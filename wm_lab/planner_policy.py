"""Step 3: World-Model Predictive Controller (MPC / Shooting Planner) + Online Adaptation.

Uses the trained `ZoneWorldModel` directly inside `get_action(obs)` to imagine H=12 steps
(60 minutes) into the future for candidate AHU/water actions, score each using the true
Comfort + Energy/CO2 trade-off, and pick the lowest-cost action.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from wm_lab.schema import BuildingSchema
from wm_lab.train_world_model import ZoneWorldModel


def _comfort_shortfall(temp_c: np.ndarray, low_c: float, high_c: float, ref_k: float = 5.0) -> np.ndarray:
    """Exact regret shape from setpoint_energy_carbon_regret.py."""
    dev = np.maximum(0.0, np.maximum(low_c - temp_c, temp_c - high_c))
    return np.where(dev <= ref_k, dev / ref_k, 1.0 + ((dev - ref_k) / ref_k) ** 2)


def _vav_controls(
    temp_c: np.ndarray,
    low_c: float,
    high_c: float,
    ahu_on: np.ndarray,
    zone_ahu: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical per-zone damper & reheat commands for a target band."""
    heat_need = np.maximum(0.0, low_c - temp_c)
    cool_need = np.maximum(0.0, temp_c - high_c)
    reheat = np.where(heat_need > 0.05, np.clip(heat_need / 1.5 * 2.0 - 1.0, -1.0, 1.0), -1.0)
    need = np.maximum(heat_need, cool_need)
    damper = np.where(need > 0.05, np.clip(need / 1.5 * 2.0 - 1.0, -1.0, 1.0), -1.0)
    off_mask = ahu_on[zone_ahu] < 0.5
    damper = np.where(off_mask, -1.0, damper)
    reheat = np.where(off_mask, -1.0, reheat)
    return damper.astype(np.float32), reheat.astype(np.float32)


class WorldModelPlannerPolicy:
    """Zero-shot building-agnostic MPC planner backed by ZoneWorldModel + EMA online adaptation."""

    name = "wm_mpc_planner"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        ckpt_path: str | Path = "wm_lab/checkpoints/fold1_wm.pt",
        horizon: int = 12,
        device: str | None = None,
    ) -> None:
        self.schema = BuildingSchema(building_meta_data, action_spec)
        self.horizon = int(horizon)
        self.start_hour = float(building_meta_data.get("morning_start_hour", 6.0))
        self.end_hour = float(building_meta_data.get("evening_start_hour", 19.0))

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(Path(ckpt_path), map_location=self.device, weights_only=True)
        self.model = ZoneWorldModel(in_dim=int(ckpt["in_dim"])).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        # Candidate templates per AHU: (ahu_on, ahu_temp, ahu_press, recirc, water_hint_temp, pump_hint)
        self.candidates = [
            (0, -1.0, -1.0,  1.0, -1.0, 0),  # 0: ALL OFF (save 100% fan/chiller)
            (1,  1.0, -0.8,  1.0, -0.5, 1),  # 1: Gentle warm/vent (low fan, high SAT)
            (1,  1.0,  0.2,  1.0,  0.4, 1),  # 2: Medium heat (AHU warm, moderate water)
            (1,  1.0,  0.9,  1.0,  1.0, 1),  # 3: Max heat (high fan + max 350K water)
            (1,  0.2, -0.8,  1.0, -1.0, 0),  # 4: Gentle cool (pump OFF, recirc max)
            (1, -0.5, -0.2,  1.0, -1.0, 0),  # 5: Medium cool (pump OFF)
            (1, -1.0,  0.8,  1.0, -1.0, 0),  # 6: Max cool (coldest SAT + high fan)
            (1, -0.4, -0.4, -1.0, -1.0, 0),  # 7: Free economizer cool (outside air, pump OFF)
        ]

        # Online test-time thermal bias adaptation (adapts World Model to unseen building walls)
        self.dt_bias = np.zeros(self.schema.n_zones, dtype=np.float32)
        self._last_pred_temp_c: np.ndarray | None = None
        self.step_count = 0

    def _hour(self, obs_arr: np.ndarray) -> float:
        s_i, c_i = self.schema.hod_sin_idx, self.schema.hod_cos_idx
        if s_i < 0 or c_i < 0:
            return (self.start_hour + self.step_count / 12.0) % 24.0
        return (math.atan2(float(obs_arr[s_i]), float(obs_arr[c_i])) % (2.0 * math.pi)) * 12.0 / math.pi

    def _rollout_ahu_candidates(self, base_state: np.ndarray, hr: float, is_now: bool, is_soon: bool) -> np.ndarray:
        """Roll out all C candidates for every AHU in one batched GPU/CPU pass over H steps."""
        s = self.schema
        v, k, c = s.n_zones, s.n_ahu, len(self.candidates)
        low_cmf = s.comfort_band_k[0] - 273.15 + 0.08
        high_cmf = s.comfort_band_k[1] - 273.15 - 0.08
        low_eco = s.eco_band_k[0] - 273.15
        high_eco = s.eco_band_k[1] - 273.15

        # Target temperature band used during rollout (switches to comfort when 06:00 arrives)
        steps_to_occ = round(((self.start_hour - hr) % 24.0) * 12.0) if is_soon else (0 if is_now else 999)
        target_low = low_cmf if (is_now or is_soon) else low_eco
        target_high = high_cmf if (is_now or is_soon) else high_eco

        # Build batched state (C, V, 16) and action (C, V, 8)
        st = np.repeat(base_state[None, :, :], c, axis=0)
        act = np.zeros((c, v, 8), dtype=np.float32)
        temps0 = base_state[:, 0]
        for ci, (on, at, ap, ar, wt, pon) in enumerate(self.candidates):
            ahu_on = np.full(k, on, dtype=np.float32)
            damp, reh = _vav_controls(temps0, target_low, target_high, ahu_on, s.zone_ahu)
            act[ci, :, 0] = damp
            act[ci, :, 1] = reh
            act[ci, :, 2] = at
            act[ci, :, 3] = ap
            act[ci, :, 4] = ar
            act[ci, :, 5] = float(on)
            act[ci, :, 6] = wt
            act[ci, :, 7] = float(pon)

        st_t = torch.from_numpy(st).to(self.device)
        act_t = torch.from_numpy(act).to(self.device)
        bias_t = torch.from_numpy(self.dt_bias).to(self.device)[None, :]

        # Approximate per-step energy feature via DeepSets encoder + Comfort trajectory score
        zone_scores = np.zeros((c, v), dtype=np.float64)
        with torch.no_grad():
            cur_st = st_t.clone()
            for h in range(self.horizon):
                x = torch.cat([cur_st, act_t], dim=-1).reshape(c * v, -1)
                dt = self.model.forward_dt(x).reshape(c, v) + bias_t
                # Predict full-building step energy if all AHUs pick candidate ci (proxy for candidate cost)
                sids = torch.arange(c, device=self.device).repeat_interleave(v)
                e_step = self.model.forward_step_energy(x, sids, c).cpu().numpy()  # (C,)

                next_temp = cur_st[:, :, 0] + dt
                cur_st[:, :, 0] = next_temp
                # Keep dist_to_low/high consistent for next step
                cur_st[:, :, 1] = next_temp - low_cmf
                cur_st[:, :, 2] = high_cmf - next_temp

                # Comfort penalty applies whenever step h is occupied (now or reaching 06:00 during precond)
                t_np = next_temp.cpu().numpy()
                active_cmf = is_now or (is_soon and (h + 1) >= steps_to_occ)
                if active_cmf:
                    cmf_pen = 0.6 * _comfort_shortfall(t_np, low_cmf, high_cmf)
                else:
                    cmf_pen = 0.6 * 0.25 * _comfort_shortfall(t_np, low_eco, high_eco)
                # Discount later steps lightly + add energy proxy (scaled to 0.2 weight per step)
                w = 0.92 ** h
                zone_scores += w * (cmf_pen + 0.2 * e_step[:, None])

        # Pick best candidate for each AHU by averaging zone_scores over that AHU's zones
        best_c = np.zeros(k, dtype=int)
        for a_i in range(k):
            mask = s.zone_ahu == a_i
            if np.any(mask):
                best_c[a_i] = int(np.argmin(zone_scores[:, mask].mean(axis=1)))
        return best_c

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        s = self.schema
        base_state = s.extract_zone_state(obs_arr)
        cur_temps = base_state[:, 0]

        # 1. Online Test-Time Adaptation: adjust bias EMA from 1-step prediction error
        if self._last_pred_temp_c is not None and self._last_pred_temp_c.shape == cur_temps.shape:
            real_dt = cur_temps - self._last_prev_temp_c
            err = np.clip(real_dt - self._last_pred_dt, -0.5, 0.5)
            self.dt_bias = 0.85 * self.dt_bias + 0.15 * err.astype(np.float32)
            self.dt_bias = np.clip(self.dt_bias, -0.4, 0.4)

        hr = self._hour(obs_arr)
        is_now = bool(obs_arr[s.cmf_now_idx] > 0.5) if s.cmf_now_idx >= 0 else False
        is_soon = bool(obs_arr[s.cmf_soon_idx] > 0.5) if s.cmf_soon_idx >= 0 else False

        # 2. Per-AHU imagination rollout
        best_c = self._rollout_ahu_candidates(base_state, hr, is_now, is_soon)
        ahu_on = np.array([self.candidates[ci][0] for ci in best_c], dtype=np.int32)
        ahu_temp = np.array([self.candidates[ci][1] for ci in best_c], dtype=np.float32)
        ahu_press = np.array([self.candidates[ci][2] for ci in best_c], dtype=np.float32)
        ahu_recirc = np.array([self.candidates[ci][3] for ci in best_c], dtype=np.float32)

        low_c = (s.comfort_band_k[0] - 273.15 + 0.08) if (is_now or is_soon) else (s.eco_band_k[0] - 273.15)
        high_c = (s.comfort_band_k[1] - 273.15 - 0.08) if (is_now or is_soon) else (s.eco_band_k[1] - 273.15)
        damper, reheat = _vav_controls(cur_temps, low_c, high_c, ahu_on, s.zone_ahu)

        # 3. Global Water Check with full-building World Model (choose best water level among 4 options)
        any_heat = bool(np.any((ahu_on[s.zone_ahu] > 0) & (reheat > -0.95)))
        water_opts = [(0, -1.0)] if not any_heat else [(0, -1.0), (1, -0.5), (1, 0.3), (1, 1.0)]
        best_score = 1e18
        best_water = (0, -1.0)
        best_pred_dt = np.zeros(s.n_zones, dtype=np.float32)

        with torch.no_grad():
            st_t = torch.from_numpy(base_state).to(self.device)
            for pon, wt in water_opts:
                act_dict = s.pack_action(ahu_temp, ahu_press, ahu_recirc, ahu_on, wt, pon, damper, reheat)
                z_act = torch.from_numpy(s.action_to_zone_matrix(act_dict)).to(self.device)
                x = torch.cat([st_t, z_act], dim=-1)
                pred_dt = (self.model.forward_dt(x) + torch.from_numpy(self.dt_bias).to(self.device)).cpu().numpy()
                sids = torch.zeros(s.n_zones, dtype=torch.long, device=self.device)
                e_pred = float(self.model.forward_step_energy(x, sids, 1).item())
                t_next = cur_temps + pred_dt
                cmf = float(np.mean(_comfort_shortfall(t_next, low_c, high_c))) if (is_now or is_soon) else 0.0
                score = 0.6 * cmf + 0.2 * e_pred
                if score < best_score:
                    best_score = score
                    best_water = (pon, wt)
                    best_pred_dt = pred_dt

        self._last_prev_temp_c = cur_temps.copy()
        self._last_pred_dt = best_pred_dt.copy()
        self._last_pred_temp_c = cur_temps + best_pred_dt
        self.step_count += 1

        return s.pack_action(
            ahu_temp, ahu_press, ahu_recirc, ahu_on, best_water[1], best_water[0], damper, reheat
        )
