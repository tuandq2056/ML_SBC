"""Track B + C: CleanV5TrackBPolicy fixing Clean-Slate V5 Comfort failures without any Crown inheritance."""
from __future__ import annotations

import math
import numpy as np

from clean_thermal_mpc import CleanThermalMPCPolicy
from gpu_models_numpy import PureNumpyOccSetNet

DEFAULT_OCC_WEIGHTS = "/home/meoluoi/sbc_persist/exp_kaggle_gpu_offline_rl_wm_20261211/kaggle_out_nb2/occ_wm_best_weights.npz"


class CleanV5TrackBPolicy(CleanThermalMPCPolicy):
    """Independent Clean-Slate V5 upgraded with causal CtrlY heat-rate RLS, active recovery=1.0, cold water precharge, and GPU OccSetNet."""

    name = "clean_v5_track_b"

    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        extra = {
            "use_gpu_occ_setnet": True,
            "gpu_occ_weights": DEFAULT_OCC_WEIGHTS,
            "gpu_occ_empty_thresh": 0.96,
            "occ_release_cold_k": 6.0,
            "use_adaptive_heat_rate": True,
            "use_water_precharge": True,
            "active_recovery_steps": 1.0,
        }
        base_kw = {}
        for k, v in kwargs.items():
            if k in extra:
                extra[k] = v
            else:
                base_kw[k] = v
        # Ensure base CleanV5 old noisy CPU MLP is disabled unless explicitly requested
        base_kw.setdefault("occ_gate_weights", None)
        super().__init__(building_meta_data=building_meta_data, action_spec=action_spec, **base_kw)
        self.PARAMS.update(extra)
        self._gpu_occ: PureNumpyOccSetNet | None = None
        if bool(self.PARAMS.get("use_gpu_occ_setnet", True)):
            self._gpu_occ = PureNumpyOccSetNet(
                str(self.PARAMS.get("gpu_occ_weights", DEFAULT_OCC_WEIGHTS)),
                building_meta_data,
                action_spec,
            )
        self._init_b_state()

    def _init_b_state(self) -> None:
        n_g = max(1, len(self._ahu_zone_groups))
        self._heat_w = np.tile([0.35, 0.10], (n_g, 1)).astype(float)
        self._heat_p = np.tile(np.eye(2) * 0.5, (n_g, 1, 1)).astype(float)
        self._n_heat = np.zeros(n_g, dtype=int)
        self._sat_prev = np.zeros(n_g, dtype=bool)
        self._asked_low_hist: list[tuple[np.ndarray, bool]] = []
        self._gpu_empty_ema = np.zeros(self.n_zones, dtype=np.float32)
        self._gpu_peak_occ = 0.0
        self._gpu_prev_occ = None
        self._last_occ_count = 0.0

    def reset(self) -> None:
        super().reset()
        gpu_occ = getattr(self, "_gpu_occ", None)
        if gpu_occ is not None:
            gpu_occ.reset()
        self._init_b_state()

    def _learn_rls(self, observed):
        super()._learn_rls(observed)
        if not bool(self.PARAMS.get("use_adaptive_heat_rate", True)):
            return
        if self.previous_observed is None or len(self.history) <= 1 or len(self._asked_low_hist) <= 1:
            return
        applied = self.history[-2]
        asked_lo, asked_active = self._asked_low_hist[-2]
        old = self.previous_observed
        q_kw = (applied["conductance"] * (applied["supply"] - old) + applied["reheat"]) * 0.001
        for ai, grp in enumerate(self._ahu_zone_groups):
            if not grp.size:
                continue
            w_g = self.zone_area[grp]
            w_g = w_g / max(float(w_g.sum()), 1e-9)
            tg0 = float(np.dot(w_g, old[grp]))
            tg1 = float(np.dot(w_g, observed[grp]))
            to = float(np.mean(applied["outside"][grp]))
            asked_g = float(np.dot(w_g, asked_lo[grp]))
            q_mean = float(np.mean(q_kw[grp]))
            sat = asked_active and (asked_g - tg0 >= 0.45) and (asked_g - tg1 >= 0.20) and (q_mean > 0.5)
            if sat and self._sat_prev[ai]:
                y = float(np.clip(tg1 - tg0, -5.0, 5.0))
                u = np.array([1.0, -(tg0 - to) / 20.0], dtype=float)
                p_mat = self._heat_p[ai]
                pu = p_mat @ u
                den = 0.995 + float(u @ pu)
                k = pu / max(den, 1e-9)
                self._heat_w[ai] += k * (y - float(u @ self._heat_w[ai]))
                self._heat_p[ai] = (p_mat - np.outer(k, pu)) / 0.995
                self._n_heat[ai] += 1
            self._sat_prev[ai] = sat

    def _group_lead_steps(self, ai: int, tg: float, to: float, target: float, cap: int) -> int:
        t, n = float(tg), 0
        h0, h1 = float(self._heat_w[ai, 0]), max(0.0, float(self._heat_w[ai, 1]))
        while t < target and n < cap:
            t += float(np.clip(h0 - h1 * (t - to) / 20.0, 0.02, 3.0))
            n += 1
        return n if t >= target else cap

    def _band(self, obs, temps, hr, weekday, occ, oat_mean, outside_ahu):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        now = bool(obs_arr[self._comfort_now_idx] > 0.5) if self._comfort_now_idx >= 0 else bool(weekday and (self.start_hour <= hr < self.end_hour))
        soon_env = bool(obs_arr[self._comfort_soon_idx] > 0.5) if self._comfort_soon_idx >= 0 else False
        before = (self.start_hour - hr) % 24.0
        aligned = weekday and (0.0 < (self.end_hour - hr) % 24.0 <= 1.0 / 12.0 + 1e-3)

        default = self.comfort_band if now else self.eco_band
        low = np.full(self.n_zones, default[0])
        high = np.full(self.n_zones, default[1])
        valid = (self.zone_low_obs >= 0) & (self.zone_high_obs >= 0)
        if np.any(valid):
            s_lo = obs_arr[self.zone_low_obs[valid]].astype(float)
            s_hi = obs_arr[self.zone_high_obs[valid]].astype(float)
            good = (s_lo > 150.0) & (s_hi < 450.0) & (s_hi > s_lo)
            idx = np.flatnonzero(valid)[good]
            low[idx] = s_lo[good]
            high[idx] = s_hi[good]

        if aligned:
            self.holiday_steps = 0
            low[:] = float(self.PARAMS["standby_minimum"])
            high[:] = float(self.PARAMS["standby_maximum"])
            self._asked_low_hist.append((low.copy(), False))
            return low, high, False

        if now:
            self._pre_started[:] = False
            low = np.maximum(low, self.comfort_band[0])
            high = np.minimum(high, self.comfort_band[1])
            err = np.where(np.isfinite(self.model_error), np.maximum(self.model_error, 0.0), 0.08)
            margin = np.clip(0.032 + 1.60 * err, 0.032, 0.080)
            low += margin if (oat_mean - 273.15) >= 14.0 else np.where(err <= 0.03, 0.04, 0.08)
            high -= margin

            self.holiday_steps = self.holiday_steps + 1 if occ <= 0.0 else 0
            if self.holiday_steps >= 24:
                low[:] = float(self.PARAMS["standby_minimum"])
                high[:] = float(self.PARAMS["standby_maximum"])
            elif self._gpu_occ is not None and bool(self.PARAMS.get("use_gpu_occ_setnet", True)):
                if hr < 13.0:
                    self._gpu_peak_occ = max(self._gpu_peak_occ, float(occ))
                should_run = bool(hr >= 13.25)
                if hr >= 11.0:
                    p_occ, _ = self._gpu_occ.step(obs_arr, compute_occ=should_run)
                else:
                    p_occ = np.ones(self.n_zones, dtype=np.float32)
                if should_run:
                    if self._gpu_prev_occ is not None and occ > self._gpu_prev_occ + 0.5:
                        self._gpu_empty_ema *= 0.25
                    elif occ >= max(self._gpu_peak_occ, 1.0) * 0.92:
                        self._gpu_empty_ema *= 0.50
                    else:
                        self._gpu_empty_ema = 0.70 * self._gpu_empty_ema + 0.30 * (1.0 - p_occ)
                    self._gpu_prev_occ = float(occ)
                    released = self._gpu_empty_ema >= float(self.PARAMS.get("gpu_occ_empty_thresh", 0.96))
                    if np.any(released):
                        sb_lo = float(self.PARAMS["standby_minimum"])
                        sb_hi = float(self.PARAMS["standby_maximum"])
                        rel_c = float(self.PARAMS.get("occ_release_cold_k", 6.0))
                        low = np.where(released, np.maximum(sb_lo, self.comfort_band[0] - rel_c), low)
                        high = np.where(released, np.minimum(sb_hi, self.comfort_band[1] + 10.0), high)
        else:
            self.holiday_steps = 0
            self._gpu_empty_ema.fill(0.0)
            self._gpu_peak_occ = 0.0
            self._gpu_prev_occ = None
            if hr >= 11.0 and self._gpu_occ is not None:
                self._gpu_occ.step(obs_arr, compute_occ=False)
            low[:] = float(self.PARAMS["standby_minimum"])
            high[:] = float(self.PARAMS["standby_maximum"])
            holiday_abort = (self._comfort_soon_idx >= 0) and (before <= 1.0 + 1e-3) and (not soon_env)
            if (not (weekday or soon_env)) or holiday_abort or before > 4.5:
                self._pre_started[:] = False
            elif 0.0 < before <= 4.5:
                target_lo = self.comfort_band[0] + 0.06
                target_hi = self.comfort_band[1] - 0.06
                arr_lead = 0.35 if (oat_mean - 273.15) < 5.0 else 0.15
                plant_w = float(self.PARAMS["plant_power_w"])
                for ai, group in enumerate(self._ahu_zone_groups):
                    if not group.size:
                        continue
                    tg = float(np.average(temps[group], weights=self.zone_area[group]))
                    to_g = float(outside_ahu[ai]) if ai < len(outside_ahu) else oat_mean
                    if not self._pre_started[ai]:
                        if bool(self.PARAMS.get("use_adaptive_heat_rate", True)) and self._n_heat[ai] >= 8:
                            lead_h = self._group_lead_steps(ai, tg, to_g, target_lo, 43) / 12.0
                            if (not soon_env) and lead_h <= 1.0:
                                lead_h = 0.0
                            eff_req = min(3.5, max(0.0, 0.92 * lead_h + 0.05))
                            if lead_h > 0.0 and eff_req > 1.0 and before <= eff_req:
                                self._pre_started[ai] = True
                                self._pre_t0[ai] = tg
                                self._pre_h0[ai] = max(before - arr_lead, 1.0 / 12.0)
                        elif weekday:
                            gap = max(0.0, target_lo - tg)
                            if gap > 5.0:
                                q_net = max(25000.0, plant_w - 0.5 * self._ua_tot * max(target_lo - to_g, 0.0))
                                r_prior = float(np.clip((q_net * 3600.0) / max(2.0 * self._c_tot, 1e6), 1.8, 25.0))
                                g_lead = float(np.clip(gap / r_prior + 0.05, 0.0, 3.5))
                                if g_lead > 1.25 and before <= g_lead:
                                    self._pre_started[ai] = True
                                    self._pre_t0[ai] = tg
                                    self._pre_h0[ai] = max(before - arr_lead, 1.0 / 12.0)
                    if self._pre_started[ai]:
                        prog = float(np.clip(1.0 - max(0.0, before - arr_lead) / max(self._pre_h0[ai], 1.0 / 12.0), 0.0, 1.0))
                        shaped = 3.0 * prog ** 2 - 2.0 * prog ** 3
                        low[group] = np.minimum(target_lo, self._pre_t0[ai] + shaped * (target_lo - self._pre_t0[ai]))
                    if soon_env and before <= 1.0:
                        prog_s = float(np.clip(1.0 - max(0.0, before - 0.083) / 0.917, 0.0, 1.0))
                        shaped_s = 3.0 * prog_s ** 2 - 2.0 * prog_s ** 3
                        ramp_lo = self.eco_band[0] + shaped_s * (target_lo - self.eco_band[0])
                        low[group] = np.maximum(low[group], ramp_lo)
                        high[group] = self.eco_band[1] + shaped_s * (target_hi - self.eco_band[1])

        rec = max(1.0, float(self.PARAMS.get("active_recovery_steps", 1.0))) if now else max(1.0, float(self.PARAMS.get("active_recovery_steps", 1.0)))
        low = np.minimum(low, temps + np.maximum((low - temps) / rec, 0.0))
        high = np.maximum(high, temps - np.maximum((temps - high) / rec, 0.0))
        self._asked_low_hist.append((low.copy(), bool(now or soon_env or np.any(self._pre_started))))
        return low, high, now

    def get_action(self, obs):
        if not bool(self.PARAMS.get("use_water_precharge", True)):
            return super().get_action(obs)
        # Ensure water_target gets precharged before opening on cold mornings by touching last_heating_step
        arr = np.asarray(obs, dtype=float).reshape(-1)
        soon_env = bool(arr[self._comfort_soon_idx] > 0.5) if self._comfort_soon_idx >= 0 else False
        now_env = bool(arr[self._comfort_now_idx] > 0.5) if self._comfort_now_idx >= 0 else False
        if soon_env and (not now_env) and self.oat_ema_c is not None and self.oat_ema_c < 13.0:
            temps = self._zone_temperatures(arr)
            if float(np.min(temps)) < self.comfort_band[0] + 0.4:
                self.last_heating_step = self.step_count
        return super().get_action(obs)
