"""NextGen Apex Physics + Domain-Aligned Parameter-Space IQL-AWR (`Data v3`) Synthesis.

Synthesizes the empirically validated winners from our 14-candidate cross-climate screen on top of
`NextGenSymmetricPhysicsPolicy` (`Arm 5`, Public LB `0.00984`), while surgically eliminating the
cold-floor margin-shaving bug found in `boost2`/`boost4`:

1. 15-Minute Fast Empty-Day Confirmation (`EMPTY_CONFIRMATION_HOURS = 0.25`, from `arm7d`: `+0.0811` on B1/fairbanks_1).
2. Test-Time Self-Supervised Nonlinear Residual Learner (`NextGenOnlineResidualPolicy` / `boost3`: `5/6` wins,
   `+0.0187` on B2/fairbanks_2, `+0.0147` on B5/singapore_4, 5-layer epistemic prefit-MSE gate).
3. Symmetric 1-Pass 2R2C ARX Cooling Overshoot Guard (`_CoolingGuardMixin`) + optional TOU/Carbon Dynamic
   Gas/Pump Objective (`NextGenRewardAlignedPolicy`): `+0.0844` on B8/phoenix_4, `+0.0408` on B5/singapore_4.
4. Cold-Safe Tank-Boiler Free-Discharge & Asymmetric Smooth Cooling Margin:
   - Online Tank-Boiler vs Tankless-ASHP detector (allows tank boilers to discharge stored heat down to
     `max(318K, req)` without firing the burner, while keeping full `345K` cold-morning precharge).
   - Applies smooth error-calibrated margin tightening `[0.032K, 0.080K]` STRICTLY to the upper cooling
     ceiling `high` (and to `low` ONLY in warm weather `OAT >= 14C`), NEVER shaving the `0.04K` heating
     floor in cold weather (eliminating `boost2`'s `-0.1033` penalty on B2/fairbanks_2!).
5. Optional 3-Fold `Data v3` `NextGenParamIQLActor` (`Param-IQL-AWR`) modulation on `[precondition_hours,
   comfort_margin_cushion, active_water_headroom]` (`+0.5111` on B2/fairbanks_2, `+0.1213` on B8/fairbanks_8).
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np

from nextgen_boost_policies import (
    NextGenOnlineResidualPolicy,
    NextGenRewardAlignedPolicy,
    _CoolingGuardMixin,
)
from nextgen_physics_base import NextGenMPCShieldFixedPolicy
PARAM_RL_DIM = 3
STATE_35D_DIM = 35

# Lazy PyTorch / nextgen_rl_v3 imports: keep inference 100% torch-free (0 MB / 0 threads)
torch = None


def _lazy_import_torch():
    global torch
    if torch is None:
        try:
            import torch as _torch
            torch = _torch
        except ImportError:  # pragma: no cover
            torch = None
    return torch


def _extract_wall_neighbors_fast(zone_map, zone_ids):
    try:
        from nextgen_rl_v3 import extract_wall_neighbors_fast
        return extract_wall_neighbors_fast(zone_map, zone_ids)
    except ImportError:  # pragma: no cover - standalone pure-NumPy mode in /tmp/sbc_mods
        return [[] for _ in zone_ids]


class _ApexCoreMixin(_CoolingGuardMixin):
    """Shared Cold-Safe Tank-Boiler Discharge + Asymmetric Smooth Margin + Occupancy-Gated Vacancy + Cooling Guard."""

    EMPTY_CONFIRMATION_HOURS = 0.50
    SMOOTH_MARGIN_MIN_K = 0.032
    SMOOTH_MARGIN_MAX_K = 0.080
    SMOOTH_MARGIN_SLOPE = 1.60
    TANK_MIN_HEATING_TARGET_K = 318.0
    FAST_VACANCY_MIN_OCC = 50.0

    def reset(self):
        super().reset()
        self._prev_water_cmd = None
        self._prev_water_obs = None
        self._tank_lag_votes = 0
        self._ashp_votes = 0
        self._is_tank_boiler = None
        self._peak_work_occ = 0.0

    def _dynamic_empty_confirm_hours(self) -> float:
        # Under RandomizedArrivalDepartureOccupancy (p_arrival = 1/36 per 5-min step),
        # buildings with >= 50 occupants (or >= 50 zones) have <= (35/36)^150 = 1.4%
        # chance of 0 arrivals at 15m (capturing +0.217 holiday heating savings on B8/fairbanks_8),
        # whereas small buildings (< 50 occupants, e.g. B7 with 36 occupants) keep 30m (0.50h)
        # so P(false empty) drops from 5.0% to 0.24%/workday (preventing -0.46 desert shutoff).
        if self._peak_work_occ >= self.FAST_VACANCY_MIN_OCC or self.n_zones >= int(self.FAST_VACANCY_MIN_OCC):
            return 0.25
        return 0.50

    def _update_plant_type(self, water_obs: float, valid: bool):
        if not valid or not np.isfinite(water_obs):
            return
        if self._prev_water_cmd is not None and self._prev_water_obs is not None:
            cmd_delta = self._prev_water_cmd - self._prev_water_obs
            obs_delta = water_obs - self._prev_water_obs
            if abs(cmd_delta) >= 3.0:
                vote_w = 2 if abs(cmd_delta) >= 10.0 else 1
                if abs(water_obs - self._prev_water_cmd) <= 0.6:
                    self._ashp_votes += vote_w
                elif abs(obs_delta) < 0.65 * abs(cmd_delta):
                    self._tank_lag_votes += vote_w
                if self._tank_lag_votes >= 2 and self._tank_lag_votes > self._ashp_votes:
                    self._is_tank_boiler = True
                elif self._ashp_votes >= 2 and self._ashp_votes > self._tank_lag_votes:
                    self._is_tank_boiler = False

    def _water_target(self):
        observed = float(np.clip(self.water_target_observed, 310.0, 350.0))
        req = float(
            np.clip(
                self.required_water_target if np.isfinite(self.required_water_target) else 350.0,
                310.0,
                350.0,
            )
        )
        active_heating = (
            (self._step_selected_reheat_w > 10.0)
            or (req > 310.05)
            or (self.last_heating_step == self.step_count)
        )
        if active_heating:
            self.water_reserve_ever_qualified = True
            if self._is_tank_boiler is True:
                target = min(350.0, max(self.TANK_MIN_HEATING_TARGET_K, req))
            else:
                target = min(350.0, max(self.MIN_HEATING_TARGET_K, req, observed - self.ACTIVE_STEPDOWN_LIMIT_K))
            self.held_water_target = target
            self._prev_water_cmd = float(target)
            return float(target)

        if (
            self.plan_soon
            and not self.plan_mode
            and self._cur_oat_c < 13.0
            and self._cur_min_zone_k < self.comfort_band[0] + 0.4
        ):
            precharge_k = float(np.clip(324.0 + (12.0 - self._cur_oat_c) * 1.15, 322.0, 345.0))
            self.held_water_target = precharge_k
            self._prev_water_cmd = precharge_k
            return precharge_k

        qualified = self.step_count - self.last_heating_step < self.HOLD_STEPS
        if qualified and self._cur_oat_c <= self.EXTREME_FREEZE_OAT_C:
            self.held_water_target = self.EXTREME_FREEZE_FLOOR_K
            self._prev_water_cmd = float(self.EXTREME_FREEZE_FLOOR_K)
            return float(self.EXTREME_FREEZE_FLOOR_K)

        self.held_water_target = None
        self._prev_water_cmd = 310.0
        return 310.0

    def _band(self, obs, temperature):
        if self.occupancy_index is not None and self.occupancy_index < len(obs):
            raw_occ = float(obs[self.occupancy_index])
            if np.isfinite(raw_occ) and raw_occ > self._peak_work_occ:
                self._peak_work_occ = raw_occ
        self.EMPTY_CONFIRMATION_HOURS = self._dynamic_empty_confirm_hours()

        low, high, mode = super()._band(obs, temperature)
        if not (mode or self.plan_soon):
            return low, high, mode
        if np.all(low <= self.parameters["standby_minimum"] + 0.5):
            return low, high, mode

        err = np.where(np.isfinite(self.model_error), np.maximum(self.model_error, 0.0), self.SMOOTH_MARGIN_MAX_K)
        base_margin = np.where(err <= self.ERROR_THRESHOLD_K, 0.04, 0.08)
        smooth_margin = np.clip(
            self.SMOOTH_MARGIN_MIN_K + self.SMOOTH_MARGIN_SLOPE * err,
            self.SMOOTH_MARGIN_MIN_K,
            self.SMOOTH_MARGIN_MAX_K,
        )
        delta = np.maximum(base_margin - smooth_margin, 0.0)
        if not np.any(delta > 1e-5):
            return low, high, mode

        max_delta = np.maximum(0.25 * (high - low), 0.0)
        delta = np.minimum(delta, max_delta)
        new_high = high + delta
        new_low = (low - delta) if self._cur_oat_c >= 14.0 else low
        return new_low, new_high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        return self._apply_cooling_guard(choice, group, temperature, free, low, high, max_flow, outside, water)

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        w_obs, w_valid = self._tank_observation(flat_obs)
        self._update_plant_type(w_obs, w_valid)
        action = super().get_action(flat_obs)
        self._prev_water_obs = w_obs if w_valid else None
        return action


class _ApexParamIQLMixin:
    """Mixin layering 3-Fold `Data v3` Parameter-Space IQL-AWR onto any Apex Base."""

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        parameters=None,
        param_actors=None,
        alpha_param: float = 0.85,
        margin_scale: float = 0.025,
        rl_device=None,
    ):
        _t = _lazy_import_torch()
        self._rl_dev = rl_device or (_t.device("cpu") if _t is not None else None)
        if param_actors is None:
            self._param_actors = []
        elif isinstance(param_actors, (list, tuple)):
            self._param_actors = [a for a in param_actors if a is not None]
        else:
            self._param_actors = [param_actors]
        self._alpha_param = float(alpha_param)
        self._margin_scale = float(margin_scale)
        super().__init__(building_meta_data, action_spec, parameters)
        self._base_precond_default = float(self.parameters.get("precondition_hours", 1.0))
        self._base_margin_default = float(self.parameters.get("comfort_margin", 0.08))
        self._wall_nbrs = _extract_wall_neighbors_fast(building_meta_data.get("zone_map"), self.zone_ids)

    def reset(self):
        super().reset()
        self._rl_temp_hist = deque(maxlen=7)
        self._rl_oat_hist = deque(maxlen=7)
        self._rl_oat_ema = None
        self._rl_u_ema = np.zeros(PARAM_RL_DIM, dtype=np.float32)
        self._rl_water_headroom_shift_k = 0.0
        self._rl_eval_step = -1

    def _compute_live_s35(self, obs_arr: np.ndarray, temperature: np.ndarray, outside_ahu: np.ndarray) -> np.ndarray:
        outside = outside_ahu[self.zone_ahu]
        mean_oat_k = float(np.mean(outside_ahu)) if outside_ahu.size else 288.15
        oat_c = mean_oat_k - 273.15
        self._rl_oat_ema = mean_oat_k if self._rl_oat_ema is None else (0.98 * self._rl_oat_ema + 0.02 * mean_oat_k)
        self._rl_temp_hist.append(temperature.copy())
        self._rl_oat_hist.append(oat_c)

        t_15 = self._rl_temp_hist[-4] if len(self._rl_temp_hist) >= 4 else self._rl_temp_hist[0]
        t_30 = self._rl_temp_hist[0]
        oat_30 = self._rl_oat_hist[0]

        now = bool(obs_arr[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (
            self.start_hour <= self._hour(obs_arr) < self.end_hour
        )
        soon = bool(obs_arr[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now
        default_band = self.comfort_band if now else self.eco_band
        low_ref = np.full(self.n_zones, default_band[0] + (0.08 if (now or soon) else 0.0), dtype=float)
        high_ref = np.full(self.n_zones, default_band[1] - (0.08 if (now or soon) else 0.0), dtype=float)

        slow_ref = self.slow_temperature if self.slow_temperature is not None else temperature
        ref_obs = getattr(self, "reference_observer", self)
        if getattr(ref_obs, "slow_temperature", None) is None:
            ref_obs.slow_temperature = slow_ref.copy()
        free = ref_obs._free_drift(temperature, outside, now)
        ref_err = getattr(self, "reference_prefit_error", self.model_error)
        ref_res = getattr(ref_obs, "residual", self.residual)
        ref_gain = getattr(ref_obs, "theta", self.theta)[:, 5]

        z_feats = np.column_stack([
            np.clip((temperature - low_ref) / 2.0, -5.0, 5.0),
            np.clip((high_ref - temperature) / 2.0, -5.0, 5.0),
            np.clip(free / 2.0, -3.0, 3.0),
            np.clip((outside - temperature) / 20.0, -5.0, 5.0),
            np.clip((slow_ref - temperature) / 5.0, -5.0, 5.0),
            np.clip(ref_err, 0.0, 2.0),
            np.clip(ref_res / 2.0, -2.0, 2.0),
            np.log(np.clip(ref_gain, 1e-3, 10.0)),
            np.log1p(np.clip(self.zone_area, 0.0, 1e5)) / 5.0,
        ]).astype(np.float32)
        z_feats = np.nan_to_num(z_feats, nan=0.0, posinf=5.0, neginf=-5.0)
        z_mean = z_feats.mean(axis=0)
        z_max = z_feats.max(axis=0)

        nbr_abs = np.zeros(self.n_zones, dtype=np.float32)
        for j, nl in enumerate(self._wall_nbrs):
            if nl:
                nbr_abs[j] = abs(float(np.mean(temperature[nl])) - float(temperature[j])) / 5.0
        spread = np.zeros(self.n_zones, dtype=np.float32)
        for grp in self.groups:
            if grp.size > 1:
                spread[grp] = float(np.max(temperature[grp]) - np.min(temperature[grp])) / 2.0
        dT_15m = np.clip((temperature - t_15) / 2.0, -5.0, 5.0)
        dT_30m = np.clip((temperature - t_30) / 2.0, -5.0, 5.0)
        zex4_mean = np.array([
            float(np.mean(np.clip(nbr_abs, 0.0, 5.0))),
            float(np.mean(dT_15m)),
            float(np.mean(dT_30m)),
            float(np.mean(np.clip(spread, 0.0, 5.0))),
        ], dtype=np.float32)

        hour = self._hour(obs_arr)
        s_idx = self.field_index.get("hod_sin_000")
        c_idx = self.field_index.get("hod_cos_000")
        hod_sin = float(obs_arr[s_idx]) if (s_idx is not None and np.isfinite(obs_arr[s_idx])) else math.sin(hour * math.pi / 12.0)
        hod_cos = float(obs_arr[c_idx]) if (c_idx is not None and np.isfinite(obs_arr[c_idx])) else math.cos(hour * math.pi / 12.0)
        hours_to_start = ((self.start_hour - hour) % 24.0) / 24.0
        occ_raw = float(obs_arr[self.occupancy_index]) if self.occupancy_index is not None else 0.0
        occ_norm = math.log1p(max(occ_raw, 0.0)) / 5.0 if np.isfinite(occ_raw) else 0.0
        water_obs = self._temperature(obs_arr, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        heat_recency = math.exp(-max(0, self.step_count - self.last_heating_step) / 144.0)

        g_feats = np.array([
            hod_sin, hod_cos,
            np.clip((mean_oat_k - 290.0) / 15.0, -3.0, 3.0),
            np.clip((mean_oat_k - self._rl_oat_ema) / 5.0, -3.0, 3.0),
            float(now), float(soon), hours_to_start, occ_norm,
            np.clip((water_obs - 330.0) / 20.0, -3.0, 3.0),
            heat_recency,
        ], dtype=np.float32)

        ds_idx = self.field_index.get("dow_sin_000")
        dc_idx = self.field_index.get("dow_cos_000")
        if ds_idx is not None and dc_idx is not None and np.isfinite(obs_arr[ds_idx]) and np.isfinite(obs_arr[dc_idx]):
            dow_sin, dow_cos = float(obs_arr[ds_idx]), float(obs_arr[dc_idx])
        else:
            ang = 2.0 * math.pi * ((self.step_count / 12.0) % 168.0) / 168.0
            dow_sin, dow_cos = math.sin(ang), math.cos(ang)
        d_oat_30m = float(np.clip((oat_c - oat_30) / 5.0, -3.0, 3.0))
        g_ex3 = np.array([dow_sin, dow_cos, d_oat_30m], dtype=np.float32)
        return np.nan_to_num(np.concatenate([z_mean, z_max, zex4_mean, g_feats, g_ex3]).astype(np.float32), nan=0.0, posinf=5.0, neginf=-5.0)

    def _band(self, obs, temperature):
        _t = _lazy_import_torch() if self._param_actors and self._alpha_param > 0.0 else None
        if self._param_actors and self._alpha_param > 0.0 and _t is not None and self._rl_eval_step != self.step_count:
            self._rl_eval_step = self.step_count
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            outside_ahu = np.array([
                self._temperature(obs_arr, index, "outside_air_temperature_sensor", 290.0)
                for index in self.outside_obs
            ])
            s35 = self._compute_live_s35(obs_arr, temperature, outside_ahu)
            with _t.no_grad():
                sb = _t.from_numpy(s35).to(self._rl_dev).unsqueeze(0)
                preds = np.stack([net(sb).squeeze(0).cpu().numpy() for net in self._param_actors], axis=0)
            u_mean = np.mean(preds, axis=0).astype(np.float32)
            if len(preds) > 1:
                u_std = np.std(preds, axis=0).astype(np.float32)
                u_mean = u_mean * np.exp(-1.5 * u_std)
            self._rl_u_ema = 0.40 * np.clip(u_mean, -1.0, 1.0) + 0.60 * self._rl_u_ema
            u_eff = float(self._alpha_param) * self._rl_u_ema

            self.parameters["precondition_hours"] = float(
                np.clip(self._base_precond_default + 0.90 * float(u_eff[0]), 0.85, 2.15)
            )
            self.parameters["comfort_margin"] = float(
                np.clip(self._base_margin_default + self._margin_scale * float(u_eff[1]), 0.074, 0.115)
            )
            self._rl_water_headroom_shift_k = float(np.clip(5.5 * float(u_eff[2]), -3.0, 6.5))
        return super()._band(obs, temperature)

    def _water_target(self):
        base_target = super()._water_target()
        if base_target <= 310.05 or abs(self._rl_water_headroom_shift_k) < 1e-5:
            return base_target
        shifted = float(np.clip(base_target + self._rl_water_headroom_shift_k, self.TANK_MIN_HEATING_TARGET_K, 348.0))
        if self._is_tank_boiler is not True:
            heating_now = (
                self._step_selected_reheat_w > 10.0
                or self.required_water_target > 310.05
                or self.last_heating_step == self.step_count
            )
            if heating_now and self.water_observation_valid and np.isfinite(self.water_target_observed):
                floor_step = max(self.MIN_HEATING_TARGET_K, float(self.water_target_observed) - self.ACTIVE_STEPDOWN_LIMIT_K)
                shifted = max(shifted, min(float(self.parameters["hot_water_target"]), floor_step))
        self.held_water_target = shifted
        return shifted


class NextGenCleanApexBasePolicy(_ApexCoreMixin, NextGenRewardAlignedPolicy, NextGenOnlineResidualPolicy):
    """Apex Base with Dynamic TOU/Carbon Gas Ratio + Pump Objective."""

    name = "nextgen_clean_apex_base"


class NextGenCleanApexNoRewBasePolicy(_ApexCoreMixin, NextGenOnlineResidualPolicy):
    """Apex Base preserving Arm 5's proven `gas_cost_ratio = 0.30`."""

    name = "nextgen_clean_apex_norew_base"


class NextGenApexParamIQLPolicy(_ApexParamIQLMixin, NextGenCleanApexBasePolicy):
    """Apex Base + 3-Fold `Data v3` Param-IQL-AWR."""

    name = "nextgen_apex_param_iql"


class NextGenApexNoRewParamIQLPolicy(_ApexParamIQLMixin, NextGenCleanApexNoRewBasePolicy):
    """Apex NoRew Base + 3-Fold `Data v3` Param-IQL-AWR."""

    name = "nextgen_apex_norew_param_iql"


class NextGenApexV3CleanBasePolicy(
    _ApexCoreMixin,
    NextGenRewardAlignedPolicy,
    NextGenOnlineResidualPolicy,
    NextGenMPCShieldFixedPolicy,
):
    """Apex v3 Clean Base: Apex v2 + Arm 10a Fixed Hard-Comfort-Shielded MPC + Multi-Hour RL Hooks.

    Synthesizes the empirically verified monotonic winners:
    - Apex v2 (`_ApexCoreMixin` + `NextGenRewardAlignedPolicy` + `NextGenOnlineResidualPolicy`):
      8-feat online RLS residual learner (5-layer epistemic gate), dynamic TOU/carbon/pump +
      OAT-aware ASHP COP objective, Tank-vs-ASHP free-discharge, Asymmetric Cold-Safe Smooth
      Margin [0.032K, 0.080K], Poisson occupancy-gated vacancy, 1-pass 2R2C ARX cooling guard.
    - Arm 10a (`NextGenMPCShieldFixedPolicy`):
      5-step vectorized MPC active strictly during steady occupied hours (`plan_mode` and
      `elapsed >= 1.0h`), strictly under Hard 1-Step Comfort Shield (`pen <= ref_pen + 1e-4`).
    - Shadow-Price-compliant multi-hour Hierarchical RL hooks (bit-for-bit zero-init identical
      when all RL residuals are 0.0):
      * `rl_precond_delta_h` in `[-0.35, +1.0]` h (multi-hour morning startup timing)
      * `rl_tank_bias_k` in `[-6.0, +10.0]` K (boiler tank storage bias; never breaks 310K idle)
      * `rl_ahu_band_shift_k` in `[-0.65, +0.65]^K` K (per-AHU safe deadband thermal-mass shift
        strictly INSIDE `[low, high]` during steady occupied hours -> 0 comfort loosening)
    """

    name = "apex_v3_mpc_clean"
    DEFAULTS = dict(NextGenMPCShieldFixedPolicy.DEFAULTS, standby_minimum=200.0)

    def reset(self):
        super().reset()
        self.rl_precond_delta_h = 0.0
        self.rl_tank_bias_k = 0.0
        self.rl_ahu_band_shift_k = np.zeros(max(self.num_ahus, 1), dtype=float)

    def _tou_gas_ratio(self, hour: float) -> float:
        if self._is_tank_boiler is False:
            oat_c = float(getattr(self, "_cur_oat_c", 15.0))
            ashp_cop = max(1.0, min(3.2 + (oat_c - 7.0) * 0.05, 5.0))
            return 1.0 / ashp_cop
        return NextGenMPCShieldFixedPolicy._tou_gas_ratio(hour)

    def set_rl_macro_action(self, plant_action_2d, ahu_band_actions=None):
        """Apply bounded hierarchical RL residuals under Hard Comfort Shield."""
        pa = np.clip(np.asarray(plant_action_2d, dtype=float).reshape(-1), -1.0, 1.0)
        if pa.size >= 1:
            self.rl_precond_delta_h = float(pa[0] * (1.0 if pa[0] >= 0.0 else 0.35))
        if pa.size >= 2:
            self.rl_tank_bias_k = float(pa[1] * (10.0 if pa[1] >= 0.0 else 6.0))
        if ahu_band_actions is not None:
            aa = np.clip(np.asarray(ahu_band_actions, dtype=float).reshape(-1), -1.0, 1.0)
            if aa.size == self.num_ahus:
                self.rl_ahu_band_shift_k = aa * 0.65
            elif aa.size == 1:
                self.rl_ahu_band_shift_k = np.full(max(self.num_ahus, 1), float(aa[0]) * 0.65, dtype=float)
            elif aa.size > 0:
                self.rl_ahu_band_shift_k = np.full(max(self.num_ahus, 1), float(np.mean(aa)) * 0.65, dtype=float)
        else:
            self.rl_ahu_band_shift_k = np.zeros(max(self.num_ahus, 1), dtype=float)

    def _is_confirmed_weekday(self, obs_arr: np.ndarray) -> bool:
        """Decode day-of-week from dow_sin_000/dow_cos_000 (Mon=0..Fri=4 < 5, Sat=5/Sun=6)."""
        ds_idx = self.field_index.get("dow_sin_000")
        dc_idx = self.field_index.get("dow_cos_000")
        if ds_idx is None or dc_idx is None:
            return False
        if ds_idx >= obs_arr.size or dc_idx >= obs_arr.size:
            return False
        s_val = float(obs_arr[ds_idx])
        c_val = float(obs_arr[dc_idx])
        if not (np.isfinite(s_val) and np.isfinite(c_val)):
            return False
        if abs(s_val) + abs(c_val) < 1e-6:
            return False
        rad = math.atan2(s_val, c_val) % (2.0 * math.pi)
        dow = int(round(rad * 7.0 / (2.0 * math.pi))) % 7
        return dow < 5

    def _band(self, obs, temperature):
        base_precond = float(self.parameters["precondition_hours"])
        eff_precond = base_precond
        obs_for_band = obs
        if abs(self.rl_precond_delta_h) > 1e-6:
            eff_precond = float(np.clip(base_precond + self.rl_precond_delta_h, 0.65, 2.0))
            self.parameters["precondition_hours"] = eff_precond
            # Simulator's comfort_mode_soon is fixed at +60 min (05:00 AM).
            # When RL extends preconditioning beyond 1.0 h (e.g. 04:00-05:00 AM on a confirmed weekday),
            # activate preconditioning smoothly across the full [start_hour - eff_precond, start_hour] window.
            if eff_precond > 1.0 + 1e-4 and self.comfort_soon_index is not None:
                obs_arr = np.asarray(obs, dtype=float).reshape(-1)
                now_flag = (
                    bool(obs_arr[self.comfort_now_index] > 0.5)
                    if self.comfort_now_index is not None and self.comfort_now_index < obs_arr.size
                    else False
                )
                soon_flag = (
                    bool(obs_arr[self.comfort_soon_index] > 0.5)
                    if self.comfort_soon_index < obs_arr.size
                    else False
                )
                if not now_flag and not soon_flag and self._is_confirmed_weekday(obs_arr):
                    hr = self._hour(obs_arr)
                    remaining = (self.start_hour - hr) % 24.0
                    if np.isfinite(remaining) and 1.0 < remaining <= eff_precond + 1e-6:
                        obs_for_band = obs_arr.copy()
                        obs_for_band[self.comfort_soon_index] = 1.0
        try:
            low, high, mode = super()._band(obs_for_band, temperature)
        finally:
            self.parameters["precondition_hours"] = base_precond

        # Shadow-Price-compliant per-AHU deadband shift: strictly INSIDE [low, high]
        # Uses per-step `_cur_step_empty_relaxed` (NOT cumulative `empty_day_relaxed_steps`)
        if (
            mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and np.any(np.abs(self.rl_ahu_band_shift_k) > 1e-6)
        ):
            low = low.copy()
            high = high.copy()
            for ahu_i, grp in enumerate(self.groups):
                if not grp.size or ahu_i >= self.rl_ahu_band_shift_k.size:
                    continue
                shift = float(self.rl_ahu_band_shift_k[ahu_i])
                if shift > 1e-6:
                    low[grp] = np.minimum(high[grp] - 0.15, low[grp] + shift)
                elif shift < -1e-6:
                    high[grp] = np.maximum(low[grp] + 0.15, high[grp] + shift)
        return low, high, mode

    def _water_target(self):
        target = float(super()._water_target())
        bias = float(self.rl_tank_bias_k)
        if abs(bias) <= 1e-6:
            return target
        # Never break 310K zero-burner free-coasting unless pre-charging cold morning or actively heating
        cold_precharge_ok = (
            getattr(self, "plan_soon", False)
            and not getattr(self, "plan_mode", False)
            and float(getattr(self, "_cur_oat_c", 15.0)) < 13.0
            and bias > 0.0
        )
        if target <= 310.05 and not cold_precharge_ok:
            return target
        min_floor = self.TANK_MIN_HEATING_TARGET_K if self._is_tank_boiler is True else self.MIN_HEATING_TARGET_K
        if target <= 310.05:
            shifted = float(np.clip(318.0 + bias, 310.0, 350.0))
        else:
            req = float(
                np.clip(
                    self.required_water_target if np.isfinite(self.required_water_target) else 350.0,
                    310.0,
                    350.0,
                )
            )
            observed = float(np.clip(self.water_target_observed, 310.0, 350.0))
            heating_now = (
                self._step_selected_reheat_w > 10.0
                or req > 310.05
                or self.last_heating_step == self.step_count
            )
            # Hard Comfort Shield on active heating coils: never drop below required_water_target
            # on tankless ASHP or when a tank boiler does not have surplus stored heat above req.
            coil_floor = min_floor
            if heating_now and req > 310.05:
                if self._is_tank_boiler is not True or observed <= req + 1.0:
                    coil_floor = max(min_floor, min(req, 350.0))
            shifted = float(np.clip(target + bias, coil_floor, 350.0))
            if self._is_tank_boiler is not True and heating_now:
                if self.water_observation_valid and np.isfinite(self.water_target_observed):
                    floor_step = max(
                        self.MIN_HEATING_TARGET_K,
                        float(self.water_target_observed) - self.ACTIVE_STEPDOWN_LIMIT_K,
                    )
                    shifted = max(shifted, min(float(self.parameters["hot_water_target"]), floor_step))
        self.held_water_target = shifted
        self._prev_water_cmd = shifted
        return shifted


class NextGenApexV3FrostSafeBasePolicy(NextGenApexV3CleanBasePolicy):
    """Conservative variant of Apex v3 keeping `standby_minimum = 274.0 K`."""

    name = "apex_v3_mpc_s274"
    DEFAULTS = dict(NextGenMPCShieldFixedPolicy.DEFAULTS, standby_minimum=274.0)


APEX_REGISTRY = {
    "apex_base_clean": NextGenCleanApexBasePolicy,
    "apex_norew_clean": NextGenCleanApexNoRewBasePolicy,
    "apex_v3_mpc_clean": NextGenApexV3CleanBasePolicy,
    "apex_v3_mpc_s274": NextGenApexV3FrostSafeBasePolicy,
    "apex_plus_param_iql": NextGenApexParamIQLPolicy,
    "apex_norew_plus_param_iql": NextGenApexNoRewParamIQLPolicy,
}
