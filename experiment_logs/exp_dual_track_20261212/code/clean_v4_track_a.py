"""Track A + C: CleanV4TrackAPolicy extending CleanV3Policy with OccRelax6, GPU OccSetNet, Early Cold Pre-Heat, Idle Water, Warm Pre-Cool, and Cooling Multi-Pressure."""
from __future__ import annotations

import numpy as np

from clean_v3_hypotheses import CleanV3Policy
from gpu_models_numpy import PureNumpyOccSetNet, PureNumpyResidualActor

DEFAULT_OCC_WEIGHTS = "/home/meoluoi/sbc_persist/exp_kaggle_gpu_offline_rl_wm_20261211/kaggle_out_nb2/occ_wm_best_weights.npz"
DEFAULT_RES_WEIGHTS = "/home/meoluoi/sbc_persist/exp_kaggle_gpu_offline_rl_wm_20261211/kaggle_out_nb1/best_residual_actor_numpy.npz"


class CleanV4TrackAPolicy(CleanV3Policy):
    """Modular Track A + C extensions on top of CleanV3_Comp2 for OFAT screening."""

    name = "clean_v4_track_a"
    DEFAULTS = dict(
        CleanV3Policy.DEFAULTS,
        # Base CleanV3_Comp2 active flags
        enable_h1_multi_occ=True,
        enable_h3_flow_return=True,
        enable_h4_adaptive_precond=True,
        # [A1] OccRelax6 (proven 7/23/0 on 30x30d) + GPU ZoneOccupancySetNet
        enable_gpu_occ=False,
        gpu_occ_weights=DEFAULT_OCC_WEIGHTS,
        gpu_occ_empty_thresh=0.96,
        gpu_occ_ema_decay=0.70,
        gpu_occ_min_hour=13.25,
        gpu_occ_conserve=False,
        occ_release_adaptive=False,
        # [A2] Early Cold Thermal-Mass Pre-Heat (00:00-06:00) & Night Idle Tank Water
        enable_early_cold_ramp=False,
        early_oat_max_c=5.0,
        early_max_lead_h=5.5,
        early_window_h=6.0,
        early_y_safety=1.10,
        early_y_slack_h=0.25,
        early_min_lead_h=0.55,
        early_late_gap_k=3.5,
        idle_freeze_floor_k=320.0,
        tank_precharge_h=0.0,
        # [A3] Morning Pre-Cooling on Warm Climates & Cooling Multi-Pressure
        enable_warm_precool=False,
        warm_precool_k=0.50,
        warm_precool_oat_min_c=18.0,
        warm_precool_start_h=6.0,
        warm_precool_end_h=11.5,
        warm_precool_weekday_only=False,
        enable_cool_mp=False,
        # [C] Bounded GPU Residual Actor overlay
        enable_gpu_residual=False,
        gpu_res_weights=DEFAULT_RES_WEIGHTS,
        gpu_res_scale=0.15,
        gpu_res_cold_oat_max_c=99.0,
    )

    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        extra = {}
        base_kw = {}
        for k, v in kwargs.items():
            if k in self.DEFAULTS:
                extra[k] = v
            else:
                base_kw[k] = v
        super().__init__(building_meta_data=building_meta_data, action_spec=action_spec, **base_kw)
        self.parameters.update(extra)
        self._gpu_occ: PureNumpyOccSetNet | None = None
        self._gpu_res: PureNumpyResidualActor | None = None
        if bool(self.parameters.get("enable_gpu_occ", False)) or bool(self.parameters.get("enable_gpu_residual", False)):
            w_occ = str(self.parameters.get("gpu_occ_weights", DEFAULT_OCC_WEIGHTS))
            self._gpu_occ = PureNumpyOccSetNet(w_occ, building_meta_data, action_spec)
            if bool(self.parameters.get("enable_gpu_residual", False)):
                w_res = str(self.parameters.get("gpu_res_weights", DEFAULT_RES_WEIGHTS))
                self._gpu_res = PureNumpyResidualActor(w_res, self._gpu_occ.schema)
        self._gpu_empty_ema = np.zeros(self.n_zones, dtype=np.float32)
        self._gpu_peak_occ = 0.0
        self._gpu_prev_occ = None

    def reset(self):
        super().reset()
        gpu_occ = getattr(self, "_gpu_occ", None)
        if gpu_occ is not None:
            gpu_occ.reset()
        self._gpu_empty_ema = np.zeros(self.n_zones, dtype=np.float32)
        self._gpu_peak_occ = 0.0
        self._gpu_prev_occ = None

    def _apply_ctrly_morning_start(self, obs_arr, temperature, low, high, soon):
        if not bool(self.parameters.get("enable_early_cold_ramp", False)):
            return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)

        if float(self._cur_oat_c) >= float(self.parameters.get("early_oat_max_c", 5.0)):
            return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)

        keys = ("y_max_lead_hours", "y_coldstart_max_lead_hours", "y_window_hours", "y_safety", "y_slack_hours", "y_coldstart_min_lead_h", "late_start_gap_K")
        saved = {k: self.parameters.get(k) for k in keys}
        self.parameters["y_max_lead_hours"] = float(self.parameters.get("early_max_lead_h", 5.5))
        self.parameters["y_coldstart_max_lead_hours"] = float(self.parameters.get("early_max_lead_h", 5.5))
        self.parameters["y_window_hours"] = float(self.parameters.get("early_window_h", 6.0))
        self.parameters["y_safety"] = float(self.parameters.get("early_y_safety", 1.10))
        self.parameters["y_slack_hours"] = float(self.parameters.get("early_y_slack_h", 0.25))
        self.parameters["y_coldstart_min_lead_h"] = float(self.parameters.get("early_min_lead_h", 0.55))
        self.parameters["late_start_gap_K"] = float(self.parameters.get("early_late_gap_k", 3.5))
        try:
            return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)
        finally:
            for k, v in saved.items():
                if v is None:
                    self.parameters.pop(k, None)
                else:
                    self.parameters[k] = v

    def _water_target(self):
        floor_k = float(self.parameters.get("idle_freeze_floor_k", 320.0))
        if abs(floor_k - 320.0) <= 1e-6:
            return super()._water_target()
        pre_h = float(self.parameters.get("tank_precharge_h", 0.0))
        if pre_h > 0.0:
            hr = float(getattr(self, "plan_hour", self.start_hour))
            weekday = bool(self._is_confirmed_weekday(getattr(self, "_last_obs_arr", None)))
            if weekday and np.isfinite(hr) and (self.start_hour - pre_h) <= hr < self.start_hour:
                floor_k = max(floor_k, 320.0)
        old = self.EXTREME_FREEZE_FLOOR_K
        self.EXTREME_FREEZE_FLOOR_K = floor_k
        try:
            return super()._water_target()
        finally:
            self.EXTREME_FREEZE_FLOOR_K = old

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if not bool(self.parameters.get("enable_cool_mp", False)):
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        t = temperature[group]
        d = free[group]
        lo = low[group]
        hi = high[group]
        response = self.theta[group, 5]
        cool = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        if bool(np.any(heat > 1e-6)) or not bool(np.any(cool > 1e-6)):
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        # Cooling-only multi-pressure ablation (uses clean super() with temporary V6 MP flag)
        old_mp = self.parameters.get("enable_v6_multi_pressure")
        self.parameters["enable_v6_multi_pressure"] = True
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            if old_mp is None:
                self.parameters.pop("enable_v6_multi_pressure", None)
            else:
                self.parameters["enable_v6_multi_pressure"] = old_mp

    def _band(self, obs, temperature):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        low, high, mode = super()._band(obs_arr, temperature)

        # [A3] Morning pre-cooling on warm climates (warm_precool_start_h - warm_precool_end_h)
        if bool(self.parameters.get("enable_warm_precool", False)) and not getattr(self, "_cur_step_empty_relaxed", False):
            hr = float(getattr(self, "plan_hour", self.start_hour))
            start_pc = float(self.parameters.get("warm_precool_start_h", self.start_hour))
            end_pc = float(self.parameters.get("warm_precool_end_h", 11.5))
            oat_min = float(self.parameters.get("warm_precool_oat_min_c", 18.0))
            oat_c = float(getattr(self, "_cur_oat_c", 15.0))
            wd_ok = (not bool(self.parameters.get("warm_precool_weekday_only", False))) or bool(
                self._is_confirmed_weekday(obs_arr)
            )
            active_pc = mode or (start_pc < self.start_hour and wd_ok)
            if active_pc and wd_ok and np.isfinite(hr) and start_pc <= hr < end_pc and oat_c >= oat_min:
                time_w = float(np.clip((end_pc - hr) / max(end_pc - start_pc, 1.0), 0.15, 1.0))
                oat_w = float(np.clip((30.0 - oat_c) / 10.0, 0.25, 1.0))
                shift = float(self.parameters.get("warm_precool_k", 0.50)) * time_w * oat_w
                high = np.maximum(low + 0.45, np.minimum(high, float(self.comfort_band[1])) - shift)

        # [A1/C] Feed shared history buffer whenever GPU Occ OR GPU Residual is active
        if self._gpu_occ is not None:
            hr = float(getattr(self, "plan_hour", self.start_hour))
            use_gpu_occ = bool(self.parameters.get("enable_gpu_occ", False))
            use_gpu_res = bool(self.parameters.get("enable_gpu_residual", False))
            occ_idx = self._gpu_occ.schema.occ_idx
            occ_now = float(obs_arr[occ_idx]) if occ_idx >= 0 and occ_idx < obs_arr.size else 0.0
            if np.isfinite(occ_now) and mode and hr < 13.0:
                self._gpu_peak_occ = max(self._gpu_peak_occ, occ_now)
            min_hr = float(self.parameters.get("gpu_occ_min_hour", 13.25))
            should_run = bool(
                use_gpu_occ
                and mode
                and np.isfinite(hr)
                and hr >= min_hr
                and not getattr(self, "_cur_step_empty_relaxed", False)
                and not getattr(self, "_occ_day_off", False)
            )
            if use_gpu_res or (use_gpu_occ and np.isfinite(hr) and hr >= 11.0):
                p_occ, _ = self._gpu_occ.step(obs_arr, compute_occ=should_run, keep_norm_buf=use_gpu_occ)
            else:
                p_occ = np.ones(self.n_zones, dtype=np.float32)

            if use_gpu_occ:
                if not mode or hr < 6.5 or occ_now <= 0.0:
                    self._gpu_empty_ema.fill(0.0)
                    if not mode or hr < 6.5:
                        self._gpu_peak_occ = 0.0
                    self._gpu_prev_occ = occ_now
                elif should_run:
                    # Reset/decay empty belief if occupants are entering rather than leaving
                    decay = float(self.parameters.get("gpu_occ_ema_decay", 0.70))
                    p_empty = 1.0 - p_occ
                    if self._gpu_prev_occ is not None and occ_now > self._gpu_prev_occ + 0.5:
                        self._gpu_empty_ema *= 0.25
                    elif occ_now >= max(self._gpu_peak_occ, 1.0) * 0.92:
                        self._gpu_empty_ema *= 0.50
                    else:
                        self._gpu_empty_ema = decay * self._gpu_empty_ema + (1.0 - decay) * p_empty
                    self._gpu_prev_occ = occ_now

                    thr = float(self.parameters.get("gpu_occ_empty_thresh", 0.96))
                    gpu_rel = self._gpu_empty_ema >= thr
                    if bool(self.parameters.get("gpu_occ_conserve", False)):
                        if self._gpu_peak_occ <= 0.5 or occ_now > self._gpu_peak_occ - 0.5:
                            gpu_rel = np.zeros(self.n_zones, dtype=bool)
                        elif np.any(gpu_rel):
                            frac_empty = max(0.0, 1.0 - occ_now / max(self._gpu_peak_occ, 1.0))
                            max_rel = int(np.floor(self.n_zones * frac_empty * 0.65))
                            max_rel = min(max_rel, int(np.floor(self._gpu_peak_occ - occ_now)))
                            if max_rel <= 0:
                                gpu_rel = np.zeros(self.n_zones, dtype=bool)
                            elif int(np.sum(gpu_rel)) > max_rel:
                                cand_idx = np.flatnonzero(gpu_rel)
                                top_idx = cand_idx[np.argsort(-self._gpu_empty_ema[cand_idx])[:max_rel]]
                                masked = np.zeros(self.n_zones, dtype=bool)
                                masked[top_idx] = True
                                gpu_rel = masked
                    if np.any(gpu_rel):
                        low = low.copy()
                        high = high.copy()
                        rel_c = float(self.parameters.get("occ_release_cold_k", 3.0))
                        if bool(self.parameters.get("occ_release_adaptive", False)):
                            oat_c = float(getattr(self, "_cur_oat_c", 15.0))
                            rel_c = float(np.clip(2.5 + 0.15 * max(-10.0 - oat_c, 0.0), 2.5, rel_c))
                        rel_w = float(self.parameters.get("occ_release_warm_k", 10.0))
                        sb_lo = float(self.parameters.get("standby_minimum", 262.0))
                        sb_hi = float(self.parameters.get("standby_maximum", 305.0))
                        low = np.where(gpu_rel, np.maximum(sb_lo, float(self.comfort_band[0]) - rel_c), low)
                        high = np.where(gpu_rel, np.minimum(sb_hi, float(self.comfort_band[1]) + rel_w), high)
                        self._occ_active_released = self._occ_active_released | gpu_rel
        return low, high, mode

    def get_action(self, obs):
        action = super().get_action(obs)
        if (
            self._gpu_res is not None
            and self._gpu_occ is not None
            and len(self._gpu_occ._raw_buf) == self._gpu_occ.hist_len
            and float(getattr(self, "_cur_oat_c", 15.0)) <= float(self.parameters.get("gpu_res_cold_oat_max_c", 99.0))
        ):
            sc = float(self.parameters.get("gpu_res_scale", 0.15))
            if sc > 1e-6:
                dz, da, dw = self._gpu_res.forward_from_buf(self._gpu_occ._raw_buf)
                cont = action["continuous_action"].copy()
                s = self._gpu_occ.schema
                cont[s.damper_act_idx] += sc * dz[:, 0]
                cont[s.reheat_act_idx] += sc * dz[:, 1]
                cont[s.temp_indices] += sc * da[: len(s.temp_indices), 0]
                cont[s.pressure_indices[: len(s.temp_indices)]] += sc * da[: len(s.temp_indices), 1]
                cont[s.recirc_indices] += sc * da[: len(s.recirc_indices), 2]
                if s.water_temp_idx is not None:
                    cont[s.water_temp_idx] += sc * dw
                spec = self.action_spec["continuous_action"]
                lo = np.asarray(getattr(spec, "low", getattr(spec, "minimum", cont)), dtype=np.float32)
                hi = np.asarray(getattr(spec, "high", getattr(spec, "maximum", cont)), dtype=np.float32)
                action["continuous_action"] = np.clip(cont, lo, hi).astype(np.float32)
        return action
