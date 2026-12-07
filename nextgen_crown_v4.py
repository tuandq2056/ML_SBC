"""NextGen Crown v4: Clean Physical Synthesis of NextGen Apex v3 + Audited Analytical Upgrades.

100% energy-conserving on `Boiler(energy_balance=True)` AND tankless `AirSourceHeatPump`:
- ZERO billing exploits, ZERO `wu_weights.py` (no in-sample NN leak), ZERO `Data v3` offline shift,
  ZERO `water - 0.5 K` / `330 K` standing-loss boiler hold carryover, ZERO PyTorch during inference.
- Preserves 100% of `NextGen Apex v3` strengths:
  * True Zero-Burner `310 K` Free-Coasting + Step-1 `Tank vs ASHP` detector + Inverse-VAV Coil Sizing.
  * `2R2C ARX` observer + `Online 8-Feat Solar/Occ RLS` (`Boost 3`) + 5-step Hard-Shielded MPC
    (preserving per-step `_cur_step_empty_relaxed`).
  * 1-Pass 2R2C Cooling Guard (with exact hydraulic reheat/water sync) + Poisson Occupancy-Gated Vacancy.
  * Multi-hour Hierarchical Residual RL hooks (`rl_precond_delta_h`, `rl_tank_bias_k`, `rl_ahu_band_shift_k`)
    with strict Zero-Init Identity & Hard Comfort Shield.
- Layers 5 independent, ablatable analytical upgrades from the audited architecture design:
  * `[C2]` Cold-side `_free_drift` clip widened `-5.0 K -> -8.0 K/step` (`drift_clip_K = 8.0`).
  * `[C1]` `standby_minimum = 262.0 K` + `CtrlY` Group-Level Heating-Rate RLS (`y_max_lead_hours = 3.5h`,
    weekday `dow_sin/cos` guard, Warm-Group Late Start, conservative `y_safety` in `0.85..0.95`,
    Day 1-2 Cold-Start Fallback when `_n_heat[g] < 12`, Hermite Smoothstep post-call ramp + `arrival_lead`).
  * `[C3]` Size-Aware Comfort Margin `clip((A_med / A_i)^p, 1/3, 3)` compatible with Asymmetric Cold-Safe
    Smooth Margin (relaxes `high` for large rooms, protects `low` when `OAT < 14 C`).
  * `[C4]` Fine 5% Economizer Grid (`0.00..0.65`, `-0.5 K` floor) + Settled Comfort Margin Relaxation
    (`_relax_band`: `+0.0004 / -0.01`, `margin_relax_settle_hours = 1.0h`).
  * `[C5]` Pump-Saturation Adaptive `response_scale` (`0.80 <-> 0.75` at `_last_pump_dp >= 15 bar`) +
    selectable Vacancy Mode (`"poisson"` vs `"continuous_cap6"` / `"continuous_cap12"`).
"""
from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np

from nextgen_apex_hybrid import NextGenApexV3CleanBasePolicy
from nextgen_boost_policies import exact_dynamic_gas_cost_ratio
from nextgen_physics_base import NextGenMPCShieldFixedPolicy, NextGenSymmetricPhysicsPolicy

SPH = 12.0  # 5-minute steps per hour


class NextGenCrownV4Policy(NextGenApexV3CleanBasePolicy):
    """Unified NextGen Crown v4 with 5 independent ablation switches + Online 8-Feat RLS switch."""

    name = "nextgen_crown_v4"

    ECON5_RECIRC_GRID: tuple[float, ...] = (
        0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
    )
    _SAT_BASE_TARGETS: np.ndarray = np.arange(285.0, 305.01, 0.5)
    _ECON5_RATIOS: np.ndarray = np.asarray(ECON5_RECIRC_GRID, dtype=float)

    DEFAULTS = dict(
        NextGenApexV3CleanBasePolicy.DEFAULTS,
        # Standby night floor (262.0 K default; testable vs 200.0 K / 274.0 K)
        standby_minimum=262.0,
        # [C2] Cold-side free-drift clip (-5.0 -> -8.0 K/step)
        enable_c2_drift_clip=True,
        drift_clip_K=8.0,
        # [C1] CtrlY Group-Level Heating-Rate RLS + Cold-Start Fallback + Arrival Lead
        enable_c1_ctrly=True,
        y_forget=0.995,
        y_min_cool=36,
        y_min_heat=8,
        y_sat_K=0.45,
        y_sat_shortfall_K=0.20,        # require true plant saturation (tg1 < asked - 0.20 K)
        y_free_kW=0.3,
        y_safety=0.92,
        y_slack_hours=0.05,
        y_window_hours=4.5,
        y_max_lead_hours=3.5,
        late_start_gap_K=6.0,
        arrival_lead_hours=0.5,
        y_use_hermite=False,           # linear early-start ramp; 05:00-06:00 base stays Hermite Smoothstep
        y_coldstart_fallback=True,
        y_coldstart_plant_w=180000.0,  # first-principles plant heating capacity for Day 1-2 prior
        y_coldstart_mass_mult=2.0,     # air + shallow slab effective thermal mass multiplier
        y_coldstart_min_lead_h=1.65,   # only trigger Day 1-2 cold-start early if predicted lead > 1.65h
        y_coldstart_max_lead_hours=3.5,
        enable_deepfreeze_active_precharge=True,
        deepfreeze_precharge_oat_c=-5.0,
        # [C3] Size-Aware Comfort Margin (disabled in Winner after Vong 1 ablation showed -0.004..-0.19 on hot climates)
        enable_c3_size_margin=False,
        size_margin_power=0.50,
        size_lead_power=0.50,
        size_weight_clip=3.0,
        size_cold_low_mode="no_shave",  # "no_shave" | "freeze" | "symmetric"
        size_margin_ref_k=0.08,
        size_relax_large_only=False,
        # [C4] 5% Economizer grid (-0.5 K floor), Hot-Night Gentle Pre-Cool Ramp & Settled Relax (OFF in Winner)
        enable_c4_econ5=True,
        enable_c4_relax_band=False,
        enable_hot_night_precool_delay=True,
        hot_precool_recovery_steps=2.0, # gentler cooling ramp during 05:00-06:00 on hot nights (avoids 05:00 Chiller slam)
        margin_relax_max=0.04,
        margin_relax_up=0.0004,
        margin_relax_down=0.01,
        margin_relax_settle_hours=1.0,
        relax_cold_safe=True,
        # [C5] Consistent theta[:, 5]-only 0.80 response prior (preserves envelope theta[:, :2] at 0.75) & Vacancy
        enable_c5_adaptive_gain=True,
        adaptive_response_scale=0.80,
        heating_response_scale=0.80,    # avoid post-RLS mismatch slash on Fairbanks
        heating_gain_saturation_dp=15.0,
        c5_theta5_only=True,
        vacancy_mode="poisson",         # "poisson" | "continuous_cap6" | "continuous_cap12"
        empty_day_occupant_steps=330.0,
        # Online 8-Feat Solar/Occ RLS (Boost 3) switch
        enable_online_rls=True,
    )

    def __init__(self, building_meta_data, action_spec=None, parameters=None):
        merged = dict(self.DEFAULTS)
        if parameters:
            merged.update(parameters)
        # When [C5] uses full response_scale (c5_theta5_only=False), pass adaptive_response_scale to base
        # so `_apply_adaptive_gain` steps heating zones down from adaptive_response_scale -> heating_response_scale
        # instead of double-slashing from 0.75. When c5_theta5_only=True, keep base response_scale = 0.75
        # so envelope priors theta[:, :2] remain exact and scale only theta[:, 5] in reset().
        if bool(merged.get("enable_c5_adaptive_gain", False)) and not bool(merged.get("c5_theta5_only", True)):
            merged["response_scale"] = float(merged.get("adaptive_response_scale", 0.80))
        super().__init__(building_meta_data, action_spec, parameters=merged)

    def reset(self):
        super().reset()
        # Cached switch flags & numeric parameters
        self._c2_enabled = bool(self.parameters.get("enable_c2_drift_clip", True))
        self._drift_low_clip = (
            max(5.0, float(self.parameters.get("drift_clip_K", 8.0)))
            if self._c2_enabled
            else 5.0
        )
        self._c1_enabled = bool(self.parameters.get("enable_c1_ctrly", True))
        self._c3_enabled = bool(self.parameters.get("enable_c3_size_margin", True))
        self._c4_econ5_enabled = bool(self.parameters.get("enable_c4_econ5", True))
        self._c4_relax_enabled = bool(self.parameters.get("enable_c4_relax_band", False))
        self._c5_gain_enabled = bool(self.parameters.get("enable_c5_adaptive_gain", False))
        self._online_rls_enabled = bool(self.parameters.get("enable_online_rls", True))

        # [C1] CtrlY per-AHU-group RLS state & fast group-mean matrices
        n_grp = len(self.groups)
        self._gw = []
        self._grp_w_mat = np.zeros((n_grp, self.n_zones), dtype=float)
        self._grp_u_mat = np.zeros((n_grp, self.n_zones), dtype=float)
        self._grp_nonempty = np.zeros(n_grp, dtype=bool)
        for i, grp in enumerate(self.groups):
            if grp.size:
                a = np.asarray(self.zone_area, dtype=float)[grp]
                w = a / max(float(a.sum()), 1e-9)
                self._gw.append(w)
                self._grp_w_mat[i, grp] = w
                self._grp_u_mat[i, grp] = 1.0 / float(grp.size)
                self._grp_nonempty[i] = True
            else:
                self._gw.append(np.ones(0, dtype=float))
        self._grp_valid_zone_map = (
            self.n_zones > 0
            and n_grp > 0
            and self.zone_ahu.size == self.n_zones
            and int(np.min(self.zone_ahu)) >= 0
            and int(np.max(self.zone_ahu)) < n_grp
        )
        # Precomputed hydraulic / AHU solver constants for single-thread speed (< 10 ms/step even at 85+ zones)
        self._max_water_cap = float(self.WATER_VALVE_CAPACITY * math.sqrt(20.0))
        self._pump_power_scale = float(100000.0 * (self.VALVE_KV_M3_PER_HOUR / 3600.0) / self.PUMP_EFFICIENCY_EST)
        self._inv_design_pressure = 1.0 / float(self.DESIGN_PRESSURE)
        # Share fast vectorized group-temperature lookup with reference_observer (eliminates ~45 np.average/step)
        self.reference_observer._group_temperature = self._group_temperature
        self._cool_w = np.tile(np.array([0.0, 0.1], dtype=float), (n_grp, 1))
        self._cool_P = np.tile(np.diag([0.25, 1.0]), (n_grp, 1, 1))
        self._heat_w = np.tile(np.array([0.5, 0.0], dtype=float), (n_grp, 1))
        self._heat_P = np.tile(np.diag([1.0, 1.0]), (n_grp, 1, 1))
        self._n_cool = np.zeros(n_grp, dtype=int)
        self._n_heat = np.zeros(n_grp, dtype=int)
        self._free_prev = np.zeros(n_grp, dtype=bool)
        self._sat_prev = np.zeros(n_grp, dtype=bool)
        self._ctrly_lows: deque = deque(maxlen=4)
        self._y_started: np.ndarray | None = None
        self._y_t0 = np.zeros(n_grp, dtype=float)
        self._y_h = np.ones(n_grp, dtype=float)
        self._ctrly_any_started = False

        # [C3] Size-aware per-zone weights
        area_arr = np.maximum(np.asarray(self.zone_area, dtype=float), 1e-6)
        rel = float(np.median(area_arr)) / area_arr if area_arr.size else np.ones(self.n_zones, dtype=float)
        w_clip = max(1.0, float(self.parameters.get("size_weight_clip", 3.0)))
        p_m = max(0.0, float(self.parameters.get("size_margin_power", 0.5))) if self._c3_enabled else 0.0
        p_l = max(0.0, float(self.parameters.get("size_lead_power", 0.5))) if self._c3_enabled else 0.0
        self._size_w_margin = np.clip(rel ** p_m, 1.0 / w_clip, w_clip) if p_m > 0.0 else np.ones(self.n_zones)
        self._size_w_lead = np.clip(rel ** p_l, 1.0 / w_clip, w_clip) if p_l > 0.0 else np.ones(self.n_zones)

        # [C4] Settled margin relaxation state
        self._relax = np.zeros(self.n_zones, dtype=float)

        # [C5] Pump saturation tracking & optional theta[:, 5]-only 0.80 prior (preserves envelope theta[:, :2] at 0.75)
        self._last_low: np.ndarray | None = None
        self._last_pump_dp = 0.0
        self.rl_ahu_relax_k = np.zeros(max(self.num_ahus, 1), dtype=float)
        self.rl_comfort_guard_k = np.zeros(max(self.num_ahus, 1), dtype=float)
        self._cur_noise_mad = 0.05
        if self._c5_gain_enabled and bool(self.parameters.get("c5_theta5_only", True)):
            ratio = float(self.parameters.get("adaptive_response_scale", 0.80)) / max(
                float(self.parameters.get("response_scale", 0.75)), 1e-6
            )
            if abs(ratio - 1.0) > 1e-6:
                self.reference_observer.theta[:, 5] *= ratio
                self.reference_observer._thermal_prior = self.reference_observer.theta[:, 5].copy()
                self.theta[:, 5] *= ratio
                self.arx_theta[:, 5] *= ratio
                self.arx_theta[:, 3] *= ratio
                self.arx_prior = self.arx_theta[:, 5].copy()

    def set_rl_macro_action(
        self,
        plant_action_2d,
        ahu_band_actions=None,
        ahu_relax_actions=None,
        ahu_guard_actions=None,
    ):
        """Apply bounded hierarchical RL residuals (precond, tank, relax, and noise-adaptive comfort guard)."""
        super().set_rl_macro_action(plant_action_2d, ahu_band_actions=ahu_band_actions)
        n_a = max(self.num_ahus, 1)
        for attr, arr_in in (("rl_ahu_relax_k", ahu_relax_actions), ("rl_comfort_guard_k", ahu_guard_actions)):
            if arr_in is not None:
                ar = np.clip(np.asarray(arr_in, dtype=float).reshape(-1), 0.0, 1.0)
                if ar.size == self.num_ahus:
                    setattr(self, attr, ar)
                elif ar.size == 1:
                    setattr(self, attr, np.full(n_a, float(ar[0]), dtype=float))
                elif ar.size > 0:
                    setattr(self, attr, np.full(n_a, float(np.mean(ar)), dtype=float))
                else:
                    setattr(self, attr, np.zeros(n_a, dtype=float))
            else:
                setattr(self, attr, np.zeros(n_a, dtype=float))

    # ------------------------------------------------------------------
    # [C5b] Vacancy confirmation horizon
    # ------------------------------------------------------------------
    def _dynamic_empty_confirm_hours(self) -> float:
        mode = str(self.parameters.get("vacancy_mode", "poisson"))
        if mode == "continuous_cap6":
            occ_steps = float(self.parameters.get("empty_day_occupant_steps", 330.0))
            steps = min(max(math.ceil(occ_steps / max(1, self.n_zones)), 3), 6)
            return float(steps) / SPH
        if mode == "continuous_cap12":
            occ_steps = float(self.parameters.get("empty_day_occupant_steps", 330.0))
            steps = min(max(math.ceil(occ_steps / max(1, self.n_zones)), 3), 12)
            return float(steps) / SPH
        return super()._dynamic_empty_confirm_hours()

    def _group_temperature(self, temperature):
        if self._grp_valid_zone_map:
            return (self._grp_w_mat @ temperature)[self.zone_ahu]
        means = np.zeros(self.n_zones, dtype=float)
        for i, grp in enumerate(self.groups):
            if grp.size:
                means[grp] = float(np.dot(self._gw[i], temperature[grp]))
        return means

    # ------------------------------------------------------------------
    # [C4a] Fine 5% Economizer Grid with -0.5 K floor + Fused Fast Solver
    # ------------------------------------------------------------------
    def _operating_points(self, group, temperature, high, outside, inside: float | None = None):
        if not self._c4_econ5_enabled:
            return super()._operating_points(group, temperature, high, outside)
        if inside is None:
            area_g = self.zone_area[group]
            inside = float(np.dot(area_g, temperature[group]) / max(float(area_g.sum()), 1e-9))
        extra_t = float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))
        targets = np.empty(self._SAT_BASE_TARGETS.size + 1, dtype=float)
        targets[:-1] = self._SAT_BASE_TARGETS
        targets[-1] = extra_t
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if np.isfinite(inside) and np.isfinite(outside) and outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
            orig_mixed = recirc * inside + (1.0 - recirc) * outside
            orig_supply = np.minimum(orig_mixed, setpoint)
            ratios = self._ECON5_RATIOS
            mixed = ratios * inside + (1.0 - ratios) * outside
            feasible = (
                (ratios >= 0.0)
                & (ratios < self.MAX_RECIRCULATION)
                & (mixed >= float(np.min(orig_supply)) - 0.5)
                & (mixed <= 305.0)
            )
            ratios = ratios[feasible]
            if ratios.size:
                setpoint = np.concatenate((setpoint, np.full(ratios.size, 305.0)))
                recirc = np.concatenate((recirc, ratios))
        return setpoint, recirc

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if not self._c4_econ5_enabled:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        t = temperature[group]
        d = free[group]
        lo = low[group]
        hi = high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        area_g = self.zone_area[group]
        inside = float(np.dot(area_g, t) / max(float(area_g.sum()), 1e-9))
        setpoint, recirc = self._operating_points(group, temperature, high, outside, inside=inside)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]

        td = t + d
        inv_resp_1000 = 1000.0 / response
        cool_need = np.maximum(td - hi, 0.0) * inv_resp_1000
        heat_need = np.maximum(lo - td, 0.0) * inv_resp_1000
        air_cap = self.AIR_CAPACITY
        cooling_flow = cool_need[None, :] / (air_cap * np.maximum(hi[None, :] - sa, 0.05))
        heating_flow = heat_need[None, :] / (air_cap * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))

        water_gap = np.maximum(water - sa, 0.0)
        max_water_heat = self._max_water_cap * water_gap
        maximum_heating_flow = max_water_heat / (air_cap * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)

        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * (fraction * fraction), self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure * self._inv_design_pressure)
        cap_pr = capacity[None, :] * pressure_ratio[:, None]
        dampers = np.clip(needed_flow / cap_pr, self.MIN_DAMPER, 1.0)
        flow = dampers * cap_pr
        conductance = flow * air_cap

        wanted_reheat = np.maximum(
            (lo[None, :] - td[None, :]) * inv_resp_1000[None, :] + conductance * (lo[None, :] - sa),
            0.0,
        )
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            max_water_heat,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        resp_m = response[None, :] * 0.001
        predicted = (td[None, :] + resp_m * (conductance * sa + reheat)) / (1.0 + resp_m * conductance)
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * (violation * violation), axis=1)

        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * air_cap * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)

        if getattr(self, "_is_tank_boiler", None) is False:
            oat_c = float(outside) - 273.15
            ashp_cop = max(1.0, min(3.2 + (oat_c - 7.0) * 0.05, 5.0))
            dyn_ratio = 1.0 / ashp_cop
        else:
            hour = getattr(self, "plan_hour", self.start_hour)
            dyn_ratio = exact_dynamic_gas_cost_ratio(hour, is_weekday=bool(getattr(self, "plan_mode", True)))

        # Analytical hot-water pump electrical power (matching NextGenRewardAlignedPolicy)
        valve_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_gap, 1.0))
        p_bar = np.clip(np.max(valve_need, axis=1) ** 2 * 1.05, 0.0, 20.0)
        pump_w = self._pump_power_scale * p_bar * np.sum(valve_need, axis=1)

        cc = float(self.parameters["comfort_cost"])
        objective = fan + chiller + dyn_ratio * gas + pump_w + cc * thermal_penalty

        off_violation = np.maximum(lo - td, 0.0) + np.maximum(td - hi, 0.0)
        off_objective = cc * float(np.sum(off_violation + 2.0 * (off_violation * off_violation)))
        return {
            "objective": objective,
            "off_objective": off_objective,
            "setpoint": setpoint,
            "recirc": recirc,
            "mixed": mixed,
            "supply": supply,
            "pressure": pressure,
            "dampers": dampers,
            "conductance": conductance,
            "reheat": reheat,
            "predicted": predicted,
        }

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        # Exact mathematical fast-path during non-occupied standby (MPC is OFF):
        # if all zones stay inside [low, high] with AHU OFF (off_objective == 0.0),
        # every ON candidate has strictly positive fan power (> 0.0), so OFF always wins.
        if not getattr(self, "plan_mode", False):
            off_pred = temperature[group] + drift[group]
            if bool(np.all((off_pred >= low[group]) & (off_pred <= high[group]))):
                return {
                    "run": 0,
                    "pressure": 0.0,
                    "setpoint": 305.0,
                    "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER),
                    "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, float(outside)),
                    "reheat": np.zeros(group.size),
                }
            return NextGenSymmetricPhysicsPolicy._plain_choice(
                self, group, temperature, drift, low, high, max_flow, outside, water
            )
        return super()._plain_choice(group, temperature, drift, low, high, max_flow, outside, water)

    # ------------------------------------------------------------------
    # [C2] Widened cold-side free-drift clip (-5.0 -> -8.0 K/step)
    # ------------------------------------------------------------------
    def _arx_free_drift(self, temperature, outside, mode):
        if not self._c2_enabled:
            return super()._arx_free_drift(temperature, outside, mode)
        if self.arx_observed is None:
            return self._ref_free_drift_wide(temperature, outside, mode)
        if self.arx_observer_mode:
            delta = self.arx_current_delta
            previous = list(self.history)[-2] if len(self.history) >= 2 else None
        else:
            delta = temperature - self.arx_observed
            previous = self.history[-1] if self.history else None
        power = (
            previous["conductance"] * (previous["supply"] - temperature) + previous["reheat"]
            if previous is not None
            else np.zeros(self.n_zones)
        )
        features = self._arx_features(temperature, outside, mode, delta, power)
        multiplier = 1.0 + self.arx_theta[:, 1] / 20.0
        raw = (np.einsum("ij,ij->i", self.arx_theta[:, :5], features) + self.arx_residual) / multiplier
        return np.clip(raw, -self._drift_low_clip, 5.0)

    def _ref_free_drift_wide(self, temperature, outside, mode):
        ref = self.reference_observer
        ref.slow_temperature = self.slow_temperature
        feats = ref._features(temperature, outside, mode, self.slow_temperature)
        raw = np.einsum("ij,ij->i", ref.theta[:, :5], feats) + ref.residual
        return np.clip(raw, -self._drift_low_clip, 5.0)

    def _free_drift(self, temperature, outside, mode):
        if not self._c2_enabled:
            if not self._online_rls_enabled:
                # Bypass Online 8-Feat RLS cleanly
                self.reference_observer.slow_temperature = self.slow_temperature
                baseline = self.reference_observer._free_drift(temperature, outside, mode)
                if not self.arx_observer_mode or not np.any(self.storage_gate):
                    return baseline
                storage = self._arx_free_drift(temperature, outside, mode)
                return np.where(self.storage_gate, storage, baseline)
            return super()._free_drift(temperature, outside, mode)

        baseline = self._ref_free_drift_wide(temperature, outside, mode)
        if self.arx_observer_mode:
            if not np.any(self.storage_gate):
                return baseline
            storage = self._arx_free_drift(temperature, outside, mode)
            return np.where(self.storage_gate, storage, baseline)

        if not self._online_rls_enabled or self._ol_cur_feat is None:
            return baseline
        alpha = self._online_alpha()
        if not np.any(alpha > 1e-4):
            return baseline
        corr = self._online_predict(self._ol_cur_feat)
        if self._ol_cur_obs_temp is not None:
            cold_risk = self._ol_cur_obs_temp < self.comfort_band[0] + 0.15
            corr = np.where(cold_risk & (corr > 0.0), 0.0, corr)
        return np.clip(baseline + alpha * corr, -self._drift_low_clip, 5.0)

    def _storage_choice_prediction(self, group, temperature, choice, outside):
        if not self._c2_enabled:
            return super()._storage_choice_prediction(group, temperature, choice, outside)
        previous = self.history[-1]
        t = np.asarray(temperature[group], dtype=float)
        theta = np.asarray(self.arx_theta[group], dtype=float)
        prev_power = previous["conductance"][group] * (previous["supply"][group] - t) + previous["reheat"][group]
        feature = np.stack(
            (
                np.ones_like(t),
                np.clip((outside - t) / 20.0, -5.0, 5.0),
                np.clip(t - self.arx_observed[group], -8.0, 8.0),
                np.clip(prev_power / 1000.0, -100.0, 100.0),
                np.broadcast_to(np.asarray(self.plan_mode, dtype=float), t.shape),
            ),
            axis=-1,
        )
        multiplier = 1.0 + theta[..., 1] / 20.0
        drift = np.clip(
            (np.sum(theta[..., :5] * feature, axis=-1) + self.arx_residual[group]) / multiplier,
            -self._drift_low_clip,
            5.0,
        )
        gain = theta[..., 5] / (1000.0 * multiplier)
        return (t + drift + gain * (choice["conductance"] * choice["supply"] + choice["reheat"])) / (
            1.0 + gain * choice["conductance"]
        )

    # ------------------------------------------------------------------
    # [C1] CtrlY Group-Level RLS Identification
    # ------------------------------------------------------------------
    def _gmean(self, values: np.ndarray, i: int) -> float:
        grp = self.groups[i]
        return float(np.dot(self._gw[i], values[grp])) if grp.size else 0.0

    @staticmethod
    def _ctrly_rls_update(w: np.ndarray, P: np.ndarray, x: np.ndarray, y: float, lam: float):
        Px = P @ x
        denom = lam + float(x @ Px)
        k = Px / max(denom, 1e-12)
        w_new = w + k * (y - float(x @ w))
        P_new = (P - np.outer(k, Px)) / lam
        P_new = 0.5 * (P_new + P_new.T)
        return w_new, np.clip(P_new, -1e3, 1e3)

    def _ctrly_learn(self, observed: np.ndarray):
        delay = int(self.parameters["observation_delay"])
        if (
            self.previous_observed is None
            or len(self.history) <= delay
            or len(self._ctrly_lows) <= delay
        ):
            return
        applied = self.history[-(delay + 1)]
        asked = self._ctrly_lows[-(delay + 1)]
        old = self.previous_observed
        q_kw = (
            applied["conductance"] * (applied["supply"] - old)
            + applied["reheat"]
        ) * 0.001
        out = applied["outside"]
        mode = bool(applied["mode"])
        lam = float(np.clip(self.parameters.get("y_forget", 0.995), 0.9, 1.0))
        y_free_kw = float(self.parameters.get("y_free_kW", 0.3))
        y_sat_k = float(self.parameters.get("y_sat_K", 0.45))
        sat_shortfall = float(self.parameters.get("y_sat_shortfall_K", 0.20))

        # Vectorized per-group means via precomputed (n_grp, n_zones) weight matrices
        tg0_all = self._grp_w_mat @ old
        tg1_all = self._grp_w_mat @ observed
        to_all = self._grp_u_mat @ out
        qmean_all = self._grp_u_mat @ q_kw
        asked_all = (self._grp_w_mat @ asked[0]) if asked is not None else tg0_all
        asked_flag = bool(asked[1]) if asked is not None else True
        q_abs = np.abs(q_kw)
        q_fin = np.isfinite(q_kw)

        for i, grp in enumerate(self.groups):
            if not grp.size:
                continue
            tg0 = float(tg0_all[i])
            tg1 = float(tg1_all[i])
            to = float(to_all[i])
            if not (math.isfinite(tg0) and math.isfinite(tg1) and math.isfinite(to) and bool(q_fin[grp].all())):
                self._free_prev[i] = False
                self._sat_prev[i] = False
                continue
            y = tg1 - tg0
            if y < -5.0:
                y = -5.0
            elif y > 5.0:
                y = 5.0

            free = (not mode) and (asked is not None) and (not asked_flag) and bool((q_abs[grp] < y_free_kw).all())
            if free and self._free_prev[i]:
                u = np.array([1.0, -(tg0 - to) / 20.0], dtype=float)
                w, P = self._ctrly_rls_update(self._cool_w[i], self._cool_P[i], u, y, lam)
                if np.isfinite(w).all() and np.isfinite(P).all():
                    self._cool_w[i], self._cool_P[i] = w, P
                    self._n_cool[i] += 1
            self._free_prev[i] = free

            asked_g = float(asked_all[i])
            sat = (
                (asked is not None)
                and (asked_g - tg0) >= y_sat_k
                and (asked_g - tg1) >= sat_shortfall
                and float(qmean_all[i]) > 0.5
            )
            if sat and self._sat_prev[i]:
                u = np.array([1.0, -(tg0 - to) / 20.0], dtype=float)
                w, P = self._ctrly_rls_update(self._heat_w[i], self._heat_P[i], u, y, lam)
                if np.isfinite(w).all() and np.isfinite(P).all():
                    self._heat_w[i], self._heat_P[i] = w, P
                    self._n_heat[i] += 1
            self._sat_prev[i] = sat

    def _learn(self, observed):
        if self._c1_enabled:
            self._ctrly_learn(observed)
        if not self._online_rls_enabled:
            # Run Tier3 2R2C ARX + Reference 1st-order RLS directly, bypassing Boost 3 8-feat RLS
            NextGenMPCShieldFixedPolicy._learn(self, observed)
            return
        if not self._c2_enabled:
            super()._learn(observed)
            return
        # With [C2] enabled, keep Boost 3 prefit evaluation consistent with -drift_low_clip
        if self.previous_observed is not None and len(self.history) > 1 and self._ol_prev_feat is not None:
            applied = self.history[-2]
            old = self.previous_observed
            ref = self.reference_observer
            ref_feat = ref._features(old, applied["outside"], applied["mode"], applied["slow"])
            base_drift = np.clip(
                np.einsum("ij,ij->i", ref.theta[:, :5], ref_feat) + ref.residual,
                -self._drift_low_clip,
                5.0,
            )
            gain = ref.theta[:, 5] / 1000.0
            base_pred = (
                old + base_drift + gain * (applied["conductance"] * applied["supply"] + applied["reheat"])
            ) / (1.0 + gain * applied["conductance"])
            ol_corr = self._online_predict(self._ol_prev_feat)
            aug_pred = (
                old
                + np.clip(base_drift + ol_corr, -self._drift_low_clip, 5.0)
                + gain * (applied["conductance"] * applied["supply"] + applied["reheat"])
            ) / (1.0 + gain * applied["conductance"])

            base_err = np.where(np.isfinite(observed - base_pred), np.minimum(np.abs(observed - base_pred), 2.0), 2.0)
            aug_diff = observed - aug_pred
            aug_err = np.where(np.isfinite(aug_diff), np.minimum(np.abs(aug_diff), 2.0), 2.0)
            self._ol_base_err = 0.94 * self._ol_base_err + 0.06 * base_err
            self._ol_aug_err = 0.94 * self._ol_aug_err + 0.06 * aug_err
            fin_d = aug_diff[np.isfinite(aug_diff)]
            if fin_d.size >= 3:
                cur_mad = float(1.4826 * np.median(np.abs(fin_d - float(np.median(fin_d)))))
                self._cur_noise_mad = 0.90 * float(getattr(self, "_cur_noise_mad", 0.05)) + 0.10 * min(cur_mad, 1.0)

            target = (observed - base_pred) * (1.0 + gain * applied["conductance"])
            valid = np.isfinite(target) & np.isfinite(self._ol_prev_feat).all(axis=1) & (np.abs(target) <= 2.5)
            if np.any(valid):
                x = self._ol_prev_feat[valid]
                cov = self._ol_cov[valid]
                mag = np.max(np.sum(np.abs(cov), axis=2), axis=1)
                cov = cov * np.minimum(1.0, 4.0 / np.maximum(mag, 1e-12))[:, None, None]
                px = np.einsum("nij,nj->ni", cov, x)
                lam = self.ONLINE_FORGETTING
                den = lam + 0.05 + np.einsum("ni,ni->n", x, px)
                kg = px / np.maximum(den[:, None], 1e-9)
                innov = np.clip(target[valid] - np.einsum("ij,ij->i", self._ol_w[valid], x), -1.0, 1.0)
                w_new = np.clip(self._ol_w[valid] + kg * innov[:, None], -0.8, 0.8)
                self._ol_w[valid] = w_new
                cov_new = (cov - np.einsum("ni,nj->nij", kg, px)) / lam
                self._ol_cov[valid] = 0.5 * (cov_new + cov_new.transpose(0, 2, 1))
        NextGenMPCShieldFixedPolicy._learn(self, observed)

    # ------------------------------------------------------------------
    # [C1] CtrlY Prediction, Cold-Start Fallback & Morning Start Shaping
    # ------------------------------------------------------------------
    def _ctrly_heat_rate(self, i: int, tg: float, to: float) -> float:
        h0, h1 = float(self._heat_w[i, 0]), float(self._heat_w[i, 1])
        return float(np.clip(h0 - max(h1, 0.0) * (tg - to) / 20.0, 0.02, 3.0))

    def _ctrly_ready(self, i: int) -> bool:
        return int(self._n_heat[i]) >= int(self.parameters.get("y_min_heat", 8))

    def _ctrly_lead_steps(self, i: int, tg: float, to: float, target: float, cap: int) -> int:
        t, n = float(tg), 0
        while t < target and n < cap:
            t += self._ctrly_heat_rate(i, t, to)
            n += 1
        return n if t >= target else cap

    def _ctrly_coldstart_lead_hours(self, tg: float, to: float, target: float) -> float:
        """First-principles thermal-mass cold-start lead (Day 1-2 when _n_heat < 12).

        Uses building geometry (C_tot, UA_tot) from `zone_map` (zero building IDs) so
        heavy multi-zone buildings (e.g. 85 zones, C_tot ~ 53 MJ/K) start earlier than
        light buildings (C_tot ~ 18 MJ/K), while warm groups (gap <= 6 K) late-start at 05:00.
        """
        gap = max(0.0, float(target) - float(tg))
        late_gap = float(self.parameters.get("late_start_gap_K", 6.0))
        if gap <= late_gap:
            return 0.0  # Warm-Group Late Start: wait for 05:00 AM comfort_mode_soon
        c_tot = float(np.sum(3800.0 * self.zone_area + 21000.0 * np.sqrt(self.zone_area)))
        ua_tot = float(np.sum(self.zone_ua))
        q_plant = max(50000.0, float(self.parameters.get("y_coldstart_plant_w", 180000.0)))
        mass_mult = max(1.0, float(self.parameters.get("y_coldstart_mass_mult", 2.0)))
        q_net = max(25000.0, q_plant - 0.5 * ua_tot * max(float(target) - float(to), 0.0))
        r_prior = float(np.clip((q_net * 3600.0) / max(mass_mult * c_tot, 1e6), 1.8, 25.0))
        lead = gap / r_prior
        min_lead = float(self.parameters.get("y_coldstart_min_lead_h", 1.65))
        if lead <= min_lead:
            return 0.0  # Recoverable inside NextGen's 1.0h comfort_mode_soon Hermite ramp
        max_lead = float(self.parameters.get("y_coldstart_max_lead_hours", 3.5))
        return float(np.clip(lead, 1.0, max_lead))

    def _group_outside_temps(self, obs_arr: np.ndarray) -> np.ndarray:
        if not self.outside_obs:
            return np.full(len(self.groups), 280.0, dtype=float)
        out_ahu = np.array([
            self._temperature(obs_arr, j, "outside_air_temperature_sensor", 290.0)
            for j in self.outside_obs
        ], dtype=float)
        out_z = out_ahu[self.zone_ahu]
        return np.array([float(np.mean(out_z[g])) if g.size else 280.0 for g in self.groups], dtype=float)

    def _apply_ctrly_morning_start(
        self,
        obs_arr: np.ndarray,
        temperature: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        soon: bool,
    ) -> np.ndarray:
        """Group-level Optimum Morning Start with Cold-Start Fallback, Hermite Smoothstep & Arrival Lead."""
        hr = float(self.plan_hour)
        if not np.isfinite(hr):
            self._ctrly_any_started = False
            return low
        remaining = (self.start_hour - hr) % 24.0
        window = float(self.parameters.get("y_window_hours", 4.5))
        is_weekday = self._is_confirmed_weekday(obs_arr)
        # Active strictly on confirmed weekdays (or when simulator comfort_mode_soon is already on).
        # Inside the final 1.0h window (05:00-06:00 AM), the simulator's `comfort_mode_soon` sensor
        # is authoritative: if it is False on a weekday, today is a scheduled holiday -> abort CtrlY!
        if (
            remaining > window
            or remaining <= 1e-6
            or not (is_weekday or soon)
            or (self.comfort_soon_index is not None and remaining <= 1.0 + 1e-3 and not soon)
        ):
            self._y_started = None
            self._ctrly_any_started = False
            return low

        if self._y_started is None:
            n_g = len(self.groups)
            self._y_started = np.zeros(n_g, dtype=bool)
            self._y_t0 = np.zeros(n_g, dtype=float)
            self._y_h = np.ones(n_g, dtype=float)

        out_g = self._group_outside_temps(obs_arr)
        margin = float(self.parameters.get("comfort_margin", 0.08))
        target_scalar = self.comfort_band[0] + margin
        max_lead_h = float(self.parameters.get("y_max_lead_hours", 3.5))
        cap = int(max_lead_h * SPH) + 1
        y_safety = float(self.parameters.get("y_safety", 0.92))
        y_slack = float(self.parameters.get("y_slack_hours", 0.05)) + float(self.rl_precond_delta_h)
        arr_lead = max(0.0, float(self.parameters.get("arrival_lead_hours", 0.5)))
        use_hermite = bool(self.parameters.get("y_use_hermite", False))
        use_fallback = bool(self.parameters.get("y_coldstart_fallback", True))
        late_gap = float(self.parameters.get("late_start_gap_K", 6.0))
        recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))

        # Size-weighted arrival target (cold-safe: do not shrink below base margin when OAT < 14 C)
        if self._c3_enabled:
            w_arr = np.maximum(self._size_w_margin, 1.0) if self._cur_oat_c < 14.0 else self._size_w_margin
        else:
            w_arr = np.ones(self.n_zones, dtype=float)
        full = self.comfort_band[0] + margin * w_arr
        clamp = np.minimum(full, temperature + np.maximum((full - temperature) / recovery, 0.0))

        result = low.copy()
        for i, grp in enumerate(self.groups):
            if not grp.size:
                continue
            tg = self._gmean(temperature, i)
            if not np.isfinite(tg):
                continue

            if not self._y_started[i]:
                if self._ctrly_ready(i):
                    # Learned group heating rate via CtrlY RLS: trust learned lead_h directly
                    # (warm groups naturally have lead_h <= 1.0h and wait for 05:00 comfort_mode_soon,
                    # whereas heavy multi-zone buildings with moderate gap still call early!).
                    lead_h = self._ctrly_lead_steps(i, tg, out_g[i], target_scalar, cap) / SPH
                    if (not soon) and lead_h <= 1.0:
                        lead_h = 0.0
                    eff_req = min(max_lead_h, max(0.0, y_safety * lead_h + y_slack))
                    if lead_h > 0.0 and eff_req > 1.0 and remaining <= eff_req:
                        self._y_started[i] = True
                        self._y_t0[i] = tg
                        self._y_h[i] = max(remaining - arr_lead, 1.0 / SPH)
                elif use_fallback and is_weekday:
                    # Cold-Start Fallback for Day 1-2 (_n_heat[i] < y_min_heat)
                    fb_lead_h = self._ctrly_coldstart_lead_hours(tg, out_g[i], target_scalar)
                    if fb_lead_h > 0.0:
                        eff_req = min(max_lead_h, max(0.0, y_safety * fb_lead_h + y_slack))
                        if eff_req > 1.0 and remaining <= eff_req:
                            self._y_started[i] = True
                            self._y_t0[i] = tg
                            self._y_h[i] = max(remaining - arr_lead, 1.0 / SPH)

            r = low[grp].copy()
            if self._y_started[i]:
                prog = float(np.clip(1.0 - (remaining - arr_lead) / max(self._y_h[i], 1.0 / SPH), 0.0, 1.0))
                shaped = (3.0 * prog ** 2 - 2.0 * prog ** 3) if use_hermite else prog
                want = self._y_t0[i] + shaped * (full[grp] - self._y_t0[i])
                want = np.minimum(want, temperature[grp] + np.maximum((want - temperature[grp]) / recovery, 0.0))
                r = np.maximum(r, want)
                # Arrival lead strictly on CtrlY-called cold groups (never overrides mild-climate Hermite)
                if arr_lead > 0.0:
                    lead_zone = remaining <= arr_lead * self._size_w_lead[grp]
                    r = np.where(lead_zone, np.maximum(r, clamp[grp]), r)

            # Never cross high - 0.05 K
            result[grp] = np.minimum(high[grp] - 0.05, r)

        self._ctrly_any_started = bool(np.any(self._y_started))
        return result

    # ------------------------------------------------------------------
    # [C3] Size-Aware Comfort Margin (Cold-Safe Asymmetric Compatible)
    # ------------------------------------------------------------------
    def _apply_size_aware_margin(self, temperature: np.ndarray, low: np.ndarray, high: np.ndarray):
        err = np.where(np.isfinite(self.model_error), np.maximum(self.model_error, 0.0), self.SMOOTH_MARGIN_MAX_K)
        base_margin = np.where(err <= self.ERROR_THRESHOLD_K, 0.04, 0.08)
        smooth_margin = np.clip(
            self.SMOOTH_MARGIN_MIN_K + self.SMOOTH_MARGIN_SLOPE * err,
            self.SMOOTH_MARGIN_MIN_K,
            self.SMOOTH_MARGIN_MAX_K,
        )
        m_hi = np.minimum(base_margin, smooth_margin)
        m_lo = m_hi if self._cur_oat_c >= 14.0 else base_margin

        w = self._size_w_margin
        relax_large_only = bool(self.parameters.get("size_relax_large_only", True))
        if relax_large_only:
            # Relax cooling ceiling for large rooms (w < 1.0 -> shift_hi < 0) without over-tightening
            # small rooms whose Smooth Margin is already well calibrated at [0.032, 0.080] K.
            ref_m = float(self.parameters.get("size_margin_ref_k", 0.08))
            shift_hi = np.minimum(ref_m * (w - 1.0), 0.0)
            shift_lo = np.zeros_like(m_lo)
        else:
            shift_hi = m_hi * (w - 1.0)
            cold_mode = str(self.parameters.get("size_cold_low_mode", "no_shave"))
            if self._cur_oat_c >= 14.0 or cold_mode == "symmetric":
                shift_lo = m_lo * (w - 1.0)
            elif cold_mode == "freeze":
                shift_lo = np.zeros_like(m_lo)
            else:
                shift_lo = np.maximum(m_lo * (w - 1.0), 0.0)

        recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))
        raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low) + shift_lo
        raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high) - shift_hi

        # Hard guard: never push bounds outside comfort window or cross each other
        raw_low = np.maximum(raw_low, self.comfort_band[0] + 0.005)
        raw_high = np.minimum(raw_high, self.comfort_band[1] - 0.005)
        mid = 0.5 * (raw_low + raw_high)
        too_close = (raw_high - raw_low) < 0.10
        if np.any(too_close):
            raw_low = np.where(too_close, mid - 0.05, raw_low)
            raw_high = np.where(too_close, mid + 0.05, raw_high)

        new_low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
        new_high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
        return new_low, new_high

    # ------------------------------------------------------------------
    # [C4b] Settled Comfort Margin Relaxation (_relax_band)
    # ------------------------------------------------------------------
    def _apply_relax_band(self, temperature: np.ndarray, low: np.ndarray, high: np.ndarray):
        settle_h = float(self.parameters.get("margin_relax_settle_hours", 1.0))
        elapsed = (float(self.plan_hour) - self.start_hour) % 24.0
        if not np.isfinite(elapsed) or elapsed < settle_h:
            return low, high

        r_up = float(self.parameters.get("margin_relax_up", 0.0004))
        r_down = float(self.parameters.get("margin_relax_down", 0.01))
        r_max = float(self.parameters.get("margin_relax_max", 0.04))
        outside_band = (temperature > self.comfort_band[1]) | (temperature < self.comfort_band[0])
        self._relax = np.clip(self._relax + np.where(outside_band, -r_down, r_up), 0.0, r_max)
        if not np.any(self._relax > 1e-6):
            return low, high

        recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))
        raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low)
        raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high)

        cold_safe = bool(self.parameters.get("relax_cold_safe", True))
        if (not cold_safe) or (self._cur_oat_c >= 14.0):
            raw_low = np.maximum(raw_low - self._relax, self.comfort_band[0] + 0.005)
        raw_high = np.minimum(raw_high + self._relax, self.comfort_band[1] - 0.005)

        new_low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
        new_high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
        return new_low, new_high

    # ------------------------------------------------------------------
    # [C5a] Pump-Saturation Adaptive Gain Selection (0.80 <-> 0.75 at dp >= 15 bar)
    # ------------------------------------------------------------------
    def _apply_adaptive_gain(self, temperature: np.ndarray):
        hi_scale = float(self.parameters.get("adaptive_response_scale", 0.80))
        heat_scale = float(self.parameters.get("heating_response_scale", 0.75))
        sat_dp = float(self.parameters.get("heating_gain_saturation_dp", 15.0))
        if abs(heat_scale - hi_scale) < 1e-9 or self._last_pump_dp < sat_dp:
            return
        heating = np.zeros(self.n_zones, dtype=bool)
        if self.history:
            heating |= self.history[-1]["reheat"] > 1.0
        if self._last_low is not None:
            heating |= temperature < self._last_low
        if np.any(heating):
            self.theta[heating, 5] *= heat_scale / max(hi_scale, 1e-6)

    # ------------------------------------------------------------------
    # Unified _band, _water_target, get_action
    # ------------------------------------------------------------------
    def _band(self, obs, temperature):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)

        # Defer RL deadband shift until AFTER all base Crown v4 band refinements so Hard Comfort Shield holds
        saved_ahu_shift = self.rl_ahu_band_shift_k
        saved_precond_delta = self.rl_precond_delta_h
        self.rl_ahu_band_shift_k = np.zeros_like(saved_ahu_shift)
        if self._c1_enabled:
            # Allow positive CtrlY y_slack preconditioning extension strictly in freezing mornings (OAT < -5 C);
            # mild/warm mornings remain clamped <= 0.0 so Zero-Init and warm parity hold bit-for-bit.
            max_pos_dh = 0.35 if float(getattr(self, "_cur_oat_c", 15.0)) < -5.0 else 0.0
            self.rl_precond_delta_h = float(np.clip(float(saved_precond_delta), -1.0, max_pos_dh))
        try:
            low, high, mode = super()._band(obs_arr, temperature)
        finally:
            self.rl_ahu_band_shift_k = saved_ahu_shift
            self.rl_precond_delta_h = saved_precond_delta

        # [C5a] Apply pump-saturation adaptive gain on self.theta[:, 5] (post reference_observer restore)
        if self._c5_gain_enabled:
            self._apply_adaptive_gain(temperature)

        # [C1] Group-level CtrlY Optimum Morning Start + Cold-Start Fallback + Arrival Lead
        if self._c1_enabled:
            if not mode:
                low = self._apply_ctrly_morning_start(obs_arr, temperature, low, high, bool(self.plan_soon))
            else:
                self._y_started = None
                self._ctrly_any_started = False

        # [C4c] Hot-Night Non-Free Chiller Gentle Pre-Cooling Ramp:
        # On hot desert/tropical nights (OAT > comfort_high - 2.0 K) where outside air cannot free-cool,
        # avoid slamming the Chiller at 100% capacity at 05:00 AM (`recovery_steps = 1.0` on a -7 K cliff)
        # by applying a gentler cooling recovery step (`hot_precool_recovery_steps`, default 2.0) during
        # the 05:00-06:00 AM `plan_soon` ramp so zones arrive smoothly at `comfort_high` right at 06:00.
        if (
            bool(self.parameters.get("enable_hot_night_precool_delay", True))
            and (not mode)
            and bool(self.plan_soon)
        ):
            oat_k = float(self._cur_oat_c) + 273.15
            if oat_k > float(self.comfort_band[1]) - 2.0:
                cool_rec = max(1.0, float(self.parameters.get("hot_precool_recovery_steps", 2.0)))
                if cool_rec > 1.0 + 1e-6:
                    hr = float(self.plan_hour)
                    remaining = (self.start_hour - hr) % 24.0 if np.isfinite(hr) else 0.0
                    # Gently damp large pre-cooling cliffs (> 2.5 K above comfort_high, e.g. desert nights)
                    # during 05:00-05:45 without delaying mild tropical pre-cooling (e.g. Singapore).
                    if remaining > 0.25:
                        base_rec = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))
                        raw_hi = np.where(high < temperature, temperature - base_rec * (temperature - high), high)
                        gentle_hi = np.maximum(raw_hi, temperature - np.maximum(temperature - raw_hi, 0.0) / cool_rec)
                        big_gap = temperature > (float(self.comfort_band[1]) + 2.5)
                        high = np.where(big_gap, np.maximum(high, np.maximum(low + 0.05, gentle_hi)), high)

        # [C3] Size-Aware Comfort Margin (active occupied hours only, not empty-day standby)
        if (
            self._c3_enabled
            and mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and float(self.parameters.get("size_margin_power", 0.5)) > 0.0
        ):
            low, high = self._apply_size_aware_margin(temperature, low, high)

        # [C4b] Settled Comfort Margin Relaxation
        if (
            self._c4_relax_enabled
            and mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and float(self.parameters.get("margin_relax_max", 0.04)) > 0.0
        ):
            low, high = self._apply_relax_band(temperature, low, high)

        # Record requested base low for CtrlY RLS & C5 adaptive gain (before RL deadband shift)
        if self._c1_enabled:
            self._ctrly_lows.append((low.copy(), bool(mode) or bool(self.plan_soon) or bool(self._ctrly_any_started)))
        self._last_low = low.copy()

        # Final layer: Shadow-Price-compliant per-AHU RL deadband shift strictly INSIDE [low, high]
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

        # ARX Dynamic Control Barrier RL-MPC Relaxation (Zero-Init identical when rl_ahu_relax_k == 0)
        if (
            mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and np.any(self.rl_ahu_relax_k > 1e-6)
        ):
            hr_cur = float(self.plan_hour)
            elapsed = (hr_cur - self.start_hour) % 24.0 if np.isfinite(hr_cur) else 0.0
            rem_close = (self.end_hour - hr_cur) % 24.0 if np.isfinite(hr_cur) else 99.0
            in_eod = 0.0 < rem_close <= 0.75
            if elapsed >= 1.0 or in_eod:
                cb_lo, cb_hi = float(self.comfort_band[0]), float(self.comfort_band[1])
                err_arr = np.where(np.isfinite(self.model_error), np.maximum(self.model_error, 0.0), 1.0)
                calm_zone = (
                    (temperature >= cb_lo + 0.015)
                    & (temperature <= cb_hi - 0.015)
                    & (err_arr <= 0.06)
                )
                if np.any(calm_zone):
                    low = low.copy()
                    high = high.copy()
                    outside_ahu = np.array([
                        self._temperature(obs_arr, i, "outside_air_temperature_sensor", 290.0)
                        for i in self.outside_obs
                    ], dtype=float)
                    n_ahus_safe = max(int(self.num_ahus), 1)
                    oat_mean_k = float(np.mean(outside_ahu)) if outside_ahu.size else (float(self._cur_oat_c) + 273.15)
                    outside_z = (
                        outside_ahu[self.zone_ahu]
                        if outside_ahu.size >= n_ahus_safe
                        else np.full(self.n_zones, oat_mean_k, dtype=float)
                    )
                    ref_obs = getattr(self, "reference_observer", self)
                    if getattr(ref_obs, "slow_temperature", None) is None:
                        ref_obs.slow_temperature = temperature.copy()
                    try:
                        free_z = np.asarray(self._free_drift(temperature, outside_z, True), dtype=float)
                    except Exception:
                        try:
                            free_z = np.asarray(ref_obs._free_drift(temperature, outside_z, True), dtype=float)
                        except Exception:
                            free_z = np.zeros(self.n_zones, dtype=float)
                    # 1-step ARX Barrier: MPC cancels known free_z, so safety guard scales with observer error + 4% drift uncertainty
                    drift_guard_hi = 0.008 + 0.04 * np.maximum(free_z, 0.0) + 0.65 * err_arr
                    drift_guard_lo = 0.008 + 0.04 * np.maximum(-free_z, 0.0) + 0.65 * err_arr
                    in_tight_eod = 0.0 < rem_close <= 0.50
                    r_scale_hi = (0.06 if float(self._cur_oat_c) >= 16.0 else 0.14) if in_tight_eod else 0.10
                    r_scale_lo = 0.12 if in_tight_eod else 0.08
                    warm_low_ok = float(self._cur_oat_c) >= 19.0
                    lo_buf = 0.045 if in_tight_eod else 0.10
                    rel_z = getattr(self, "_occ_active_released", None)
                    has_rel = rel_z is not None and len(rel_z) == self.n_zones and bool(np.any(rel_z))
                    for ahu_i, grp in enumerate(self.groups):
                        if not grp.size or ahu_i >= self.rl_ahu_relax_k.size:
                            continue
                        u_rel = float(self.rl_ahu_relax_k[ahu_i])
                        if u_rel <= 1e-6:
                            continue
                        occ_grp = grp[~rel_z[grp]] if has_rel else grp
                        if not occ_grp.size:
                            continue
                        tg_cur = temperature[occ_grp]
                        if bool(np.any((tg_cur < cb_lo) | (tg_cur > cb_hi))):
                            continue
                        cz = calm_zone[grp] & (~rel_z[grp] if has_rel else True)
                        if not np.any(cz):
                            continue
                        hi_g = high[grp]
                        safe_hi_ceil = np.maximum(hi_g, cb_hi - drift_guard_hi[grp])
                        high[grp] = np.where(cz, np.minimum(safe_hi_ceil, hi_g + r_scale_hi * u_rel), hi_g)

                        lo_g = low[grp]
                        cz_lo = cz if warm_low_ok else (cz & (temperature[grp] >= cb_lo + drift_guard_lo[grp] + lo_buf))
                        if np.any(cz_lo):
                            safe_lo_floor = np.minimum(lo_g, cb_lo + drift_guard_lo[grp])
                            low[grp] = np.where(cz_lo, np.maximum(safe_lo_floor, lo_g - r_scale_lo * u_rel), lo_g)

        # Noise-adaptive RL comfort safety guard (0.045 K max shrink inside deadband, inspired by nmindui margin)
        if (
            mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and np.any(self.rl_comfort_guard_k > 1e-6)
        ):
            low = low.copy()
            high = high.copy()
            rel_z = getattr(self, "_occ_active_released", None)
            has_rel = rel_z is not None and len(rel_z) == self.n_zones and bool(np.any(rel_z))
            recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))
            for ahu_i, grp in enumerate(self.groups):
                if not grp.size or ahu_i >= self.rl_comfort_guard_k.size:
                    continue
                u_g = float(self.rl_comfort_guard_k[ahu_i])
                if u_g <= 1e-6:
                    continue
                occ_mask_g = (~rel_z[grp]) if has_rel else np.ones(grp.size, dtype=bool)
                if not np.any(occ_mask_g):
                    continue
                dk_g = 0.045 * u_g
                room = np.maximum(0.5 * (high[grp] - low[grp] - 0.10), 0.0)
                sh = np.where(occ_mask_g, np.minimum(dk_g, room), 0.0)
                t_g = temperature[grp]
                raw_lo = low[grp] + sh
                raw_hi = high[grp] - sh
                low[grp] = np.minimum(raw_lo, t_g + np.maximum((raw_lo - t_g) / recovery, 0.0))
                high[grp] = np.maximum(raw_hi, t_g - np.maximum((t_g - raw_hi) / recovery, 0.0))

        return low, high, mode

    def _water_target(self):
        # Preserve 100% of NextGen Apex v3 Zero-Burner 310 K Free-Coast + Tank-vs-ASHP + RL tank bias.
        target = float(super()._water_target())
        # During the final 1.0h morning preconditioning window (`plan_soon`) in deep freeze (OAT < -5 C),
        # ensure a tank boiler precharges smoothly toward `precharge_k` (345 K) EVEN WHEN small active
        # reheat (`> 10 W`) is already flowing during CtrlY ramp, preventing 06:00 AM coil starvation on
        # heavy 85-zone buildings (zero standing-loss impact outside 05:00-06:00 or warm climates).
        if (
            bool(self.parameters.get("enable_deepfreeze_active_precharge", True))
            and self.plan_soon
            and not self.plan_mode
            and self._is_tank_boiler is not False
            and self._cur_oat_c < float(self.parameters.get("deepfreeze_precharge_oat_c", -5.0))
            and self._cur_min_zone_k < self.comfort_band[0] - 0.5
        ):
            precharge_k = float(np.clip(324.0 + (12.0 - self._cur_oat_c) * 1.15, 322.0, 345.0))
            if precharge_k > target:
                target = precharge_k
                self.held_water_target = target
                self._prev_water_cmd = target
        return target

    def get_action(self, obs):
        action = super().get_action(obs)
        # Track realized hot-water pump differential pressure for [C5a] adaptive gain
        if len(self.pressure_indices) > self.num_ahus:
            if action["discrete_action"][-1]:
                p_lim = self._normalization_limits("differential_pressure_setpoint", 0.0, 20.0)
                dp = float(self._decode_action(action["continuous_action"][self.pressure_indices[-1]], p_lim))
                self._last_pump_dp = float(np.clip(dp, 0.0, 20.0)) if np.isfinite(dp) else 0.0
            else:
                self._last_pump_dp = 0.0
        return action


# ---------------------------------------------------------------------------
# Ablation Variant Classes (Clean Step-by-Step Ladder for Reproducible Studies)
# ---------------------------------------------------------------------------
class CrownV4_AnchorApexV3(NextGenCrownV4Policy):
    """Exact Apex v3 anchor (all Crown v4 switches OFF, standby=200 K)."""

    name = "crown_v4_anchor_v3"
    DEFAULTS = dict(
        NextGenCrownV4Policy.DEFAULTS,
        standby_minimum=200.0,
        enable_c2_drift_clip=False,
        enable_c1_ctrly=False,
        enable_deepfreeze_active_precharge=False,
        enable_c3_size_margin=False,
        enable_c4_econ5=False,
        enable_c4_relax_band=False,
        enable_hot_night_precool_delay=False,
        enable_c5_adaptive_gain=False,
        enable_online_rls=True,
    )


class CrownV4_PlusC2(CrownV4_AnchorApexV3):
    """Step 1: Anchor + [C2] drift_clip_K=8.0."""

    name = "crown_v4_c2"
    DEFAULTS = dict(CrownV4_AnchorApexV3.DEFAULTS, enable_c2_drift_clip=True, drift_clip_K=8.0)


class CrownV4_PlusC2C1_S262(CrownV4_PlusC2):
    """Step 2a: + [C1] standby=262 K + True-Sat CtrlY RLS + Cold-Start Fallback + Deep-Freeze Precharge."""

    name = "crown_v4_c2_c1_s262"
    DEFAULTS = dict(
        CrownV4_PlusC2.DEFAULTS,
        standby_minimum=262.0,
        enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
    )


class CrownV4_PlusC2C1_S200(CrownV4_PlusC2C1_S262):
    """Step 2b: Compare standby_minimum=200.0 K vs 262.0 K."""

    name = "crown_v4_c2_c1_s200"
    DEFAULTS = dict(CrownV4_PlusC2C1_S262.DEFAULTS, standby_minimum=200.0)


class CrownV4_PlusC2C1_S274(CrownV4_PlusC2C1_S262):
    """Step 2c: Compare standby_minimum=274.0 K (frost-safe) vs 262.0 K."""

    name = "crown_v4_c2_c1_s274"
    DEFAULTS = dict(CrownV4_PlusC2C1_S262.DEFAULTS, standby_minimum=274.0)


class CrownV4_PlusC3_P50(CrownV4_PlusC2C1_S262):
    """Step 3a: + [C3] Size-Aware Margin (p=0.50, cold-safe no_shave)."""

    name = "crown_v4_c3_p50"
    DEFAULTS = dict(CrownV4_PlusC2C1_S262.DEFAULTS, enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50)


class CrownV4_PlusC3_P35(CrownV4_PlusC2C1_S262):
    """Step 3b: + [C3] Size-Aware Margin (p=0.35, cold-safe no_shave)."""

    name = "crown_v4_c3_p35"
    DEFAULTS = dict(CrownV4_PlusC2C1_S262.DEFAULTS, enable_c3_size_margin=True, size_margin_power=0.35, size_lead_power=0.35)


class CrownV4_PlusC4_Econ5(CrownV4_PlusC3_P50):
    """Step 4a: + [C4a] Fine 5% Economizer Grid (-0.5 K floor)."""

    name = "crown_v4_c4_econ5"
    DEFAULTS = dict(CrownV4_PlusC3_P50.DEFAULTS, enable_c4_econ5=True)


class CrownV4_PlusC4_Relax(CrownV4_PlusC4_Econ5):
    """Step 4b: + [C4b] Settled Margin Relaxation (_relax_band)."""

    name = "crown_v4_c4_relax"
    DEFAULTS = dict(CrownV4_PlusC4_Econ5.DEFAULTS, enable_c4_relax_band=True)


class CrownV4_PlusC5_Gain(CrownV4_PlusC4_Econ5):
    """Step 5a: + [C5a] Adaptive response_scale (0.80 <-> 0.75 at dp >= 15 bar)."""

    name = "crown_v4_c5_gain"
    DEFAULTS = dict(
        CrownV4_PlusC4_Econ5.DEFAULTS,
        enable_c5_adaptive_gain=True,
        adaptive_response_scale=0.80,
        heating_response_scale=0.75,
    )


class CrownV4_PlusC5_VacCont6(CrownV4_PlusC4_Econ5):
    """Step 5b: Compare Continuous Vacancy ceil(330/N_zones) capped at 6 steps (30m)."""

    name = "crown_v4_c5_vac6"
    DEFAULTS = dict(CrownV4_PlusC4_Econ5.DEFAULTS, vacancy_mode="continuous_cap6")


class CrownV4_NoOnlineRLS(CrownV4_PlusC4_Econ5):
    """Step 6: Verify Online 8-Feat RLS (Boost 3) contribution (OFF vs ON)."""

    name = "crown_v4_no_rls"
    DEFAULTS = dict(CrownV4_PlusC4_Econ5.DEFAULTS, enable_online_rls=False)


CROWN_V4_REGISTRY = {
    "nextgen_crown_v4": NextGenCrownV4Policy,
    "crown_v4_anchor_v3": CrownV4_AnchorApexV3,
    "crown_v4_c2": CrownV4_PlusC2,
    "crown_v4_c2_c1_s262": CrownV4_PlusC2C1_S262,
    "crown_v4_c2_c1_s200": CrownV4_PlusC2C1_S200,
    "crown_v4_c2_c1_s274": CrownV4_PlusC2C1_S274,
    "crown_v4_c3_p50": CrownV4_PlusC3_P50,
    "crown_v4_c3_p35": CrownV4_PlusC3_P35,
    "crown_v4_c4_econ5": CrownV4_PlusC4_Econ5,
    "crown_v4_c4_relax": CrownV4_PlusC4_Relax,
    "crown_v4_c5_gain": CrownV4_PlusC5_Gain,
    "crown_v4_c5_vac6": CrownV4_PlusC5_VacCont6,
    "crown_v4_no_rls": CrownV4_NoOnlineRLS,
}
