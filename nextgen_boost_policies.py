"""Next-Gen Boost Policies built on top of NextGenSymmetricPhysicsPolicy (Public LB 0.00984).

All policies are:
- 100% pure analytical physics + lightweight NumPy test-time online adaptation (zero `.pt`, zero PyTorch overhead).
- 100% energy-conserving (zero billing exploits; compatible with Boiler(energy_balance=True) AND tankless ASHP).
- CPU 1-thread fast (<1 ms/step) and strictly action-bounded.

Four distinct, scientifically grounded upgrade families:
1. NextGenRewardAlignedPolicy (boost1_reward_aligned):
   - Replaces hardcoded gas_cost_ratio=0.30 with exact dynamic TOU+carbon marginal reward ratio (~0.45-0.51).
   - Adds analytical hot-water pump electrical power into the AHU operating-point objective.
2. NextGenTankAdaptivePolicy (boost2_tank_margin):
   - Online Tank-Boiler vs Tankless-ASHP detection to eliminate redundant burner holding above `req` on tank boilers.
   - Smooth continuous error-calibrated comfort margin [0.03 K, 0.08 K] replacing the hard 0.01 K cliff.
3. NextGenOnlineResidualPolicy (boost3_online_residual):
   - Pure-NumPy Test-Time Self-Supervised Nonlinear Thermal Residual Learner (diurnal solar/internal-gain
     harmonics + ambient rate-of-change + occupancy + inter-zone gradient) with 5-layer physical safety scaffold
     (zero-init, tanh box clamp, cold-zone interlock, per-zone epistemic prefit-MSE gate).
4. NextGenUltraHybridPolicy (boost4_ultra_hybrid):
   - Full-stack synthesis of Reward-Aligned + Pump Power + Tank-Aware Free-Coast + Smooth Margin +
     Online Self-Supervised Nonlinear Residual + Symmetric Cooling ARX Forecast Guard.
"""
from __future__ import annotations

import math
import numpy as np

from nextgen_physics_base import NextGenSymmetricPhysicsPolicy


# Exact PG&E TOU electricity prices (cents/kWh) and grid carbon intensity (kg/MWh)
# matching smart_buildings/smart_control/reward/electricity_energy_cost.py
_ELEC_WEEKDAY_CENTS = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
)
_ELEC_CARBON_KG_MWH = (
    88.20, 87.79, 87.88, 87.83, 88.00, 88.20,
    89.71, 93.98, 98.86, 100.79, 101.39, 101.78,
    102.59, 103.44, 104.14, 104.74, 102.07, 97.04,
    93.58, 92.46, 91.73, 90.69, 89.77, 89.00,
)
# Gas: ~$7.8/MMBtu / 293.071 kWh/MMBtu = 2.661 cents/kWh; CO2 = 53.12/293.071 = 181.25 kg/MWh
_GAS_CENTS_KWH = 2.661
_GAS_CARBON_KG_MWH = 181.25
# Nominal rate ratio in SetpointEnergyCarbonRegretFunction: max_gas / max_elec = 205 / 80 = 2.5625
_MAX_GAS_TO_ELEC_RATIO = 205.0 / 80.0


def exact_dynamic_gas_cost_ratio(hour: float, is_weekday: bool = True) -> float:
    """Compute exact marginal reward ratio (1 W gas / 1 W electricity) at given hour."""
    h = int(math.floor(hour)) % 24 if np.isfinite(hour) else 12
    e_price = _ELEC_WEEKDAY_CENTS[h] if is_weekday else 16.0
    e_carb = _ELEC_CARBON_KG_MWH[h]
    # Cost term (weight 0.2): normalized by (1 * e_price + R * g_price)
    cost_denom = e_price + _MAX_GAS_TO_ELEC_RATIO * _GAS_CENTS_KWH
    # Carbon term (weight 0.2): normalized by (1 * e_carb + R * g_carb)
    carb_denom = e_carb + _MAX_GAS_TO_ELEC_RATIO * _GAS_CARBON_KG_MWH
    elec_marginal = e_price / cost_denom + e_carb / carb_denom
    gas_marginal = _GAS_CENTS_KWH / cost_denom + _GAS_CARBON_KG_MWH / carb_denom
    return float(np.clip(gas_marginal / max(elec_marginal, 1e-9), 0.30, 0.65))


class NextGenRewardAlignedPolicy(NextGenSymmetricPhysicsPolicy):
    """Boost 1: Exact dynamic TOU+carbon gas_cost_ratio + analytical pump power in AHU objective."""

    name = "boost1_reward_aligned"
    PUMP_EFFICIENCY_EST = 0.70

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        data = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        # Recompute objective with exact dynamic gas/elec ratio and hot-water pump electrical power
        reheat = data["reheat"]
        gas = reheat.sum(axis=1)
        old_ratio = float(self.parameters["gas_cost_ratio"])
        if getattr(self, "_is_tank_boiler", None) is False:
            # Electric ASHP dynamic COP matching simulator/air_source_heat_pump.py (3.2 @ 7C, +/-0.05/C, [1, 5])
            oat_c = float(outside) - 273.15
            ashp_cop = max(1.0, min(3.2 + (oat_c - 7.0) * 0.05, 5.0))
            dyn_ratio = 1.0 / ashp_cop
        else:
            hour = getattr(self, "plan_hour", self.start_hour)
            dyn_ratio = exact_dynamic_gas_cost_ratio(hour, is_weekday=bool(getattr(self, "plan_mode", True)))

        # Analytical hot-water pump electrical power for each candidate operating point
        water_gap = np.maximum(water - data["supply"][:, None], 1.0)
        valve_need = reheat / (self.WATER_VALVE_CAPACITY * water_gap)
        p_bar = np.clip(np.max(valve_need, axis=1) ** 2 * 1.05, 0.0, 20.0)
        flow_m3s = (self.VALVE_KV_M3_PER_HOUR / 3600.0) * np.sum(valve_need, axis=1)
        pump_w = 100000.0 * p_bar * flow_m3s / self.PUMP_EFFICIENCY_EST

        data["objective"] = data["objective"] + (dyn_ratio - old_ratio) * gas + pump_w
        return data


class NextGenTankAdaptivePolicy(NextGenSymmetricPhysicsPolicy):
    """Boost 2: Online Tank-vs-ASHP detection (zero artificial burner hold on tanks) + smooth error margin."""

    name = "boost2_tank_margin"
    SMOOTH_MARGIN_MIN_K = 0.032
    SMOOTH_MARGIN_MAX_K = 0.080
    SMOOTH_MARGIN_SLOPE = 1.6
    TANK_MIN_HEATING_TARGET_K = 316.0

    def reset(self):
        super().reset()
        self._prev_water_cmd = None
        self._prev_water_obs = None
        self._tank_lag_votes = 0
        self._ashp_votes = 0
        self._is_tank_boiler = None  # None = unknown, True = tank boiler, False = tankless ASHP

    def _update_plant_type(self, water_obs: float, valid: bool):
        if not valid or not np.isfinite(water_obs):
            return
        if self._prev_water_cmd is not None and self._prev_water_obs is not None:
            cmd_delta = self._prev_water_cmd - self._prev_water_obs
            obs_delta = water_obs - self._prev_water_obs
            if abs(cmd_delta) >= 3.0:
                # Tankless ASHP snaps immediately to setpoint (obs_delta ~ cmd_delta)
                # Tank Boiler moves at <= 2.5 K / 5 min (or cools slowly at ~0.02 K / 5 min)
                if abs(water_obs - self._prev_water_cmd) <= 0.6:
                    self._ashp_votes += 1
                elif abs(obs_delta) < 0.65 * abs(cmd_delta):
                    self._tank_lag_votes += 1
                if self._tank_lag_votes >= 2 and self._tank_lag_votes > self._ashp_votes:
                    self._is_tank_boiler = True
                elif self._ashp_votes >= 2 and self._ashp_votes > self._tank_lag_votes:
                    self._is_tank_boiler = False

    def _water_target(self):
        observed = float(np.clip(self.water_target_observed, 310.0, 350.0))
        req = float(np.clip(
            self.required_water_target if np.isfinite(self.required_water_target) else 350.0,
            310.0, 350.0,
        ))
        active_heating = (
            (self._step_selected_reheat_w > 10.0)
            or (req > 310.05)
            or (self.last_heating_step == self.step_count)
        )

        if active_heating:
            self.water_reserve_ever_qualified = True
            if self._is_tank_boiler is True:
                # On a Tank Boiler, never fire the burner above max(316K, req) just to hold `observed - 2K`!
                # The tank naturally supplies stored heat as it cools toward `req`.
                target = min(350.0, max(self.TANK_MIN_HEATING_TARGET_K, req))
            else:
                # Unknown or Tankless ASHP: keep full safe rate-limited stepdown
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
            precharge_k = float(np.clip(323.0 + (12.0 - self._cur_oat_c) * 1.10, 321.0, 344.0))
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

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        w_obs, w_valid = self._tank_observation(flat_obs)
        self._update_plant_type(w_obs, w_valid)
        action = super().get_action(flat_obs)
        self._prev_water_obs = w_obs if w_valid else None
        return action

    def _band(self, obs, temperature):
        # Smooth continuous error-calibrated margin instead of hard cliff at model_error <= 0.01 K
        low, high, mode = super()._band(obs, temperature)
        if not (mode or self.plan_soon):
            return low, high, mode
        # Avoid touching empty-day relaxed standby bands
        if np.all(low <= self.parameters["standby_minimum"] + 0.5):
            return low, high, mode

        err = np.where(np.isfinite(self.model_error), np.maximum(self.model_error, 0.0), self.SMOOTH_MARGIN_MAX_K)
        # Base Tier1 already gave 0.04K margin to err<=0.01 and 0.08K to err>0.01
        base_margin = np.where(err <= self.ERROR_THRESHOLD_K, 0.04, 0.08)
        smooth_margin = np.clip(
            self.SMOOTH_MARGIN_MIN_K + self.SMOOTH_MARGIN_SLOPE * err,
            self.SMOOTH_MARGIN_MIN_K,
            self.SMOOTH_MARGIN_MAX_K,
        )
        # Only tighten where smooth_margin < base_margin (never loosen past safety)
        delta = np.maximum(base_margin - smooth_margin, 0.0)
        if not np.any(delta > 1e-5):
            return low, high, mode
        # Ensure we don't cross low/high
        max_delta = np.maximum(0.25 * (high - low), 0.0)
        delta = np.minimum(delta, max_delta)
        return low - delta, high + delta, mode


class NextGenOnlineResidualPolicy(NextGenSymmetricPhysicsPolicy):
    """Boost 3: NextGen 0.00984 Base + Pure-NumPy Test-Time Self-Supervised Nonlinear Residual Learner.

    Learns per-zone nonlinear thermal drift residuals (diurnal solar/internal-gain harmonics,
    ambient trend, occupancy ratio, inter-zone gradient) online at test time with 5-layer safety:
    1. Zero-Init Identity (0.0 correction at t=0).
    2. Smooth tanh box clamp (+/-0.40 K).
    3. Cold-zone safety interlock (disables positive drift bias when T < low - 0.15 K).
    4. Epistemic prefit-MSE gate (activates per-zone only when online_err < 0.94 * base_err after warmup).
    5. Strict observer isolation (never contaminates base 1st-order RLS or 2nd-order ARX identification).
    """

    name = "boost3_online_residual"
    ONLINE_FEAT_DIM = 8
    ONLINE_FORGETTING = 0.994
    ONLINE_MAX_CORR_K = 0.40
    ONLINE_MIN_STEPS = 36
    ONLINE_GATE_RATIO = 0.94
    ONLINE_MAX_ALPHA = 0.65

    def reset(self):
        super().reset()
        d = self.ONLINE_FEAT_DIM
        self._ol_w = np.zeros((self.n_zones, d), dtype=float)
        self._ol_cov = np.repeat(np.eye(d, dtype=float)[None, :, :] * 0.25, self.n_zones, axis=0)
        self._ol_base_err = np.full(self.n_zones, 0.08, dtype=float)
        self._ol_aug_err = np.full(self.n_zones, 0.08, dtype=float)
        self._ol_prev_feat = None
        self._ol_prev_oat = None
        self._ol_cur_feat = None
        self._ol_cur_obs_temp = None
        self._ol_interlock_active = np.zeros(self.n_zones, dtype=bool)

    def _build_online_features(self, obs_arr, temperature, outside, mode):
        hour = self._hour(obs_arr)
        if not np.isfinite(hour):
            hour = (self.start_hour + self.step_count / 12.0) % 24.0
        ang1 = 2.0 * math.pi * hour / 24.0
        ang2 = 2.0 * ang1
        oat_c = np.clip((outside - 273.15) / 25.0, -2.0, 2.0)
        if self._ol_prev_oat is None:
            doat = np.zeros(self.n_zones, dtype=float)
        else:
            doat = np.clip((outside - self._ol_prev_oat) / 2.0, -2.0, 2.0)
        occ = 0.0
        if self.occupancy_index is not None and self.occupancy_index < obs_arr.size:
            raw_occ = float(obs_arr[self.occupancy_index])
            if np.isfinite(raw_occ):
                occ = float(np.clip(raw_occ / 20.0, 0.0, 2.0))
        grp_diff = np.clip((self._group_temperature(temperature) - temperature) / 5.0, -2.0, 2.0)
        return np.column_stack((
            np.full(self.n_zones, math.sin(ang1)),
            np.full(self.n_zones, math.cos(ang1)),
            np.full(self.n_zones, math.sin(ang2)),
            np.full(self.n_zones, math.cos(ang2)),
            oat_c,
            doat,
            np.full(self.n_zones, occ if mode else 0.0),
            grp_diff,
        ))

    def _online_predict(self, feat: np.ndarray) -> np.ndarray:
        raw = np.einsum("ij,ij->i", self._ol_w, feat)
        scale = self.ONLINE_MAX_CORR_K
        return scale * np.tanh(raw / scale)

    def _online_alpha(self) -> np.ndarray:
        if self.step_count < self.ONLINE_MIN_STEPS:
            return np.zeros(self.n_zones, dtype=float)
        valid = (
            np.isfinite(self._ol_base_err)
            & np.isfinite(self._ol_aug_err)
            & (self._ol_base_err > 0.005)
            & (self._ol_aug_err < self.ONLINE_GATE_RATIO * self._ol_base_err)
        )
        improvement = np.where(valid, (self._ol_base_err - self._ol_aug_err) / np.maximum(self._ol_base_err, 0.005), 0.0)
        alpha = np.clip(improvement * 4.0, 0.0, self.ONLINE_MAX_ALPHA)
        return np.where(self._ol_interlock_active, 0.0, alpha)

    def _learn(self, observed):
        # Compute causal prefit residual BEFORE base observer updates
        if self.previous_observed is not None and len(self.history) > 1 and self._ol_prev_feat is not None:
            applied = list(self.history)[-2]
            old = self.previous_observed
            ref = self.reference_observer
            ref_feat = ref._features(old, applied["outside"], applied["mode"], applied["slow"])
            base_drift = np.clip(np.einsum("ij,ij->i", ref.theta[:, :5], ref_feat) + ref.residual, -5.0, 5.0)
            gain = ref.theta[:, 5] / 1000.0
            base_pred = (old + base_drift + gain * (applied["conductance"] * applied["supply"] + applied["reheat"])) / (
                1.0 + gain * applied["conductance"]
            )
            ol_corr = self._online_predict(self._ol_prev_feat)
            aug_pred = (
                old + np.clip(base_drift + ol_corr, -5.0, 5.0)
                + gain * (applied["conductance"] * applied["supply"] + applied["reheat"])
            ) / (1.0 + gain * applied["conductance"])

            base_err = np.where(np.isfinite(observed - base_pred), np.minimum(np.abs(observed - base_pred), 2.0), 2.0)
            aug_err = np.where(np.isfinite(observed - aug_pred), np.minimum(np.abs(observed - aug_pred), 2.0), 2.0)
            self._ol_base_err = 0.94 * self._ol_base_err + 0.06 * base_err
            self._ol_aug_err = 0.94 * self._ol_aug_err + 0.06 * aug_err

            # Target residual in drift space: y = (obs - base_pred) * (1 + gain * conductance)
            target = (observed - base_pred) * (1.0 + gain * applied["conductance"])
            valid = np.isfinite(target) & np.isfinite(self._ol_prev_feat).all(axis=1) & (np.abs(target) <= 2.5)
            if np.any(valid):
                x = self._ol_prev_feat[valid]
                cov = self._ol_cov[valid]
                # Trace cap to prevent covariance blow-up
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

        super()._learn(observed)

    def _free_drift(self, temperature, outside, mode):
        base = super()._free_drift(temperature, outside, mode)
        # Never contaminate delay-compensation observer step
        if self.arx_observer_mode or self._ol_cur_feat is None:
            return base
        alpha = self._online_alpha()
        if not np.any(alpha > 1e-4):
            return base
        corr = self._online_predict(self._ol_cur_feat)
        # Layer-3 one-way safety: never allow positive drift bias to under-heat a cold zone
        if self._ol_cur_obs_temp is not None:
            cold_risk = self._ol_cur_obs_temp < self.comfort_band[0] + 0.15
            corr = np.where(cold_risk & (corr > 0.0), 0.0, corr)
        return np.clip(base + alpha * corr, -5.0, 5.0)

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        z_temps = self._zone_temperatures(flat_obs)
        outside_ahu = np.array([
            self._temperature(flat_obs, index, "outside_air_temperature_sensor", 290.0)
            for index in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu] if outside_ahu.size else np.full(self.n_zones, 290.0)
        mode = bool(flat_obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        self._ol_cur_obs_temp = z_temps
        self._ol_interlock_active = mode & (z_temps < self.comfort_band[0] - 0.15)
        self._ol_cur_feat = self._build_online_features(flat_obs, z_temps, outside, mode)
        action = super().get_action(flat_obs)
        self._ol_prev_feat = self._ol_cur_feat.copy()
        self._ol_prev_oat = outside.copy()
        return action


class _CoolingGuardMixin:
    """Shared 1-pass Symmetric ARX Cooling Guard with exact hydraulic reheat/water sync."""

    COOL_GUARD_LIMIT_K = 0.20

    def _apply_cooling_guard(self, choice, group, temperature, free, low, high, max_flow, outside, water):
        if (
            not choice["run"]
            or not self.plan_mode
            or not self.history
            or self.arx_observed is None
            or not np.any(self.storage_gate[group])
        ):
            return choice
        qualified = (
            self.storage_gate[group]
            & np.isfinite(self.storage_prefit_error[group])
            & (self.storage_prefit_error[group] < self.MAX_GUARD_PRIOR_ERROR_K)
            & (temperature[group] > self.comfort_band[1] - 0.5)
        )
        if not np.any(qualified):
            return choice
        prediction = self._storage_choice_prediction(group, temperature, choice, outside)
        overshoot = np.maximum(prediction - high[group], 0.0)
        eligible = qualified & np.isfinite(prediction) & (overshoot > self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return choice
        drop = np.where(eligible, np.clip(overshoot, 0.0, self.COOL_GUARD_LIMIT_K), 0.0)
        requested_hi = high.copy()
        requested_hi[group] = np.maximum(low[group] + 0.05, high[group] - drop)
        candidate = self._plain_choice(group, temperature, free, low, requested_hi, max_flow, outside, water)
        if not candidate["run"]:
            return choice
        revised = self._storage_choice_prediction(group, temperature, candidate, outside)
        orig_loss = float(np.sum(overshoot[eligible]))
        new_loss = float(np.sum(np.maximum(revised[eligible] - high[group][eligible], 0.0)))
        if np.isfinite(new_loss) and new_loss < orig_loss - 1e-6:
            # Keep hydraulic reheat accumulator & required water temperature synchronized
            self._step_selected_reheat_w += float(np.sum(candidate["reheat"])) - float(np.sum(choice["reheat"]))
            self.required_water_target = max(
                self.required_water_target,
                self._required_target(group, temperature, free, low, max_flow, candidate),
            )
            return candidate
        return choice


class NextGenUltraHybridPolicy(
    _CoolingGuardMixin, NextGenRewardAlignedPolicy, NextGenTankAdaptivePolicy, NextGenOnlineResidualPolicy
):
    """Boost 4: Full-Stack Hybrid (Reward-Aligned + Pump + Tank-Aware + Smooth Margin + Online Residual + Cooling Guard)."""

    name = "boost4_ultra_hybrid"

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        return self._apply_cooling_guard(choice, group, temperature, free, low, high, max_flow, outside, water)


class NextGenAdaptivePrecondHybridPolicy(NextGenUltraHybridPolicy):
    """Boost 5: Boost 4 + 2-Pass ARX Cooling Guard + Climate-Adaptive Preconditioning Horizon."""

    name = "boost5_adaptive_precond_hybrid"
    COOL_GUARD_LIMIT_K = 0.25
    COOL_REFINEMENT_PASSES = 2

    def _adaptive_precond_hours(self, temperature) -> float:
        # Full 1.0h horizon in extreme cold (<0C) or extreme heat (>34C) or large thermal gap (>3.5K)
        oat_c = getattr(self, "_cur_oat_c", 15.0)
        heat_gap = float(np.max(np.maximum(self.comfort_band[0] - temperature, 0.0))) if temperature.size else 0.0
        cool_gap = float(np.max(np.maximum(temperature - self.comfort_band[1], 0.0))) if temperature.size else 0.0
        max_gap = max(heat_gap, cool_gap)
        if oat_c < 2.0 or oat_c > 33.0 or max_gap > 3.0:
            return 1.0
        # Smoothly shorten to 0.65h in mild/moderate weather when gap is small
        gap_frac = float(np.clip((max_gap - 1.0) / 2.0, 0.0, 1.0))
        return float(np.clip(0.65 + 0.35 * gap_frac, 0.65, 1.0))

    def _band(self, obs, temperature):
        orig_h = self.parameters["precondition_hours"]
        try:
            self.parameters["precondition_hours"] = self._adaptive_precond_hours(temperature)
            return super()._band(obs, temperature)
        finally:
            self.parameters["precondition_hours"] = orig_h

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # Call Tier3/NextGen base choose_ahu (bypassing 1-pass cooling guard in Boost 4)
        choice = NextGenOnlineResidualPolicy._choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water)
        if (
            not choice["run"]
            or not self.plan_mode
            or not self.history
            or self.arx_observed is None
            or not np.any(self.storage_gate[group])
        ):
            return choice
        qualified = (
            self.storage_gate[group]
            & np.isfinite(self.storage_prefit_error[group])
            & (self.storage_prefit_error[group] < self.MAX_GUARD_PRIOR_ERROR_K)
            & (temperature[group] > self.comfort_band[1] - 0.5)
        )
        if not np.any(qualified):
            return choice
        prediction = self._storage_choice_prediction(group, temperature, choice, outside)
        overshoot = np.maximum(prediction - high[group], 0.0)
        eligible = qualified & np.isfinite(prediction) & (overshoot > self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return choice

        best = choice
        best_loss = float(np.sum(overshoot[eligible]))
        cumulative = np.zeros(group.size)
        for _ in range(self.COOL_REFINEMENT_PASSES):
            pred = self._storage_choice_prediction(group, temperature, best, outside)
            gap = np.maximum(pred - high[group], 0.0)
            cumulative = np.where(
                eligible,
                np.minimum(cumulative + np.clip(gap, 0.0, self.COOL_GUARD_LIMIT_K), self.COOL_GUARD_LIMIT_K),
                0.0,
            )
            requested_hi = high.copy()
            requested_hi[group] = np.maximum(low[group] + 0.05, high[group] - cumulative)
            candidate = self._plain_choice(group, temperature, free, low, requested_hi, max_flow, outside, water)
            if not candidate["run"]:
                break
            revised = self._storage_choice_prediction(group, temperature, candidate, outside)
            loss = float(np.sum(np.maximum(revised[eligible] - high[group][eligible], 0.0)))
            if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                break
            best, best_loss = candidate, loss
        if best is not choice:
            self._step_selected_reheat_w += float(np.sum(best["reheat"])) - float(np.sum(choice["reheat"]))
            self.required_water_target = max(
                self.required_water_target,
                self._required_target(group, temperature, free, low, max_flow, best),
            )
        return best


class NextGenTightMarginHybridPolicy(NextGenAdaptivePrecondHybridPolicy):
    """Boost 6: Boost 5 + Tighter Error-Calibrated Comfort Margin [0.018K, 0.075K] & Deeper Tank Coast."""

    name = "boost6_tight_margin_hybrid"
    SMOOTH_MARGIN_MIN_K = 0.018
    SMOOTH_MARGIN_MAX_K = 0.075
    SMOOTH_MARGIN_SLOPE = 1.20
    TANK_MIN_HEATING_TARGET_K = 314.0


class NextGenTankCoolGuardPolicy(_CoolingGuardMixin, NextGenRewardAlignedPolicy, NextGenTankAdaptivePolicy):
    """Slot 2: Pure Analytical Physics (Tank-Aware Free-Coast + Smooth Margin + 1-Pass ARX Cooling Guard)."""

    name = "slot2_tank_coolguard"

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        return self._apply_cooling_guard(choice, group, temperature, free, low, high, max_flow, outside, water)


class NextGenSafeUltraHybridPolicy(NextGenUltraHybridPolicy):
    """Slot 4: Conservative-Margin Ultra Hybrid (stronger cold-climate protection + full online/cooling gains)."""

    name = "slot4_safe_ultra_hybrid"
    SMOOTH_MARGIN_MIN_K = 0.036
    SMOOTH_MARGIN_MAX_K = 0.080
    SMOOTH_MARGIN_SLOPE = 1.80
    TANK_MIN_HEATING_TARGET_K = 318.0


BOOST_POLICY_REGISTRY = {
    "arm5_nextgen_sym_precool": NextGenSymmetricPhysicsPolicy,
    "boost1_reward_aligned": NextGenRewardAlignedPolicy,
    "boost2_tank_margin": NextGenTankAdaptivePolicy,
    "boost3_online_residual": NextGenOnlineResidualPolicy,
    "boost4_ultra_hybrid": NextGenUltraHybridPolicy,
    "boost5_adaptive_precond_hybrid": NextGenAdaptivePrecondHybridPolicy,
    "boost6_tight_margin_hybrid": NextGenTightMarginHybridPolicy,
    "slot2_tank_coolguard": NextGenTankCoolGuardPolicy,
    "slot4_safe_ultra_hybrid": NextGenSafeUltraHybridPolicy,
}
