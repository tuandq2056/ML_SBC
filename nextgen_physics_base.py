"""Next-Generation Analytical Physics Base Controllers for Smart Buildings.

Attribution & Scientific Provenance:
- Builds upon public analytical physics foundations by Daniel Wu (analytical zone-AHU model),
  jazivxt (Facilities V42 bounded RLS & error reserve), and penguin069 (EmptyDayConsistentPolicy
  through SmoothRefinedRecoveryPolicy Nov 13, public LB 0.00982).
- Strictly EXCLUDES pulse-charging billing exploits (StorageDispatch / HotStorage348 / HotStorage340)
  that targeted pre-patch non-energy-balanced tank accounting.
- Introduces two new genuine physical upgrades tailored for energy-conserving plants
  (Boiler energy_balance=True AND tankless ASHP compatibility):
  1. NextGenEnergyBalancedBasePolicy (Arm 4): True Zero-Burner Free Coasting (commands 310K when
     reheat == 0 so burner power drops to 0W instead of continuously burning Q_loss at `setpoint=observed`,
     paired with 30 K/h lead-time morning tank precharging and ASHP-safe active step-down).
  2. NextGenSymmetricPhysicsPolicy (Arm 5): Adds low-error Hermite Smoothstep pre-cooling for
     hot/tropical climates (Singapore / Phoenix) alongside heating startup shaping.
"""
from __future__ import annotations

import copy
import math
from collections import deque
import numpy as np

from physics_foundation import DeepFastRecoveryPolicy, EmptyDayConsistentPolicy, WarmStandbyPolicy, bounded_rls


class FineSupplySearchMixin:
    """0.5 K fine supply-air temperature grid + optional free-cooling recirculation grid."""

    RECIRCULATION_GRID: tuple[float, ...] = ()
    ORIGINAL_POINT_COUNT = 84

    def _operating_points(self, group, temperature, high, outside):
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        targets = np.arange(285.0, 305.01, 0.5)
        targets = np.concatenate((targets, [float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        if not self.RECIRCULATION_GRID or not (np.isfinite(inside) and np.isfinite(outside) and outside < inside - 0.5):
            return setpoint, recirc
        original_mixed = recirc * inside + (1.0 - recirc) * outside
        original_supply = np.minimum(original_mixed, setpoint)
        ratios = np.asarray(self.RECIRCULATION_GRID, dtype=float)
        mixed = ratios * inside + (1.0 - ratios) * outside
        feasible = (
            (ratios >= 0.0)
            & (ratios < self.MAX_RECIRCULATION)
            & (mixed >= float(np.min(original_supply)))
            & (mixed <= float(np.max(original_supply)))
            & (mixed <= 305.0)
        )
        ratios = ratios[feasible]
        if not ratios.size:
            return setpoint, recirc
        return (
            np.concatenate((setpoint, np.full(ratios.size, 305.0))),
            np.concatenate((recirc, ratios)),
        )

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        setpoint, recirc = self._operating_points(group, temperature, high, outside)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]

        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))

        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)

        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY

        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum(
            (lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :] + conductance * (lo[None, :] - sa),
            0.0,
        )
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0
        )
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)

        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        objective = fan + chiller + self.parameters['gas_cost_ratio'] * gas
        objective += self.parameters['comfort_cost'] * thermal_penalty

        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters['comfort_cost'] * np.sum(off_violation + 2.0 * off_violation ** 2)
        return {
            'objective': objective,
            'off_objective': float(off_objective),
            'setpoint': setpoint,
            'recirc': recirc,
            'mixed': mixed,
            'supply': supply,
            'pressure': pressure,
            'dampers': dampers,
            'conductance': conductance,
            'reheat': reheat,
            'predicted': predicted,
        }


class Tier1AirEconomizerVacancyPolicy(FineSupplySearchMixin, EmptyDayConsistentPolicy):
    """Arm 1: 91-point SAT/Economizer search + 0.08->0.04K error-gated margin + 30m vacancy & clock fix."""

    name = 'tier1_air_economizer_vacancy'
    DEFAULTS = dict(DeepFastRecoveryPolicy.DEFAULTS, comfort_margin=0.08)
    RECIRCULATION_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
    EMPTY_CONFIRMATION_HOURS = 0.5
    CLOCK_TOLERANCE_HOURS = 1e-6
    ERROR_THRESHOLD_K = 0.01
    FIXED_MARGIN_FRACTION = 0.5

    def reset(self):
        super().reset()
        self._cur_step_empty_relaxed = False

    def _eligible_margin_zones(self):
        err = self.model_error
        return np.isfinite(err) & (err >= 0.0) & (err <= self.ERROR_THRESHOLD_K)

    def _band(self, obs, temperature):
        prev_empty = self.empty_day_relaxed_steps
        self._cur_step_empty_relaxed = False
        low, high, mode = super()._band(obs, temperature)

        # 1. Floating-point atan2 clock boundary tolerance at EMPTY_CONFIRMATION_HOURS
        if mode and self.empty_day_relaxed_steps == prev_empty and self.occupancy_index is not None:
            occupants = float(obs[self.occupancy_index])
            if np.isfinite(occupants) and occupants == 0.0:
                raw_elapsed = self._hour(obs) - self.start_hour
                elapsed = 0.0 if abs(raw_elapsed) <= self.CLOCK_TOLERANCE_HOURS else raw_elapsed % 24.0
                duration = (self.end_hour - self.start_hour) % 24.0
                if abs(elapsed - self.EMPTY_CONFIRMATION_HOURS) <= self.CLOCK_TOLERANCE_HOURS and elapsed < duration:
                    self.empty_day_relaxed_steps += 1
                    self._cur_step_empty_relaxed = True
                    return (
                        np.full(self.n_zones, self.parameters['standby_minimum']),
                        np.full(self.n_zones, self.parameters['standby_maximum']),
                        mode,
                    )

        if self.empty_day_relaxed_steps != prev_empty:
            self._cur_step_empty_relaxed = True
            return low, high, mode

        # 2. Halve fixed comfort padding (0.08 -> 0.04 K) strictly on low-error zones
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else bool(mode)
        if not (mode or soon):
            return low, high, mode
        reduction = max(0.0, float(self.parameters['comfort_margin'])) * (1.0 - self.FIXED_MARGIN_FRACTION)
        eligible = self._eligible_margin_zones()
        if not reduction or not np.any(eligible):
            return low, high, mode

        recovery = max(1.0, float(self.parameters['recovery_steps']))
        t = temperature[eligible]
        old_low, old_high = low[eligible], high[eligible]
        target_low = np.where(old_low > t, t + recovery * (old_low - t), old_low) - reduction
        target_high = np.where(old_high < t, t + recovery * (old_high - t), old_high) + reduction
        low = low.copy()
        high = high.copy()
        low[eligible] = np.minimum(target_low, t + np.maximum((target_low - t) / recovery, 0.0))
        high[eligible] = np.maximum(target_high, t - np.maximum((t - target_high) / recovery, 0.0))
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        data = self._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        best = int(np.argmin(data['objective']))
        if data['off_objective'] <= data['objective'][best]:
            return {
                'run': 0, 'pressure': 0.0, 'setpoint': 305.0, 'recirc': 0.7,
                'damper': np.full(group.size, self.MIN_DAMPER), 'conductance': np.zeros(group.size),
                'supply': np.full(group.size, data['mixed'][best]), 'reheat': np.zeros(group.size),
            }
        return {
            'run': 1, 'pressure': float(data['pressure'][best]), 'setpoint': float(data['setpoint'][best]),
            'recirc': float(data['recirc'][best]), 'damper': data['dampers'][best],
            'conductance': data['conductance'][best], 'supply': np.full(group.size, data['supply'][best]),
            'reheat': data['reheat'][best],
        }


class Tier2HydraulicDemandWaterPolicy(Tier1AirEconomizerVacancyPolicy):
    """Arm 2: Tier 1 + Inverse-coil VAV water sizing (320K floor + coast) + 1.001x float32-safe pump reset."""

    name = 'tier2_hydraulic_demand_water'
    MIN_HEATING_TARGET_K = 320.0
    COIL_CAPACITY_HEADROOM = 0.95
    TARGET_HEADROOM_K = 2.0
    COAST_AFTER_EXPIRY = True
    PRESSURE_SAFETY_FACTOR = 1.001
    VALVE_KV_M3_PER_HOUR = 0.108
    FLOW_PRODUCT_TOLERANCE = 8.0 * np.finfo(np.float32).eps

    def reset(self):
        super().reset()
        self.held_water_target = None
        self.required_water_target = 310.0
        self.water_reserve_ever_qualified = False
        self.water_target_observed = 340.0
        self.last_valid_water_observation = None
        self.water_observation_valid = False
        self._step_selected_reheat_w = 0.0

    def _tank_observation(self, obs):
        fallback = self.last_valid_water_observation
        if fallback is None:
            fallback = self.held_water_target if self.held_water_target is not None else 340.0
        index = self.water_sensor
        if index is None or index >= obs.size:
            return float(fallback), False
        raw = float(obs[index])
        if np.isfinite(raw) and 150.0 < raw < 450.0:
            return raw, True
        norm = self.obs_norm.get('supply_water_temperature_sensor', {})
        mean = float(norm.get('sample_mean', 340.0))
        std = float(norm.get('sample_std', math.sqrt(norm.get('sample_variance', 1.0))))
        decoded = raw * std + mean
        if np.isfinite(decoded) and 150.0 < decoded < 450.0:
            return float(decoded), True
        return float(fallback), False

    def _required_target(self, group, temperature, free, low, max_flow, choice):
        if not choice['run']:
            return 310.0
        supply = choice['supply']
        heating_need = np.maximum(low[group] - temperature[group] - free[group], 0.0) * 1000.0 / self.theta[group, 5]
        desired_flow = heating_need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - low[group], 0.5))
        desired_conductance = np.maximum(
            choice['conductance'], self.AIR_CAPACITY * np.minimum(desired_flow, max_flow[group])
        )
        wanted_reheat = np.maximum(
            (low[group] - temperature[group] - free[group]) * 1000.0 / self.theta[group, 5]
            + desired_conductance * (low[group] - supply),
            0.0,
        )
        air_limit = desired_conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0)
        feasible_reheat = np.minimum(wanted_reheat, air_limit)
        active = feasible_reheat > 10.0
        if not np.any(active):
            return 310.0
        max_water_conductance = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * self.COIL_CAPACITY_HEADROOM
        targets = supply + feasible_reheat / max_water_conductance + self.TARGET_HEADROOM_K
        return float(np.clip(np.max(targets[active]), 310.0, 350.0))

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if choice['run']:
            self._step_selected_reheat_w += float(np.sum(choice['reheat']))
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, choice),
        )
        return choice

    def _water_target(self):
        qualified = self.step_count - self.last_heating_step < self.HOLD_STEPS
        observed = float(np.clip(self.water_target_observed, 150.0, 450.0))
        if qualified:
            self.water_reserve_ever_qualified = True
            current = float(self.required_water_target)
            if not np.isfinite(current):
                current = 350.0
            current = float(np.clip(current, 310.0, 350.0))
            value = min(350.0, max(self.MIN_HEATING_TARGET_K, observed, current))
            self.held_water_target = value
        else:
            self.held_water_target = None
            if self.COAST_AFTER_EXPIRY and self.water_reserve_ever_qualified:
                value = float(np.clip(observed, 310.0, 350.0))
            else:
                value = 310.0
        return float(value)

    def _encode_water_direct(self, kind, value, low, high):
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            low = float(spec.get('min_native_value', low))
            high = float(spec.get('max_native_value', high))
            out_low = float(spec.get('min_normalized_value', -1.0))
            out_high = float(spec.get('max_normalized_value', 1.0))
        else:
            out_low, out_high = -1.0, 1.0
        return np.clip(
            out_low + (np.asarray(value) - low) * (out_high - out_low) / max(high - low, 1e-12),
            out_low, out_high,
        )

    def _native_action(self, kind, value, low, high):
        if kind != 'supply_water_temperature_setpoint':
            return super()._native_action(kind, value, low, high)
        return self._encode_water_direct(kind, self._water_target(), low, high)

    def _normalization_limits(self, kind, native_low, native_high):
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            return (
                float(spec.get('min_native_value', native_low)),
                float(spec.get('max_native_value', native_high)),
                float(spec.get('min_normalized_value', -1.0)),
                float(spec.get('max_normalized_value', 1.0)),
            )
        return float(native_low), float(native_high), -1.0, 1.0

    @staticmethod
    def _decode_action(value, limits):
        native_low, native_high, out_low, out_high = limits
        return native_low + (np.asarray(value, dtype=float) - out_low) * (native_high - native_low) / (
            out_high - out_low
        )

    def _encode_action_upward(self, kind, desired, limits, default_low, default_high):
        encoded = np.asarray(self._native_action(kind, desired, default_low, default_high), dtype=np.float32)
        decoded = self._decode_action(encoded, limits)
        encoded = np.where(decoded < desired, np.nextafter(encoded, np.float32(np.inf)), encoded).astype(np.float32)
        return np.clip(encoded, -1.0, 1.0).astype(np.float32)

    def _optimize_pump_hydraulics(self, action):
        if len(self.pressure_indices) <= self.num_ahus or not action['discrete_action'][-1]:
            return action
        pressure_kind = 'differential_pressure_setpoint'
        valve_kind = 'reheat_valve_percentage_command'
        pressure_limits = self._normalization_limits(pressure_kind, 0.0, 20.0)
        valve_limits = self._normalization_limits(valve_kind, 0.0, 1.0)
        if (
            not np.isfinite(pressure_limits + valve_limits).all()
            or pressure_limits[1] <= pressure_limits[0]
            or pressure_limits[3] <= pressure_limits[2]
            or valve_limits[1] <= valve_limits[0]
            or valve_limits[3] <= valve_limits[2]
        ):
            return action

        continuous = action['continuous_action']
        pressure_index = self.pressure_indices[-1]
        old_pressure = float(self._decode_action(continuous[pressure_index], pressure_limits))
        old_valves = np.clip(self._decode_action(continuous[self.valve_indices], valve_limits), 0.0, 1.0)
        if not np.isfinite(old_pressure) or old_pressure <= 0.0 or not np.isfinite(old_valves).all():
            return action
        valve_cap = min(1.0, valve_limits[1])
        if valve_cap <= 0.0:
            return action

        flow_product = old_valves * math.sqrt(old_pressure)
        hydraulic_scale = 100000.0 * self.VALVE_KV_M3_PER_HOUR / 3600.0
        old_power = hydraulic_scale * old_pressure * float(np.sum(flow_product))
        minimum_pressure = (float(np.max(flow_product)) / valve_cap) ** 2
        target_pressure = min(old_pressure, max(0.0, pressure_limits[0], minimum_pressure * self.PRESSURE_SAFETY_FACTOR))
        if target_pressure <= 0.0 or target_pressure >= old_pressure:
            return action

        encoded_pressure = self._encode_action_upward(pressure_kind, target_pressure, pressure_limits, 0.0, 20.0)
        new_pressure = float(self._decode_action(encoded_pressure, pressure_limits))
        if not (0.0 < new_pressure < old_pressure and new_pressure <= 20.0):
            return action

        desired_valves = flow_product / math.sqrt(new_pressure)
        encoded_valves = self._encode_action_upward(valve_kind, desired_valves, valve_limits, 0.0, 1.0)
        new_valves = np.clip(self._decode_action(encoded_valves, valve_limits), 0.0, 1.0)
        new_product = new_valves * math.sqrt(new_pressure)
        difference = new_product - flow_product
        tolerance = self.FLOW_PRODUCT_TOLERANCE * np.maximum(1.0, flow_product)
        if (
            np.any(desired_valves > valve_cap)
            or np.any(new_valves > valve_cap + self.FLOW_PRODUCT_TOLERANCE)
            or np.any(np.abs(difference) > tolerance)
            or np.any(difference < -tolerance)
        ):
            return action

        new_power = hydraulic_scale * new_pressure * float(np.sum(new_product))
        if new_power >= old_power:
            return action

        continuous[pressure_index] = encoded_pressure
        continuous[self.valve_indices] = encoded_valves
        history = self.history[-1]
        delivered_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * new_product * np.maximum(self.water_target_observed - history['supply'], 0.0),
            history['conductance'] * np.maximum(self.MAX_DISCHARGE_K - history['supply'], 0.0),
        )
        history['reheat'] = delivered_reheat
        self.last_action = action
        return action

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self.water_target_observed, self.water_observation_valid = self._tank_observation(flat_obs)
        if self.water_observation_valid:
            self.last_valid_water_observation = self.water_target_observed
        self.required_water_target = 310.0
        self._step_selected_reheat_w = 0.0
        action = super().get_action(flat_obs)
        return self._optimize_pump_hydraulics(action)


def storage_temperature_step(
    temperature, previous_delta, previous_conductance, previous_supply, previous_reheat,
    conductance, supply, reheat, outside, mode, theta, residual,
):
    """Discrete 2nd-order 2R2C ARX thermal step capturing floor-slab / interior thermal mass lag."""
    temperature = np.asarray(temperature, dtype=float)
    theta = np.asarray(theta, dtype=float)
    previous_power = previous_conductance * (previous_supply - temperature) + previous_reheat
    feature = np.stack(
        (
            np.ones_like(temperature),
            np.clip((outside - temperature) / 20.0, -5.0, 5.0),
            np.clip(previous_delta, -8.0, 8.0),
            np.clip(previous_power / 1000.0, -100.0, 100.0),
            np.broadcast_to(np.asarray(mode, dtype=float), temperature.shape),
        ),
        axis=-1,
    )
    multiplier = 1.0 + theta[..., 1] / 20.0
    drift = np.clip((np.sum(theta[..., :5] * feature, axis=-1) + residual) / multiplier, -5.0, 5.0)
    gain = theta[..., 5] / (1000.0 * multiplier)
    return (temperature + drift + gain * (conductance * supply + reheat)) / (1.0 + gain * conductance)


def heating_target_increment(shortfall, reference_response, forecast_response, conductance):
    reference_gain = np.maximum(np.asarray(reference_response, dtype=float), 0.01) / 1000.0
    forecast_gain = np.maximum(np.asarray(forecast_response, dtype=float), 0.01) / 1000.0
    sensitivity = (forecast_gain / reference_gain) * (1.0 + reference_gain * conductance) / (
        1.0 + forecast_gain * conductance
    )
    return np.asarray(shortfall, dtype=float) / np.maximum(sensitivity, 0.1)


class _ReferenceCausalObserver(WarmStandbyPolicy):
    """Lightweight causal 1st-order RLS observer mirror for gating the 2nd-order ARX observer."""
    name = 'reference_causal_observer'


class Tier3RefinedARXRecoveryPolicy(Tier2HydraulicDemandWaterPolicy):
    """Arm 3: Clean Layer-20 Reference (0.00982 physics core, zero billing exploit).

    Adds:
    1. Gated 2nd-order 2R2C ARX observer strictly for 1-step sensor delay compensation.
    2. 2-pass morning sensitivity-scaled Forecast Heat Guard (first 2 service hours).
    3. HEATING_ONLY Hermite Smoothstep (3p^2 - 2p^3) morning preconditioning ramp.
    """

    name = 'tier3_arx2_smooth_ref'
    MAX_RESPONSE_RATIO = 4.0
    INITIAL_STORAGE_RETENTION = 0.7
    STORAGE_ERROR_RATIO = 0.9
    MIN_GATE_STEPS = 24
    GUARD_LIMIT_K = 0.25
    MIN_GUARD_DISAGREEMENT_K = 0.03
    MAX_GUARD_PRIOR_ERROR_K = 0.05
    GUARD_FIRST_SERVICE_HOURS = 2.0
    REFINEMENT_PASSES = 2
    ENABLE_STARTUP_SHAPE = True
    HEATING_ONLY_STARTUP = True

    def reset(self):
        super().reset()
        gain = self.theta[:, 5] * 1.1
        self.arx_theta = np.column_stack((
            self.theta[:, 0],
            self.theta[:, 1],
            np.full(self.n_zones, self.INITIAL_STORAGE_RETENTION),
            -self.INITIAL_STORAGE_RETENTION * gain,
            self.theta[:, 4],
            gain,
        ))
        self.arx_prior = gain.copy()
        diagonal = np.asarray([0.12, 0.2, 0.15, 0.3, 0.16, 0.8])
        self.arx_covariance = np.broadcast_to(np.diag(diagonal), (self.n_zones, 6, 6)).copy()
        self.arx_residual = np.zeros(self.n_zones)
        self.arx_previous_delta = np.zeros(self.n_zones)
        self.arx_observed = None
        self.arx_current_delta = np.zeros(self.n_zones)
        self.arx_observer_mode = True

        self.reference_observer = _ReferenceCausalObserver(self.metadata, self.action_spec, self.parameters)
        self.storage_gate = np.zeros(self.n_zones, dtype=bool)
        self.reference_prefit_error = np.full(self.n_zones, 0.08)
        self.storage_prefit_error = np.full(self.n_zones, 0.08)
        self.plan_mode = False
        self.plan_soon = False
        self.plan_hour = self.start_hour
        self.theta[:, 5] = gain / (1.0 + self.arx_theta[:, 1] / 20.0)

    def _arx_features(self, temperature, outside, mode, delta, previous_power):
        return np.column_stack((
            np.ones(self.n_zones),
            np.clip((outside - temperature) / 20.0, -5.0, 5.0),
            np.clip(delta, -8.0, 8.0),
            np.clip(previous_power / 1000.0, -100.0, 100.0),
            np.full(self.n_zones, float(mode)),
        ))

    def _arx_free_drift(self, temperature, outside, mode):
        if self.arx_observed is None:
            return self.reference_observer._free_drift(temperature, outside, mode)
        if self.arx_observer_mode:
            delta = self.arx_current_delta
            previous = list(self.history)[-2] if len(self.history) >= 2 else None
        else:
            delta = temperature - self.arx_observed
            previous = self.history[-1] if self.history else None
        power = (
            previous['conductance'] * (previous['supply'] - temperature) + previous['reheat']
            if previous is not None
            else np.zeros(self.n_zones)
        )
        features = self._arx_features(temperature, outside, mode, delta, power)
        multiplier = 1.0 + self.arx_theta[:, 1] / 20.0
        return np.clip((np.einsum('ij,ij->i', self.arx_theta[:, :5], features) + self.arx_residual) / multiplier, -5.0, 5.0)

    def _free_drift(self, temperature, outside, mode):
        self.reference_observer.slow_temperature = self.slow_temperature
        baseline = self.reference_observer._free_drift(temperature, outside, mode)
        if not self.arx_observer_mode or not np.any(self.storage_gate):
            return baseline
        storage = self._arx_free_drift(temperature, outside, mode)
        return np.where(self.storage_gate, storage, baseline)

    def _learn(self, observed):
        reference = self.reference_observer
        reference.previous_observed = None if self.previous_observed is None else self.previous_observed.copy()
        reference.history = deque((copy.deepcopy(entry) for entry in self.history), maxlen=3)
        reference.slow_temperature = self.slow_temperature.copy()
        reference._learn(observed)
        self.reference_prefit_error = reference.model_error.copy()

        self.model_error = self.storage_prefit_error.copy()
        self.arx_observer_mode = True
        old = self.previous_observed
        current_delta = np.zeros(self.n_zones) if old is None else observed - old
        if old is not None and len(self.history) > 1:
            applied = list(self.history)[-2]
            previous = list(self.history)[-3] if len(self.history) > 2 else None
            previous_power = (
                previous['conductance'] * (previous['supply'] - old) + previous['reheat']
                if previous is not None
                else np.zeros(self.n_zones)
            )
            before = self._arx_features(old, applied['outside'], applied['mode'], self.arx_previous_delta, previous_power)
            raw = self.arx_theta
            multiplier = 1.0 + raw[:, 1] / 20.0
            gain = raw[:, 5] / 1000.0
            drift = np.einsum('ij,ij->i', raw[:, :5], before) + self.arx_residual
            prediction = (
                multiplier * old + drift + gain * (applied['conductance'] * applied['supply'] + applied['reheat'])
            ) / (multiplier + gain * applied['conductance'])
            error = np.where(np.isfinite(observed - prediction), np.minimum(np.abs(observed - prediction), 2.0), 2.0)
            self.model_error = 0.94 * self.model_error + 0.06 * error

            endpoint = self._arx_features(
                observed, applied['outside'], applied['mode'], self.arx_previous_delta, previous_power
            )
            power = (applied['conductance'] * (applied['supply'] - observed) + applied['reheat']) / 1000.0
            x = np.column_stack((endpoint, power))
            valid = np.isfinite(x).all(axis=1) & np.isfinite(current_delta) & (np.abs(current_delta) <= 8.0)
            if np.any(valid):
                covariance = self.arx_covariance[valid]
                magnitude = np.max(np.sum(np.abs(covariance), axis=2), axis=1)
                covariance *= np.minimum(1.0, 10.0 / np.maximum(magnitude, 1e-12))[:, None, None]
                px = np.einsum('nij,nj->ni', covariance, x[valid])
                forgetting = float(self.parameters['forgetting_factor'])
                den = forgetting + np.einsum('ni,ni->n', x[valid], px)
                kg = px / np.maximum(den[:, None], 1e-9)
                innovation = np.clip(
                    current_delta[valid] - self.arx_residual[valid] - np.einsum('ij,ij->i', raw[valid], x[valid]),
                    -2.0, 2.0,
                )
                proposed = raw[valid] + kg * innovation[:, None]
                lower = np.zeros_like(proposed)
                upper = np.ones_like(proposed) * np.asarray([2.0, 10.0, 0.99, 0.0, 2.0, 1.0])
                lower[:, 0] = -2.0
                lower[:, 3] = -4.0
                lower[:, 5] = 0.25 * self.arx_prior[valid]
                upper[:, 5] = self.MAX_RESPONSE_RATIO * self.arx_prior[valid]
                proposed = np.clip(proposed, lower, upper)
                proposed[:, 3] = np.maximum(proposed[:, 3], -0.99 * proposed[:, 5])
                self.arx_theta[valid] = proposed
                updated = (covariance - np.einsum('ni,nj->nij', kg, px)) / forgetting
                self.arx_covariance[valid] = 0.5 * (updated + updated.transpose(0, 2, 1))

            remaining = np.clip(current_delta - np.einsum('ij,ij->i', self.arx_theta, x), -5.0, 5.0)
            remaining = np.where(np.isfinite(remaining), remaining, self.arx_residual)
            rate = float(self.parameters['disturbance_rate'])
            self.arx_residual = np.clip((1.0 - rate) * self.arx_residual + rate * remaining, -5.0, 5.0)

        self.arx_observed = observed.copy()
        self.arx_previous_delta = current_delta.copy()
        self.arx_current_delta = current_delta.copy()
        self.storage_prefit_error = self.model_error.copy()

        raw_response = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
        reference_response = reference.theta[:, 5]
        useful = self.step_count >= self.MIN_GATE_STEPS
        valid_gate = (
            np.isfinite(raw_response)
            & (raw_response > 0.01)
            & np.isfinite(self.storage_prefit_error)
            & np.isfinite(self.reference_prefit_error)
            & (self.reference_prefit_error > 0.002)
        )
        self.storage_gate = (
            valid_gate
            & useful
            & (self.storage_prefit_error < self.STORAGE_ERROR_RATIO * self.reference_prefit_error)
        )
        ratio = raw_response / np.maximum(reference_response, 0.01)
        self.storage_gate &= (ratio >= 0.35) & (ratio <= 2.5)

        self.theta = reference.theta.copy()
        self.theta[self.storage_gate, 5] = raw_response[self.storage_gate]
        self.residual = reference.residual.copy()
        self.model_error = np.where(self.storage_gate, self.storage_prefit_error, self.reference_prefit_error)

    def _band(self, obs, temperature):
        # Delay compensation just finished; restore reference gain/error before band & AHU inverse solver
        self.arx_observer_mode = False
        self.theta = self.reference_observer.theta.copy()
        self.residual = self.reference_observer.residual.copy()
        self.model_error = self.reference_prefit_error.copy()

        low, high, mode = super()._band(obs, temperature)
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else bool(mode)
        self.plan_mode = bool(mode)
        self.plan_soon = soon
        self.plan_hour = self._hour(obs)

        if not self.ENABLE_STARTUP_SHAPE or mode or not soon:
            return low, high, mode
        horizon = float(self.parameters['precondition_hours'])
        remaining = (self.start_hour - self.plan_hour) % 24.0
        if not np.isfinite(remaining) or horizon <= 0.0 or not (1e-6 < remaining <= horizon + 1e-6):
            return low, high, mode

        progress = float(np.clip(1.0 - remaining / horizon, 0.0, 1.0))
        shaped = 3.0 * progress ** 2 - 2.0 * progress ** 3
        margin = float(self.parameters['comfort_margin'])
        target = self.eco_band[0] + shaped * (self.comfort_band[0] - self.eco_band[0]) + margin
        original = self.eco_band[0] + progress * (self.comfort_band[0] - self.eco_band[0]) + margin
        shift = target - original

        recovery = max(1.0, float(self.parameters['recovery_steps']))
        absolute = np.where(low > temperature, temperature + recovery * (low - temperature), low)
        desired = absolute + shift
        changed = np.isfinite(temperature) & np.isfinite(self.model_error) & (self.model_error < 0.08)
        if self.HEATING_ONLY_STARTUP:
            changed &= (temperature < self.comfort_band[0]) & (self.slow_temperature < self.comfort_band[0])
        if not changed.any():
            return low, high, mode

        requested = np.minimum(desired, temperature + np.maximum((desired - temperature) / recovery, 0.0))
        result = low.copy()
        result[changed] = np.minimum(high[changed] - 0.05, requested[changed])
        return result, high, mode

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        data = self._candidate_objectives(group, temperature, drift, low, high, max_flow, outside, water)
        best = int(np.argmin(data['objective']))
        if data['off_objective'] <= data['objective'][best]:
            return {
                'run': 0, 'pressure': 0.0, 'setpoint': 305.0, 'recirc': 0.7,
                'damper': np.full(group.size, self.MIN_DAMPER), 'conductance': np.zeros(group.size),
                'supply': np.full(group.size, data['mixed'][best]), 'reheat': np.zeros(group.size),
            }
        return {
            'run': 1, 'pressure': float(data['pressure'][best]), 'setpoint': float(data['setpoint'][best]),
            'recirc': float(data['recirc'][best]), 'damper': data['dampers'][best].copy(),
            'conductance': data['conductance'][best].copy(), 'supply': np.full(group.size, data['supply'][best]),
            'reheat': data['reheat'][best].copy(),
        }

    def _storage_choice_prediction(self, group, temperature, choice, outside):
        previous = self.history[-1]
        return storage_temperature_step(
            temperature[group],
            temperature[group] - self.arx_observed[group],
            previous['conductance'][group],
            previous['supply'][group],
            previous['reheat'][group],
            choice['conductance'],
            choice['supply'],
            choice['reheat'],
            outside,
            self.plan_mode,
            self.arx_theta[group],
            self.arx_residual[group],
        )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (
            not normal['run']
            or not self.plan_mode
            or not self.history
            or self.arx_observed is None
            or (self.plan_hour - self.start_hour) % 24.0 >= self.GUARD_FIRST_SERVICE_HOURS
            or not np.any(self.history[-1]['reheat'][group] > 50.0)
        ):
            return normal

        qualified = (
            self.storage_gate[group]
            & np.isfinite(self.storage_prefit_error[group])
            & (self.storage_prefit_error[group] < self.MAX_GUARD_PRIOR_ERROR_K)
            & (self.history[-1]['reheat'][group] > 50.0)
        )
        prediction = self._storage_choice_prediction(group, temperature, normal, outside)
        shortfall = np.maximum(low[group] - prediction, 0.0)
        eligible = qualified & np.isfinite(prediction) & (shortfall > self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return normal

        original_loss = float(np.sum(shortfall[eligible]))
        best, best_loss = normal, original_loss
        cumulative = np.zeros(group.size)
        best_lift = cumulative.copy()
        for _ in range(self.REFINEMENT_PASSES):
            predicted = self._storage_choice_prediction(group, temperature, best, outside)
            gap = np.maximum(low[group] - predicted, 0.0)
            storage_response = self.arx_theta[group, 5] / (1.0 + self.arx_theta[group, 1] / 20.0)
            increment = heating_target_increment(gap, self.theta[group, 5], storage_response, best['conductance'])
            cumulative = np.where(
                eligible, np.minimum(cumulative + np.clip(increment, 0.0, self.GUARD_LIMIT_K), self.GUARD_LIMIT_K), 0.0
            )
            requested = low.copy()
            requested[group] = np.minimum(high[group] - 0.05, low[group] + cumulative)
            candidate = self._plain_choice(group, temperature, free, requested, high, max_flow, outside, water)
            if not candidate['run']:
                break
            revised = self._storage_choice_prediction(group, temperature, candidate, outside)
            loss = float(np.sum(np.maximum(low[group][eligible] - revised[eligible], 0.0)))
            if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                break
            best, best_loss, best_lift = candidate, loss, cumulative.copy()

        if best is normal:
            return normal

        # Update selected reheat delta and required water target for the refined choice
        self._step_selected_reheat_w += float(np.sum(best['reheat'])) - float(np.sum(normal['reheat']))
        required_low = low.copy()
        required_low[group] += best_lift
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, required_low, max_flow, best),
        )
        return best


class NextGenEnergyBalancedBasePolicy(Tier3RefinedARXRecoveryPolicy):
    """Arm 4 (Original Upgrade A): True Zero-Burner Tank Free-Coast + Boiler Lead-Time Precharge.

    Fixes the hidden standing-loss gas waste of ObservedWaterCoastPolicy under `Boiler(energy_balance=True)`:
    - In `boiler.py`, commanding `setpoint = observed` when `reheat == 0` forces `needed = Q_loss > 0`,
      firing the gas burner continuously 24/7 just to fight ambient tank cooling!
    - Instead, when `reheat <= 10 W` and no cold-morning precharge is needed, this policy commands
      `310.0 K` (`Q_burner = 0 W`), allowing the 1.5 m^3 insulated tank to genuinely free-coast
      (~0.2 K/hour natural drop) with zero fuel burn.
    - During `comfort_mode_soon` (`05:00-06:00 AM`, 60 min lead time at 30 K/h heating rate) on cold mornings,
      it analytically precharges the tank to `[322 K, 345 K]` so morning warmup never starves.
    - During active reheat (`reheat > 10 W`), it commands `max(320 K, required_water_target, observed - 2.0 K)`
      so tankless ASHPs also receive full instantaneous coil temperature without step mismatch.
    """

    name = 'nextgen_eb_free_coast'
    ACTIVE_STEPDOWN_LIMIT_K = 2.0
    EXTREME_FREEZE_OAT_C = -8.0
    EXTREME_FREEZE_FLOOR_K = 320.0

    def reset(self):
        super().reset()
        self._cur_oat_c = 15.0
        self._cur_min_zone_k = 294.0

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        outside_ahu = np.array([
            self._temperature(flat_obs, index, 'outside_air_temperature_sensor', 290.0)
            for index in self.outside_obs
        ])
        self._cur_oat_c = float(np.mean(outside_ahu)) - 273.15 if outside_ahu.size else 15.0
        z_temps = self._zone_temperatures(flat_obs)
        self._cur_min_zone_k = float(np.min(z_temps)) if z_temps.size else 294.0
        return super().get_action(flat_obs)

    def _water_target(self):
        observed = float(np.clip(self.water_target_observed, 310.0, 350.0))
        req = float(np.clip(self.required_water_target if np.isfinite(self.required_water_target) else 350.0, 310.0, 350.0))
        active_heating = (
            (self._step_selected_reheat_w > 10.0)
            or (req > 310.05)
            or (self.last_heating_step == self.step_count)
        )

        if active_heating:
            self.water_reserve_ever_qualified = True
            # Rate-limit downward step relative to observed during active flow (100% safe on both Tank & ASHP)
            target = min(350.0, max(self.MIN_HEATING_TARGET_K, req, observed - self.ACTIVE_STEPDOWN_LIMIT_K))
            self.held_water_target = target
            return float(target)

        # Idle coil (`reheat <= 10 W`): check if morning lead-time precharge is needed before 06:00 AM
        if (
            self.plan_soon
            and not self.plan_mode
            and self._cur_oat_c < 13.0
            and self._cur_min_zone_k < self.comfort_band[0] + 0.4
        ):
            precharge_k = float(np.clip(324.0 + (12.0 - self._cur_oat_c) * 1.15, 322.0, 345.0))
            self.held_water_target = precharge_k
            return precharge_k

        # Sub-zero deep-freeze safety floor (320K -> 345K takes 50 min < 60 min morning window)
        qualified = self.step_count - self.last_heating_step < self.HOLD_STEPS
        if qualified and self._cur_oat_c <= self.EXTREME_FREEZE_OAT_C:
            self.held_water_target = self.EXTREME_FREEZE_FLOOR_K
            return float(self.EXTREME_FREEZE_FLOOR_K)

        # Otherwise: command 310.0 K so Boiler burner turns 100% OFF (true zero-fuel free coast!)
        self.held_water_target = None
        return 310.0


class NextGenSymmetricPhysicsPolicy(NextGenEnergyBalancedBasePolicy):
    """Arm 5 (Original Upgrade B): Arm 4 + Symmetric Smoothstep Pre-Cooling for Tropical/Hot Climates."""

    name = 'nextgen_eb_sym_precool'

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        if mode or not self.plan_soon:
            return low, high, mode

        horizon = float(self.parameters['precondition_hours'])
        remaining = (self.start_hour - self.plan_hour) % 24.0
        if not np.isfinite(remaining) or horizon <= 0.0 or not (1e-6 < remaining <= horizon + 1e-6):
            return low, high, mode

        # Smoothstep shaping on upper cooling boundary when zones are warm above comfort ceiling
        hot_zones = (
            np.isfinite(temperature)
            & np.isfinite(self.model_error)
            & (self.model_error < 0.08)
            & (temperature > self.comfort_band[1])
            & (self.slow_temperature > self.comfort_band[1] - 0.2)
        )
        if not hot_zones.any():
            return low, high, mode

        progress = float(np.clip(1.0 - remaining / horizon, 0.0, 1.0))
        shaped = 3.0 * progress ** 2 - 2.0 * progress ** 3
        margin = float(self.parameters['comfort_margin'])
        target_hi = self.eco_band[1] + shaped * (self.comfort_band[1] - self.eco_band[1]) - margin
        orig_hi = self.eco_band[1] + progress * (self.comfort_band[1] - self.eco_band[1]) - margin
        shift_hi = target_hi - orig_hi  # > 0 in first half of hour (gentler chiller start), < 0 near 06:00

        recovery = max(1.0, float(self.parameters['recovery_steps']))
        abs_hi = np.where(high < temperature, temperature - recovery * (temperature - high), high)
        desired_hi = abs_hi + shift_hi
        requested_hi = np.maximum(desired_hi, temperature - np.maximum((temperature - desired_hi) / recovery, 0.0))

        res_high = high.copy()
        res_high[hot_zones] = np.maximum(low[hot_zones] + 0.05, requested_hi[hot_zones])
        return low, res_high, mode


class _SolarOccCausalObserver(_ReferenceCausalObserver):
    """Gated 8-feature causal RLS observer adding diurnal solar (hod_sin/cos) & occupancy gain.

    Maintains the uncontaminated 5-feature RLS in parallel and activates the 8-feature
    solar/occupancy drift strictly per-zone when causal pre-fit error improves by >= 3%.
    """

    name = 'solar_occ_causal_observer'
    EXO_GATE_STEPS = 24
    EXO_ERROR_RATIO = 0.97

    def reset(self):
        super().reset()
        self._obs_steps = 0
        self._theta9 = np.zeros((self.n_zones, 9), dtype=float)
        self._theta9[:, :5] = self.theta[:, :5]
        # [5]=hod_sin, [6]=hod_cos, [7]=occ_norm start at 0.0 (exact Zero-Init Identity)
        self._theta9[:, 8] = self.theta[:, 5]
        prior9 = np.array([0.12, 0.20, 0.15, 0.15, 0.16, 0.04, 0.04, 0.06, 0.80], dtype=float)
        self._cov9 = np.repeat(np.diag(prior9)[None, :, :], self.n_zones, axis=0)
        self._res9 = np.zeros(self.n_zones, dtype=float)
        self._err9 = np.full(self.n_zones, 0.08, dtype=float)
        self._exo_gate = np.zeros(self.n_zones, dtype=bool)
        self._cur_exo = (0.0, 1.0, 0.0)
        self._prev_exo = (0.0, 1.0, 0.0)

    def _features8(self, temperature, outside, mode, slow, exo):
        base5 = self._features(temperature, outside, mode, slow)
        hs, hc, occ_n = exo
        return np.column_stack((
            base5,
            np.full(self.n_zones, hs, dtype=float),
            np.full(self.n_zones, hc, dtype=float),
            np.full(self.n_zones, occ_n, dtype=float),
        ))

    def _free_drift(self, temperature, outside, mode):
        base_drift = super()._free_drift(temperature, outside, mode)
        if not np.any(self._exo_gate):
            return base_drift
        feats8 = self._features8(temperature, outside, mode, self.slow_temperature, self._cur_exo)
        exo_drift = np.clip(np.einsum('ij,ij->i', self._theta9[:, :8], feats8) + self._res9, -5.0, 5.0)
        return np.where(self._exo_gate, exo_drift, base_drift)

    def _learn(self, observed):
        delay = int(self.parameters['observation_delay'])
        old = self.previous_observed
        has_valid_hist = (old is not None) and (len(self.history) > delay)
        applied = list(self.history)[-(delay + 1)] if has_valid_hist else None

        # 1. Run standard 5-feature reference RLS first (updates self.theta, self.residual, self.model_error)
        super()._learn(observed)
        err5 = self.model_error.copy()

        if not has_valid_hist:
            return

        self._obs_steps += 1
        feats8 = self._features8(old, applied['outside'], applied['mode'], applied['slow'], self._prev_exo)
        drift9 = np.einsum('ij,ij->i', self._theta9[:, :8], feats8) + self._res9
        gain9 = self._theta9[:, 8] / 1000.0
        pred9 = (old + drift9 + gain9 * (applied['conductance'] * applied['supply'] + applied['reheat'])) / (
            1.0 + gain9 * applied['conductance']
        )
        step_err9 = np.where(np.isfinite(observed - pred9), np.minimum(np.abs(observed - pred9), 2.0), 2.0)
        prev_err9 = self._err9.copy()

        power = (applied['conductance'] * (applied['supply'] - observed) + applied['reheat']) / 1000.0
        x9 = np.column_stack((feats8, power))
        delta = observed - old
        valid = np.isfinite(x9).all(axis=1) & np.isfinite(delta) & (np.abs(delta) <= 3.0)

        lower = np.broadcast_to(
            np.array([-2.0, 0.0, 0.0, 0.0, 0.0, -0.35, -0.35, 0.0, 0.0], dtype=float),
            self._theta9.shape,
        ).copy()
        upper = np.broadcast_to(
            np.array([2.0, 5.0, 2.0, 2.0, 2.0, 0.35, 0.35, 0.80, 1.0], dtype=float),
            self._theta9.shape,
        ).copy()
        lower[:, 8] = 0.5 * self._thermal_prior
        upper[:, 8] = 1.5 * self._thermal_prior

        if np.any(valid):
            fit9, cov9 = bounded_rls(
                self._theta9[valid],
                self._cov9[valid],
                x9[valid],
                delta[valid] - self._res9[valid],
                lower[valid],
                upper[valid],
                float(self.parameters['forgetting_factor']),
            )
            self._theta9[valid], self._cov9[valid] = fit9, cov9

        rem9 = np.clip(delta - np.einsum('ni,ni->n', self._theta9, x9), -5.0, 5.0)
        rate = float(self.parameters['disturbance_rate'])
        self._res9 = np.clip((1.0 - rate) * self._res9 + rate * rem9, -5.0, 5.0)
        self._err9 = 0.94 * prev_err9 + 0.06 * step_err9

        self._exo_gate = (
            (self._obs_steps >= self.EXO_GATE_STEPS)
            & np.isfinite(self._err9)
            & np.isfinite(err5)
            & (err5 > 0.002)
            & (self._err9 < self.EXO_ERROR_RATIO * err5)
        )
        # Expose gated improvement cleanly on 6-col interface for parent ARX comparison
        self.theta[self._exo_gate, 5] = self._theta9[self._exo_gate, 8]
        self.model_error = np.where(self._exo_gate, self._err9, err5)


class NextGenCarbonGasPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 6a: True Carbon+Cost gas_cost_ratio (0.49) + Warm-Weather Boiler Wakeup Deterrent.

    - Aligns internal AHU optimization with the true competition reward derivative:
      1 W of natural gas emits 1.91x the CO2 of 1 W of electricity, yielding a combined
      marginal reward ratio of ~0.49 instead of the legacy USD-only 0.30 estimate.
    - Adds an explicit if-else wakeup guard in warm weather (OAT > 15C) when the boiler
      is currently OFF/coasting (`held_water_target is None`), discouraging tiny simultaneous
      chiller-cooling + reheat (< 1500 W) when slightly warmer supply air avoids firing the tank.
    """

    name = 'arm6a_carbon_gas'
    DEFAULTS = dict(NextGenSymmetricPhysicsPolicy.DEFAULTS, gas_cost_ratio=0.49)
    WARM_WAKEUP_OAT_K = 288.15  # 15.0 C
    WARM_WAKEUP_MAX_REHEAT_W = 1500.0
    WARM_WAKEUP_PENALTY_W = 140.0

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        data = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if outside > self.WARM_WAKEUP_OAT_K and self.held_water_target is None:
            reheat_sum = data['reheat'].sum(axis=1)
            chilling = data['supply'] < (data['mixed'] - 0.1)
            sim_reheat = chilling & (reheat_sum > 10.0) & (reheat_sum < self.WARM_WAKEUP_MAX_REHEAT_W)
            if np.any(sim_reheat):
                data['objective'] = data['objective'] + np.where(sim_reheat, self.WARM_WAKEUP_PENALTY_W, 0.0)
        return data


class NextGenTropicalCeilingPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 6b: Midday Solar/Tropical Cooling Ceiling Cushion Guard.

    Prevents the 0.04 K ultra-thin upper cooling margin from causing 1-step solar/occupancy
    overshoot comfort penalties in hot climates (Singapore, Atlanta summer, Phoenix) during
    peak daytime hours (08:30-17:00 when OAT > 21C).
    """

    name = 'arm6b_tropical_ceiling'
    SOLAR_GUARD_OAT_C = 21.0
    SOLAR_GUARD_START_H = 8.5
    SOLAR_GUARD_END_H = 17.0
    SOLAR_CEILING_RESTORE_K = 0.04

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        if not mode or self._cur_oat_c <= self.SOLAR_GUARD_OAT_C:
            return low, high, mode
        if not (self.SOLAR_GUARD_START_H <= self.plan_hour <= self.SOLAR_GUARD_END_H):
            return low, high, mode

        # Restore 0.04K upper ceiling cushion on low-error zones pressed near the cooling ceiling
        eligible = self._eligible_margin_zones() & (temperature > (high - 0.45))
        if not np.any(eligible):
            return low, high, mode

        recovery = max(1.0, float(self.parameters['recovery_steps']))
        t = temperature[eligible]
        old_hi = high[eligible]
        raw_hi = np.where(old_hi < t, t - recovery * (t - old_hi), old_hi) - self.SOLAR_CEILING_RESTORE_K
        guarded_hi = np.maximum(raw_hi, t - np.maximum((t - raw_hi) / recovery, 0.0))

        res_high = high.copy()
        res_high[eligible] = np.maximum(low[eligible] + 0.08, guarded_hi)
        return low, res_high, mode


class NextGenSolarOccupancyPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 6c: Pure-NumPy Online Gated Solar (hod_sin/cos) + Occupancy RLS Observer (Zero .pt)."""

    name = 'arm6c_solar_occ_rls'

    def reset(self):
        super().reset()
        self.reference_observer = _SolarOccCausalObserver(self.metadata, self.action_spec, self.parameters)

    def _extract_exo(self, obs_arr):
        hour = self._hour(obs_arr)
        s_idx = self.field_index.get('hod_sin_000')
        c_idx = self.field_index.get('hod_cos_000')
        hs = (
            float(obs_arr[s_idx])
            if (s_idx is not None and np.isfinite(obs_arr[s_idx]))
            else math.sin(hour * math.pi / 12.0)
        )
        hc = (
            float(obs_arr[c_idx])
            if (c_idx is not None and np.isfinite(obs_arr[c_idx]))
            else math.cos(hour * math.pi / 12.0)
        )
        occ_raw = (
            float(obs_arr[self.occupancy_index])
            if (self.occupancy_index is not None and np.isfinite(obs_arr[self.occupancy_index]))
            else 0.0
        )
        occ_n = math.log1p(max(occ_raw, 0.0)) / 5.0
        return (hs, hc, occ_n)

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self.reference_observer._cur_exo = self._extract_exo(flat_obs)
        act = super().get_action(flat_obs)
        self.reference_observer._prev_exo = self.reference_observer._cur_exo
        return act


class NextGenArm6FullPolicy(
    NextGenCarbonGasPolicy,
    NextGenTropicalCeilingPolicy,
    NextGenSolarOccupancyPolicy,
):
    """Arm 6 Full (Pure Analytical + If-Else Winner Candidate, Zero .pt Dependencies).

    Combines all three physically grounded fixes over Arm 5:
    1. True Carbon+Cost gas_cost_ratio (0.49) + Warm-Weather Boiler Wakeup Guard (Arm 6a).
    2. Midday Solar/Tropical Cooling Ceiling Cushion Guard (Arm 6b).
    3. Gated Online Solar + Occupancy 8-Feature RLS Observer (Arm 6c).
    """

    name = 'arm6_full_if_else'


class NextGenCalibratedCostPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 7a: Simulator-Calibrated Comfort Cost (1/n_zones) + Hourly Carbon+TOU Gas Ratio.

    In `setpoint_energy_carbon_regret.py`, 1 K violation on 1 zone costs `0.12 / n_zones` reward,
    while 1 W electricity costs ~0.55e-6 reward -> exact 1-step break-even is ~220,000 / n_zones W/K
    (~5,500 W/K for a 40-zone building, vs Arm 5's hardcoded 65,000 W/K).
    Scaling comfort_cost by `SHADOW_MULT * 220,000 / n_zones` stops AHU fans/chillers from
    wasting 1,500+ W just to chase tiny 0.02-0.04 K excursions, while exact hourly gas/elec
    marginal penalty ratio (0.48-0.55) aligns reheat vs air-side tradeoffs.
    """

    name = 'arm7a_cost_med'
    SHADOW_MULT = 3.5
    MIN_COMFORT_COST = 12000.0
    MAX_COMFORT_COST = 45000.0

    def reset(self):
        super().reset()
        exact_1step = 220000.0 / max(float(self.n_zones), 1.0)
        self._calibrated_comfort_cost = float(
            np.clip(self.SHADOW_MULT * exact_1step, self.MIN_COMFORT_COST, self.MAX_COMFORT_COST)
        )

    def _hourly_gas_ratio(self):
        h = float(getattr(self, 'plan_hour', 12.0)) % 24.0
        if 12.0 <= h < 19.0:
            return 0.48
        if 6.0 <= h < 12.0:
            return 0.50
        return 0.55

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        orig_cc = self.parameters['comfort_cost']
        orig_gr = self.parameters['gas_cost_ratio']
        self.parameters['comfort_cost'] = self._calibrated_comfort_cost
        self.parameters['gas_cost_ratio'] = self._hourly_gas_ratio()
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.parameters['comfort_cost'] = orig_cc
            self.parameters['gas_cost_ratio'] = orig_gr


class NextGenCalibratedCostLowPolicy(NextGenCalibratedCostPolicy):
    """Arm 7a2: Stronger simulator-calibrated comfort cost (SHADOW_MULT = 2.0, ~11k W/K for 40 zones)."""

    name = 'arm7a2_cost_low'
    SHADOW_MULT = 2.0
    MIN_COMFORT_COST = 8000.0
    MAX_COMFORT_COST = 35000.0


class NextGenBoilerFreeDischargePolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 7b: Unthrottled Tank Free-Discharge + End-of-Day Boiler Coasting.

    Under `Boiler(energy_balance=True)`:
    1. Removes the `observed - 2.0 K` downward floor during active heating so an over-hot tank
       (e.g. 345 K when coil only needs 322 K) discharges freely without firing the burner to
       fight standing loss (still safe for tankless ASHP since `req` includes 2 K headroom).
    2. In the final 45 minutes before evening shutdown (`18:15-19:00`), if the tank already has
       >= `req + 1.5 K` stored heat, commands 310 K so the burner stays OFF and stored tank
       heat finishes the workday instead of dissipating overnight.
    """

    name = 'arm7b_boiler_discharge'
    EOD_COAST_HOURS = 0.75
    EOD_TANK_BUFFER_K = 1.5

    def _water_target(self):
        observed = float(np.clip(self.water_target_observed, 310.0, 350.0))
        req = float(np.clip(self.required_water_target if np.isfinite(self.required_water_target) else 350.0, 310.0, 350.0))
        active_heating = (
            (self._step_selected_reheat_w > 10.0)
            or (req > 310.05)
            or (self.last_heating_step == self.step_count)
        )
        if active_heating:
            self.water_reserve_ever_qualified = True
            rem_to_end = (self.end_hour - self.plan_hour) % 24.0
            if (
                self.plan_mode
                and 0.0 < rem_to_end <= self.EOD_COAST_HOURS
                and observed >= max(self.MIN_HEATING_TARGET_K, req) + self.EOD_TANK_BUFFER_K
            ):
                self.held_water_target = None
                return 310.0
            target = min(350.0, max(self.MIN_HEATING_TARGET_K, req))
            self.held_water_target = target
            return float(target)
        return super()._water_target()


class NextGenTOUPrecoolPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 7c: Time-of-Use & Carbon-Intensity Pre-Cooling into the 3 K Comfort Deadband.

    In `electricity_energy_cost.py`, weekday electricity jumps from 18c -> 20c (+11%) and grid
    carbon peaks at 103-105 kg/MWh at 12:00-18:59. On hot days (OAT > 24C), gently pre-cooling
    up to 0.8 K below the upper ceiling during 09:30-12:00 stores coolth in the 4-hour floor slab
    (`interior_mass`) to shave peak afternoon chiller load.
    """

    name = 'arm7c_tou_precool'
    TOU_OAT_MIN_C = 24.0
    TOU_START_H = 9.5
    TOU_PEAK_H = 12.0
    TOU_MAX_SHIFT_K = 0.8

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        if not mode or self._cur_oat_c <= self.TOU_OAT_MIN_C:
            return low, high, mode
        if not (self.TOU_START_H <= self.plan_hour < self.TOU_PEAK_H):
            return low, high, mode

        ramp = (self.plan_hour - self.TOU_START_H) / max(self.TOU_PEAK_H - self.TOU_START_H, 1e-6)
        shift_k = self.TOU_MAX_SHIFT_K * float(np.clip(ramp, 0.0, 1.0))
        if shift_k <= 1e-4:
            return low, high, mode

        res_high = np.maximum(low + 0.5, high - shift_k)
        return low, res_high, mode


class NextGenFastVacancyPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 7d: Faster 15-Minute Empty-Day Confirmation (0.5h -> 0.25h)."""

    name = 'arm7d_fast_vacancy'
    EMPTY_CONFIRMATION_HOURS = 0.25


class NextGenMultiStepMPCPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 8a: Fast Vectorized Multi-Step Lookahead AHU MPC (H=5 steps = 20 min, 100% Online Physics).

    Fixes the 1-step myopic blindness of Arm 5 without any offline training data or distribution shift:
    - Evaluates the Top-12 candidates from Arm 5's 91-point grid + OFF over a 5-step (20 min) horizon.
    - Penalizes candidates that over-cool/over-heat non-critical zones via MIN_DAMPER=0.1 and create
      future reheat/chiller bills at t+1..t+4.
    - Incorporates exact simulator TOU electricity pricing (16c/18c/20c) & hourly carbon intensity
      (88-105 kg/MWh) plus upcoming evening shutdown (19:00) coasting.
    """

    name = 'arm8a_mpc_ahu'
    MPC_HORIZON = 5       # current step + 4 future 5-min steps (20 min lookahead)
    MPC_TOP_K = 12
    MPC_GAMMA = 0.92
    MPC_FUTURE_WEIGHT = 0.85

    @staticmethod
    def _tou_elec_mult(hour: float) -> float:
        h = hour % 24.0
        if 12.0 <= h < 19.0:
            return 1.031   # 20c + ~104 kg/MWh peak
        if 6.0 <= h < 12.0:
            return 1.000   # 18c + ~99 kg/MWh mid
        return 0.949       # 16c + ~89 kg/MWh off-peak

    @staticmethod
    def _tou_gas_ratio(hour: float) -> float:
        h = hour % 24.0
        if 12.0 <= h < 19.0:
            return 0.48
        if 6.0 <= h < 12.0:
            return 0.50
        return 0.55

    def _future_band_bounds(self, h_k: float, n_grp: int, was_empty: bool):
        h = h_k % 24.0
        if was_empty:
            return (
                np.full(n_grp, self.parameters['standby_minimum']),
                np.full(n_grp, self.parameters['standby_maximum']),
                False,
            )
        in_comfort = self.start_hour <= h < self.end_hour
        if in_comfort:
            m = 0.04
            return (
                np.full(n_grp, self.comfort_band[0] + m),
                np.full(n_grp, self.comfort_band[1] - m),
                True,
            )
        rem = (self.start_hour - h) % 24.0
        horizon = max(0.1, float(self.parameters['precondition_hours']))
        if 1e-6 < rem <= horizon:
            p = float(np.clip(1.0 - rem / horizon, 0.0, 1.0))
            sp = 3.0 * p ** 2 - 2.0 * p ** 3
            lo = self.eco_band[0] + sp * (self.comfort_band[0] - self.eco_band[0]) + 0.04
            hi = self.eco_band[1] + sp * (self.comfort_band[1] - self.eco_band[1]) - 0.04
            return np.full(n_grp, lo), np.full(n_grp, hi), False
        return (
            np.full(n_grp, self.parameters['standby_minimum']),
            np.full(n_grp, self.parameters['standby_maximum']),
            False,
        )

    def _mpc_future_costs(self, group, T_init, free_grp, outside, max_flow_grp):
        """Vectorized analytical multi-step continuation cost for K+1 candidate next states."""
        n_cand, n_grp = T_init.shape
        response = np.maximum(self.theta[group, 5], 0.01)  # K per kW
        cap_cool_w = max_flow_grp * self.AIR_CAPACITY * 10.0
        cap_heat_w = max_flow_grp * self.AIR_CAPACITY * 12.0
        was_empty = bool(self.plan_mode and getattr(self, '_cur_step_empty_relaxed', False) and self.step_count > 6)

        T_cur = T_init.copy()
        total_future = np.zeros(n_cand, dtype=float)
        base_hour = float(getattr(self, 'plan_hour', 12.0))
        cc = float(self.parameters['comfort_cost'])

        for k in range(1, self.MPC_HORIZON):
            h_k = (base_hour + k / 12.0) % 24.0
            lo_k, hi_k, mode_k = self._future_band_bounds(h_k, n_grp, was_empty)
            e_mult = self._tou_elec_mult(h_k)
            g_ratio = self._tou_gas_ratio(h_k)

            # Free-drift 1 step forward
            T_free = T_cur + free_grp[None, :]
            cool_need_w = np.maximum(T_free - hi_k[None, :], 0.0) * 1000.0 / response[None, :]
            heat_need_w = np.maximum(lo_k[None, :] - T_free, 0.0) * 1000.0 / response[None, :]

            # Economizer free cooling when ambient air is cooler than zone
            econ_avail = outside < (T_free - 1.5)
            cool_elec_rate = np.where(econ_avail, 0.08, 1.0 / 3.5 + 0.06)
            cool_w_deliv = np.minimum(cool_need_w, cap_cool_w[None, :])
            heat_w_deliv = np.minimum(heat_need_w, cap_heat_w[None, :])

            # Residual violation if physical capacity is exceeded
            cool_short_k = np.maximum(cool_need_w - cool_w_deliv, 0.0) * response[None, :] / 1000.0
            heat_short_k = np.maximum(heat_need_w - heat_w_deliv, 0.0) * response[None, :] / 1000.0
            viol_k = cool_short_k + heat_short_k

            step_cost = (
                e_mult * np.sum(cool_elec_rate * cool_w_deliv + (g_ratio + 0.05) * heat_w_deliv, axis=1)
                + cc * np.sum(viol_k + 2.0 * viol_k ** 2, axis=1)
            )
            total_future += (self.MPC_GAMMA ** k) * step_cost

            # Next state after optimal future step brings T back toward feasible band
            T_cur = T_free + (heat_w_deliv - cool_w_deliv) * response[None, :] / 1000.0

        return self.MPC_FUTURE_WEIGHT * total_future

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        data = self._candidate_objectives(group, temperature, drift, low, high, max_flow, outside, water)
        obj = data['objective']
        n_cand = obj.size
        k = min(self.MPC_TOP_K, n_cand)
        top_idx = np.argpartition(obj, k - 1)[:k]

        t_grp = temperature[group]
        d_grp = drift[group]
        off_pred = t_grp + d_grp
        T_stack = np.vstack([data['predicted'][top_idx], off_pred[None, :]])

        e0 = self._tou_elec_mult(float(getattr(self, 'plan_hour', 12.0)))
        fut = self._mpc_future_costs(group, T_stack, d_grp, outside, max_flow[group])

        tot_cand = e0 * obj[top_idx] + fut[:k]
        tot_off = e0 * float(data['off_objective']) + float(fut[k])
        best_local = int(np.argmin(tot_cand))
        best = int(top_idx[best_local])

        if tot_off <= float(tot_cand[best_local]):
            return {
                'run': 0, 'pressure': 0.0, 'setpoint': 305.0, 'recirc': 0.7,
                'damper': np.full(group.size, self.MIN_DAMPER), 'conductance': np.zeros(group.size),
                'supply': np.full(group.size, data['mixed'][best]), 'reheat': np.zeros(group.size),
            }
        return {
            'run': 1, 'pressure': float(data['pressure'][best]), 'setpoint': float(data['setpoint'][best]),
            'recirc': float(data['recirc'][best]), 'damper': data['dampers'][best].copy(),
            'conductance': data['conductance'][best].copy(), 'supply': np.full(group.size, data['supply'][best]),
            'reheat': data['reheat'][best].copy(),
        }

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # Use our MPC _plain_choice as the primary selector, then apply Arm 3's 2-pass ARX guard on top
        normal = self._plain_choice(group, temperature, free, low, high, max_flow, outside, water)
        if normal['run']:
            self._step_selected_reheat_w += float(np.sum(normal['reheat']))
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, normal),
        )
        if (
            not normal['run']
            or not self.plan_mode
            or not self.history
            or self.arx_observed is None
            or (self.plan_hour - self.start_hour) % 24.0 >= self.GUARD_FIRST_SERVICE_HOURS
            or not np.any(self.history[-1]['reheat'][group] > 50.0)
        ):
            return normal

        qualified = (
            self.storage_gate[group]
            & np.isfinite(self.storage_prefit_error[group])
            & (self.storage_prefit_error[group] < self.MAX_GUARD_PRIOR_ERROR_K)
            & (self.history[-1]['reheat'][group] > 50.0)
        )
        prediction = self._storage_choice_prediction(group, temperature, normal, outside)
        shortfall = np.maximum(low[group] - prediction, 0.0)
        eligible = qualified & np.isfinite(prediction) & (shortfall > self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return normal

        original_loss = float(np.sum(shortfall[eligible]))
        best, best_loss = normal, original_loss
        cumulative = np.zeros(group.size)
        best_lift = cumulative.copy()
        for _ in range(self.REFINEMENT_PASSES):
            predicted = self._storage_choice_prediction(group, temperature, best, outside)
            gap = np.maximum(low[group] - predicted, 0.0)
            storage_response = self.arx_theta[group, 5] / (1.0 + self.arx_theta[group, 1] / 20.0)
            increment = heating_target_increment(gap, self.theta[group, 5], storage_response, best['conductance'])
            cumulative = np.where(
                eligible, np.minimum(cumulative + np.clip(increment, 0.0, self.GUARD_LIMIT_K), self.GUARD_LIMIT_K), 0.0
            )
            requested = low.copy()
            requested[group] = np.minimum(high[group] - 0.05, low[group] + cumulative)
            candidate = self._plain_choice(group, temperature, free, requested, high, max_flow, outside, water)
            if not candidate['run']:
                break
            revised = self._storage_choice_prediction(group, temperature, candidate, outside)
            loss = float(np.sum(np.maximum(low[group][eligible] - revised[eligible], 0.0)))
            if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                break
            best, best_loss, best_lift = candidate, loss, cumulative.copy()

        if best is normal:
            return normal

        self._step_selected_reheat_w += float(np.sum(best['reheat'])) - float(np.sum(normal['reheat']))
        required_low = low.copy()
        required_low[group] += best_lift
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, required_low, max_flow, best),
        )
        return best


class NextGenFullMPCPolicy(
    NextGenMultiStepMPCPolicy,
    NextGenCalibratedCostPolicy,
    NextGenBoilerFreeDischargePolicy,
):
    """Arm 8b: Full Online Physics MPC (5-Step AHU MPC + Calibrated Cost + Tank Free-Discharge)."""

    name = 'arm8b_mpc_full'


class NextGenShieldedMPCPolicy(NextGenMultiStepMPCPolicy):
    """Arm 8c: Hard-Comfort-Shielded Multi-Step AHU MPC (H=5) with Exact Coil Capacity.

    Preserves arm8a_mpc_ahu's energy/carbon wins across Singapore/Denver/Atlanta/Phoenix while
    eliminating Fairbanks comfort regression via:
    1. Exact physical reheat coil capacity (`min(air_cap, water_valve_cap * (water - 293))`) in
       future rollout so MPC never defers heating when the tank/coil is near saturation.
    2. Hard 1-step Comfort Shield: only candidates (or OFF) with 1-step thermal violation penalty
       `<= base_best_penalty + 1e-4` are eligible for MPC reranking.
    """

    name = 'arm8_mpc_shield'
    MPC_HORIZON = 5
    MPC_TOP_K = 16
    MPC_GAMMA = 0.92
    MPC_FUTURE_WEIGHT = 0.85

    def _mpc_future_costs_water(self, group, T_init, free_grp, outside, max_flow_grp, water):
        n_cand, n_grp = T_init.shape
        response = np.maximum(self.theta[group, 5], 0.01)
        cap_cool_w = max_flow_grp * self.AIR_CAPACITY * 10.0
        air_heat_cap = max_flow_grp * self.AIR_CAPACITY * max(self.MAX_DISCHARGE_K - 293.0, 1.0)
        water_heat_cap = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * max(float(water) - 293.0, 0.0)
        cap_heat_w = np.minimum(air_heat_cap, water_heat_cap)
        was_empty = bool(self.plan_mode and getattr(self, '_cur_step_empty_relaxed', False) and self.step_count > 6)

        T_cur = T_init.copy()
        total_future = np.zeros(n_cand, dtype=float)
        base_hour = float(getattr(self, 'plan_hour', 12.0))
        cc = float(self.parameters['comfort_cost'])

        for k in range(1, self.MPC_HORIZON):
            h_k = (base_hour + k / 12.0) % 24.0
            lo_k, hi_k, _ = self._future_band_bounds(h_k, n_grp, was_empty)
            e_mult = self._tou_elec_mult(h_k)
            g_ratio = self._tou_gas_ratio(h_k)

            T_free = T_cur + free_grp[None, :]
            cool_need_w = np.maximum(T_free - hi_k[None, :], 0.0) * 1000.0 / response[None, :]
            heat_need_w = np.maximum(lo_k[None, :] - T_free, 0.0) * 1000.0 / response[None, :]

            econ_avail = outside < (T_free - 1.5)
            cool_elec_rate = np.where(econ_avail, 0.08, 1.0 / 3.5 + 0.06)
            cool_w_deliv = np.minimum(cool_need_w, cap_cool_w[None, :])
            heat_w_deliv = np.minimum(heat_need_w, cap_heat_w[None, :])

            cool_short_k = np.maximum(cool_need_w - cool_w_deliv, 0.0) * response[None, :] / 1000.0
            heat_short_k = np.maximum(heat_need_w - heat_w_deliv, 0.0) * response[None, :] / 1000.0
            viol_k = cool_short_k + heat_short_k

            step_cost = (
                e_mult * np.sum(cool_elec_rate * cool_w_deliv + (g_ratio + 0.05) * heat_w_deliv, axis=1)
                + cc * np.sum(viol_k + 2.0 * viol_k ** 2, axis=1)
            )
            total_future += (self.MPC_GAMMA ** k) * step_cost
            T_cur = T_free + (heat_w_deliv - cool_w_deliv) * response[None, :] / 1000.0

        return self.MPC_FUTURE_WEIGHT * total_future

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        data = self._candidate_objectives(group, temperature, drift, low, high, max_flow, outside, water)
        obj = data['objective']
        best_base = int(np.argmin(obj))
        base_is_off = float(data['off_objective']) <= float(obj[best_base])

        t_grp = temperature[group]
        d_grp = drift[group]
        lo_grp = low[group]
        hi_grp = high[group]
        off_pred = t_grp + d_grp

        pred_all = data['predicted']
        viol_all = np.maximum(lo_grp[None, :] - pred_all, 0.0) + np.maximum(pred_all - hi_grp[None, :], 0.0)
        pen_all = np.sum(viol_all + 2.0 * viol_all ** 2, axis=1)
        off_viol = np.maximum(lo_grp - off_pred, 0.0) + np.maximum(off_pred - hi_grp, 0.0)
        off_pen = float(np.sum(off_viol + 2.0 * off_viol ** 2))
        ref_pen = off_pen if base_is_off else float(pen_all[best_base])

        # Hard Comfort Shield: never allow MPC to introduce 1-step comfort violations vs Arm 5
        safe_cand = pen_all <= (ref_pen + 1e-4)
        safe_off = off_pen <= (ref_pen + 1e-4)

        k = min(self.MPC_TOP_K, obj.size)
        masked_obj = np.where(safe_cand, obj, 1e12)
        top_idx = np.argpartition(masked_obj, k - 1)[:k]
        if best_base not in top_idx:
            top_idx[0] = best_base

        T_stack = np.vstack([pred_all[top_idx], off_pred[None, :]])
        e0 = self._tou_elec_mult(float(getattr(self, 'plan_hour', 12.0)))
        fut = self._mpc_future_costs_water(group, T_stack, d_grp, outside, max_flow[group], water)

        tot_cand = np.where(safe_cand[top_idx], e0 * obj[top_idx] + fut[:k], 1e12)
        tot_off = (e0 * float(data['off_objective']) + float(fut[k])) if safe_off else 1e12

        best_local = int(np.argmin(tot_cand))
        best = int(top_idx[best_local])

        if tot_off <= float(tot_cand[best_local]):
            return {
                'run': 0, 'pressure': 0.0, 'setpoint': 305.0, 'recirc': 0.7,
                'damper': np.full(group.size, self.MIN_DAMPER), 'conductance': np.zeros(group.size),
                'supply': np.full(group.size, data['mixed'][best]), 'reheat': np.zeros(group.size),
            }
        return {
            'run': 1, 'pressure': float(data['pressure'][best]), 'setpoint': float(data['setpoint'][best]),
            'recirc': float(data['recirc'][best]), 'damper': data['dampers'][best].copy(),
            'conductance': data['conductance'][best].copy(), 'supply': np.full(group.size, data['supply'][best]),
            'reheat': data['reheat'][best].copy(),
        }


class NextGenShieldedMPCH8Policy(NextGenShieldedMPCPolicy):
    """Arm 8d: Hard-Comfort-Shielded Multi-Step AHU MPC with Longer Horizon (H=8 steps = 35 min)."""

    name = 'arm8_mpc_shield_h8'
    MPC_HORIZON = 8
    MPC_GAMMA = 0.94
    MPC_FUTURE_WEIGHT = 0.85


class NextGenShieldedMPCColdTankPolicy(NextGenShieldedMPCPolicy):
    """Arm 8e: Shielded MPC (H=5) + Cold-Climate-Only Tank Free-Discharge (OAT < 5 C).

    Applies Arm 7b's unthrottled tank free-discharge & EOD coasting strictly when OAT < 5 C
    (capturing Fairbanks +0.021 gain while leaving mild Atlanta completely untouched).
    """

    name = 'arm8_mpc_shield_cold_tank'
    COLD_DISCHARGE_OAT_C = 5.0
    EOD_COAST_HOURS = 0.75
    EOD_TANK_BUFFER_K = 1.5

    def _water_target(self):
        if self._cur_oat_c >= self.COLD_DISCHARGE_OAT_C:
            return super()._water_target()
        observed = float(np.clip(self.water_target_observed, 310.0, 350.0))
        req = float(np.clip(self.required_water_target if np.isfinite(self.required_water_target) else 350.0, 310.0, 350.0))
        active_heating = (
            (self._step_selected_reheat_w > 10.0)
            or (req > 310.05)
            or (self.last_heating_step == self.step_count)
        )
        if active_heating:
            self.water_reserve_ever_qualified = True
            rem_to_end = (self.end_hour - self.plan_hour) % 24.0
            if (
                self.plan_mode
                and 0.0 < rem_to_end <= self.EOD_COAST_HOURS
                and observed >= max(self.MIN_HEATING_TARGET_K, req) + self.EOD_TANK_BUFFER_K
            ):
                self.held_water_target = None
                return 310.0
            target = min(350.0, max(self.MIN_HEATING_TARGET_K, req))
            self.held_water_target = target
            return float(target)
        return super()._water_target()


class NextGenPulseCoastPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 9a/9b: Deadband Pulse-and-Coast (ON-OFF Hysteresis) to cut 200 Pa + 30% OAT parasitic load.

    When Arm 5 must turn an AHU ON under partial load & harsh OAT, instead of stopping right at the
    comfort boundary (which forces the AHU back ON every 5-min step), this policy tests pushing the
    zone deeper into the comfort deadband by PULSE_DEPTH_K so the AHU can stay completely OFF for
    multiple subsequent steps. Accepted strictly when cycle-average cost beats Arm 5 by >= 8%
    without worsening 1-step comfort penalty or spiking fan pressure.
    """

    name = 'arm9a_pulse_coast_05'
    PULSE_DEPTH_K = 0.5
    MAX_COAST_STEPS = 6.0
    MIN_CYCLE_SAVING = 0.92
    MAX_PRESSURE_MULT = 1.5
    MAX_PRESSURE_FLOOR_PA = 450.0
    EOD_NO_PULSE_HOURS = 0.5

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        base_data = self._candidate_objectives(group, temperature, drift, low, high, max_flow, outside, water)
        best = int(np.argmin(base_data['objective']))
        base_obj = float(base_data['objective'][best])
        if float(base_data['off_objective']) <= base_obj:
            return {
                'run': 0, 'pressure': 0.0, 'setpoint': 305.0, 'recirc': 0.7,
                'damper': np.full(group.size, self.MIN_DAMPER), 'conductance': np.zeros(group.size),
                'supply': np.full(group.size, base_data['mixed'][best]), 'reheat': np.zeros(group.size),
            }

        normal = {
            'run': 1, 'pressure': float(base_data['pressure'][best]), 'setpoint': float(base_data['setpoint'][best]),
            'recirc': float(base_data['recirc'][best]), 'damper': base_data['dampers'][best].copy(),
            'conductance': base_data['conductance'][best].copy(), 'supply': np.full(group.size, base_data['supply'][best]),
            'reheat': base_data['reheat'][best].copy(),
        }

        # Only pulse during occupied comfort mode, not near end-of-day coasting
        rem_to_end = (self.end_hour - getattr(self, 'plan_hour', 12.0)) % 24.0
        if not getattr(self, 'plan_mode', False) or rem_to_end <= self.EOD_NO_PULSE_HOURS:
            return normal

        t_grp = temperature[group]
        d_grp = drift[group]
        lo_grp = low[group]
        hi_grp = high[group]
        t_free = t_grp + d_grp

        need_cool = t_free > hi_grp
        need_heat = t_free < lo_grp
        # Never pulse on mixed heating/cooling AHU groups
        if (need_cool.any() and need_heat.any()) or (not need_cool.any() and not need_heat.any()):
            return normal

        base_pred = base_data['predicted'][best]
        base_viol = np.maximum(lo_grp - base_pred, 0.0) + np.maximum(base_pred - hi_grp, 0.0)
        base_pen = float(np.sum(base_viol + 2.0 * base_viol ** 2))
        max_p = max(normal['pressure'] * self.MAX_PRESSURE_MULT, self.MAX_PRESSURE_FLOOR_PA)

        pulse_low = low.copy()
        pulse_high = high.copy()
        depth = float(self.PULSE_DEPTH_K)

        if need_cool.any():
            # Only pulse cooling when outside air is hot enough that continuous ON pays ventilation tax
            if outside <= float(np.min(hi_grp)) - 1.5:
                return normal
            near_hi = t_free > (hi_grp - depth)
            if not near_hi.any():
                return normal
            new_hi = np.where(near_hi, np.maximum(lo_grp + 0.5, hi_grp - depth), hi_grp)
            pulse_high[group] = new_hi
            is_cooling = True
        else:
            # Only pulse heating when outside air is cold enough that continuous ON pays freezing OAT tax
            if outside >= float(np.max(lo_grp)) - 5.0:
                return normal
            near_lo = t_free < (lo_grp + depth)
            if not near_lo.any():
                return normal
            new_lo = np.where(near_lo, np.minimum(hi_grp - 0.5, lo_grp + depth), lo_grp)
            pulse_low[group] = new_lo
            is_cooling = False

        p_data = self._candidate_objectives(group, temperature, drift, pulse_low, pulse_high, max_flow, outside, water)
        p_best = int(np.argmin(p_data['objective']))
        p_pressure = float(p_data['pressure'][p_best])
        if p_pressure > max_p:
            return normal

        p_pred = p_data['predicted'][p_best]
        p_viol = np.maximum(lo_grp - p_pred, 0.0) + np.maximum(p_pred - hi_grp, 0.0)
        p_pen = float(np.sum(p_viol + 2.0 * p_viol ** 2))
        if p_pen > base_pen + 1e-4:
            return normal

        # Compute earned OFF coast steps across all active zones in the group
        if is_cooling:
            margin_gained = hi_grp - p_pred
            pos_drift = np.maximum(d_grp, 0.015)
            # Restrict coast estimate to zones drifting up or currently near hi
            active_mask = (d_grp > 0.005) | need_cool
            if not active_mask.any() or np.any(margin_gained[active_mask] <= 0.05):
                return normal
            coast_steps = float(np.min(margin_gained[active_mask] / pos_drift[active_mask]))
        else:
            margin_gained = p_pred - lo_grp
            neg_drift = np.maximum(-d_grp, 0.015)
            active_mask = (d_grp < -0.005) | need_heat
            if not active_mask.any() or np.any(margin_gained[active_mask] <= 0.05):
                return normal
            coast_steps = float(np.min(margin_gained[active_mask] / neg_drift[active_mask]))

        n_coast = min(self.MAX_COAST_STEPS, max(0.0, math.floor(coast_steps)))
        if n_coast < 1.0:
            return normal

        # True energy cost of pulse candidate (excluding artificial pulse band penalty)
        p_energy = float(p_data['objective'][p_best]) - float(self.parameters['comfort_cost']) * float(
            np.sum(
                np.maximum(pulse_low[group] - p_pred, 0.0) + np.maximum(p_pred - pulse_high[group], 0.0)
                + 2.0 * (np.maximum(pulse_low[group] - p_pred, 0.0) + np.maximum(p_pred - pulse_high[group], 0.0)) ** 2
            )
        )
        base_energy = base_obj - float(self.parameters['comfort_cost']) * base_pen
        if p_energy <= 0.0 or base_energy <= 0.0:
            return normal

        # Accept strictly when cycle-average energy/step beats normal by >= 8%
        if (p_energy / (1.0 + n_coast)) >= (base_energy * self.MIN_CYCLE_SAVING):
            return normal

        return {
            'run': 1, 'pressure': p_pressure, 'setpoint': float(p_data['setpoint'][p_best]),
            'recirc': float(p_data['recirc'][p_best]), 'damper': p_data['dampers'][p_best].copy(),
            'conductance': p_data['conductance'][p_best].copy(), 'supply': np.full(group.size, p_data['supply'][p_best]),
            'reheat': p_data['reheat'][p_best].copy(),
        }


class NextGenPulseCoast10Policy(NextGenPulseCoastPolicy):
    """Arm 9b: Deeper Deadband Pulse-and-Coast (1.0 K depth, up to 8 OFF steps)."""

    name = 'arm9b_pulse_coast_10'
    PULSE_DEPTH_K = 1.0
    MAX_COAST_STEPS = 8.0


class NextGenPenguinPrecoolPolicy(NextGenSymmetricPhysicsPolicy):
    """Arm 9c: Online Night Economizer Precool (ported from AsteriosPanoras PenguinPrecool).

    During the 5-hour pre-dawn window before comfort_mode_soon, when outdoor air is at least
    PC_ECON_K (2 K) cooler than mean zone temperature on warm/cooling-need buildings, lowers
    standby_maximum to harvest free outside-air cooling into the building thermal mass (0 chiller).
    Auto-freezes permanently if 2 mornings arrive overcooled.
    """

    name = 'arm9c_penguin_precool'
    PC_GATE_C = 11.0
    PC_ECON_K = 2.0
    PC_BELOW_HI_K = 0.5
    PC_STEP_K = 0.25
    PC_ALPHA = 0.5
    PC_WINDOW_HOURS = 5.0

    def reset(self):
        super().reset()
        self._pc_frozen = False
        self._pc_overcool_mornings = 0
        self._pc_need_ema = None
        self._pc_day_max_oat_c = -99.0
        self._pc_prev_day_max_oat_c = None
        self._pc_day_max_cool_excess = 0.0
        self._pc_was_mode = False
        self._pc_precool_active_night = False

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        oat_c = float(getattr(self, '_cur_oat_c', 15.0))
        if oat_c > self._pc_day_max_oat_c:
            self._pc_day_max_oat_c = oat_c

        mean_t = float(np.nanmean(temperature)) if temperature.size else 295.0
        max_t = float(np.nanmax(temperature)) if temperature.size else 295.0
        min_t = float(np.nanmin(temperature)) if temperature.size else 295.0
        cb_lo = float(self.comfort_band[0])
        cb_hi = float(self.comfort_band[1])

        # Track occupied day start/end transitions for online learning & overcool guard
        if mode and not self._pc_was_mode:
            # Morning arrival: check if night precool overcooled any zone
            if self._pc_precool_active_night and min_t < (cb_lo + 0.3):
                self._pc_overcool_mornings += 1
                if self._pc_overcool_mornings >= 2:
                    self._pc_frozen = True
            self._pc_precool_active_night = False
            self._pc_day_max_cool_excess = 0.0
        elif (not mode) and self._pc_was_mode:
            # End of occupied day: update online EMA of cooling need & warm-gate OAT
            self._pc_prev_day_max_oat_c = self._pc_day_max_oat_c
            self._pc_day_max_oat_c = oat_c
            if self._pc_need_ema is None:
                self._pc_need_ema = self._pc_day_max_cool_excess
            else:
                self._pc_need_ema = self.PC_ALPHA * self._pc_day_max_cool_excess + (1.0 - self.PC_ALPHA) * self._pc_need_ema
        self._pc_was_mode = bool(mode)

        if mode:
            excess = max(0.0, max_t - (cb_hi - 0.25))
            if excess > self._pc_day_max_cool_excess:
                self._pc_day_max_cool_excess = excess
            return low, high, mode

        if self._pc_frozen:
            return low, high, mode

        # Check 5-hour pre-dawn window before start_hour (and outside comfort_mode_soon)
        remaining = (self.start_hour - getattr(self, 'plan_hour', 12.0)) % 24.0
        horizon = float(self.parameters['precondition_hours'])
        if not (horizon < remaining <= horizon + self.PC_WINDOW_HOURS):
            return low, high, mode

        # Warm gate + cooling need gate
        ref_oat_c = self._pc_prev_day_max_oat_c if self._pc_prev_day_max_oat_c is not None else self._pc_day_max_oat_c
        warm_gate = ref_oat_c >= self.PC_GATE_C
        need_gate = (self._pc_need_ema > 0.0) if (self._pc_need_ema is not None) else (ref_oat_c >= 18.0 or mean_t > cb_hi - 0.5)
        if not (warm_gate and need_gate):
            return low, high, mode

        # Free economizer condition: outdoor air strictly cooler than indoor mean by >= 2 K
        oat_k = oat_c + 273.15
        if oat_k > (mean_t - self.PC_ECON_K):
            return low, high, mode

        target_standby_max = max(cb_hi - self.PC_BELOW_HI_K, max_t - self.PC_STEP_K, cb_lo + 0.5)
        if target_standby_max >= float(np.max(high)):
            return low, high, mode

        self._pc_precool_active_night = True
        new_high = np.minimum(high, np.maximum(low + 0.1, target_standby_max))
        return low, new_high, mode


class NextGenMPCShieldFixedPolicy(NextGenShieldedMPCPolicy):
    """Arm 10a: Shielded MPC with 2 verified bug fixes from denver_3 audit:
    1. Strictly disable MPC when plan_mode is False (prevents 102-step weekend AHU hallucination).
    2. Strictly disable MPC during first 1.0 h of occupied morning (preserves Arm 5 smoothstep ramp).
    """

    name = 'arm10a_mpc_shield_fixed'
    MPC_MIN_OCC_HOURS = 1.0

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        if not getattr(self, 'plan_mode', False):
            return NextGenSymmetricPhysicsPolicy._plain_choice(
                self, group, temperature, drift, low, high, max_flow, outside, water
            )
        elapsed = (getattr(self, 'plan_hour', 12.0) - self.start_hour) % 24.0
        if elapsed < self.MPC_MIN_OCC_HOURS:
            return NextGenSymmetricPhysicsPolicy._plain_choice(
                self, group, temperature, drift, low, high, max_flow, outside, water
            )
        return super()._plain_choice(group, temperature, drift, low, high, max_flow, outside, water)


class NextGenCleanBasePolicy(NextGenMPCShieldFixedPolicy):
    """Arm 10: Clean Low-Level Foundation for Hierarchical Residual PPO.

    Combines:
    - Fixed Shielded MPC (Arm 10a: active strictly during steady occupied hours).
    - Zero unoccupied night/weekend standby heating waste (`standby_minimum = 200.0 K`, since
      comfort reward scales strictly with `average_occupancy`).
    - Verified high-level RL control hooks (zero-init identical to arm10_clean_base):
        * `rl_precond_delta_h` in [-0.5, +1.5] h
        * `rl_band_shift_k`    in [-0.8, +0.8] K (strictly inside comfort band -> 0 comfort risk)
        * `rl_tank_bias_k`     in [-10.0, +15.0] K (shifts boiler target inside [310, 350] K)
    """

    name = 'arm10_clean_base'
    DEFAULTS = dict(NextGenMPCShieldFixedPolicy.DEFAULTS, standby_minimum=200.0)

    def __init__(self, building_meta_data, action_spec, parameters=None):
        assert hasattr(NextGenMPCShieldFixedPolicy, '_water_target'), 'Base missing _water_target'
        super().__init__(building_meta_data, action_spec, parameters=parameters)

    def reset(self):
        super().reset()
        self.rl_precond_delta_h = 0.0
        self.rl_band_shift_k = 0.0
        self.rl_tank_bias_k = 0.0

    def set_rl_macro_action(self, action_3d):
        """Map normalized macro-action a in [-1, 1]^3 to safe physical residual commands."""
        a = np.clip(np.asarray(action_3d, dtype=float).reshape(-1), -1.0, 1.0)
        # a[0] in [-1, 1] -> precond delta in [-0.5, +1.5] h (0.0 -> 0.0 h exact zero-init)
        self.rl_precond_delta_h = float(a[0] * (1.5 if a[0] >= 0.0 else 0.5))
        # a[1] in [-1, 1] -> deadband shift in [-0.8, +0.8] K
        self.rl_band_shift_k = float(a[1] * 0.8)
        # a[2] in [-1, 1] -> tank target bias in [-10.0, +15.0] K
        self.rl_tank_bias_k = float(a[2] * (15.0 if a[2] >= 0.0 else 10.0))

    def _band(self, obs, temperature):
        base_precond = float(self.parameters['precondition_hours'])
        if abs(self.rl_precond_delta_h) > 1e-6:
            self.parameters['precondition_hours'] = float(np.clip(base_precond + self.rl_precond_delta_h, 0.5, 2.5))
        try:
            low, high, mode = super()._band(obs, temperature)
        finally:
            self.parameters['precondition_hours'] = base_precond

        # Safe deadband shift strictly inside [low, high] during active occupied mode
        shift = float(self.rl_band_shift_k)
        if mode and abs(shift) > 1e-6 and not getattr(self, '_cur_step_empty_relaxed', False):
            low = low.copy()
            high = high.copy()
            if shift > 0.0:
                low = np.minimum(high - 0.15, low + shift)
            else:
                high = np.maximum(low + 0.15, high + shift)
        return low, high, mode

    def _water_target(self):
        target = float(super()._water_target())
        bias = float(self.rl_tank_bias_k)
        if abs(bias) > 1e-6 and (getattr(self, 'plan_mode', False) or getattr(self, 'plan_soon', False)):
            shifted = float(np.clip(target + bias, 310.0, 350.0))
            if self.held_water_target is not None:
                self.held_water_target = shifted
            return shifted
        return target


NEXTGEN_POLICY_REGISTRY = {
    'arm0_old_base': EmptyDayConsistentPolicy,
    'arm1_air_econ_vac': Tier1AirEconomizerVacancyPolicy,
    'arm2_hyd_water_pump': Tier2HydraulicDemandWaterPolicy,
    'arm3_arx2_smooth_ref': Tier3RefinedARXRecoveryPolicy,
    'arm4_nextgen_eb_coast': NextGenEnergyBalancedBasePolicy,
    'arm5_nextgen_sym_precool': NextGenSymmetricPhysicsPolicy,
    'arm6a_carbon_gas': NextGenCarbonGasPolicy,
    'arm6b_tropical_ceiling': NextGenTropicalCeilingPolicy,
    'arm6c_solar_occ_rls': NextGenSolarOccupancyPolicy,
    'arm6_full_if_else': NextGenArm6FullPolicy,
    'arm7a_cost_med': NextGenCalibratedCostPolicy,
    'arm7a2_cost_low': NextGenCalibratedCostLowPolicy,
    'arm7b_boiler_discharge': NextGenBoilerFreeDischargePolicy,
    'arm7c_tou_precool': NextGenTOUPrecoolPolicy,
    'arm7d_fast_vacancy': NextGenFastVacancyPolicy,
    'arm8a_mpc_ahu': NextGenMultiStepMPCPolicy,
    'arm8b_mpc_full': NextGenFullMPCPolicy,
    'arm8_mpc_shield': NextGenShieldedMPCPolicy,
    'arm8_mpc_shield_h8': NextGenShieldedMPCH8Policy,
    'arm8_mpc_shield_cold_tank': NextGenShieldedMPCColdTankPolicy,
    'arm9a_pulse_coast_05': NextGenPulseCoastPolicy,
    'arm9b_pulse_coast_10': NextGenPulseCoast10Policy,
    'arm9c_penguin_precool': NextGenPenguinPrecoolPolicy,
    'arm10a_mpc_shield_fixed': NextGenMPCShieldFixedPolicy,
    'arm10_clean_base': NextGenCleanBasePolicy,
}




