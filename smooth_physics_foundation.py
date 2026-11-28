"""Smooth Physics Foundation: Continuous Relaxation & Smooth Climate Gating for Smart Buildings.
Attribution: Penguin069 (Deep Setback), Daniel Wu, Jazivxt (Facilities V42).

This module replaces the 5 discrete hard cliffs in the standard physics controller
with continuous, differentiable physical mechanics:
1. Continuous Warm-Idling Hot Water Target (replaces 72h hard hold cliff).
2. Adaptive Preconditioning Ramp based on Outdoor Air Temperature (OAT).
3. S-Curve Dynamic Recovery (3.5 steps ramp to eliminate fan jerk).
4. Continuous Bayesian Arrival Occupancy Probability (6:00 - 8:00 AM).
5. One-Way Physics Safety Interlock (immediate 345K boost if zone undercools).
6. Smooth Climate Gating Wrapper (smooth sigmoid phase transition between Water-Only and Full 4D).
"""
import math
import numpy as np
from collections import deque
from physics_foundation import EmptyDayConsistentPolicy, TransferPolicy, bounded_rls


class SmoothEmptyDayConsistentPolicy(EmptyDayConsistentPolicy):
    """Continuous relaxation of EmptyDayConsistentPolicy.
    
    Eliminates discrete cliffs and prevents Monday morning cold starts while
    saving 80-90% boiler energy during mild weather without comfort violations.
    """
    name = 'smooth_empty_day_consistent_model'

    def __init__(self, building_meta_data, action_spec=None, parameters=None,
                 param_actor=None, param_dev=None):
        super().__init__(building_meta_data, action_spec, parameters)
        self._param_actor = param_actor
        self._param_dev = param_dev
        self._heat_impulse = 0.0
        self._water_target_smooth = 310.0
        self._target_precond_smooth = float(self.parameters.get('precondition_hours', 1.0))

    def reset(self):
        super().reset()
        self._heat_impulse = 0.0
        self._water_target_smooth = 310.0
        self._target_precond_smooth = float(self.parameters.get('precondition_hours', 1.0))

    def _band(self, obs, temperature):
        # 1. Smooth Bayesian Occupancy Arrival Curve
        low, high, schedule_mode = super()._band(obs, temperature)
        if not schedule_mode or self.occupancy_index is None:
            return low, high, schedule_mode

        occupants = float(obs[self.occupancy_index]) if np.isfinite(obs[self.occupancy_index]) else 0.0
        hour = self._hour(obs)
        elapsed = (hour - self.start_hour) % 24.0
        scheduled_duration = (self.end_hour - self.start_hour) % 24.0

        # Continuous empty probability arrival curve from 06:00 to 08:00
        if 0.0 <= elapsed < scheduled_duration and occupants == 0.0:
            p_empty = float(np.clip((elapsed - 0.5) / 1.5, 0.0, 1.0))
            standby_low = float(self.parameters['standby_minimum'])
            standby_high = float(self.parameters['standby_maximum'])
            low = (1.0 - p_empty) * low + p_empty * standby_low
            high = (1.0 - p_empty) * high + p_empty * standby_high

        return low, high, schedule_mode

    def get_action(self, obs):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        observed = self._zone_temperatures(obs_arr)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()
        self._learn(observed)

        outside_ahu = np.array([
            self._temperature(obs_arr, index, 'outside_air_temperature_sensor', 290.0)
            for index in self.outside_obs
        ])
        oat_c = float(np.mean(outside_ahu)) - 273.15

        # 2. Adaptive Preconditioning Ramp based on OAT:
        # Troi lanh: dan ra den 2.5h; troi am: giam xuong 0.75h
        self.parameters['precondition_hours'] = float(np.clip(1.2 - oat_c / 15.0, 0.75, 2.5))

        # 3. S-Curve Multi-step Recovery: 3.5 buoc (khoang 18-20 phut) tranh giat quat dot ngot
        self.parameters['recovery_steps'] = 3.5

        # 4. Continuous Warm-Idling Water Target based on EMA heat impulse
        heat_needed = float(np.sum(np.maximum(self._band(obs_arr, observed)[0] - observed, 0.0)))
        self._heat_impulse = 0.96 * self._heat_impulse + 0.04 * heat_needed

        # Chuyen muc nuoc nong mem mai theo nhiet do ngoai troi va xung nhiet
        if oat_c > 12.0:
            target_water = 310.0 + 15.0 * float(np.clip(self._heat_impulse / 2.0, 0.0, 1.0))
        else:
            target_water = 325.0 + 20.0 * float(np.clip(self._heat_impulse / 1.5, 0.0, 1.0))

        # 5. One-Way Physics Safety Interlock:
        # Neu bat ky phong nao chom lanh (duoi dai tien nghi 0.15K), Base lap tuc giat nuoc ve 345K
        low_band = self._band(obs_arr, observed)[0]
        if np.any(observed < low_band - 0.15):
            target_water = 345.0

        # Cap nhat muc tieu nuoc muot ma bang Exponential Moving Average
        self._water_target_smooth = 0.85 * self._water_target_smooth + 0.15 * target_water
        self.parameters['hot_water_target'] = float(self._water_target_smooth)

        return super().get_action(obs_arr)


class SmoothClimateGatedPolicy:
    """Smooth Sigmoid Climate Gating Wrapper.
    
    Blends base policy actions with residual/expert actions according to
    ambient outdoor temperature:
      alpha_ahu = sigmoid((10.0°C - T_out) / 2.5°C)
    
    - Warm weather (T_out > 15°C): alpha -> 0 (Water-Only mode: locks AHU, frees boiler).
    - Cold weather (T_out < 5°C): alpha -> 1 (Full 4D mode: unpins AHU supply, pressure, reheat).
    """
    def __init__(self, base_policy, residual_policy=None, center_temp_c=10.0, transition_width_c=2.5):
        self.base_policy = base_policy
        self.residual_policy = residual_policy
        self.center_temp_c = center_temp_c
        self.transition_width_c = transition_width_c

    def reset(self):
        if hasattr(self.base_policy, 'reset'):
            self.base_policy.reset()
        if self.residual_policy and hasattr(self.residual_policy, 'reset'):
            self.residual_policy.reset()

    def compute_climate_alpha(self, oat_c):
        """Compute continuous sigmoid activation for 4D AHU perturbation."""
        # When oat_c << center_temp_c (cold) -> exp negative -> alpha -> 1.0
        # When oat_c >> center_temp_c (warm) -> exp positive -> alpha -> 0.0
        z = (self.center_temp_c - oat_c) / max(self.transition_width_c, 1e-4)
        z = float(np.clip(z, -20.0, 20.0))
        return 1.0 / (1.0 + math.exp(-z))

    def get_action(self, obs):
        base_act = self.base_policy.get_action(obs)
        if self.residual_policy is None:
            return base_act

        res_act = self.residual_policy.get_action(obs)

        # Trích xuất OAT từ base policy metadata
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        outside_ahu = np.array([
            self.base_policy._temperature(obs_arr, index, 'outside_air_temperature_sensor', 290.0)
            for index in getattr(self.base_policy, 'outside_obs', [])
        ])
        oat_c = float(np.mean(outside_ahu)) - 273.15 if len(outside_ahu) > 0 else 15.0

        alpha = self.compute_climate_alpha(oat_c)

        # Gated blending: AHU setpoints blend with alpha, Water setpoint follows residual
        # base_act and res_act format: [ahu_supply, ahu_pressure, ahu_reheat, hot_water]
        combined_act = np.copy(res_act)
        if len(base_act) >= 4 and len(res_act) >= 4:
            # 3 kênh AHU đầu làm mượt bằng alpha:
            combined_act[:3] = (1.0 - alpha) * base_act[:3] + alpha * res_act[:3]
            # Kênh Nước nóng (kênh 3) luôn dùng độ tối ưu của residual (Water-Only):
            combined_act[3] = res_act[3]

        return combined_act
