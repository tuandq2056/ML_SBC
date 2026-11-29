"""Smooth Physics Foundation: Continuous Relaxation & Parameter-Space AWR for Smart Buildings.
Attribution: Penguin069 (Deep Setback), Daniel Wu, Jazivxt (Facilities V42).

Fixes and upgrades grounded in simulator physics & Data v3 schema:
1. Single Causal RLS Update (_learned_step guard prevents double _learn() mutation per step).
2. Fast-Attack / Smooth-Decay Climate-Aware Hot Water Target:
   - Instant 345K boost on active heating demand, reheat > 10W, or One-Way Safety Interlock.
   - Smooth climate-gated warm-idling decay to 310K in mild/warm weather while preserving
     72h warm standby in freezing climates (eliminating Monday cold starts without mild-weather gas waste).
3. Comfort-Safe Smooth Schedule & Recovery:
   - Keeps fast recovery (recovery_steps=1.0) during occupied hours so stochastic weekday arrivals
     never suffer comfort regret; applies smooth ramp (recovery_steps=2.0) only during unoccupied pre-ramp.
   - Smooth 30-minute standby blend strictly AFTER empty_confirm_hours (never dropping comfort at 06:30 AM).
4. Un-dampened, Side-Effect-Free Safety Interlock (_raw_comfort_low_high).
5. Causal 31D ParameterActorNet (Zero-Init Identity) + Per-Axis Normalized Data v3 AWR helpers.
6. Dict-Action Safe SmoothClimateGatedPolicy & SmoothThermalAugmentedV3Policy (Stage 1 18D + Smooth + AWR).
"""
import math
from collections import deque
import numpy as np

from physics_foundation import EmptyDayConsistentPolicy, TransferPolicy, bounded_rls

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allows pure-numpy import when torch is absent
    torch = None
    nn = None
    F = None

try:
    from thermal_residual_net import ThermalAugmentedV3Policy
except ImportError:
    ThermalAugmentedV3Policy = None


PARAM_STATE_DIM = 31  # [z_mean(9), z_max(9), g_cur(10), dow_sin, dow_cos, d_oat_30m]
PARAM_OUT_DIM = 4     # [u_precond, u_empty_confirm, u_comfort_margin, u_water_target] in [-1, 1]^4


def compute_climate_sigmoid(oat_c, center_c=11.0, width_c=3.0):
    """Smooth climate gate in (0, 1): ~1.0 in cold weather, ~0.0 in warm weather."""
    z = float(np.clip((center_c - float(oat_c)) / max(float(width_c), 1e-4), -20.0, 20.0))
    return 1.0 / (1.0 + math.exp(-z))


def extract_v3_shard_param_states(npz_dict):
    """Aggregate variable-zone shard arrays into cross-building [N, 31] causal parameter states.

    Computes masked mean/max per shard BEFORE cross-shard concatenation so shards with
    different max_zones never fail or suffer zero-padding distortion.
    Strictly excludes g_extra_cur[:, 3] (post-step comfort violation flag).
    """
    z_cur = np.asarray(npz_dict['z_cur'], dtype=np.float32)
    m_cur = np.asarray(npz_dict['m_cur'], dtype=np.float32)
    g_cur = np.asarray(npz_dict['g_cur'], dtype=np.float32)

    denom = np.maximum(m_cur.sum(axis=1), 1.0)  # [N, 1]
    z_mean = (z_cur * m_cur).sum(axis=1) / denom  # [N, 9]
    z_masked = np.where(m_cur > 0.5, z_cur, -1e9)
    z_max = np.where(denom > 0.0, z_masked.max(axis=1), 0.0).astype(np.float32)  # [N, 9]

    if 'g_extra_cur' in npz_dict:
        g_ex = np.asarray(npz_dict['g_extra_cur'], dtype=np.float32)[:, :3]
    else:
        g_ex = np.zeros((len(g_cur), 3), dtype=np.float32)

    s_cur = np.concatenate([z_mean, z_max, g_cur, g_ex], axis=1).astype(np.float32)
    return np.nan_to_num(s_cur, nan=0.0, posinf=5.0, neginf=-5.0)


def normalize_v3_param_targets(sched_cur, xb_cur, xe_cur):
    """Normalize Data v3 physical excitations to zero-centered [-1, 1]^4 around Anchor (0.0 == Anchor).

    Data v3 Anchor defaults:
      - precondition_hours = 1.0  (excited in [1.0, 2.5])
      - empty_confirm_hours = 2.0 (excited in [0.33, 2.0])
      - comfort_margin = 0.12     (excited in [0.03, 0.18])
      - water delta = xe[:, 3] - xb[:, 3] (0.0 at Anchor, excited in [-0.85, +0.05])
    """
    sched = np.asarray(sched_cur, dtype=np.float32)
    xb = np.asarray(xb_cur, dtype=np.float32)
    xe = np.asarray(xe_cur, dtype=np.float32)

    u_precond = np.clip((sched[:, 0] - 1.0) / 1.5, -1.0, 1.0)
    u_empty = np.clip((sched[:, 1] - 2.0) / 1.67, -1.0, 1.0)
    u_margin = np.clip((sched[:, 2] - 0.12) / 0.08, -1.0, 1.0)
    u_water = np.clip(xe[:, 3] - xb[:, 3], -1.0, 1.0)

    u_all = np.column_stack([u_precond, u_empty, u_margin, u_water]).astype(np.float32)
    return np.nan_to_num(u_all, nan=0.0, posinf=1.0, neginf=-1.0)


def build_v3_param_axis_mask(policy_tags, is_anchor, u_target, anchor_weight=0.15):
    """Build per-axis training mask [N, 4] for orthogonal 1-axis-at-a-time Data v3 blocks.

    Prevents unexcited axes (e.g. ortho_sat or inactive schedule dims during ortho_water)
    from artificially dragging learned parameter residuals toward zero.
    """
    n = len(u_target)
    mask = np.zeros((n, PARAM_OUT_DIM), dtype=np.float32)
    tags = np.asarray(policy_tags).astype(str)
    anc = np.asarray(is_anchor, dtype=np.int32).reshape(-1) > 0

    sched_rows = (tags == 'ortho_sched') | (np.abs(u_target[:, 0]) > 1e-4) | (np.abs(u_target[:, 1]) > 1e-4)
    margin_rows = (tags == 'ortho_margin') | (np.abs(u_target[:, 2]) > 1e-4)
    water_rows = (tags == 'ortho_water') | (np.abs(u_target[:, 3]) > 1e-4)

    mask[sched_rows, 0] = 1.0
    mask[sched_rows, 1] = 1.0
    mask[margin_rows, 2] = 1.0
    mask[water_rows, 3] = 1.0
    mask[anc, :] = np.maximum(mask[anc, :], float(anchor_weight))
    return mask


if nn is not None:
    class ParameterActorNet(nn.Module):
        """Zero-Init Identity Residual Actor in Physical Parameter Space (31D -> 4D in [-1, 1]^4)."""

        def __init__(self, in_dim=PARAM_STATE_DIM, hidden=128, out_dim=PARAM_OUT_DIM):
            super().__init__()
            self.in_dim = int(in_dim)
            self.out_dim = int(out_dim)
            self.in_norm = nn.LayerNorm(self.in_dim)
            self.fc1 = nn.Linear(self.in_dim, hidden)
            self.ln1 = nn.LayerNorm(hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.ln2 = nn.LayerNorm(hidden)
            self.delta_head = nn.Linear(hidden, self.out_dim)
            self.gate_head = nn.Linear(hidden, self.out_dim)

            # Exact Zero-Init Identity: output == 0 at initialization while keeping non-zero gate gradients
            nn.init.zeros_(self.delta_head.weight)
            nn.init.zeros_(self.delta_head.bias)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.constant_(self.gate_head.bias, 0.5)

        def forward(self, state_or_zmean, g_feats=None):
            x = torch.cat([state_or_zmean, g_feats], dim=-1) if g_feats is not None else state_or_zmean
            h = F.gelu(self.ln1(self.fc1(self.in_norm(x))))
            h = h + F.gelu(self.ln2(self.fc2(h)))
            gate = torch.sigmoid(self.gate_head(h))
            return gate * torch.tanh(self.delta_head(h))
else:  # pragma: no cover
    ParameterActorNet = None


class SmoothEmptyDayConsistentPolicy(EmptyDayConsistentPolicy):
    """Continuous, causal relaxation of EmptyDayConsistentPolicy with optional ParameterActorNet."""

    name = 'smooth_empty_day_consistent_model'

    def __init__(self, building_meta_data, action_spec=None, parameters=None,
                 param_actor=None, param_dev=None):
        self._init_smooth_config(param_actor=param_actor, param_dev=param_dev)
        super().__init__(building_meta_data, action_spec, parameters)

    def _init_smooth_config(self, param_actor=None, param_dev=None):
        if param_actor is None:
            self._param_actors = []
        elif isinstance(param_actor, (list, tuple)):
            self._param_actors = [a for a in param_actor if a is not None]
        else:
            self._param_actors = [param_actor]
        self._param_actor = param_actor
        if param_dev is not None:
            self._param_dev = param_dev
        elif torch is not None:
            self._param_dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self._param_dev = None

    def reset(self):
        super().reset()
        self._learned_step = -1
        self._heat_impulse = 0.0
        self._cur_oat_c = 15.0
        self._param_oat_ema = None
        self._param_oat_hist = deque(maxlen=7)
        self._safety_interlock_active = False
        self._base_hot_water_param = float(self.parameters.get('hot_water_target', 345.0))
        self._base_margin_param = float(self.parameters.get('comfort_margin', 0.12))
        self._water_target_smooth = 325.0
        self._desired_active_water = self._base_hot_water_param
        self._dynamic_empty_confirm_h = float(self.EMPTY_CONFIRMATION_HOURS)
        self._cur_u = np.zeros(PARAM_OUT_DIM, dtype=np.float32)
        self._target_precond_smooth = float(self.parameters.get('precondition_hours', 1.0))

    def _learn(self, observed):
        if getattr(self, '_learned_step', -1) == self.step_count:
            return
        self._learned_step = self.step_count
        super()._learn(observed)

    def _raw_comfort_low_high(self, obs_arr):
        """Side-effect-free, un-dampened [low, high, now, soon] for safety interlock & state extraction."""
        now = bool(obs_arr[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (
            self.start_hour <= self._hour(obs_arr) < self.end_hour)
        soon = bool(obs_arr[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now
        default = self.comfort_band if now else self.eco_band
        low = np.full(self.n_zones, default[0], dtype=float)
        high = np.full(self.n_zones, default[1], dtype=float)

        valid = (self.zone_low_obs >= 0) & (self.zone_high_obs >= 0)
        if np.any(valid):
            sensor_low = obs_arr[self.zone_low_obs[valid]].astype(float)
            sensor_high = obs_arr[self.zone_high_obs[valid]].astype(float)
            good = (sensor_low > 150.0) & (sensor_high < 450.0) & (sensor_high > sensor_low)
            indices = np.flatnonzero(valid)[good]
            low[indices] = sensor_low[good]
            high[indices] = sensor_high[good]

        if now:
            low = np.maximum(low, self.comfort_band[0])
            high = np.minimum(high, self.comfort_band[1])
            if self.occupancy_index is not None:
                occ = float(obs_arr[self.occupancy_index])
                elapsed = (self._hour(obs_arr) - self.start_hour) % 24.0
                sched_dur = (self.end_hour - self.start_hour) % 24.0
                emp_h = float(getattr(self, '_dynamic_empty_confirm_h', self.EMPTY_CONFIRMATION_HOURS))
                if np.isfinite(occ) and occ == 0.0 and emp_h <= elapsed < sched_dur:
                    p_emp = float(np.clip((elapsed - emp_h) / 0.5, 0.0, 1.0))
                    low = (1.0 - p_emp) * low + p_emp * float(self.parameters['standby_minimum'])
                    high = (1.0 - p_emp) * high + p_emp * float(self.parameters['standby_maximum'])
        elif soon:
            hour = self._hour(obs_arr)
            remaining = max(0.0, (self.start_hour - hour) % 24.0)
            progress = np.clip(1.0 - remaining / max(0.1, float(self.parameters['precondition_hours'])), 0.0, 1.0)
            low = np.full(self.n_zones, self.eco_band[0] + progress * (self.comfort_band[0] - self.eco_band[0]))
            high = np.full(self.n_zones, self.eco_band[1] + progress * (self.comfort_band[1] - self.eco_band[1]))
        else:
            low[:] = float(self.parameters['standby_minimum'])
            high[:] = float(self.parameters['standby_maximum'])

        margin = float(self.parameters['comfort_margin']) if (now or soon) else 0.0
        low += margin
        high -= margin
        return low, high, now, soon

    def _band(self, obs, temperature):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        now = bool(obs_arr[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (
            self.start_hour <= self._hour(obs_arr) < self.end_hour)
        soon = bool(obs_arr[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now

        # Keep fast recovery (1.0) during active comfort hours; smooth 2.0-step ramp during preconditioning
        old_rec = self.parameters['recovery_steps']
        self.parameters['recovery_steps'] = 1.0 if now else (2.0 if soon else 1.5)
        try:
            # Call DeepFastRecoveryPolicy._band (skipping EmptyDayConsistentPolicy's hard cliff)
            low, high, schedule_mode = super(EmptyDayConsistentPolicy, self)._band(obs_arr, temperature)
        finally:
            self.parameters['recovery_steps'] = old_rec

        if not schedule_mode or self.occupancy_index is None:
            return low, high, schedule_mode

        occupants = float(obs_arr[self.occupancy_index])
        elapsed = (self._hour(obs_arr) - self.start_hour) % 24.0
        scheduled_duration = (self.end_hour - self.start_hour) % 24.0
        emp_h = float(getattr(self, '_dynamic_empty_confirm_h', self.EMPTY_CONFIRMATION_HOURS))

        if (not np.isfinite(occupants)) or occupants != 0.0 or not (emp_h <= elapsed < scheduled_duration):
            return low, high, schedule_mode

        # Smooth 30-minute confirmation blend strictly AFTER empty_confirm_hours
        self.empty_day_relaxed_steps += 1
        p_empty = float(np.clip((elapsed - emp_h) / 0.5, 0.0, 1.0))
        standby_low = float(self.parameters['standby_minimum'])
        standby_high = float(self.parameters['standby_maximum'])
        low = (1.0 - p_empty) * low + p_empty * standby_low
        high = (1.0 - p_empty) * high + p_empty * standby_high
        return low, high, schedule_mode

    def _extract_param_state(self, obs_arr, temperature, outside_ahu, low, high, mode, oat_c):
        outside = outside_ahu[self.zone_ahu]
        mean_oat = float(np.mean(outside_ahu))
        free = self._free_drift(temperature, outside, mode)

        z_feats = np.column_stack([
            np.clip((temperature - low) / 2.0, -5.0, 5.0),
            np.clip((high - temperature) / 2.0, -5.0, 5.0),
            np.clip(free / 2.0, -3.0, 3.0),
            np.clip((outside - temperature) / 20.0, -5.0, 5.0),
            np.clip((self.slow_temperature - temperature) / 5.0, -5.0, 5.0),
            np.clip(self.model_error, 0.0, 2.0),
            np.clip(self.residual / 2.0, -2.0, 2.0),
            np.log(np.clip(self.theta[:, 5], 1e-3, 10.0)),
            np.log1p(np.clip(self.zone_area, 0.0, 1e5)) / 5.0,
        ]).astype(np.float32)
        z_feats = np.nan_to_num(z_feats, nan=0.0, posinf=5.0, neginf=-5.0)
        z_mean = z_feats.mean(axis=0)
        z_max = z_feats.max(axis=0)

        hour = self._hour(obs_arr)
        s_idx = self.field_index.get('hod_sin_000')
        c_idx = self.field_index.get('hod_cos_000')
        hod_sin = float(obs_arr[s_idx]) if s_idx is not None else math.sin(hour * math.pi / 12.0)
        hod_cos = float(obs_arr[c_idx]) if c_idx is not None else math.cos(hour * math.pi / 12.0)

        c_now = float(obs_arr[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else float(mode)
        c_soon = float(obs_arr[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else c_now
        hours_to_start = ((self.start_hour - hour) % 24.0) / 24.0
        occ_raw = float(obs_arr[self.occupancy_index]) if self.occupancy_index is not None else 0.0
        occ_norm = math.log1p(max(occ_raw, 0.0)) / 5.0 if np.isfinite(occ_raw) else 0.0
        water_obs = self._temperature(obs_arr, self.water_sensor, 'supply_water_temperature_sensor', 340.0)
        heat_recency = math.exp(-max(0, self.step_count - self.last_heating_step) / 144.0)

        g_feats = np.array([
            hod_sin, hod_cos,
            np.clip((mean_oat - 290.0) / 15.0, -3.0, 3.0),
            np.clip((mean_oat - self._param_oat_ema) / 5.0, -3.0, 3.0),
            c_now, c_soon, hours_to_start, occ_norm,
            np.clip((water_obs - 330.0) / 20.0, -3.0, 3.0),
            heat_recency,
        ], dtype=np.float32)

        ds_idx = self.field_index.get('dow_sin_000')
        dc_idx = self.field_index.get('dow_cos_000')
        if ds_idx is not None and dc_idx is not None:
            dow_sin, dow_cos = float(obs_arr[ds_idx]), float(obs_arr[dc_idx])
        else:
            ang = 2.0 * math.pi * ((self.step_count / 12.0) % 168.0) / 168.0
            dow_sin, dow_cos = math.sin(ang), math.cos(ang)
        d_oat_30m = float(np.clip((oat_c - self._param_oat_hist[0]) / 5.0, -3.0, 3.0))

        g_ex3 = np.array([dow_sin, dow_cos, d_oat_30m], dtype=np.float32)
        s31 = np.concatenate([z_mean, z_max, g_feats, g_ex3]).astype(np.float32)
        return np.nan_to_num(s31, nan=0.0, posinf=5.0, neginf=-5.0)

    def _native_action(self, kind, value, low, high):
        if kind == 'supply_water_temperature_setpoint':
            steps_since_heat = self.step_count - self.last_heating_step
            if self._safety_interlock_active:
                active_w = max(345.0, float(self._desired_active_water))
                self._water_target_smooth = active_w
                value = active_w
            elif steps_since_heat <= 2:
                # Active heating demand or reheat > 10W on current/previous step: fast upward attack
                active_w = float(self._desired_active_water)
                self._water_target_smooth = active_w
                value = active_w
            else:
                # Smooth climate-aware warm-idling decay (replaces hard 72h 345K lock in mild weather)
                cold_gate = compute_climate_sigmoid(self._cur_oat_c, center_c=11.0, width_c=3.0)
                if steps_since_heat < self.HOLD_STEPS:
                    # Freezing weather keeps ~343-345K across 72h; mild weather decays after 1h idle
                    mild_decay = math.exp(-max(0, steps_since_heat - 12) / 36.0)
                    hold_weight = cold_gate + (1.0 - cold_gate) * mild_decay
                else:
                    hold_weight = 0.0

                idle_base = 310.0 + (self._desired_active_water - 310.0) * hold_weight
                idle_target = float(np.clip(idle_base + 15.0 * float(self._cur_u[3]), 310.0, 350.0))
                alpha_w = 0.12 if idle_target < self._water_target_smooth else 0.50
                self._water_target_smooth = (1.0 - alpha_w) * self._water_target_smooth + alpha_w * idle_target
                value = float(self._water_target_smooth)
            return TransferPolicy._native_action(self, kind, value, low, high)
        return super()._native_action(kind, value, low, high)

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
        mean_oat = float(np.mean(outside_ahu)) if outside_ahu.size else 288.15
        oat_c = mean_oat - 273.15
        self._cur_oat_c = oat_c
        self._param_oat_ema = mean_oat if self._param_oat_ema is None else (0.98 * self._param_oat_ema + 0.02 * mean_oat)
        self._param_oat_hist.append(oat_c)

        # 1. Baseline OAT-adaptive preconditioning & defaults before ParameterActor modulation
        base_precond = float(np.clip(1.25 - oat_c / 16.0, 0.85, 2.35))
        self.parameters['precondition_hours'] = base_precond
        self.parameters['comfort_margin'] = self._base_margin_param
        self._dynamic_empty_confirm_h = float(self.EMPTY_CONFIRMATION_HOURS)

        # Estimate delay-filtered temperature cleanly (same causal filter as TransferPolicy)
        temperature = observed.copy()
        if self.history and int(self.parameters['observation_delay']) == 1:
            last = self.history[-1]
            drift = self._free_drift(observed, last['outside'], last['mode'])
            gain = self.theta[:, 5] / 1000.0
            temperature = (observed + drift + gain * (last['conductance'] * last['supply'] + last['reheat'])) / (
                1.0 + gain * last['conductance'])
            temperature = np.clip(temperature, observed - 8.0, observed + 8.0)

        low_raw, high_raw, now_flag, soon_flag = self._raw_comfort_low_high(obs_arr)

        # 2. Optional Parameter-Space AWR Actor Inference (Zero-Init Identity + EMA smoothing)
        if self._param_actors and torch is not None:
            s31 = self._extract_param_state(obs_arr, temperature, outside_ahu, low_raw, high_raw, now_flag, oat_c)
            st = torch.tensor(s31, dtype=torch.float32, device=self._param_dev).unsqueeze(0)
            with torch.no_grad():
                preds = np.stack([net(st).squeeze(0).cpu().numpy() for net in self._param_actors], axis=0)
            u_mean = np.mean(preds, axis=0).astype(np.float32)
            if len(preds) > 1:
                u_std = np.std(preds, axis=0).astype(np.float32)
                u_mean = u_mean * np.exp(-1.5 * u_std)
            self._cur_u = 0.35 * np.clip(u_mean, -1.0, 1.0) + 0.65 * self._cur_u
        else:
            self._cur_u = np.zeros(PARAM_OUT_DIM, dtype=np.float32)

        # Apply bounded physical parameter shifts
        self.parameters['precondition_hours'] = float(np.clip(base_precond + 0.75 * float(self._cur_u[0]), 0.75, 2.50))
        self._dynamic_empty_confirm_h = float(np.clip(
            float(self.EMPTY_CONFIRMATION_HOURS) + 1.00 * float(self._cur_u[1]), 0.75, 2.50))
        self.parameters['comfort_margin'] = float(np.clip(
            self._base_margin_param + 0.06 * float(self._cur_u[2]), 0.05, 0.20))

        # Recompute un-dampened safety floor after parameter modulation
        low_safety, _, now_s, soon_s = self._raw_comfort_low_high(obs_arr)
        heat_needed = float(np.sum(np.maximum(low_safety - observed, 0.0)))
        self._heat_impulse = 0.94 * self._heat_impulse + 0.06 * heat_needed

        # 3. One-Way Physics Safety Interlock (un-dampened by recovery_steps!)
        self._safety_interlock_active = bool((now_s or soon_s) and np.any(observed < low_safety - 0.15))
        base_hw = float(self.parameters.get('hot_water_target', self._base_hot_water_param))
        if self._safety_interlock_active:
            self._desired_active_water = max(345.0, base_hw)
        else:
            self._desired_active_water = float(np.clip(base_hw + 8.0 * float(self._cur_u[3]), 335.0, 350.0))

        return super().get_action(obs_arr)


if ThermalAugmentedV3Policy is not None:
    class SmoothThermalAugmentedV3Policy(SmoothEmptyDayConsistentPolicy, ThermalAugmentedV3Policy):
        """Full Unified Policy: Stage 1 18D Neural Thermal Drift + Smooth Base + Parameter-Space AWR."""

        name = 'smooth_thermal_v3_param_awr'

        def __init__(self, building_meta_data, action_spec=None, parameters=None,
                     thermal_nets=None, alpha_nn=0.5, param_actor=None, param_dev=None, dev=None):
            use_dev = dev or param_dev or (
                torch.device('cuda' if torch.cuda.is_available() else 'cpu') if torch is not None else None
            )
            self._init_smooth_config(param_actor=param_actor, param_dev=param_dev or use_dev)
            ThermalAugmentedV3Policy.__init__(
                self, building_meta_data, action_spec, parameters,
                thermal_nets=thermal_nets, alpha_nn=alpha_nn, dev=use_dev,
            )

        def get_action(self, obs):
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            self._cur_ctx = self._extract_ctx_v3(obs_arr)
            act = SmoothEmptyDayConsistentPolicy.get_action(self, obs_arr)
            self._prev_ctx = self._cur_ctx
            return act
else:  # pragma: no cover
    SmoothThermalAugmentedV3Policy = None


class SmoothClimateGatedPolicy:
    """Smooth Sigmoid Climate Gating Wrapper supporting official Kaggle hybrid dict actions."""

    def __init__(self, base_policy, residual_policy=None, center_temp_c=10.0, transition_width_c=2.5):
        self.base_policy = base_policy
        self.residual_policy = residual_policy
        self.center_temp_c = float(center_temp_c)
        self.transition_width_c = float(transition_width_c)

    def reset(self):
        if hasattr(self.base_policy, 'reset'):
            self.base_policy.reset()
        if self.residual_policy is not None and hasattr(self.residual_policy, 'reset'):
            self.residual_policy.reset()

    def compute_climate_alpha(self, oat_c):
        return compute_climate_sigmoid(oat_c, center_c=self.center_temp_c, width_c=self.transition_width_c)

    def get_action(self, obs):
        base_act = self.base_policy.get_action(obs)
        if self.residual_policy is None:
            return base_act

        res_act = self.residual_policy.get_action(obs)
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        outside_obs = getattr(self.base_policy, 'outside_obs', [])
        if outside_obs and hasattr(self.base_policy, '_temperature'):
            outside_ahu = np.array([
                self.base_policy._temperature(obs_arr, index, 'outside_air_temperature_sensor', 290.0)
                for index in outside_obs
            ])
            oat_c = float(np.mean(outside_ahu)) - 273.15
        else:
            oat_c = 15.0

        alpha = self.compute_climate_alpha(oat_c)

        # Official Kaggle simulator dict action format
        if isinstance(base_act, dict) and isinstance(res_act, dict):
            bc = np.asarray(base_act['continuous_action'], dtype=np.float32)
            rc = np.asarray(res_act['continuous_action'], dtype=np.float32)
            bd = np.asarray(base_act['discrete_action'], dtype=np.int32)
            rd = np.asarray(res_act['discrete_action'], dtype=np.int32)

            out_c = ((1.0 - alpha) * bc + alpha * rc).astype(np.float32)
            # Water loop channels always follow residual optimization unless safety interlock fires
            for idx_attr in ('water_indices', 'valve_indices'):
                idxs = getattr(self.base_policy, idx_attr, [])
                if len(idxs):
                    out_c[idxs] = rc[idxs]
            p_idxs = getattr(self.base_policy, 'pressure_indices', [])
            n_ahus = getattr(self.base_policy, 'num_ahus', len(p_idxs))
            if len(p_idxs) > n_ahus:
                out_c[p_idxs[n_ahus:]] = rc[p_idxs[n_ahus:]]

            interlock = bool(
                getattr(self.base_policy, '_safety_interlock_active', False)
                or getattr(self.residual_policy, '_safety_interlock_active', False)
            )
            if interlock:
                for w_idx in getattr(self.base_policy, 'water_indices', []):
                    out_c[w_idx] = max(float(bc[w_idx]), float(rc[w_idx]))

            out_d = rd.copy() if alpha >= 0.5 else bd.copy()
            if len(out_d) > 0:
                out_d[-1] = max(int(bd[-1]), int(rd[-1]))
            return {
                'continuous_action': np.clip(out_c, -1.0, 1.0).astype(np.float32),
                'discrete_action': out_d.astype(np.int32),
            }

        # Fallback for 4D flat vector tests
        combined_act = np.copy(res_act)
        if len(base_act) >= 4 and len(res_act) >= 4:
            combined_act[:3] = (1.0 - alpha) * base_act[:3] + alpha * res_act[:3]
            combined_act[3] = res_act[3]
        return combined_act
