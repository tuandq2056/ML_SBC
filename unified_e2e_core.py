"""Unified E2E Core: Stage 1 (v2_17f) + Stage 2 Counterfactual IQL-Spline-Warp (12+14 feats).

Combines all team breakthroughs into one cohesive, zero-leak module:
1. Scale-invariant DeepSets (U_ZONE_DIM=12, U_GLOBAL_DIM=14) matching Data v2 schema.
2. DAWN Actor (no LayerNorm on Actor trunk/zone_enc) + Bounded RationalQuadraticWarp1D.
3. Unclamped Water Target (removes 72h 345K hard clamp unless zone < low - 0.15K) +
   Soft-Margin Comfort Shield (0.05) + Test-time Ensemble Variance Gating (Dodeja).
4. Exact MRO parity with ThermalAugmentedV2Policy when actors=[] or at init.
5. Spawn-safe parallel CPU workers for Co-Adapted Stage-1 replay & 7-day OOF/Blind eval.
"""
from collections import deque
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from physics_foundation import TransferPolicy
from thermal_residual_net import (
    ThermalResidualResNet,
    ThermalAugmentedV2Policy,
)
from warp_resip import (
    RationalQuadraticWarp1D,
    extract_warp_state,
)

U_ZONE_DIM = 12    # 9 core + [zone_ua_norm, dT_30m, temp_spread_ahu]
U_GLOBAL_DIM = 14  # 10 core + [dow_sin, dow_cos, d_oat_30m, prev_viol_flag]
U_ACT_DIM = 4      # [sat, press, recirc, water]


class UnifiedWarpActor(nn.Module):
    """DAWN-style DeepSets Spline-Warp Actor (no Actor LayerNorm) on 12+14 POMDP features."""

    def __init__(self, zone_dim=U_ZONE_DIM, global_dim=U_GLOBAL_DIM,
                 hidden=128, action_dim=U_ACT_DIM, num_bins=8,
                 min_std=0.02, max_std=0.18):
        super().__init__()
        self.action_dim = action_dim
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.warp = RationalQuadraticWarp1D(num_bins=num_bins)
        n_spline = self.warp.num_params_per_dim

        # DAWN (2026): omit LayerNorm on Actor to avoid gradient shrinkage & Identity lock
        self.zone_enc = nn.Sequential(
            nn.Linear(zone_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        ctx_dim = hidden * 2 + global_dim + action_dim
        self.trunk = nn.Sequential(
            nn.Linear(ctx_dim, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
        )
        self.spline_head = nn.Linear(256, action_dim * n_spline)
        self.gate_head = nn.Linear(256, action_dim)
        self.std_head = nn.Linear(256, action_dim)

        nn.init.zeros_(self.spline_head.weight)
        nn.init.zeros_(self.spline_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -2.0)
        nn.init.zeros_(self.std_head.weight)
        nn.init.constant_(self.std_head.bias, -1.2)

    def _encode(self, z_feats, z_mask, g_feats, x_base):
        h = self.zone_enc(z_feats) * z_mask
        denom = z_mask.sum(dim=1).clamp(min=1.0)
        z_mean = h.sum(dim=1) / denom
        z_max = h.masked_fill(z_mask.expand_as(h) < 0.5, -1e9).max(dim=1).values
        z_max = torch.where(denom > 0, z_max, torch.zeros_like(z_max))

        me_mean = (z_feats[:, :, 5:6] * z_mask).sum(dim=1) / denom
        unc_scale = torch.clamp((me_mean - 0.04) / 0.16, min=0.25, max=1.0)

        ctx = torch.cat([z_mean, z_max, g_feats, x_base], dim=-1)
        feat = self.trunk(ctx)
        raw_spline = self.spline_head(feat).view(-1, self.action_dim, self.warp.num_params_per_dim)
        gate = unc_scale * torch.sigmoid(self.gate_head(feat))
        std = self.min_std + (self.max_std - self.min_std) * torch.sigmoid(self.std_head(feat))
        return raw_spline, gate, std

    def forward(self, z_feats, z_mask, g_feats, x_base, n_antithetic=4):
        raw_spline, gate, std = self._encode(z_feats, z_mask, g_feats, x_base)
        if n_antithetic <= 0:
            x_warped, _, log_det = self.warp(x_base, raw_spline, gate=gate.unsqueeze(-1))
            return x_warped, gate, log_det, std

        B_sz = x_base.shape[0]
        nodes = torch.tensor([0.3, 0.8, 1.5], device=x_base.device, dtype=x_base.dtype).view(1, 3, 1)
        headroom = (self.warp.B - 1e-4 - x_base.abs()).clamp(min=0.0).unsqueeze(1)
        deltas = torch.minimum(std.unsqueeze(1) * nodes, headroom)
        x_pre = torch.cat([x_base.unsqueeze(1) + deltas, x_base.unsqueeze(1) - deltas], dim=1)
        rs_exp = raw_spline.unsqueeze(1).expand(B_sz, 6, -1, -1)
        gt_exp = gate.unsqueeze(1).unsqueeze(-1).expand(B_sz, 6, -1, -1)
        _, y_raw_mc, log_det_mc = self.warp(x_pre, rs_exp, gate=gt_exp)
        return y_raw_mc.mean(dim=1).clamp(-1.0, 1.0), gate, log_det_mc.mean(dim=1), std

    def log_prob(self, z_feats, z_mask, g_feats, x_base, y_data):
        raw_spline, gate, std = self._encode(z_feats, z_mask, g_feats, x_base)
        x_pre, log_det_inv = self.warp.inverse(y_data, raw_spline, gate=gate.unsqueeze(-1))
        z_norm = (x_pre - x_base) / std
        log_p0 = (-0.5 * (z_norm.pow(2) + 2.0 * torch.log(std) + math.log(2.0 * math.pi))).sum(dim=-1)
        return log_p0 + log_det_inv, gate, log_det_inv, std


class UnifiedValueNet(nn.Module):
    """IQL State Value Net V(s) on 12+14 POMDP features (LayerNorm retained for Critic stability)."""

    def __init__(self, zone_dim=U_ZONE_DIM, global_dim=U_GLOBAL_DIM, hidden=128):
        super().__init__()
        self.zone_enc = nn.Sequential(
            nn.Linear(zone_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.v_net = nn.Sequential(
            nn.Linear(hidden * 2 + global_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, z_feats, z_mask, g_feats):
        h = self.zone_enc(z_feats) * z_mask
        denom = z_mask.sum(dim=1).clamp(min=1.0)
        z_mean = h.sum(dim=1) / denom
        z_max = h.masked_fill(z_mask.expand_as(h) < 0.5, -1e9).max(dim=1).values
        z_max = torch.where(denom > 0, z_max, torch.zeros_like(z_max))
        return self.v_net(torch.cat([z_mean, z_max, g_feats], dim=-1))


class _UnifiedCriticHead(nn.Module):
    def __init__(self, zone_dim=U_ZONE_DIM, global_dim=U_GLOBAL_DIM,
                 hidden=128, action_dim=U_ACT_DIM):
        super().__init__()
        self.zone_enc = nn.Sequential(
            nn.Linear(zone_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.q_net = nn.Sequential(
            nn.Linear(hidden * 2 + global_dim + action_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, z_feats, z_mask, g_feats, x_eff):
        h = self.zone_enc(z_feats) * z_mask
        denom = z_mask.sum(dim=1).clamp(min=1.0)
        z_mean = h.sum(dim=1) / denom
        z_max = h.masked_fill(z_mask.expand_as(h) < 0.5, -1e9).max(dim=1).values
        z_max = torch.where(denom > 0, z_max, torch.zeros_like(z_max))
        return self.q_net(torch.cat([z_mean, z_max, g_feats, x_eff], dim=-1))


class UnifiedTwinCritic(nn.Module):
    """IQL Twin Critics Q1(s, a), Q2(s, a) with LayerNorm."""

    def __init__(self, zone_dim=U_ZONE_DIM, global_dim=U_GLOBAL_DIM,
                 hidden=128, action_dim=U_ACT_DIM):
        super().__init__()
        self.q1 = _UnifiedCriticHead(zone_dim, global_dim, hidden, action_dim)
        self.q2 = _UnifiedCriticHead(zone_dim, global_dim, hidden, action_dim)

    def forward(self, z_feats, z_mask, g_feats, x_eff):
        return self.q1(z_feats, z_mask, g_feats, x_eff), self.q2(z_feats, z_mask, g_feats, x_eff)


class UnifiedE2EPolicy(ThermalAugmentedV2Policy):
    """Stage 1 Thermal (v2_17f) + Stage 2 Counterfactual IQL-Warp + Soft Shield + Water Reset.

    Exact MRO guarantee: with actors=[] (or at zero init), outputs match
    ThermalAugmentedV2Policy bit-for-bit (`diff = 0.00000000`).
    """
    name = 'unified_e2e_v2'

    def __init__(self, building_meta_data, action_spec=None, parameters=None,
                 thermal_nets=None, alpha_nn=0.5, actors=None, action_modifier=None,
                 dev=None, smooth_alpha=0.5, soft_shield_margin=0.05,
                 target_water_only=False, ens_unc_beta=6.0):
        self._actors = actors if isinstance(actors, (list, tuple)) else ([actors] if actors is not None else [])
        self._action_modifier = action_modifier
        self._actor_dev = dev or torch.device('cpu')
        self._smooth_alpha = float(smooth_alpha)
        self._soft_shield_margin = float(soft_shield_margin)
        self._target_water_only = bool(target_water_only)
        self._ens_unc_beta = float(ens_unc_beta)
        super().__init__(
            building_meta_data, action_spec, parameters,
            thermal_nets=thermal_nets, alpha_nn=alpha_nn, dev=dev
        )

    def reset(self):
        super().reset()
        self._oat_ema = None
        self._last_transition = None
        self._last_gate = np.zeros(U_ACT_DIM, dtype=np.float32)
        self._prev_delta_x = np.zeros(U_ACT_DIM, dtype=np.float32)
        self._prev_viol_flag = 0.0
        self._shield_checks = 0
        self._shield_hits = 0

    def _ahu_step_metrics(self, group, temperature, free, low, high, outside, choice):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        inside = float(np.average(t, weights=self.zone_area[group]))
        supply, conductance, reheat = choice['supply'], choice['conductance'], choice['reheat']
        predicted = (t + d + response * (conductance * supply + reheat) / 1000.0) / (
            1.0 + response * conductance / 1000.0)
        violation = np.maximum(lo - predicted, 0.0) + np.maximum(predicted - hi, 0.0)
        thermal_penalty = float(np.sum(violation + 2.0 * violation ** 2))
        if choice['run'] == 0:
            obj = float(self.parameters['comfort_cost']) * thermal_penalty
        else:
            flow = conductance / self.AIR_CAPACITY
            mixed = choice['recirc'] * inside + (1.0 - choice['recirc']) * outside
            fan = float(flow.sum()) * choice['pressure'] * (2.0 - choice['recirc']) / 0.9
            chiller = float((flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0)).sum()) / 3.5
            gas = float(reheat.sum())
            obj = fan + chiller + float(self.parameters['gas_cost_ratio']) * gas + float(self.parameters['comfort_cost']) * thermal_penalty
        return thermal_penalty, float(obj)

    def _reproject_ahu(self, group, temperature, free, low, high, max_flow, outside, water,
                       setpoint_w, pressure_w, recirc_w):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))

        mixed = recirc_w * inside + (1.0 - recirc_w) * outside
        supply = min(mixed, setpoint_w)
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need / (self.AIR_CAPACITY * np.maximum(hi - supply, 0.05))
        heating_flow = heat_need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5))

        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * max(water - supply, 0.0)
        maximum_heating_flow = maximum_water_heat / (self.AIR_CAPACITY * max(self.MAX_DISCHARGE_K - supply, 0.1))
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)

        pressure_ratio = math.sqrt(pressure_w / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity * pressure_ratio), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity * pressure_ratio
        conductance = flow * self.AIR_CAPACITY

        water_gap = max(water - supply, 0.0)
        wanted_reheat = np.maximum(
            (lo - t - d) * 1000.0 / response + conductance * (lo - supply), 0.0)
        reheat_limit = np.minimum(
            conductance * max(self.MAX_DISCHARGE_K - supply, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap)
        reheat = np.minimum(wanted_reheat, reheat_limit)
        return {
            'run': 1, 'pressure': float(pressure_w), 'setpoint': float(setpoint_w),
            'recirc': float(recirc_w), 'damper': dampers, 'conductance': conductance,
            'supply': np.full(group.size, supply), 'reheat': reheat,
        }

    def get_action(self, obs):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        # MRO: establish Stage 1 v2 context BEFORE _learn() and _free_drift()!
        self._cur_ctx = self._extract_ctx_v2(obs_arr)
        observed = self._zone_temperatures(obs_arr)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()
        self._learn(observed)

        outside_ahu = np.array([
            self._temperature(obs_arr, index, 'outside_air_temperature_sensor', 290.0)
            for index in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu]
        mode = bool(obs_arr[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True

        temperature = observed.copy()
        if self.history and int(self.parameters['observation_delay']) == 1:
            last = self.history[-1]
            drift = self._free_drift(observed, last['outside'], last['mode'])
            gain = self.theta[:, 5] / 1000.0
            temperature = (observed + drift + gain * (last['conductance'] * last['supply'] + last['reheat'])) / (
                1.0 + gain * last['conductance'])
            temperature = np.clip(temperature, observed - 8.0, observed + 8.0)

        low, high, mode = self._band(obs_arr, temperature)
        z9, g10, self._oat_ema, _, _, free = extract_warp_state(
            self, obs_arr, temperature, low, high, mode, self._oat_ema)

        # Build 12+14 Data v2 RL features causally from _cur_ctx
        extra6 = self._cur_ctx[3]  # [n_zones, 6]: ua_norm, dT_30m, spread, dow_sin, dow_cos, d_oat_30m
        z_f = np.hstack([z9, extra6[:, :3]]).astype(np.float32)
        g_ex4 = np.array([
            float(extra6[0, 3]), float(extra6[0, 4]), float(extra6[0, 5]), float(self._prev_viol_flag)
        ], dtype=np.float32)
        g_f = np.concatenate([g10, g_ex4]).astype(np.float32)

        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            flow_reading = obs_arr[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(flow_reading) & (flow_reading > 0.0), flow_reading, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)

        water_observed = self._temperature(obs_arr, self.water_sensor, 'supply_water_temperature_sensor', 340.0)
        if np.any(temperature + free < low):
            self.last_heating_step = self.step_count
        recent_heat = self.step_count - self.last_heating_step < 24
        water_available = water_observed

        base_choices = []
        any_reheat_10 = False
        for i, group in enumerate(self.groups):
            if not group.size:
                base_choices.append(None)
                continue
            c = self._choose_ahu(group, temperature, free, low, high, max_flow,
                                 float(outside_ahu[i]), float(water_available))
            base_choices.append(c)
            if np.any(c['reheat'] > 10.0):
                any_reheat_10 = True

        if any_reheat_10:
            self.last_heating_step = self.step_count
        hold_steps = getattr(self, 'HOLD_STEPS', 24)
        hold_active = self.step_count - self.last_heating_step < hold_steps
        base_water_target = float(self.parameters['hot_water_target']) if (recent_heat or any_reheat_10 or hold_active) else 310.0

        active_indices = [i for i, c in enumerate(base_choices) if c is not None and c['run'] == 1]
        if active_indices:
            weights = np.array([self.zone_area[self.groups[i]].sum() for i in active_indices], dtype=float)
            weights /= max(weights.sum(), 1e-8)
            sat_b = sum(w * base_choices[i]['setpoint'] for w, i in zip(weights, active_indices))
            press_b = sum(w * base_choices[i]['pressure'] for w, i in zip(weights, active_indices))
            recirc_b = sum(w * base_choices[i]['recirc'] for w, i in zip(weights, active_indices))
        else:
            sat_b, press_b, recirc_b = 305.0, 0.0, 0.7

        x_base = np.array([
            np.clip((sat_b - 295.0) / 10.0, -1.0, 1.0),
            np.clip((press_b - 1000.0) / 1000.0, -1.0, 1.0),
            np.clip((recirc_b - 0.5) / 0.5, -1.0, 1.0),
            np.clip((base_water_target - 330.0) / 20.0, -1.0, 1.0),
        ], dtype=np.float32)

        gate_val = np.zeros(U_ACT_DIM, dtype=np.float32)
        if self._action_modifier is not None:
            x_eff = self._action_modifier(self.step_count, z_f, g_f, x_base)
        elif self._actors:
            zt = torch.tensor(z_f, dtype=torch.float32, device=self._actor_dev).unsqueeze(0)
            zm = torch.ones((1, z_f.shape[0], 1), dtype=torch.float32, device=self._actor_dev)
            gt = torch.tensor(g_f, dtype=torch.float32, device=self._actor_dev).unsqueeze(0)
            xb = torch.tensor(x_base, dtype=torch.float32, device=self._actor_dev).unsqueeze(0)
            with torch.no_grad():
                outs = [net(zt, zm, gt, xb) for net in self._actors]
            xs = np.stack([o[0].squeeze(0).cpu().numpy() for o in outs], axis=0)
            x_raw = xs.mean(axis=0).astype(np.float32)
            # Dodeja test-time epistemic uncertainty shrinking when ensemble disagrees
            if len(self._actors) > 1 and self._ens_unc_beta > 0:
                ens_std = xs.std(axis=0)
                unc_w = np.exp(-self._ens_unc_beta * ens_std).astype(np.float32)
                x_raw = x_base + unc_w * (x_raw - x_base)
            gate_val = np.mean([o[1].squeeze(0).cpu().numpy() for o in outs], axis=0).astype(np.float32)
            raw_dx = x_raw - x_base
            if not np.allclose(raw_dx, 0.0, atol=1e-7):
                sm_dx = self._smooth_alpha * raw_dx + (1.0 - self._smooth_alpha) * self._prev_delta_x
                self._prev_delta_x = sm_dx
                x_eff = np.clip(x_base + sm_dx, -1.0, 1.0).astype(np.float32)
            else:
                self._prev_delta_x = np.zeros(U_ACT_DIM, dtype=np.float32)
                x_eff = x_base.copy()
        else:
            x_eff = x_base.copy()

        if self._target_water_only:
            x_eff = np.array([x_base[0], x_base[1], x_base[2], x_eff[3]], dtype=np.float32)

        delta_x = x_eff - x_base
        if np.allclose(delta_x, 0.0, atol=1e-7):
            water_target = base_water_target
        else:
            # Unclamped Dodeja Water: allow RL to break 72h 345K hold unless cold risk (< low - 0.15K)
            water_target = float(np.clip(330.0 + 20.0 * float(x_eff[3]), 310.0, 350.0))
            if self._action_modifier is None and np.any(temperature + free < low - 0.15):
                water_target = max(water_target, base_water_target)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.n_zones)
        supply = outside.copy()
        reheat = np.zeros(self.n_zones)

        for i, group in enumerate(self.groups):
            c = base_choices[i]
            if c is None:
                continue
            if c['run'] == 1 and not self._target_water_only and not np.allclose(delta_x[:3], 0.0, atol=1e-7):
                sat_w = float(np.clip(c['setpoint'] + 10.0 * float(delta_x[0]), 285.0, 305.0))
                press_w = float(np.clip(c['pressure'] + 1000.0 * float(delta_x[1]), self.MIN_PRESSURE, self.DESIGN_PRESSURE))
                recirc_w = float(np.clip(c['recirc'] + 0.5 * float(delta_x[2]), 0.0, self.MAX_RECIRCULATION))
                c_w = self._reproject_ahu(
                    group, temperature, free, low, high, max_flow,
                    float(outside_ahu[i]), float(water_available), sat_w, press_w, recirc_w)
                if self._soft_shield_margin < 1e6 and self._action_modifier is None:
                    self._shield_checks += 1
                    pen_b, _ = self._ahu_step_metrics(group, temperature, free, low, high, float(outside_ahu[i]), c)
                    pen_w, obj_w = self._ahu_step_metrics(group, temperature, free, low, high, float(outside_ahu[i]), c_w)
                    if (not np.isfinite(obj_w)) or (pen_w > pen_b + self._soft_shield_margin):
                        self._shield_hits += 1
                    else:
                        c = c_w
                else:
                    c = c_w

            discrete[i] = c['run']
            continuous[self.temp_indices[i]] = TransferPolicy._native_action(
                self, f'{self.ahu_ids[i]}_supply_air_temperature_setpoint', c['setpoint'], 285.0, 305.0)
            continuous[self.pressure_indices[i]] = TransferPolicy._native_action(
                self, f'{self.ahu_ids[i]}_supply_air_static_pressure_setpoint', c['pressure'], 0.0, 2000.0)
            continuous[self.recirculation_indices[i]] = TransferPolicy._native_action(
                self, f'{self.ahu_ids[i]}_recirculation_percentage_command', c['recirc'], 0.0, 1.0)
            continuous[self.damper_indices[group]] = TransferPolicy._native_action(
                self, 'supply_air_damper_percentage_command', c['damper'], 0.0, 1.0)
            conductance[group] = c['conductance']
            supply[group] = c['supply']
            reheat[group] = c['reheat']

        if np.any(reheat > 10.0):
            self.last_heating_step = self.step_count

        valve_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_available - supply, 1.0))
        pressure_water = float(np.clip(np.max(valve_need) ** 2 * 1.05, 0.0, 20.0))
        if pressure_water > 1e-8:
            valves = np.clip(valve_need / math.sqrt(pressure_water), 0.0, 1.0)
            discrete[-1] = 1
        else:
            valves = np.zeros(self.n_zones)

        continuous[self.valve_indices] = TransferPolicy._native_action(
            self, 'reheat_valve_percentage_command', valves, 0.0, 1.0)
        if self.water_indices:
            continuous[self.water_indices[0]] = TransferPolicy._native_action(
                self, 'supply_water_temperature_setpoint', water_target, 310.0, 350.0)
        if len(self.pressure_indices) > self.num_ahus:
            continuous[self.pressure_indices[-1]] = TransferPolicy._native_action(
                self, 'differential_pressure_setpoint', pressure_water, 0.0, 20.0)

        actual_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * math.sqrt(pressure_water) * valves * np.maximum(water_available - supply, 0.0),
            conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0))
        self.history.append({'conductance': conductance, 'supply': supply,
                             'reheat': actual_reheat, 'outside': outside.copy(),
                             'mode': mode, 'slow': self.slow_temperature.copy()})
        self.slow_temperature += (temperature - self.slow_temperature) / 48.0
        self.previous_observed = observed.copy()
        self.step_count += 1
        self._prev_ctx = self._cur_ctx
        self._prev_viol_flag = float(mode and np.any((observed < low - 0.05) | (observed > high + 0.05)))
        self._last_transition = (z_f, g_f, x_base, x_eff)
        self._last_gate = gate_val

        action = {'continuous_action': np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                  'discrete_action': discrete.astype(np.int32)}
        self.last_action = action
        return action


def _load_mod_explicit(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def collect_coadapted_worker(args):
    """Collect 7-day On-Manifold Stage-1 Anchor + Ortho-Block Replay on 1 scenario."""
    work_dir, data_root, sc_str, s1_ckpt, s1_dim, alpha_nn, steps, block_steps, seed = args
    torch.set_num_threads(1)
    for p in [data_root, work_dir]:
        if p:
            while p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
    os.chdir(data_root)

    _load_mod_explicit('physics_foundation', Path(work_dir) / 'physics_foundation.py')
    trn = _load_mod_explicit('thermal_residual_net', Path(work_dir) / 'thermal_residual_net.py')
    ue = _load_mod_explicit('unified_e2e_core', Path(work_dir) / 'unified_e2e_core.py')
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data

    cpu_dev = torch.device('cpu')
    s1_net = trn.ThermalResidualResNet(in_dim=s1_dim).to(cpu_dev)
    s1_net.load_state_dict(torch.load(s1_ckpt, map_location=cpu_dev, weights_only=True))
    s1_net.eval()

    sc_path = Path(sc_str)
    bldg, sc_key = sc_path.parts[-2], f'{sc_path.parts[-2]}/{sc_path.parts[-1]}'
    rng = np.random.default_rng(seed)

    def _roll(mode):
        env = load_hybrid_environment(sc_path / 'config.gin')
        obs, _ = env.reset()
        meta = create_building_meta_data(env, sc_path)
        state_ref = {'axis': 3, 'delta': 0.0, 'tag': 'anchor_stage1'}

        def _mod(step_cnt, z_f, g_f, xb):
            if step_cnt % block_steps == 0:
                # 50% water focus (biggest tested headroom), 50% AHU 3-axis ortho
                ax = 3 if rng.random() < 0.50 else int(rng.integers(0, 3))
                state_ref['axis'] = ax
                state_ref['tag'] = ['ortho_sat', 'ortho_press', 'ortho_recirc', 'ortho_water'][ax]
                if ax == 0:
                    state_ref['delta'] = float(rng.uniform(-0.25, 0.25))
                elif ax == 1:
                    state_ref['delta'] = float(rng.uniform(-0.35, 0.25))
                elif ax == 2:
                    state_ref['delta'] = float(rng.uniform(-0.45, 0.30))
                else:
                    state_ref['delta'] = float(rng.uniform(-0.80, 0.05))
            x = xb.copy()
            ax = state_ref['axis']
            if ax < 3 and xb[1] <= -0.99:
                return x
            x[ax] = float(np.clip(x[ax] + state_ref['delta'], -1.0, 1.0))
            return x

        pol = ue.UnifiedE2EPolicy(
            meta, env.action_spec(), thermal_nets=[s1_net], alpha_nn=alpha_nn,
            actors=[], action_modifier=(None if mode == 'anchor' else _mod), dev=cpu_dev,
        )
        zl, gl, xbl, xel, rl, tags = [], [], [], [], [], []
        for _ in range(steps):
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            act = pol.get_action(obs_arr)
            zf, gf, xb, xe = pol._last_transition
            obs, r, _, _, _ = env.step(act)
            zl.append(zf); gl.append(gf); xbl.append(xb); xel.append(xe)
            rl.append(float(r)); tags.append(state_ref['tag'])
        return zl, gl, xbl, xel, rl, tags

    anc = _roll('anchor')
    ort = _roll('ortho')
    return {'bldg': bldg, 'scenario': sc_key, 'anc': anc, 'ort': ort}


def eval_unified_worker(args):
    """Evaluate UnifiedE2EPolicy (Stage 1 + optional Stage 2 Actors) for 7 days (returning 864s + 2016s)."""
    work_dir, data_root, sc_str, s1_ckpts, s1_dim, alpha_nn, actor_ckpts, shield_margin, water_only, steps = args
    torch.set_num_threads(1)
    for p in [data_root, work_dir]:
        if p:
            while p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
    os.chdir(data_root)

    _load_mod_explicit('physics_foundation', Path(work_dir) / 'physics_foundation.py')
    trn = _load_mod_explicit('thermal_residual_net', Path(work_dir) / 'thermal_residual_net.py')
    ue = _load_mod_explicit('unified_e2e_core', Path(work_dir) / 'unified_e2e_core.py')
    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data

    cpu_dev = torch.device('cpu')
    s1_nets = []
    for p in s1_ckpts:
        net = trn.ThermalResidualResNet(in_dim=s1_dim).to(cpu_dev)
        net.load_state_dict(torch.load(p, map_location=cpu_dev, weights_only=True))
        net.eval()
        s1_nets.append(net)

    actors = []
    for p in actor_ckpts:
        act_net = ue.UnifiedWarpActor().to(cpu_dev)
        act_net.load_state_dict(torch.load(p, map_location=cpu_dev, weights_only=True))
        act_net.eval()
        actors.append(act_net)

    sc_path = Path(sc_str)
    env = load_hybrid_environment(sc_path / 'config.gin')
    obs, _ = env.reset()
    meta = create_building_meta_data(env, sc_path)
    pol = ue.UnifiedE2EPolicy(
        meta, env.action_spec(), thermal_nets=s1_nets, alpha_nn=alpha_nn,
        actors=actors, dev=cpu_dev, smooth_alpha=0.5,
        soft_shield_margin=shield_margin, target_water_only=water_only,
    )

    r_list = []
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, r, _, _, _ = env.step(act)
        r_list.append(float(r))

    r_arr = np.asarray(r_list, dtype=np.float64)
    return {
        'scenario': f'{sc_path.parts[-2]}/{sc_path.parts[-1]}',
        'building': sc_path.parts[-2],
        'score_864': float(r_arr[:min(864, len(r_arr))].sum()),
        'score_full': float(r_arr.sum()),
        'shield_rate': float(pol._shield_hits / max(pol._shield_checks, 1)) if pol._shield_checks > 0 else 0.0,
    }


def verify_unified_e2e_module():
    """Fast math & gradient check for Unified 12+14 Actor/Critic/Value nets."""
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    actor = UnifiedWarpActor().to(dev)
    critic = UnifiedTwinCritic().to(dev)
    vnet = UnifiedValueNet().to(dev)

    z = torch.randn(4, 15, U_ZONE_DIM, device=dev)
    z[:, :, 5] = 0.25
    m = torch.ones(4, 15, 1, device=dev)
    g = torch.randn(4, U_GLOBAL_DIM, device=dev)
    xb = torch.linspace(-0.9, 0.9, 16, device=dev).view(4, 4)

    xw, gate, log_det, std = actor(z, m, g, xb, n_antithetic=4)
    id_err = float((xw - xb).abs().max().item())
    log_pi, _, _, _ = actor.log_prob(z, m, g, xb, xb + 0.05)
    v = vnet(z, m, g)
    q1, q2 = critic(z, m, g, xw)
    (-(log_pi.mean()) + (v - torch.min(q1, q2).detach()).pow(2).mean()).backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                  for p in actor.parameters() if p.requires_grad)
    return {'id_err': id_err, 'grad_ok': grad_ok}
