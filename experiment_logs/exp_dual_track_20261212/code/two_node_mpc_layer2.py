"""Risk-Sensitive Short-Horizon Residual MPC Layer 2 wrapping TwoNodeDispatchPolicy.

Design goals:
- Keep TwoNodeDispatchPolicy (LB 0.00931) completely untouched as baseline and fallback.
- Separate persistent tail risk (correlated cold zones) from the central q90 target.
- Evaluate top-K physically valid 3D-grid candidates over a 6-step (30 min) 2-node rollout
  using hourly TOU/carbon weights from _exact_elec_to_gas_ratio (no future leakage).
- Guard overrides with a Strict Improvement Gate (comfort, terminal mass debt, min gain).
- Accelerate large buildings (n_zones >= 80) with coarse-to-fine 3D grid evaluation.
"""
from __future__ import annotations

import math
import numpy as np

from two_node_dispatch import (
    AIR_CP,
    COOLING_COP,
    DESIGN_PRESSURE_PA,
    DISCHARGE_LIMIT_K,
    FAN_EFF,
    MAX_RECIRC,
    MIN_DAMPER,
    MIN_PRESSURE_PA,
    PUMP_EFF,
    PRESSURES,
    RECIRCULATIONS,
    SETPOINTS,
    WATER_VALVE_CAP,
    TwoNodeDispatchPolicy,
    _exact_elec_to_gas_ratio,
)


def _piecewise_5k(miss: np.ndarray) -> np.ndarray:
    excess = miss - 5.0
    return np.where(miss <= 5.0, miss, 5.0 + 5.0 * (excess / 5.0 + (excess / 5.0) ** 2))


class RiskSensitiveMPC2NodePolicy(TwoNodeDispatchPolicy):
    """Layer 2 wrapper with optional tail guard, 6-step MPC, strict gate, and fast grid."""

    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        self.use_tail_guard = bool(kwargs.pop("use_tail_guard", True))
        self.use_mpc6 = bool(kwargs.pop("use_mpc6", False))
        self.use_strict_gate = bool(kwargs.pop("use_strict_gate", False))
        self.use_fast_grid = bool(kwargs.pop("use_fast_grid", True))

        self.tail_persist_steps = int(kwargs.pop("tail_persist_steps", 6))
        self.tail_deficit_k = float(kwargs.pop("tail_deficit_k", 1.5))
        self.tail_lead_h_per_k = float(kwargs.pop("tail_lead_h_per_k", 0.25))
        self.tail_weight = float(kwargs.pop("tail_weight", 2.0))
        self.tail_deep_k = float(kwargs.pop("tail_deep_k", 2.0))
        self.mpc_horizon = int(kwargs.pop("mpc_horizon", 6))
        self.mpc_topk = int(kwargs.pop("mpc_topk", 16))
        self.fast_grid_min_zones = int(kwargs.pop("fast_grid_min_zones", 100))
        self.tail_max_lead_h = float(kwargs.pop("tail_max_lead_h", 8.0))
        self.tail_freeze_k = float(kwargs.pop("tail_freeze_k", 14.0))
        self.tail_min_spread_k = float(kwargs.pop("tail_min_spread_k", 0.0))

        self.eps_c = float(kwargs.pop("eps_c", 0.02))
        self.eps_T = float(kwargs.pop("eps_T", 0.05))
        self.delta = float(kwargs.pop("delta", 0.002))

        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)

        # Precompute full 3D lattice and coarse-to-fine lattice indices.
        self._p_vals = np.asarray(PRESSURES, dtype=np.float64)
        self._s_vals = np.asarray(SETPOINTS, dtype=np.float64)
        self._r_vals = np.asarray(RECIRCULATIONS, dtype=np.float64)

        self._p_scale_full = np.sqrt(self.grid_p / DESIGN_PRESSURE_PA)
        self._fan_r_full = 2.0 - self.grid_r

        self._coarse_pi = np.array([0, 2, 4, 6, len(self._p_vals) - 1], dtype=np.int32)
        self._coarse_si = np.unique(np.linspace(0, len(self._s_vals) - 1, 7).round().astype(np.int32))
        self._coarse_ri = np.array([0, 1, 3], dtype=np.int32)
        cp, cs, cr = np.meshgrid(
            self._p_vals[self._coarse_pi],
            self._s_vals[self._coarse_si],
            self._r_vals[self._coarse_ri],
            indexing="ij",
        )
        self._cp, self._cs, self._cr = cp.ravel(), cs.ravel(), cr.ravel()
        self._c_p_scale = np.sqrt(self._cp / DESIGN_PRESSURE_PA)
        self._c_fan_r = 2.0 - self._cr
        self._c_idx_p, self._c_idx_s, self._c_idx_r = [
            x.ravel() for x in np.meshgrid(self._coarse_pi, self._coarse_si, self._coarse_ri, indexing="ij")
        ]

        # Precompute index lookup to expand neighborhood around coarse winner.
        self._reset_layer2_state()

    def _reset_layer2_state(self) -> None:
        n = int(getattr(self, "n_zones", 0))
        self._tail_cold_streak = np.zeros(n, dtype=np.int32)
        self._tail_res_ema = np.zeros(n, dtype=np.float64)
        self.tail_mask = np.zeros(n, dtype=bool)
        self._last_tail_mask = np.zeros(n, dtype=bool)
        self.tail_active_steps = 0
        self.gate_total_steps = 0
        self.gate_accepted_steps = 0
        self.gate_rejected_cmf = 0
        self.gate_rejected_debt = 0
        self.gate_rejected_gain = 0
        self.mass_end_base = None
        self.mass_end_cand = None

    def reset(self) -> None:
        super().reset()
        self._reset_layer2_state()

    def _targets(self, obs: np.ndarray, est: np.ndarray, hr: float, day: int):
        low, high, engaged = super()._targets(obs, est, hr, day)
        if not self.use_tail_guard:
            self.tail_mask[:] = False
            self._last_tail_mask[:] = False
            return low, high, engaged

        margin = np.clip(
            float(self.p["base_margin"]) + float(self.p["margin_sigma"]) * self.noise,
            float(self.p["base_margin"]),
            float(self.p["max_margin"]),
        )
        c_lo = self.comfort_band[0] + margin
        cold = np.maximum(c_lo - est, 0.0)
        # Weight persistent cold deficit and negative prediction error.
        neg_err = np.zeros_like(cold)
        if self.innovation is not None and self.innovation.shape == cold.shape:
            neg_err = np.maximum(-self.innovation, 0.0)
        signal = cold + 0.5 * neg_err
        self._tail_cold_streak = np.where(cold > 0.2, self._tail_cold_streak + 1, 0)
        self._tail_res_ema = 0.85 * self._tail_res_ema + 0.15 * signal

        spread_ok = np.ones_like(cold, dtype=bool)
        if self.tail_min_spread_k > 0.0:
            med_t = float(np.median(est))
            spread_ok = (med_t - est) >= self.tail_min_spread_k

        self.tail_mask = (
            (self._tail_cold_streak >= self.tail_persist_steps)
            & (self._tail_res_ema >= self.tail_deficit_k)
            & spread_ok
        )
        if self.tail_mask.any():
            self.tail_active_steps += 1
            now = bool(obs[self.now_idx] > 0.5) if self.now_idx >= 0 else (day < 5 and self.start_hour <= hr < self.end_hour)
            soon = bool(obs[self.soon_idx] > 0.5) if self.soon_idx >= 0 else False
            wait = 0.0 if now else self._hours_to_start(hr, day, soon)
            tail_gap = float(np.median(np.maximum(c_lo[self.tail_mask] - est[self.tail_mask], 0.0)))
            lead_tail = float(
                np.clip(
                    (float(self.p["lead_base_h"]) + self.tail_lead_h_per_k * tail_gap) * max(self.lead_scale, 1.0),
                    float(self.p["lead_min_h"]),
                    float(self.p["lead_max_h"]),
                )
            )
            deep_tail = bool(np.any(est[self.tail_mask] < c_lo[self.tail_mask] - self.tail_freeze_k))
            # Never force night/weekend 24/7 heating across normal cold buildings.
            # Only extend preheat window for deeply cold tail zones before morning start.
            effective_lead = min(max(lead_tail, 6.0 if deep_tail else lead_tail), self.tail_max_lead_h)
            if now or wait <= effective_lead:
                steps_left = max(1.0, wait * 12.0 - 2.0) if not now else 1.0
                ramp_tail = np.where(
                    est[self.tail_mask] < c_lo[self.tail_mask],
                    est[self.tail_mask] + (c_lo[self.tail_mask] - est[self.tail_mask]) / steps_left,
                    c_lo[self.tail_mask],
                )
                target_tail = c_lo[self.tail_mask] if now else np.minimum(ramp_tail, c_lo[self.tail_mask])
                low = low.copy()
                low[self.tail_mask] = np.maximum(low[self.tail_mask], target_tail)
                if (not engaged) and wait <= effective_lead:
                    # Only engage inside the preheat window for the persistent tail group.
                    non_tail = ~self.tail_mask
                    low[non_tail] = np.minimum(low[non_tail], est[non_tail])
                    engaged = True

        self._last_tail_mask = self.tail_mask.copy()
        return low, high, engaged

    def _score_grid(
        self,
        p: np.ndarray,
        s: np.ndarray,
        r: np.ndarray,
        p_scale: np.ndarray,
        fan_r: np.ndarray,
        g: np.ndarray,
        tie: np.ndarray,
        pull: np.ndarray,
        est_g: np.ndarray,
        lo_g: np.ndarray,
        hi_g: np.ndarray,
        need_lo: np.ndarray,
        need_hi: np.ndarray,
        t_ret: float,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        comfort_w: float,
        e_weight: float,
        ashp_cop: float,
    ):
        mixed = r * t_ret + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]

        full = AIR_CP * max_flow[None, :] * p_scale[:, None]
        least = MIN_DAMPER * full
        hot = min(DISCHARGE_LIMIT_K, water)
        lo, hi = lo_g[None, :], hi_g[None, :]
        nl, nh = need_lo[None, :], need_hi[None, :]

        heat = least * (supply - lo) < nl
        water_cap = WATER_VALVE_CAP * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / np.maximum(hot - lo, 0.5)), least, np.minimum(full, useful))
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(supply > lo + 0.5, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0, np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < est_g[None, :], full, least),
        )
        cond = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)

        after = (est_g[None, :] + g[None, :] * (coil + cond * supply + pull[None, :])) / (
            1.0 + g[None, :] * (cond + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        shape = _piecewise_5k(miss)

        air = cond.sum(axis=1)
        fan = air / AIR_CP * np.maximum(p, MIN_PRESSURE_PA) / FAN_EFF * fan_r
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / COOLING_COP

        coil_sum = coil.sum(axis=1)
        if self.is_ashp:
            elec_part = fan + chiller + coil_sum / ashp_cop
            fuel_part = 0.0
            e_scale = 1.0
        else:
            elec_part = fan + chiller
            fuel_part = coil_sum
            e_scale = e_weight

        w_want = coil / (WATER_VALVE_CAP * np.maximum(water - supply, 1.0))
        p_bar = np.clip(np.max(w_want, axis=1) ** 2 * 1.03, 0.0, 20.0)
        q_m3s = (0.108 / 3600.0) * np.sum(w_want, axis=1)
        pump_w = 100000.0 * p_bar * q_m3s / PUMP_EFF
        pump_cost = (1.0 if self.is_ashp else e_weight) * pump_w

        energy_per_e = elec_part  # fan + chiller (+ coil/cop for ASHP)
        energy_cost = e_scale * elec_part + fuel_part + pump_cost
        cost = energy_cost + comfort_w * np.sum(shape, axis=1)
        return cost, cond, full, supply, coil, fan, chiller, coil_sum, pump_w, energy_per_e

    def _eval_dispatch(self, group, est, low, high, load_tot, mass_now, outside, water, max_flow, engaged, hr, weekday):
        g = self.gain[group]
        tie = self.coupling[group]
        pull = load_tot[group] + tie * mass_now[group]
        need_lo = (low[group] - est[group]) / g + tie * low[group] - pull
        need_hi = (high[group] - est[group]) / g + tie * high[group] - pull

        floating = (est[group] + g * pull) / (1.0 + g * tie)
        miss_off = np.maximum(low[group] - floating, 0.0) + np.maximum(floating - high[group], 0.0)

        comfort_w = float(self.p["comfort_base_w"])
        shape_off = _piecewise_5k(miss_off)
        cost_off = comfort_w * float(np.sum(shape_off))

        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": MAX_RECIRC,
            "damper": np.full(group.size, MIN_DAMPER), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
        }
        if cost_off <= 0.0 or (not engaged):
            return off

        est_g = est[group]
        lo_g, hi_g = low[group], high[group]
        weights = self.last_flow[group]
        t_ret = float(np.sum(weights * est_g) / max(float(np.sum(weights)), 1e-9))

        e_weight = _exact_elec_to_gas_ratio(hr, weekday)
        oat_c = float(outside) - 273.15
        ashp_cop = max(1.0, min(3.2 + (oat_c - 7.0) * 0.05, 5.0)) if self.is_ashp else 1.0

        use_coarse = self.use_fast_grid and self.n_zones >= self.fast_grid_min_zones
        if use_coarse:
            c_res = self._score_grid(
                self._cp, self._cs, self._cr, self._c_p_scale, self._c_fan_r,
                g, tie, pull, est_g, lo_g, hi_g, need_lo, need_hi,
                t_ret, outside, water, max_flow, comfort_w, e_weight, ashp_cop,
            )
            c_best = int(np.argmin(c_res[0]))
            pi0, si0, ri0 = int(self._c_idx_p[c_best]), int(self._c_idx_s[c_best]), int(self._c_idx_r[c_best])
            p_sub = self._p_vals[max(0, pi0 - 1): min(len(self._p_vals), pi0 + 2)]
            s_sub = self._s_vals[max(0, si0 - 1): min(len(self._s_vals), si0 + 2)]
            r_sub = self._r_vals[max(0, ri0 - 1): min(len(self._r_vals), ri0 + 2)]
            pp, ss, rr = np.meshgrid(p_sub, s_sub, r_sub, indexing="ij")
            p, s, r = pp.ravel(), ss.ravel(), rr.ravel()
            p_scale = np.sqrt(p / DESIGN_PRESSURE_PA)
            fan_r = 2.0 - r
        else:
            p, s, r = self.grid_p, self.grid_s, self.grid_r
            p_scale, fan_r = self._p_scale_full, self._fan_r_full

        cost, cond, full, supply, coil, fan, chiller, coil_sum, pump_w, elec_part = self._score_grid(
            p, s, r, p_scale, fan_r,
            g, tie, pull, est_g, lo_g, hi_g, need_lo, need_hi,
            t_ret, outside, water, max_flow, comfort_w, e_weight, ashp_cop,
        )
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off

        chosen_idx = best
        if self.use_mpc6 and self.mpc_horizon >= 2:
            chosen_idx = self._select_mpc6(
                best, cost, cond, supply, coil, fan, chiller, coil_sum, pump_w, elec_part,
                g, tie, est_g, lo_g, hi_g, load_tot[group], mass_now[group],
                group, comfort_w, hr, weekday,
            )

        return {
            "run": 1,
            "pressure": float(p[chosen_idx]),
            "setpoint": float(s[chosen_idx]),
            "recirc": float(r[chosen_idx]),
            "damper": np.clip(cond[chosen_idx] / np.maximum(full[chosen_idx], 1e-9), MIN_DAMPER, 1.0),
            "conductance": cond[chosen_idx],
            "supply": np.full(group.size, float(supply[chosen_idx, 0])),
            "coil": coil[chosen_idx],
        }

    def _select_mpc6(
        self,
        best_idx: int,
        cost_1step: np.ndarray,
        cond: np.ndarray,
        supply: np.ndarray,
        coil: np.ndarray,
        fan: np.ndarray,
        chiller: np.ndarray,
        coil_sum: np.ndarray,
        pump_w: np.ndarray,
        elec_part: np.ndarray,
        g: np.ndarray,
        tie: np.ndarray,
        est_g: np.ndarray,
        lo_g: np.ndarray,
        hi_g: np.ndarray,
        load_g: np.ndarray,
        mass_g: np.ndarray,
        group: np.ndarray,
        comfort_w: float,
        hr: float,
        weekday: int,
    ) -> int:
        try:
            k_cap = min(max(2, self.mpc_topk), cost_1step.size)
            order = np.argsort(cost_1step)[:k_cap]
            if best_idx not in order:
                order[0] = best_idx
            else:
                pos = int(np.where(order == best_idx)[0][0])
                order[0], order[pos] = order[pos], order[0]

            c_cond = cond[order]          # (K, Z)
            c_sup = supply[order]         # (K, 1)
            c_coil = coil[order]          # (K, Z)
            c_elec = elec_part[order]     # (K,)
            c_fuel = np.zeros(k_cap) if self.is_ashp else coil_sum[order]
            c_pump = pump_w[order]        # (K,)

            air = np.broadcast_to(est_g[None, :], (k_cap, group.size)).copy()
            mass = np.broadcast_to(mass_g[None, :], (k_cap, group.size)).copy()
            inv_denom = 1.0 / (1.0 + g[None, :] * (c_cond + tie[None, :]))
            static_drive = c_coil + c_cond * c_sup + load_g[None, :]
            mr = float(self.p["mass_rate"])

            tail = self._last_tail_mask[group] if self._last_tail_mask.size >= self.n_zones else np.zeros(group.size, dtype=bool)
            has_tail = bool(tail.any())

            total_cost = np.zeros(k_cap, dtype=np.float64)
            total_cmf = np.zeros(k_cap, dtype=np.float64)
            for step in range(self.mpc_horizon):
                ew = _exact_elec_to_gas_ratio(hr + step / 12.0, weekday)
                air = (air + g[None, :] * (static_drive + tie[None, :] * mass)) * inv_denom
                mass = mass + mr * (air - mass)
                miss = np.maximum(lo_g[None, :] - air, 0.0) + np.maximum(air - hi_g[None, :], 0.0)
                shape = _piecewise_5k(miss)
                cmf_step = shape.sum(axis=1)
                if has_tail:
                    cmf_step = cmf_step + self.tail_weight * shape[:, tail].sum(axis=1)
                if self.is_ashp:
                    step_energy = c_elec + c_pump
                else:
                    step_energy = ew * c_elec + c_fuel + ew * c_pump
                total_cost += step_energy + comfort_w * cmf_step
                total_cmf += cmf_step

            if not (np.isfinite(total_cost).all() and np.isfinite(total_cmf).all() and np.isfinite(mass).all()):
                return best_idx

            self.mass_end_base = mass[0].copy()
            self.mass_end_cand = None
            m_best = int(np.argmin(total_cost))
            if m_best == 0:
                return best_idx

            self.mass_end_cand = mass[m_best].copy()
            self.gate_total_steps += 1
            if self.use_strict_gate:
                if total_cmf[m_best] > total_cmf[0] + self.eps_c:
                    self.gate_rejected_cmf += 1
                    return best_idx
                mean_drop = float(np.mean(mass[m_best]) - np.mean(mass[0]))
                tail_drop = float(np.mean(mass[m_best, tail]) - np.mean(mass[0, tail])) if has_tail else 0.0
                if mean_drop < -self.eps_T or (has_tail and tail_drop < -self.eps_T):
                    self.gate_rejected_debt += 1
                    return best_idx
                gain = float(total_cost[0] - total_cost[m_best])
                if gain < max(abs(float(total_cost[0])) * self.delta, 1e-6):
                    self.gate_rejected_gain += 1
                    return best_idx

            self.gate_accepted_steps += 1
            return int(order[m_best])
        except (FloatingPointError, ValueError, OverflowError, ZeroDivisionError):
            return best_idx


class Layer2_B_TailOnly(RiskSensitiveMPC2NodePolicy):
    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        super().__init__(
            building_meta_data, action_spec=action_spec,
            use_tail_guard=True, use_mpc6=False, use_strict_gate=False, use_fast_grid=True, **kwargs
        )


class Layer2_C_Tail_MPC6_NoGate(RiskSensitiveMPC2NodePolicy):
    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        super().__init__(
            building_meta_data, action_spec=action_spec,
            use_tail_guard=True, use_mpc6=True, use_strict_gate=False, use_fast_grid=True, **kwargs
        )


class Layer2_D_Full_Shielded_MPC6(RiskSensitiveMPC2NodePolicy):
    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        super().__init__(
            building_meta_data, action_spec=action_spec,
            use_tail_guard=True, use_mpc6=True, use_strict_gate=True, use_fast_grid=True, **kwargs
        )


class Layer2_R2_MPC6_Only(RiskSensitiveMPC2NodePolicy):
    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        super().__init__(
            building_meta_data, action_spec=action_spec,
            use_tail_guard=False, use_mpc6=True, use_strict_gate=True, use_fast_grid=True, **kwargs
        )


class Layer2_R2_TailV2_Only(RiskSensitiveMPC2NodePolicy):
    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        super().__init__(
            building_meta_data, action_spec=action_spec,
            use_tail_guard=True, use_mpc6=False, use_strict_gate=False, use_fast_grid=True,
            tail_deficit_k=3.0, tail_freeze_k=14.0, tail_persist_steps=6, **kwargs
        )


class Layer2_R2_TailV2_MPC6_Full(RiskSensitiveMPC2NodePolicy):
    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        super().__init__(
            building_meta_data, action_spec=action_spec,
            use_tail_guard=True, use_mpc6=True, use_strict_gate=True, use_fast_grid=True,
            tail_deficit_k=3.0, tail_freeze_k=14.0, tail_persist_steps=6, **kwargs
        )
