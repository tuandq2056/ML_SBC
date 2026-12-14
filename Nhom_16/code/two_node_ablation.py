"""Leave-one-out ablation variants for TwoNodeDispatchPolicy on Modal."""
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
    SETPOINTS,
    WATER_VALVE_CAP,
    TwoNodeDispatchPolicy,
    _exact_elec_to_gas_ratio,
)


class Ablation_NoPiecewise5K(TwoNodeDispatchPolicy):
    """Replace simulator-matched 5K piecewise penalty with Crown's quadratic penalty from 0K."""

    def _eval_dispatch(self, group, est, low, high, load_tot, mass_now, outside, water, max_flow, engaged, hr, weekday):
        g = self.gain[group]
        tie = self.coupling[group]
        pull = load_tot[group] + tie * mass_now[group]
        need_lo = (low[group] - est[group]) / g + tie * low[group] - pull
        need_hi = (high[group] - est[group]) / g + tie * high[group] - pull

        floating = (est[group] + g * pull) / (1.0 + g * tie)
        miss_off = np.maximum(low[group] - floating, 0.0) + np.maximum(floating - high[group], 0.0)

        comfort_w = float(self.p["comfort_base_w"])
        shape_off = miss_off + 2.0 * (miss_off ** 2)
        cost_off = comfort_w * float(np.sum(shape_off))

        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": MAX_RECIRC,
            "damper": np.full(group.size, MIN_DAMPER), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
        }
        if cost_off <= 0.0 or (not engaged):
            return off

        weights = self.last_flow[group]
        t_ret = float(np.sum(weights * est[group]) / max(float(np.sum(weights)), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * t_ret + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]

        full = AIR_CP * max_flow[None, :] * np.sqrt(p / DESIGN_PRESSURE_PA)[:, None]
        least = MIN_DAMPER * full
        hot = min(DISCHARGE_LIMIT_K, water)
        lo, hi = low[group][None, :], high[group][None, :]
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
            np.where(supply < est[group][None, :], full, least),
        )
        cond = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)

        after = (est[group][None, :] + g[None, :] * (coil + cond * supply + pull[None, :])) / (
            1.0 + g[None, :] * (cond + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        shape = miss + 2.0 * (miss ** 2)

        air = cond.sum(axis=1)
        fan = air / AIR_CP * np.maximum(p, MIN_PRESSURE_PA) / FAN_EFF * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / COOLING_COP

        e_weight = _exact_elec_to_gas_ratio(hr, weekday)
        if self.is_ashp:
            oat_c = float(outside) - 273.15
            ashp_cop = max(1.0, min(3.2 + (oat_c - 7.0) * 0.05, 5.0))
            elec_part = fan + chiller + coil.sum(axis=1) / ashp_cop
            fuel_part = 0.0
            e_scale = 1.0
        else:
            elec_part = fan + chiller
            fuel_part = coil.sum(axis=1)
            e_scale = e_weight

        w_want = coil / (WATER_VALVE_CAP * np.maximum(water - supply, 1.0))
        p_bar = np.clip(np.max(w_want, axis=1) ** 2 * 1.03, 0.0, 20.0)
        q_m3s = (0.108 / 3600.0) * np.sum(w_want, axis=1)
        pump_w = 100000.0 * p_bar * q_m3s / PUMP_EFF
        pump_cost = (1.0 if self.is_ashp else e_weight) * pump_w

        cost = e_scale * elec_part + fuel_part + pump_cost + comfort_w * np.sum(shape, axis=1)
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1,
            "pressure": float(p[best]),
            "setpoint": float(s[best]),
            "recirc": float(r[best]),
            "damper": np.clip(cond[best] / np.maximum(full[best], 1e-9), MIN_DAMPER, 1.0),
            "conductance": cond[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
        }


class Ablation_No3DPressure(TwoNodeDispatchPolicy):
    """Collapse 9 pressures to single fixed 2000 Pa (keep 14 SAT x 4 recirc)."""

    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)
        P, S, R = np.meshgrid(np.array([2000.0]), SETPOINTS, np.array([0.70, 0.50, 0.25, 0.0]), indexing="ij")
        self.grid_p = P.ravel()
        self.grid_s = S.ravel()
        self.grid_r = R.ravel()


class Ablation_NoQ90UseMax(TwoNodeDispatchPolicy):
    """Replace q90 morning gap/shortfall with max across all zones."""

    def _targets(self, obs: np.ndarray, est: np.ndarray, hr: float, day: int):
        now = bool(obs[self.now_idx] > 0.5) if self.now_idx >= 0 else (day < 5 and self.start_hour <= hr < self.end_hour)
        soon = bool(obs[self.soon_idx] > 0.5) if self.soon_idx >= 0 else False
        count = float(obs[self.count_idx]) if self.count_idx >= 0 else 1.0

        margin = np.clip(float(self.p["base_margin"]) + float(self.p["margin_sigma"]) * self.noise,
                         float(self.p["base_margin"]), float(self.p["max_margin"]))
        c_lo = self.comfort_band[0] + margin
        c_hi = self.comfort_band[1] - margin

        if now:
            elapsed = (hr - self.start_hour) % 24.0
            occ_ok = (not np.isfinite(count)) or (count > 0.0)
            if not self.morning_checked and elapsed < 0.5:
                zone_late = np.maximum(self.comfort_band[0] - est, est - self.comfort_band[1])
                late = float(np.max(np.maximum(zone_late, 0.0)))
                if occ_ok:
                    up = 1.15 if late > 0.35 else (0.95 if late < 0.08 else 1.0)
                    self.lead_scale = float(np.clip(self.lead_scale * up, 0.70, 2.00))
                    self.morning_checked = True
                else:
                    self._pending_late = late
            elif not self.morning_checked and elapsed >= 0.5 and occ_ok:
                if self._pending_late is not None:
                    up = 1.15 if self._pending_late > 0.35 else (0.95 if self._pending_late < 0.08 else 1.0)
                    self.lead_scale = float(np.clip(self.lead_scale * up, 0.70, 2.00))
                self._pending_late = None
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= float(self.p["empty_confirm_h"])
            if empty:
                self._pending_late = None
                return c_lo, c_hi, False
            low, high = c_lo.copy(), c_hi.copy()
            if (not self.sense_dead) and (not self.day_off) and self.leaving and self.released.any():
                released = self.released
                low = np.where(released, self.comfort_band[0] - float(self.p["occ_release_cold"]), low)
                high = np.where(released, self.comfort_band[1] + float(self.p["occ_release_warm"]), high)
            return low, high, True

        wait = self._hours_to_start(hr, day, soon)
        zone_gap = np.maximum(c_lo - est, est - c_hi)
        gap = float(np.max(np.maximum(zone_gap, 0.0)))
        lead = float(np.clip((float(self.p["lead_base_h"]) + float(self.p["lead_h_per_k"]) * max(gap, 0.0)) * self.lead_scale,
                             float(self.p["lead_min_h"]), float(self.p["lead_max_h"])))
        if wait <= lead:
            self.morning_checked = False
            self._pending_late = None
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(est < c_lo, est + (c_lo - est) / steps_left, c_lo)
            high = np.where(est > c_hi, est - (est - c_hi) / steps_left, c_hi)
            return np.minimum(low, c_lo), np.maximum(high, c_hi), True
        return c_lo, c_hi, False
