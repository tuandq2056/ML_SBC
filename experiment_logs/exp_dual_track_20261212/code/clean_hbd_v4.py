"""HBD v4 experimental wrapper over frozen CleanHBDV2FinalPolicy.

Tests asymmetric deep-cold tail guards for denver_1-like buildings without
modifying the verified clean_hbd_final.py baseline.
"""
from __future__ import annotations

import numpy as np

from clean_hbd_final import CleanHBDV2FinalPolicy


class CleanHBDV4Policy(CleanHBDV2FinalPolicy):
    """HBD v4 candidates over frozen HBDV3_Robust_Fine."""

    name = "clean_hbd_v4"

    DEFAULTS = {
        **CleanHBDV2FinalPolicy.DEFAULTS,
        "cliff_tail_late_tol": 0.0,
        "cliff_tail_gap_excess": 0.0,
        "cliff_tail_gap_w": 0.0,
        "enable_preheat_boost": False,
        "cold_lead_floor": 0.70,
        "adaptive_lead_max_h": 6.50,
    }

    def _targets(self, obs: np.ndarray, est: np.ndarray, hr: float, day: int):
        w_tail = float(self.p["cliff_tail_gap_w"])
        if w_tail <= 0.0 and float(self.p["cliff_tail_late_tol"]) <= 0.0 and float(self.p["cold_lead_floor"]) <= 0.70:
            return super()._targets(obs, est, hr, day)

        now = bool(obs[self.now_idx] > 0.5) if self.now_idx >= 0 else (day < 5 and self.start_hour <= hr < self.end_hour)
        soon = bool(obs[self.soon_idx] > 0.5) if self.soon_idx >= 0 else False
        count = float(obs[self.count_idx]) if self.count_idx >= 0 else 1.0

        margin = np.clip(
            float(self.p["base_margin"]) + float(self.p["margin_sigma"]) * self.noise,
            float(self.p["base_margin"]),
            float(self.p["max_margin"]),
        )
        c_lo = self.comfort_band[0] + margin
        c_hi = self.comfort_band[1] - margin
        idle_lo = np.full(self.n_zones, self.comfort_band[0] - float(self.p["setback_cold"]))
        idle_hi = np.full(self.n_zones, self.comfort_band[1] + float(self.p["setback_warm"]))

        if now:
            elapsed = (hr - self.start_hour) % 24.0
            occ_ok = (not np.isfinite(count)) or (count > 0.0)
            z_late = np.maximum(np.maximum(self.comfort_band[0] - est, est - self.comfort_band[1]), 0.0)
            late_q90 = float(np.quantile(z_late, 0.90))
            tol = float(self.p["cliff_tail_late_tol"])
            late_tail = max(0.0, float(np.max(z_late)) - tol) if tol > 0.0 else 0.0
            late = max(late_q90, late_tail)

            z_gap_now = np.maximum(c_lo - est, 0.0)
            lead_lo = float(self.p["cold_lead_floor"]) if float(np.max(z_gap_now)) > 10.0 else 0.70

            if not self.morning_checked and elapsed < 0.5:
                if occ_ok:
                    up = 1.15 if late > 0.35 else (0.95 if late < 0.08 else 1.0)
                    self.lead_scale = float(np.clip(self.lead_scale * up, lead_lo, 2.00))
                    self.morning_checked = True
                else:
                    self._pending_late = late
            elif not self.morning_checked and elapsed >= 0.5 and occ_ok:
                if self._pending_late is not None:
                    up = 1.15 if self._pending_late > 0.35 else (0.95 if self._pending_late < 0.08 else 1.0)
                    self.lead_scale = float(np.clip(self.lead_scale * up, lead_lo, 2.00))
                self._pending_late = None
                self.morning_checked = True

            empty = np.isfinite(count) and count == 0.0 and elapsed >= float(self.p["empty_confirm_h"])
            if empty:
                self._pending_late = None
                return idle_lo, idle_hi, True, False
            low, high = c_lo.copy(), c_hi.copy()
            if (not self.sense_dead) and (not self.day_off) and self.leaving and self.released.any():
                released = self.released
                low = np.where(released, self.comfort_band[0] - float(self.p["occ_release_cold"]), low)
                high = np.where(released, self.comfort_band[1] + float(self.p["occ_release_warm"]), high)
            return low, high, True, True

        wait = self._hours_to_start(hr, day, soon)
        z_gap = np.maximum(np.maximum(c_lo - est, est - c_hi), 0.0)
        gap_q90 = float(np.quantile(z_gap, 0.90))
        if w_tail > 0.0:
            excess = float(self.p["cliff_tail_gap_excess"])
            gap = max(gap_q90, gap_q90 + w_tail * max(0.0, float(np.max(z_gap)) - gap_q90 - excess))
        else:
            gap = gap_q90
        max_lead = float(self.p["adaptive_lead_max_h"]) if (self.lead_scale > 1.05 or gap > gap_q90 + 2.0) else float(self.p["lead_max_h"])
        lead = float(
            np.clip(
                (float(self.p["lead_base_h"]) + float(self.p["lead_h_per_k"]) * max(gap, 0.0)) * self.lead_scale,
                float(self.p["lead_min_h"]),
                max_lead,
            )
        )
        if wait <= lead:
            self.morning_checked = False
            self._pending_late = None
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(est < c_lo, est + (c_lo - est) / steps_left, c_lo)
            high = np.where(est > c_hi, est - (est - c_hi) / steps_left, c_hi)
            return np.minimum(low, c_lo), np.maximum(high, c_hi), False, True
        return idle_lo, idle_hi, False, False

    def get_action(self, obs) -> dict:
        act = super().get_action(obs)
        if not bool(self.p["enable_preheat_boost"]):
            return act
        # When preheating cold zones (below comfort_band[0] - 4 K) with non-ASHP boiler,
        # command boost hot water immediately without waiting for oat_ema < -5C.
        if (not self.is_ashp) and (self.seen is not None) and self.water_indices:
            arr = np.asarray(obs, dtype=float).reshape(-1)
            hr, day = self._clock(arr)
            now_flag = bool(arr[self.now_idx] > 0.5) if self.now_idx >= 0 else (day < 5 and self.start_hour <= hr < self.end_hour)
            soon_pre = bool(arr[self.soon_idx] > 0.5) if self.soon_idx >= 0 else False
            w_hrs = self._hours_to_start(hr, day, soon_pre)
            if (not now_flag) and (w_hrs <= float(self.p["adaptive_lead_max_h"])) and bool(act["discrete_action"][-1] == 1):
                if float(np.min(self.seen)) < self.comfort_band[0] - 4.0:
                    w_boost = float(self.p["hot_water_boost"])
                    act["continuous_action"][self.water_indices[0]] = float(self._encode(w_boost, self.wat_norm))
                    self._last_water_cmd = w_boost
                    act = self._safe_action(act["continuous_action"], act["discrete_action"])
                    self.last_action = act
        return act
