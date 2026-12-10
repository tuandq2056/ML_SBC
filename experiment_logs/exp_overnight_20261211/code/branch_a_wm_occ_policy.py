"""Branch A Final: Frozen High-Precision Core + Causal Self-Healing Revocation & 1/total_occ Scaling."""
from __future__ import annotations

import math
import numpy as np

from nextgen_crown_v6 import NextGenCrownV6Policy


class BranchAWMFinalPolicy(NextGenCrownV6Policy):
    """High-precision causal occupancy with afternoon +70 W revocation and 1/total_occupancy & K-AHU risk scaling."""

    name = "branch_a_wm_final"
    DEFAULTS = dict(
        NextGenCrownV6Policy.DEFAULTS,
        enable_v6_occ_sense=True,
        occ_min_samples=4,
        alpha_occ=2.0,
        tau_rev=0.45,
        eta_ema=0.25,
        rho_rev=1.0,
        gamma_occ=0.25,
        occ_ref=30.0,
        occ_floor_n0=4.0,
    )

    def reset(self):
        super().reset()
        self._rev_ema = np.zeros(self.n_zones, dtype=float)
        self._last_safe_count = 0.0
        self._last_is_weekday = True

    def _safe_count(self, obs_arr: np.ndarray) -> float:
        idx = self.occupancy_index
        if idx is None or idx >= obs_arr.size:
            return 0.0
        val = float(obs_arr[idx])
        return max(0.0, val) if math.isfinite(val) else 0.0

    def _update_weekday(self, obs_arr: np.ndarray) -> None:
        fi = getattr(self, "field_index", {})
        si, ci = fi.get("dow_sin_000"), fi.get("dow_cos_000")
        if si is not None and ci is not None and si < obs_arr.size and ci < obs_arr.size:
            ang = math.atan2(float(obs_arr[si]), float(obs_arr[ci]))
            self._last_is_weekday = math.cos(ang) > 0.0

    def _occ_observe_and_sense(self, obs_arr: np.ndarray, reading: np.ndarray):
        self._last_safe_count = self._safe_count(obs_arr)
        self._update_weekday(obs_arr)
        super()._occ_observe_and_sense(obs_arr, reading)

        if self._occ_count_1 is not None and self._occ_count_2 is not None:
            if self._occ_count_1 == 0.0 and self._occ_count_2 == 0.0:
                self._rev_ema[:] = 0.0

        # Pillar 1A: Causal Self-Healing Afternoon Revocation (+70 W thermal anomaly)
        if self._occ_leaving and self._occ_innov is not None and self._occ_sens is not None:
            raw_p = self._occ_innov / np.maximum(70.0 * self._occ_sens, 1e-9)
            surprise = raw_p - np.median(raw_p)
            for grp in getattr(self, "groups", []):
                if grp.size >= 4:
                    surprise[grp] = raw_p[grp] - np.median(raw_p[grp])

            alpha_occ = float(self.parameters.get("alpha_occ", 2.0))
            tau_rev = float(self.parameters.get("tau_rev", 0.45))
            eta_ema = float(self.parameters.get("eta_ema", 0.25))
            rho_rev = int(round(float(self.parameters.get("rho_rev", 1.0))))

            n_s = len(self._occ_samples)
            med_s = float(np.median(self._occ_samples)) if n_s > 0 else 1.0
            sig_est = (n_s * med_s + alpha_occ * 1.0) / max(n_s + alpha_occ, 1e-6)
            people_delta = surprise / max(sig_est, 0.35)
            mad_p = 1.4826 * float(np.median(np.abs(people_delta)))

            self._rev_ema = (1.0 - eta_ema) * self._rev_ema + eta_ema * people_delta
            if np.any(self._occ_released):
                rev_mask = self._occ_released & (
                    (self._rev_ema > tau_rev) | ((people_delta > 1.8 * tau_rev) & (mad_p <= 0.30))
                )
                if np.any(rev_mask):
                    self._occ_released[rev_mask] = False
                    self._occ_departures[rev_mask] = np.maximum(0, self._occ_departures[rev_mask] - rho_rev)
                    self._occ_day_off = False

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        cc0 = float(self.parameters["comfort_cost"])
        gamma_occ = float(self.parameters.get("gamma_occ", 0.25))
        if gamma_occ > 1e-9 and getattr(self, "plan_mode", False) and self._last_safe_count > 0.5:
            occ_ref = float(self.parameters.get("occ_ref", 30.0))
            n0 = float(self.parameters.get("occ_floor_n0", 4.0))
            k_factor = float(getattr(self, "num_ahus", 4)) / 4.0
            occ_factor = (occ_ref / max(self._last_safe_count, n0)) ** gamma_occ
            scale = float(np.clip(k_factor * occ_factor, 0.55, 1.80))
            self.parameters["comfort_cost"] = cc0 * scale
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.parameters["comfort_cost"] = cc0

    def get_action(self, obs):
        flat = np.asarray(obs, dtype=float).reshape(-1)
        assert np.all(np.isfinite(flat))
        action = super().get_action(flat)
        cont = np.asarray(action["continuous_action"], dtype=np.float32)
        assert np.all(np.isfinite(cont))
        spec = self.action_spec["continuous_action"]
        lo = np.asarray(getattr(spec, "low", getattr(spec, "minimum", cont)), dtype=np.float32)
        hi = np.asarray(getattr(spec, "high", getattr(spec, "maximum", cont)), dtype=np.float32)
        action["continuous_action"] = np.clip(cont, lo, hi).astype(np.float32)
        return action


BranchAWMOccPolicy = BranchAWMFinalPolicy
