"""Two-node dispatch policy with a cold-weather hot-water adjustment.

When the smoothed outdoor temperature `outside_ema` is strictly below
`oat_gate_c` (or whenever `oat_gate_c is None`), the policy adjusts
`hot_water_active` by `water_delta_k` (clipped to [308.0, 358.0] K); if
`only_active=False`, it also adjusts `hot_water_idle` and `hot_water_warm_idle`
while the gate is active. Otherwise it delegates directly to TwoNodeDispatchPolicy.
"""
from __future__ import annotations

import math
import numpy as np

from two_node_dispatch import TwoNodeDispatchPolicy

FREEZING_OFFSET_K = 273.15
MIN_WATER_K = 308.0
MAX_WATER_K = 358.0


class TwoNodeOATWaterPolicy(TwoNodeDispatchPolicy):
    """TwoNodeDispatchPolicy with OAT-gated active hot-water headroom."""

    name = "two_node_oat_water"

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        water_delta_k: float = 20.0,
        oat_gate_c: float | None = 0.0,
        only_active: bool = True,
        **kwargs,
    ):
        self.water_delta_k = float(water_delta_k)
        if not math.isfinite(self.water_delta_k):
            raise ValueError(f"water_delta_k must be finite, got {water_delta_k!r}")
        if oat_gate_c is not None and not math.isfinite(float(oat_gate_c)):
            raise ValueError(f"oat_gate_c must be finite or None, got {oat_gate_c!r}")
        self.oat_gate_k = None if oat_gate_c is None else (float(oat_gate_c) + FREEZING_OFFSET_K)
        self.only_active = bool(only_active)
        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)

    def _should_boost_water(self) -> bool:
        if (not np.isfinite(self.water_delta_k)) or abs(self.water_delta_k) < 1e-9:
            return False
        if self.oat_gate_k is None:
            return True
        if self.outside_ema is None:
            return False
        oat = float(self.outside_ema)
        return bool(np.isfinite(oat) and (oat < self.oat_gate_k))

    def get_action(self, obs: np.ndarray) -> dict:
        if not self._should_boost_water():
            return super().get_action(obs)

        orig_active = self.p["hot_water_active"]
        orig_idle = self.p["hot_water_idle"]
        orig_warm = self.p["hot_water_warm_idle"]
        try:
            self.p["hot_water_active"] = float(
                np.clip(float(orig_active) + self.water_delta_k, MIN_WATER_K, MAX_WATER_K)
            )
            if not self.only_active:
                self.p["hot_water_idle"] = float(
                    np.clip(float(orig_idle) + self.water_delta_k, MIN_WATER_K, MAX_WATER_K)
                )
                self.p["hot_water_warm_idle"] = float(
                    np.clip(float(orig_warm) + self.water_delta_k, MIN_WATER_K, MAX_WATER_K)
                )
            return super().get_action(obs)
        finally:
            self.p["hot_water_active"] = orig_active
            self.p["hot_water_idle"] = orig_idle
            self.p["hot_water_warm_idle"] = orig_warm
