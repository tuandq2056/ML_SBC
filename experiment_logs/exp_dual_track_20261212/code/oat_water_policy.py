"""OAT-gated hot-water headroom wrapper on TwoNodeDispatchPolicy.

Addresses valve saturation (water_cap) in freezing climates without touching
engaged timing, AHU grids, or warm-climate idle water (310 K).
Zero runtime overhead; falls back strictly to TwoNodeDispatchPolicy when warm.
"""
from __future__ import annotations

import numpy as np

from two_node_dispatch import TwoNodeDispatchPolicy


class OATWaterBoostPolicy(TwoNodeDispatchPolicy):
    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        water_delta_k: float = 0.0,
        oat_gate_c: float | None = None,
        only_active: bool = True,
        boost_delta_k: float = 0.0,
        **kwargs,
    ):
        self.water_delta_k = float(water_delta_k)
        self.oat_gate_k = None if oat_gate_c is None else (float(oat_gate_c) + 273.15)
        self.only_active = bool(only_active)
        self.boost_delta_k = float(boost_delta_k)
        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)
        self._base_p = dict(self.p)

    def get_action(self, obs):
        dw = self.water_delta_k
        db = self.boost_delta_k
        apply_boost = (self.oat_gate_k is None) or (
            self.outside_ema is not None and float(self.outside_ema) < self.oat_gate_k
        )
        if not apply_boost or (abs(dw) < 1e-9 and abs(db) < 1e-9):
            return super().get_action(obs)
        self.p["hot_water_active"] = float(np.clip(self._base_p["hot_water_active"] + dw, 308.0, 358.0))
        if not self.only_active:
            self.p["hot_water_idle"] = float(np.clip(self._base_p["hot_water_idle"] + dw, 308.0, 358.0))
            self.p["hot_water_warm_idle"] = float(np.clip(self._base_p["hot_water_warm_idle"] + dw, 308.0, 358.0))
        if abs(db) >= 1e-9:
            self.p["hot_water_boost"] = float(np.clip(self._base_p["hot_water_boost"] + db, 320.0, 360.0))
        try:
            return super().get_action(obs)
        finally:
            self.p["hot_water_active"] = self._base_p["hot_water_active"]
            self.p["hot_water_idle"] = self._base_p["hot_water_idle"]
            self.p["hot_water_warm_idle"] = self._base_p["hot_water_warm_idle"]
            self.p["hot_water_boost"] = self._base_p["hot_water_boost"]
