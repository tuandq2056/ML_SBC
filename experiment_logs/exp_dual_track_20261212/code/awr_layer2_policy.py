"""Safe Parameter-Space Offline AWR Layer 2 wrapper on TwoNodeDispatchPolicy.

Properties:
- Never modifies TwoNodeDispatchPolicy (LB 0.00931).
- Zero-Init Identity: when model_path is None and no fixed/explore override is set,
  delegates directly to TwoNodeDispatchPolicy bit-for-bit.
- Pure NumPy inference (< 0.05 ms overhead), 0 PyTorch, 0 sklearn, no symlog.
- Applies bounded macro residuals:
  * delta_sat in [-1.0, +1.0] K
  * delta_hot_water in [-2.0, +2.0] K
  * delta_pressure_ratio in [-0.08, +0.08]
- Never forces night/weekend engaged=True early.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from two_node_dispatch import (
    DESIGN_PRESSURE_PA,
    MIN_PRESSURE_PA,
    TwoNodeDispatchPolicy,
)


class SafeAWRLayer2Policy(TwoNodeDispatchPolicy):
    FEATURE_DIM = 12

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        model_path=None,
        explore_sigma=0.0,
        fixed_delta_water=0.0,
        fixed_delta_sat=0.0,
        fixed_delta_pressure_ratio=0.0,
        use_fast_grid=False,
        fast_grid_min_zones=95,
        std_gate=0.5,
        min_lcb_gain=0.0,
        seed=42,
        **kwargs,
    ):
        self.model_path = model_path
        self.explore_sigma = max(0.0, float(explore_sigma))
        self.fixed_delta_water = float(fixed_delta_water)
        self.fixed_delta_sat = float(fixed_delta_sat)
        self.fixed_delta_pressure_ratio = float(fixed_delta_pressure_ratio)
        self.use_fast_grid = bool(use_fast_grid)
        self.fast_grid_min_zones = int(fast_grid_min_zones)
        self.std_gate = float(std_gate)
        self.min_lcb_gain = float(min_lcb_gain)
        self._rng = np.random.default_rng(int(seed))
        self.zero_init = True
        self._model = None
        super().__init__(building_meta_data, action_spec=action_spec, **kwargs)
        self._base_p = dict(self.p)
        self._has_override = (
            abs(self.fixed_delta_sat) > 0.0
            or abs(self.fixed_delta_water) > 0.0
            or abs(self.fixed_delta_pressure_ratio) > 0.0
            or self.explore_sigma > 0.0
        )
        self._prev_oat_c = None
        self._last_feat = np.zeros(self.FEATURE_DIM, dtype=np.float64)
        self._last_sat = float(np.mean(self.sats))
        self._last_p_norm = 0.5
        self._last_res = (0.0, 0.0, 0.0)
        self.awr_steps = 0
        self.awr_active_steps = 0
        self.awr_gate_rejected = 0

        if model_path:
            try:
                p = Path(model_path)
                if not p.exists():
                    # Try sibling file inside /app/code_new (Modal mount) or ../results/.
                    here_p = Path(__file__).resolve().parent / Path(model_path).name
                    res_p = Path(__file__).resolve().parents[1] / "results" / Path(model_path).name
                    p = here_p if here_p.exists() else res_p
                data = json.loads(p.read_text(encoding="utf-8"))
                self._model = data
                self.zero_init = False
            except Exception:
                self._model = None
                self.zero_init = True

    def reset(self) -> None:
        super().reset()
        self._prev_oat_c = None
        self._last_feat = np.zeros(self.FEATURE_DIM, dtype=np.float64)
        self._last_sat = float(np.mean(self.sats))
        self._last_p_norm = 0.5
        self._last_res = (0.0, 0.0, 0.0)
        self.awr_steps = 0
        self.awr_active_steps = 0
        self.awr_gate_rejected = 0

    def _compute_features(self, temps, oat_k: float, hr: float, engaged: bool) -> np.ndarray:
        mid = 0.5 * (float(self.comfort_band[0]) + float(self.comfort_band[1]))
        err = np.asarray(temps, dtype=np.float64) - mid
        oat_c = float(oat_k) - 273.15
        d_oat = 0.0 if self._prev_oat_c is None else (oat_c - self._prev_oat_c)
        self._prev_oat_c = oat_c
        noise_mean = float(np.mean(self.noise)) if np.size(self.noise) else 0.0
        ang = 2.0 * math.pi * float(hr) / 24.0
        feat = np.array(
            [
                float(np.mean(err)),
                float(np.max(np.abs(err))),
                float(np.quantile(err, 0.10)),
                float(np.quantile(err, 0.90)),
                oat_c,
                d_oat,
                1.0 if engaged else 0.0,
                math.sin(ang),
                math.cos(ang),
                float(self._last_sat - 273.15),
                float(self._last_p_norm),
                noise_mean,
            ],
            dtype=np.float64,
        )
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_residual(self, feat: np.ndarray):
        if self.zero_init or not self._model:
            return 0.0, 0.0, 0.0, float("inf")
        try:
            mean = np.asarray(self._model["mean"], dtype=np.float64)
            std = np.maximum(np.asarray(self._model["std"], dtype=np.float64), 1e-8)
            x = (np.asarray(feat, dtype=np.float64).reshape(self.FEATURE_DIM) - mean) / std
            models = self._model["ensemble"]
            preds = np.asarray(
                [np.asarray(m["coef"], dtype=np.float64) @ x + np.asarray(m.get("intercept", [0.0, 0.0, 0.0]), dtype=np.float64) for m in models],
                dtype=np.float64,
            )
            pred = preds.mean(axis=0)
            unc = float(np.sqrt(np.mean(np.var(preds, axis=0))))
            qg = self._model.get("q_gain", {})
            q_val = float(np.asarray(qg.get("coef", np.zeros(self.FEATURE_DIM)), dtype=np.float64) @ x + float(qg.get("intercept", 0.0)))
            if (not np.isfinite(unc)) or unc > self.std_gate or (not np.isfinite(q_val)) or q_val <= self.min_lcb_gain:
                self.awr_gate_rejected += 1
                return 0.0, 0.0, 0.0, unc
            return float(pred[0]), float(pred[1]), float(pred[2]), unc
        except Exception:
            return 0.0, 0.0, 0.0, float("inf")

    def _get_step_residual(self, feat: np.ndarray):
        ds, dw, dp = 0.0, 0.0, 0.0
        if not self.zero_init:
            ds, dw, dp, _ = self.predict_residual(feat)
        if self._has_override:
            ds += self.fixed_delta_sat
            dw += self.fixed_delta_water
            dp += self.fixed_delta_pressure_ratio
            if self.explore_sigma > 0.0:
                ds += float(self._rng.normal(0.0, self.explore_sigma))
                dw += float(self._rng.normal(0.0, self.explore_sigma * 2.0))
                dp += float(self._rng.normal(0.0, self.explore_sigma * 0.05))
        ds = float(np.clip(ds, -1.0, 1.0))
        dw = float(np.clip(dw, -2.0, 2.0))
        dp = float(np.clip(dp, -0.08, 0.08))
        return ds, dw, dp

    def _eval_dispatch(self, group, est, low, high, load_tot, mass_now, outside, water, max_flow, engaged, hr, weekday):
        result = super()._eval_dispatch(group, est, low, high, load_tot, mass_now, outside, water, max_flow, engaged, hr, weekday)
        feat = self._compute_features(est, outside, hr, engaged)
        self._last_feat = feat
        if not result.get("run"):
            self._last_res = (0.0, 0.0, 0.0)
            return result
        self.awr_steps += 1
        if self.zero_init and not self._has_override:
            self._last_sat = float(result["setpoint"])
            self._last_p_norm = float(result["pressure"]) / DESIGN_PRESSURE_PA
            self._last_res = (0.0, 0.0, 0.0)
            return result

        ds, dw, dp = self._get_step_residual(feat)
        if abs(ds) > 1e-9 or abs(dw) > 1e-9 or abs(dp) > 1e-9:
            self.awr_active_steps += 1
        result["setpoint"] = float(np.clip(result["setpoint"] + ds, 285.0, 305.0))
        result["pressure"] = float(np.clip(result["pressure"] * (1.0 + dp), MIN_PRESSURE_PA, DESIGN_PRESSURE_PA))
        self._last_sat = float(result["setpoint"])
        self._last_p_norm = float(result["pressure"]) / DESIGN_PRESSURE_PA
        self._last_res = (ds, dw, dp)
        return result

    def get_action(self, obs):
        if self.zero_init and not self._has_override:
            return super().get_action(obs)
        dw = float(self._last_res[1])
        if self._has_override and self.zero_init:
            dw = float(np.clip(self.fixed_delta_water, -2.0, 2.0))
        if abs(dw) > 1e-9:
            self.p["hot_water_active"] = float(np.clip(self._base_p["hot_water_active"] + dw, 308.0, 355.0))
            self.p["hot_water_idle"] = float(np.clip(self._base_p["hot_water_idle"] + dw, 308.0, 355.0))
            self.p["hot_water_warm_idle"] = float(np.clip(self._base_p["hot_water_warm_idle"] + dw, 308.0, 355.0))
            self.p["hot_water_boost"] = float(np.clip(self._base_p["hot_water_boost"] + dw, 308.0, 355.0))
        try:
            return super().get_action(obs)
        finally:
            self.p["hot_water_active"] = self._base_p["hot_water_active"]
            self.p["hot_water_idle"] = self._base_p["hot_water_idle"]
            self.p["hot_water_warm_idle"] = self._base_p["hot_water_warm_idle"]
            self.p["hot_water_boost"] = self._base_p["hot_water_boost"]
