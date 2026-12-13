"""Lightweight Residual World Model Layer 2 policy (NumPy 5-MLP ensemble, LCB-gated).

Evaluates a small fixed set of 8 bounded macro-residual candidates around TwoNodeDispatchPolicy
using the learned 15->32->16->2 ensemble predicting (delta_r, delta_cmf) over a 6h block.
Selects a non-zero residual only if:
  * LCB = mean(delta_r) - lcb_k * std(delta_r) > min_lcb_gain
  * mean(delta_cmf) >= -max_cmf_drop
Otherwise returns the exact TwoNodeDispatchPolicy (LB 0.00931) action.
"""
from __future__ import annotations

import numpy as np

from awr_layer2_policy import SafeAWRLayer2Policy


class ResidualWM2NodePolicy(SafeAWRLayer2Policy):
    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        model_path="wm_mlp_weights.json",
        lcb_k=1.5,
        min_lcb_gain=0.002,
        max_cmf_drop=0.005,
        **kwargs,
    ):
        self.lcb_k = float(lcb_k)
        self.max_cmf_drop = float(max_cmf_drop)
        self.wm_selected = 0
        self.wm_total = 0
        super().__init__(
            building_meta_data,
            action_spec=action_spec,
            model_path=model_path,
            min_lcb_gain=min_lcb_gain,
            **kwargs,
        )
        self._wm_ready = False
        if self._model and "x_mean" in self._model and "ensemble" in self._model:
            try:
                self._x_mean = np.asarray(self._model["x_mean"], dtype=np.float64)
                self._x_std = np.maximum(np.asarray(self._model["x_std"], dtype=np.float64), 1e-8)
                self._y_mean = np.asarray(self._model["y_mean"], dtype=np.float64)
                self._y_std = np.asarray(self._model["y_std"], dtype=np.float64)
                self._cands = np.asarray(self._model["candidates"], dtype=np.float64)
                self._members = [
                    {k: np.asarray(v, dtype=np.float64) for k, v in m.items()}
                    for m in self._model["ensemble"]
                ]
                self._wm_ready = True
            except Exception:
                self._wm_ready = False
                self.zero_init = True

    def reset(self) -> None:
        super().reset()
        self.wm_selected = 0
        self.wm_total = 0

    def predict_residual(self, feat: np.ndarray):
        if not self._wm_ready:
            return 0.0, 0.0, 0.0, float("inf")
        try:
            f = np.asarray(feat, dtype=np.float64).reshape(self.FEATURE_DIM)
            k = self._cands.shape[0]
            x_raw = np.hstack([np.broadcast_to(f[None, :], (k, self.FEATURE_DIM)), self._cands])
            x = (x_raw - self._x_mean[None, :]) / self._x_std[None, :]
            preds = []
            for m in self._members:
                a1 = np.tanh(x @ m["W1"] + m["b1"])
                a2 = np.tanh(a1 @ m["W2"] + m["b2"])
                y = (a2 @ m["W3"] + m["b3"]) * self._y_std[None, :] + self._y_mean[None, :]
                preds.append(y)
            arr = np.asarray(preds, dtype=np.float64)  # (M, K, 2)
            dr_mean = arr[:, :, 0].mean(axis=0)
            dr_std = arr[:, :, 0].std(axis=0)
            dc_mean = arr[:, :, 1].mean(axis=0)

            lcb = dr_mean - self.lcb_k * dr_std
            # Candidate 0 is always Base (0, 0, 0)
            valid = (lcb > self.min_lcb_gain) & (dc_mean >= -self.max_cmf_drop)
            valid[0] = False
            self.wm_total += 1
            if not valid.any():
                return 0.0, 0.0, 0.0, float(dr_std[0])
            lcb_masked = np.where(valid, lcb, -1e18)
            best = int(np.argmax(lcb_masked))
            self.wm_selected += 1
            ds, dw, dp = self._cands[best]
            return float(ds), float(dw), float(dp), float(dr_std[best])
        except Exception:
            return 0.0, 0.0, 0.0, float("inf")
