"""Pure-NumPy runtime inference for GPU-trained ZoneOccupancySetNet & ResidualActor (0 PyTorch, 0 sklearn)."""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from wm_lab.schema import BuildingSchema

_GELU_K = math.sqrt(2.0 / math.pi)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Fast float32 GELU tanh approximation (NumPy-only, ~4x faster than float64 erf)."""
    z = np.asarray(x, dtype=np.float32)
    return 0.5 * z * (1.0 + np.tanh(np.float32(_GELU_K) * (z + np.float32(0.044715) * (z * z * z))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _resolve_weights_path(weights_path: str | Path, modal_fallback: str) -> Path:
    p = Path(str(weights_path))
    if p.exists():
        return p
    fb = Path(modal_fallback)
    return fb if fb.exists() else p


class PureNumpyOccSetNet:
    """Online pure-NumPy executor for GPU-trained ZoneOccupancySetNet (`AUROC=0.957`)."""

    def __init__(self, weights_path: str | Path, building_meta_data: Mapping[str, Any], action_spec: Any, hist_len: int = 24) -> None:
        self.schema = BuildingSchema(building_meta_data, action_spec)
        self.hist_len = int(hist_len)
        wp = _resolve_weights_path(weights_path, "/data/weights/nb2/occ_wm_best_weights.npz")
        with np.load(str(wp), allow_pickle=False) as d:
            self.w = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
        self.mean = self.w["norm_mean"].astype(np.float32)
        self.std = np.maximum(self.w["norm_std"].astype(np.float32), 1e-6)
        self.reset()

    def reset(self) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=self.hist_len)
        self._raw_buf: deque[np.ndarray] = deque(maxlen=self.hist_len)
        self._prev_temp: np.ndarray | None = None
        self._prev_total_occ: float | None = None

    def extract_24d(self, obs: np.ndarray) -> np.ndarray:
        """Build exact 24D causal per-zone features matching `collect_offline_dataset.py`."""
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        base19 = self.schema.extract_zone_state(arr)
        temps = base19[:, 0].astype(np.float64)
        total_occ = float(arr[self.schema.occ_idx]) if self.schema.occ_idx >= 0 else 0.0
        dtemp = np.zeros(self.schema.n_zones, dtype=np.float32) if self._prev_temp is None else (temps - self._prev_temp).astype(np.float32)
        docc = 0.0 if self._prev_total_occ is None else (total_occ - self._prev_total_occ) / 10.0
        self._prev_temp = temps.copy()
        self._prev_total_occ = total_occ

        dow_sin = float(arr[self.schema.dow_sin_idx]) if self.schema.dow_sin_idx >= 0 else 0.0
        dow_cos = float(arr[self.schema.dow_cos_idx]) if self.schema.dow_cos_idx >= 0 else 1.0
        extras = np.empty((self.schema.n_zones, 5), dtype=np.float32)
        extras[:, 0] = dow_sin
        extras[:, 1] = dow_cos
        extras[:, 2] = dtemp
        extras[:, 3] = total_occ / 100.0
        extras[:, 4] = docc
        return np.concatenate((base19, extras), axis=1).astype(np.float32)

    def _run_gru(self, seq: np.ndarray) -> np.ndarray:
        """seq: (V, H, 64) -> hidden state (V, 96)."""
        w_ih = self.w["occ.gru.weight_ih_l0"]
        w_hh = self.w["occ.gru.weight_hh_l0"]
        b_ih = self.w["occ.gru.bias_ih_l0"]
        b_hh = self.w["occ.gru.bias_hh_l0"]
        v, h_steps, _ = seq.shape
        hid = w_hh.shape[1]
        h = np.zeros((v, hid), dtype=np.float32)
        gi_all = seq @ w_ih.T + b_ih
        for t in range(h_steps):
            gi = gi_all[:, t, :]
            gh = h @ w_hh.T + b_hh
            r = _sigmoid(gi[:, :hid] + gh[:, :hid])
            z = _sigmoid(gi[:, hid : 2 * hid] + gh[:, hid : 2 * hid])
            n = np.tanh(gi[:, 2 * hid :] + r * gh[:, 2 * hid :])
            h = (1.0 - z) * n + z * h
        return h

    def _run_attn_layer(self, x: np.ndarray, idx: int) -> np.ndarray:
        """Exact post-norm 4-head Self-Attention TransformerEncoderLayer (V, 96)."""
        p = f"occ.attn.layers.{idx}"
        v, d = x.shape
        nhead = 4
        hd = d // nhead
        qkv = x @ self.w[f"{p}.self_attn.in_proj_weight"].T + self.w[f"{p}.self_attn.in_proj_bias"]
        q = qkv[:, :d].reshape(v, nhead, hd).transpose(1, 0, 2)
        k = qkv[:, d : 2 * d].reshape(v, nhead, hd).transpose(1, 0, 2)
        val = qkv[:, 2 * d :].reshape(v, nhead, hd).transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(hd)
        scores -= np.max(scores, axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn /= np.sum(attn, axis=-1, keepdims=True)
        ctx = (attn @ val).transpose(1, 0, 2).reshape(v, d)
        sa_out = ctx @ self.w[f"{p}.self_attn.out_proj.weight"].T + self.w[f"{p}.self_attn.out_proj.bias"]
        x = _layer_norm(x + sa_out, self.w[f"{p}.norm1.weight"], self.w[f"{p}.norm1.bias"])
        ff1 = np.maximum(0.0, x @ self.w[f"{p}.linear1.weight"].T + self.w[f"{p}.linear1.bias"])
        ff2 = ff1 @ self.w[f"{p}.linear2.weight"].T + self.w[f"{p}.linear2.bias"]
        return _layer_norm(x + ff2, self.w[f"{p}.norm2.weight"], self.w[f"{p}.norm2.bias"])

    def step(self, obs: np.ndarray, compute_occ: bool = True, keep_norm_buf: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Update raw + normalized 24-step ring buffers; skip heavy net when `compute_occ=False`."""
        feat = self.extract_24d(obs)
        self._raw_buf.append(feat)
        if keep_norm_buf or compute_occ:
            norm_feat = ((feat - self.mean) / self.std).astype(np.float32)
            self._buf.append(norm_feat)
        v = self.schema.n_zones
        if (not compute_occ) or len(self._buf) < self.hist_len:
            return np.ones(v, dtype=np.float32), np.ones(v, dtype=np.float32)

        hist = np.stack(self._buf, axis=1)
        seq = _gelu(hist @ self.w["occ.proj.weight"].T + self.w["occ.proj.bias"]).astype(np.float32)
        hz = self._run_gru(seq)
        hz = self._run_attn_layer(hz, 0)
        hz = self._run_attn_layer(hz, 1)
        logits = (hz @ self.w["occ.occ_head.weight"].T + self.w["occ.occ_head.bias"]).reshape(-1)
        cnt_raw = (hz @ self.w["occ.count_head.weight"].T + self.w["occ.count_head.bias"]).reshape(-1)
        probs = _sigmoid(logits).astype(np.float32)
        counts = np.log1p(np.exp(np.clip(cnt_raw, -20.0, 20.0))).astype(np.float32)
        return probs, counts


class PureNumpyResidualActor:
    """Pure-NumPy executor for NB1 HierarchicalResidualActor (`20` arrays, bounded deltas)."""

    def __init__(self, weights_path: str | Path, schema: BuildingSchema) -> None:
        self.schema = schema
        wp = _resolve_weights_path(weights_path, "/data/weights/nb1/best_residual_actor_numpy.npz")
        with np.load(str(wp), allow_pickle=False) as d:
            self.w = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
        self.mean = self.w["norm_mean"].astype(np.float32)
        self.std = np.maximum(self.w["norm_std"].astype(np.float32), 1e-6)
        self.ahu_oh = np.eye(self.schema.n_ahu, dtype=np.float32)[self.schema.zone_ahu]
        self.ahu_cnt = np.maximum(self.ahu_oh.sum(axis=0, keepdims=True).T, 1.0)

    def forward_from_buf(self, buf: deque[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute (dz (V, 2), da (K, 3), dw scalar) from raw 24D history buffer."""
        raw = np.stack(buf, axis=1)  # (V, H, 24)
        x = ((raw - self.mean) / self.std).astype(np.float32)
        seq = x @ self.w["encoder.project.weight"].T + self.w["encoder.project.bias"]
        w_ih = self.w["encoder.gru.weight_ih_l0"]
        w_hh = self.w["encoder.gru.weight_hh_l0"]
        b_ih = self.w["encoder.gru.bias_ih_l0"]
        b_hh = self.w["encoder.gru.bias_hh_l0"]
        v, h_steps, _ = seq.shape
        hid = w_hh.shape[1]
        h = np.zeros((v, hid), dtype=np.float32)
        gi_all = seq @ w_ih.T + b_ih
        for t in range(h_steps):
            gi = gi_all[:, t, :]
            gh = h @ w_hh.T + b_hh
            r = _sigmoid(gi[:, :hid] + gh[:, :hid])
            z = _sigmoid(gi[:, hid : 2 * hid] + gh[:, hid : 2 * hid])
            n = np.tanh(gi[:, 2 * hid :] + r * gh[:, 2 * hid :])
            h = (1.0 - z) * n + z * h
        ha = (self.ahu_oh.T @ h) / self.ahu_cnt
        hb = np.concatenate((h.mean(axis=0), h.max(axis=0)), axis=-1)
        z_hid = np.maximum(0.0, h @ self.w["actor.zone.0.weight"].T + self.w["actor.zone.0.bias"])
        dz = 0.20 * np.tanh(z_hid @ self.w["actor.zone.2.weight"].T + self.w["actor.zone.2.bias"])
        a_hid = np.maximum(0.0, ha @ self.w["actor.ahu.0.weight"].T + self.w["actor.ahu.0.bias"])
        da = 0.25 * np.tanh(a_hid @ self.w["actor.ahu.2.weight"].T + self.w["actor.ahu.2.bias"])
        w_hid = np.maximum(0.0, hb @ self.w["actor.water.0.weight"].T + self.w["actor.water.0.bias"])
        dw = float(0.25 * np.tanh(w_hid @ self.w["actor.water.2.weight"].T + self.w["actor.water.2.bias"])[0])
        return dz, da, dw
