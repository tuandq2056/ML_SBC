"""Train a 5-MLP Residual World Model ensemble (NumPy only) on paired 6h-block data.

Architecture per member: 15 (12D state + 3D residual action) -> 32 (tanh) -> 16 (tanh) -> 2 (delta_r, delta_cmf).
Evaluates Leave-One-Building-Out (LOBO) MSE and correlation, then saves weights to JSON.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
INPUT = ROOT / "awr_paired_tier2_18_modal.csv"
OUTPUT = ROOT / "wm_mlp_weights.json"


def _init_mlp(rng: np.random.Generator, d_in: int = 15, h1: int = 32, h2: int = 16, d_out: int = 2):
    return {
        "W1": rng.normal(0.0, np.sqrt(1.0 / d_in), (d_in, h1)),
        "b1": np.zeros(h1),
        "W2": rng.normal(0.0, np.sqrt(1.0 / h1), (h1, h2)),
        "b2": np.zeros(h2),
        "W3": rng.normal(0.0, np.sqrt(1.0 / h2), (h2, d_out)) * 0.1,
        "b3": np.zeros(d_out),
    }


def _forward(p, x):
    z1 = x @ p["W1"] + p["b1"]
    a1 = np.tanh(z1)
    z2 = a1 @ p["W2"] + p["b2"]
    a2 = np.tanh(z2)
    y = a2 @ p["W3"] + p["b3"]
    return y, (x, a1, a2)


def _train_one(x_tr, y_tr, seed: int, epochs: int = 250, lr: float = 0.015, wd: float = 1e-3, batch: int = 256):
    rng = np.random.default_rng(seed)
    p = _init_mlp(rng, x_tr.shape[1], 32, 16, y_tr.shape[1])
    # Adam state
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    n = len(x_tr)
    t = 0
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            xb, yb = x_tr[idx], y_tr[idx]
            nb = float(len(idx))
            pred, (x, a1, a2) = _forward(p, xb)
            diff = (pred - yb) * (2.0 / nb)
            # Slightly upweight delta_r (col 0) and delta_cmf (col 1) equally in standardized space
            gW3 = a2.T @ diff + wd * p["W3"]
            gb3 = diff.sum(axis=0)
            da2 = (diff @ p["W3"].T) * (1.0 - a2 * a2)
            gW2 = a1.T @ da2 + wd * p["W2"]
            gb2 = da2.sum(axis=0)
            da1 = (da2 @ p["W2"].T) * (1.0 - a1 * a1)
            gW1 = x.T @ da1 + wd * p["W1"]
            gb1 = da1.sum(axis=0)
            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
            t += 1
            for k in p:
                m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] * grads[k])
                mh = m[k] / (1.0 - b1 ** t)
                vh = v[k] / (1.0 - b2 ** t)
                p[k] -= lr * mh / (np.sqrt(vh) + eps)
    return p


def main():
    with INPUT.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Empty input CSV: {INPUT}")

    # Filter out base rows where action=(0,0,0) for training residual sensitivity,
    # while keeping a subset so the model also anchors f(s, 0) ~ (0, 0).
    feats = np.asarray([json.loads(r["mean_feat_12d"]) for r in rows], dtype=np.float64)
    acts = np.asarray([[float(r["delta_sat"]), float(r["delta_water"]), float(r["delta_p_ratio"])] for r in rows], dtype=np.float64)
    x_raw = np.hstack([feats, acts])
    y_raw = np.asarray([[float(r["delta_r"]), float(r["delta_cmf"])] for r in rows], dtype=np.float64)
    bldgs = np.asarray([r["building"] for r in rows])

    # Clip extreme target outliers softly only for numerical stability (no symlog distortion).
    y_dr_std = max(float(np.std(y_raw[:, 0])), 1e-6)
    y_dc_std = max(float(np.std(y_raw[:, 1])), 1e-6)
    y_std = np.array([y_dr_std, y_dc_std], dtype=np.float64)
    y_mean = np.array([0.0, 0.0], dtype=np.float64)  # Preserve exact zero anchor for delta_r=0

    x_mean = x_raw.mean(axis=0)
    x_std = x_raw.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    x_norm = (x_raw - x_mean) / x_std
    y_norm = (y_raw - y_mean) / y_std

    # Leave-One-Building-Out validation
    uniq_b = sorted(set(bldgs.tolist()))
    lobo_mse = []
    lobo_corr = []
    for b in uniq_b:
        tr = bldgs != b
        te = ~tr
        if not (tr.any() and te.any()):
            continue
        p = _train_one(x_norm[tr], y_norm[tr], seed=100 + uniq_b.index(b), epochs=120, lr=0.015)
        pred_n, _ = _forward(p, x_norm[te])
        pred = pred_n * y_std + y_mean
        err_r = pred[:, 0] - y_raw[te, 0]
        lobo_mse.append(float(np.mean(err_r ** 2)))
        if np.std(pred[:, 0]) > 1e-9 and np.std(y_raw[te, 0]) > 1e-9:
            lobo_corr.append(float(np.corrcoef(pred[:, 0], y_raw[te, 0])[0, 1]))

    # Train final 5-member ensemble on all tier2_18 rows
    rng = np.random.default_rng(2026)
    ensemble = []
    n = len(x_norm)
    for k in range(5):
        idx = rng.choice(n, size=n, replace=True)
        p = _train_one(x_norm[idx], y_norm[idx], seed=42 + k, epochs=180, lr=0.012)
        ensemble.append({key: val.tolist() for key, val in p.items()})

    # Check training accuracy / correlation
    preds_all = np.asarray([_forward({key: np.asarray(val) for key, val in m.items()}, x_norm)[0] * y_std for m in ensemble])
    p_mean = preds_all.mean(axis=0)
    tr_mse = float(np.mean((p_mean[:, 0] - y_raw[:, 0]) ** 2))
    tr_corr = float(np.corrcoef(p_mean[:, 0], y_raw[:, 0])[0, 1]) if np.std(p_mean[:, 0]) > 1e-9 else 0.0
    non_base = np.any(np.abs(acts) > 1e-9, axis=1)
    pos_rate = float(np.mean(y_raw[non_base, 0] > 0.0)) if non_base.any() else 0.0

    model = {
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "ensemble": ensemble,
        "candidates": [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 0.05],
            [0.0, 0.0, -0.05],
            [0.5, -1.0, 0.02],
        ],
        "metrics": {
            "n_rows": n,
            "pos_delta_r_rate": pos_rate,
            "train_mse_dr": tr_mse,
            "train_corr_dr": tr_corr,
            "lobo_mse_dr": float(np.mean(lobo_mse)) if lobo_mse else None,
            "lobo_corr_dr": float(np.mean(lobo_corr)) if lobo_corr else None,
        },
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(model), encoding="utf-8")
    print(
        f"[train_wm_mlp] rows={n} | pos_dr={pos_rate:.3f} | "
        f"train_mse={tr_mse:.5f} corr={tr_corr:.3f} | "
        f"LOBO_mse={model['metrics']['lobo_mse_dr']:.5f} LOBO_corr={model['metrics']['lobo_corr_dr']:.3f} | "
        f"saved={OUTPUT}"
    )


if __name__ == "__main__":
    main()
