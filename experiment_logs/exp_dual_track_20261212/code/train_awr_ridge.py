"""Train a NumPy-only offline AWR Ridge residual ensemble."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
INPUT = ROOT / "awr_paired_tier2_18_modal.csv"
OUTPUT = ROOT / "awr_ridge_weights.json"


def ridge(x, y, alpha=10.0, weights=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones(len(x), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    design = np.column_stack((np.ones(len(x)), x))
    reg = np.eye(design.shape[1]) * alpha
    reg[0, 0] = 0.0
    if y.ndim == 1:
        rhs = design.T @ (w * y)
    else:
        rhs = design.T @ (w[:, None] * y)
    return np.linalg.solve(design.T @ (w[:, None] * design) + reg, rhs)


def main():
    with INPUT.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("mean_feat_12d")]

    x = np.asarray([json.loads(r["mean_feat_12d"]) for r in rows], dtype=float).reshape(-1, 12)
    y = np.asarray(
        [[float(r["delta_sat"]), float(r["delta_water"]), float(r["delta_p_ratio"])] for r in rows],
        dtype=float,
    )
    reward = np.asarray([float(r["block_r"]) - float(r["base_r"]) for r in rows], dtype=float)

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    z = (x - mean) / std

    value_coef = ridge(z, reward)
    value = np.column_stack((np.ones(len(z)), z)) @ value_coef
    advantage = reward - value
    beta = max(float(np.std(advantage)), 1e-6)
    awr = np.exp(np.clip(advantage / beta, -4.0, 4.0))

    positive = reward > 0.0
    weights = awr[positive] * reward[positive]
    indices = np.flatnonzero(positive)
    rng = np.random.default_rng(42)
    ensemble = []
    for _ in range(5):
        if len(indices):
            sample = rng.choice(indices, size=len(indices), replace=True)
            sample_w = weights[np.searchsorted(indices, sample)]
            coef = ridge(z[sample], y[sample], weights=sample_w)
        else:
            coef = ridge(z, y)
        ensemble.append({"intercept": coef[0].tolist(), "coef": coef[1:].T.tolist()})

    q = ridge(z, reward)
    model = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "ensemble": ensemble,
        "q_gain": {"intercept": float(q[0]), "coef": q[1:].tolist()},
        "thresholds": {"std_gate": 0.5, "min_lcb_gain": 0.0},
        "alpha": 10.0,
        "beta": beta,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(model, indent=2), encoding="utf-8")

    buildings = sorted({r["building"] for r in rows})
    scores = []
    for b in buildings:
        train = np.array([r["building"] != b for r in rows])
        test = ~train
        if train.any() and test.any():
            c = ridge(z[train], reward[train])
            pred = np.column_stack((np.ones(test.sum()), z[test])) @ c
            scores.append(float(np.mean((pred - reward[test]) ** 2)))

    lobo_mse = float(np.mean(scores)) if scores else float("nan")
    print(f"trained {len(rows)} rows; LOBO MSE={lobo_mse:.6g}; saved {OUTPUT}")


if __name__ == "__main__":
    main()
