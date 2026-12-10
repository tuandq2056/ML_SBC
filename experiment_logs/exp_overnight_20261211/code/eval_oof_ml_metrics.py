"""Dependency-light OOF metrics for causal zone occupancy and lag-aligned thermal forecasts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_NPZ = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211/discovery/oof_traj_7d.npz")
DEFAULT_OUT = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211/discovery/oof_ml_metrics.json")


def _scores(prob: np.ndarray, truth: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    pred = prob >= thr
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2.0 * precision * recall / max(precision + recall, 1e-12)),
        "brier": float(np.mean((prob.astype(float) - truth.astype(float)) ** 2)),
        "n": int(truth.size),
    }


def _causal_occ_empty_probs(d: dict[str, np.ndarray], alpha_occ: float = 0.85, eta: float = 0.12) -> np.ndarray:
    """Mass-conserving causal Bayesian zone occupancy filter -> P(empty) of shape (T, Z)."""
    T_zones = d["T_zones"]
    num_occ = d["num_occ"]
    hod = d["hod"]
    ahu_ids = d["ahu_ids"]
    T, Z = T_zones.shape
    peak_occ = max(float(np.max(num_occ)), float(Z))
    cap = max(1.0, float(math.ceil(peak_occ / max(1, Z) - 1e-9)))
    n_hat = np.full(Z, cap, dtype=float)
    ema = np.zeros(Z, dtype=float)
    out_empty_prob = np.zeros((T, Z), dtype=float)
    groups = [np.where(ahu_ids == g)[0] for g in np.unique(ahu_ids)]
    for t in range(1, T):
        raw_dt = T_zones[t] - T_zones[t - 1]
        anom = raw_dt - np.median(raw_dt)
        for grp in groups:
            if grp.size >= 4:
                anom[grp] = raw_dt[grp] - np.median(raw_dt[grp])
        ema = (1.0 - eta) * ema + eta * anom
        c_now = max(0.0, float(num_occ[t]))
        c_prev = max(0.0, float(num_occ[t - 1]))
        delta = c_now - c_prev
        if c_now <= 0.0 and c_prev <= 0.0:
            n_hat[:] = 0.0
        elif delta > 0.0:
            # Morning / arrival mass-conserving attribution
            ev_in = np.maximum(0.0, ema)
            sc = max(1e-4, float(np.median(np.abs(ema))) + 1e-4)
            room_left = np.maximum(0.0, cap - n_hat)
            w = room_left * np.exp(np.clip(alpha_occ * ev_in / sc, -10.0, 10.0))
            w_sum = float(w.sum())
            if w_sum > 1e-12:
                n_hat = np.clip(n_hat + delta * (w / w_sum), 0.0, cap)
            else:
                n_hat = np.full(Z, min(cap, c_now / Z), dtype=float)
        elif delta < 0.0 and float(hod[t]) >= 13.0:
            # Afternoon departure mass-conserving attribution (supports multi-person departures)
            moved = -delta
            ev_out = np.maximum(0.0, -ema)
            sc = max(1e-4, float(np.median(np.abs(ema))) + 1e-4)
            w = np.maximum(0.0, n_hat) * np.exp(np.clip(alpha_occ * ev_out / sc, -10.0, 10.0))
            w_sum = float(w.sum())
            if w_sum > 1e-12:
                n_hat = np.clip(n_hat - moved * (w / w_sum), 0.0, cap)
        # Re-anchor total mass to observed c_now when positive
        if c_now > 0.0 and float(n_hat.sum()) > 1e-12:
            n_hat = np.clip(n_hat * (c_now / float(n_hat.sum())), 0.0, cap)
        out_empty_prob[t] = np.clip(1.0 - n_hat / cap, 0.0, 1.0)
    return out_empty_prob


def evaluate(npz_path: Path) -> dict:
    data = np.load(npz_path)
    groups: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        if "__" not in key:
            continue
        scenario, name = key.rsplit("__", 1)
        groups.setdefault(scenario, {})[name] = data[key]

    fold_data: dict[int, list[tuple[str, dict[str, np.ndarray]]]] = {}
    for scenario, d in groups.items():
        prefix = scenario.split("__", 1)[0]
        fold = 0 if prefix in {"building_train_1", "building_train_7"} else (1 if prefix in {"building_train_2", "building_train_5"} else 2)
        fold_data.setdefault(fold, []).append((scenario, d))

    result: dict = {"occupancy": {}, "temperature": {}, "folds": sorted(fold_data)}
    occ_rows = []
    for fold, items in sorted(fold_data.items()):
        train = [x for f, vals in fold_data.items() if f != fold for x in vals]
        best_alpha = 0.85
        best_brier = 1e9
        for cand_alpha in (0.50, 0.85, 1.25, 1.80):
            ps, ts = [], []
            for _, d in train:
                p_emp = _causal_occ_empty_probs(d, alpha_occ=cand_alpha)
                mask_t = (d["cmode"] > 0.5) & (d["hod"] >= 13.0)
                if np.any(mask_t):
                    ps.append(p_emp[mask_t].reshape(-1))
                    ts.append((d["zone_avg_occ"][mask_t] <= 1e-6).reshape(-1))
            if ps:
                sc = _scores(np.concatenate(ps), np.concatenate(ts))
                if sc["brier"] < best_brier:
                    best_brier = sc["brier"]
                    best_alpha = cand_alpha

        causal_p, legacy_p, truth_y = [], [], []
        for _, d in items:
            mask_t = (d["cmode"] > 0.5) & (d["hod"] >= 13.0)
            if not np.any(mask_t):
                continue
            p_emp = _causal_occ_empty_probs(d, alpha_occ=best_alpha)
            causal_p.append(p_emp[mask_t].reshape(-1))
            truth_y.append((d["zone_avg_occ"][mask_t] <= 1e-6).reshape(-1))
            n_peak = max(float(np.max(d["num_occ"])), 1.0)
            b_emp = np.clip(1.0 - d["num_occ"] / n_peak, 0.0, 1.0)
            b_mat = np.broadcast_to(b_emp[:, None], d["zone_avg_occ"].shape)
            legacy_p.append(b_mat[mask_t].reshape(-1))

        if truth_y:
            vy = np.concatenate(truth_y)
            occ_rows.append({
                "fold": fold,
                "oof_alpha_occ": best_alpha,
                "causal_bayesian": _scores(np.concatenate(causal_p), vy, thr=0.5),
                "causal_bayesian_tau80": _scores(np.concatenate(causal_p), vy, thr=0.80),
                "legacy_uniform": _scores(np.concatenate(legacy_p), vy, thr=0.5),
            })
    result["occupancy"]["by_fold"] = occ_rows
    result["temperature"] = _temperature_metrics(data)
    return result


def _temperature_metrics(data) -> dict:
    out: dict = {"by_fold": []}
    scenarios = sorted({k.rsplit("__", 1)[0] for k in data.files if k.endswith("__T_zones")})
    for scenario in scenarios:
        def get(name):
            return data[f"{scenario}__{name}"]
        temps = get("T_zones")
        nxt = get("T_next")
        actions = get("actions")
        oat = get("oat")
        mode = get("cmode")
        damper = actions[:, :-1].mean(axis=1)
        valve = actions[:, -1:].mean(axis=1)
        preds = {}
        for lag, label in ((0, "lag_aligned"), (1, "lagged_action_t_minus_1")):
            xs, ys = [], []
            for i in range(len(temps) - 1):
                ai = max(0, i - lag)
                xs.append([1.0, damper[ai], valve[ai], oat[i] - temps[i].mean(), mode[i]])
                ys.append((nxt[i] - temps[i]).mean())
            x = np.asarray(xs)
            y = np.asarray(ys)
            beta, *_ = np.linalg.lstsq(x, y, rcond=None)
            pred = x @ beta
            metrics = {}
            for k in (1, 3):
                err = [abs(float((temps[i + k].mean() - temps[i].mean()) - pred[i] * k)) for i in range(len(temps) - k)]
                metrics[f"{k}_step_mae"] = float(np.mean(err))
            preds[label] = metrics
        fold = 0 if scenario.startswith(("building_train_1__", "building_train_7__")) else (1 if scenario.startswith(("building_train_2__", "building_train_5__")) else 2)
        out["by_fold"].append({"scenario": scenario, "fold": fold, **preds})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()
    result = evaluate(a.npz)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["occupancy"], indent=2))


if __name__ == "__main__":
    main()
