"""Step 3 Tournament Runner: Canary 8x7d, Tier 1 30x7d (crn_7d), Stress 3x30d (gateway)."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
EXP_DIR = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211")
BASE_7D_PKL = Path("/home/meoluoi/sbc_persist/exp23_fast/base_all30_crown_v6_2016.pkl.gz")
BASE_30D_CSV = EXP_DIR / "tier2" / "base_tier2_18x30d.csv"

for p in (str(REPO_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_runner import CANARY_8, FOLD_MAP, SCEN_ROOT, run_batch, scenarios_from_pairs

STRESS_3 = [
    ("building_train_7", "fairbanks_7"),
    ("building_train_5", "denver_3"),
    ("building_train_2", "fairbanks_2"),
]


def _load_base_7d() -> dict[str, dict[str, float]]:
    with gzip.open(BASE_7D_PKL, "rb") as f:
        data = pickle.load(f)
    out: dict[str, dict[str, float]] = {}
    if isinstance(data, dict):
        items = data.values()
    else:
        items = data
    for item in items:
        sc = str(item["scenario"])
        out[sc] = {
            "total_r": float(np.sum(item["step_r"])),
            "total_cmf": float(np.sum(item["step_cmf"])),
        }
    return out


def _load_base_30d() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(BASE_30D_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["policy_name"] == "CrownV6_Base_0RL":
                out[r["scenario"]] = {
                    "total_r": float(r["total_r"]),
                    "total_cmf": float(r["total_cmf"]),
                    "w1_r": float(r["w1_r"]),
                    "w2_r": float(r["w2_r"]),
                    "w3_r": float(r["w3_r"]),
                    "w4_r": float(r["w4_r"]),
                }
    return out


def _summarize_7d(rows: list[dict[str, Any]], base_7d: dict[str, dict[str, float]], label: str) -> dict[str, Any]:
    drs, dcmfs, per_fold = [], [], {0: [], 1: [], 2: []}
    details = []
    for r in rows:
        sc = r["scenario"]
        b = base_7d[sc]
        dr = float(r["total_r"]) - b["total_r"]
        dcmf = float(r["total_cmf"]) - b["total_cmf"]
        drs.append(dr)
        dcmfs.append(dcmf)
        fld = int(r["fold"])
        if fld in per_fold:
            per_fold[fld].append(dr)
        details.append((sc, fld, dr, dcmf, float(r["mean_ms_step"])))
    wins = sum(1 for x in drs if x > 1e-6)
    losses = sum(1 for x in drs if x < -1e-6)
    fold_means = {f: float(np.mean(v)) if v else 0.0 for f, v in per_fold.items()}
    summary = {
        "policy": label,
        "n": len(drs),
        "mean_dR": float(np.mean(drs)),
        "med_dR": float(np.median(drs)),
        "min_dR": float(np.min(drs)),
        "sum_dCmf": float(np.sum(dcmfs)),
        "min_dCmf": float(np.min(dcmfs)),
        "wins": wins,
        "losses": losses,
        "fold_means": fold_means,
        "all_folds_pos": all(v > 0.0 for v in fold_means.values() if len(per_fold[0]) > 0),
        "gate1_pass": all(v > 0.0 for v in fold_means.values()) and (float(np.sum(dcmfs)) >= 0.0) and (float(np.min(dcmfs)) >= -0.015),
    }
    print(f"\n=== 7d SUMMARY: {label} ===")
    for sc, fld, dr, dcmf, ms in sorted(details):
        print(f"  {sc:28s} F{fld} dR={dr:+.5f} dCmf={dcmf:+.5f} ms={ms:.3f}")
    print(f"  TOTAL: mean_dR={summary['mean_dR']:+.5f} med={summary['med_dR']:+.5f} min={summary['min_dR']:+.5f} W/L={wins}/{losses} sum_dCmf={summary['sum_dCmf']:+.5f} min_dCmf={summary['min_dCmf']:+.5f} folds={fold_means} GATE1={summary['gate1_pass']}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["canary", "tier1", "stress"])
    p.add_argument("--policy-name", required=True)
    p.add_argument("--policy-spec", required=True)
    p.add_argument("--kwargs-json", default="{}")
    args = p.parse_args()

    kw = json.loads(args.kwargs_json)
    if args.stage == "canary":
        base_7d = _load_base_7d()
        csv_path = EXP_DIR / "tier0" / "canary_8x7d.csv"
        rows = run_batch(args.policy_name, args.policy_spec, scenarios_from_pairs(CANARY_8), csv_path, mode="crn_7d", n_steps=2016, workers=6, policy_kwargs=kw)
        _summarize_7d(rows, base_7d, args.policy_name)
    elif args.stage == "tier1":
        base_7d = _load_base_7d()
        pairs = []
        for sc in sorted(base_7d.keys()):
            b, w = sc.split("/", 1)
            pairs.append((b, w))
        non_b2 = [(b, w) for b, w in pairs if b != "building_train_2"]
        b2_only = [(b, w) for b, w in pairs if b == "building_train_2"]
        csv_path = EXP_DIR / "tier1" / "tier1_30x7d.csv"
        run_batch(args.policy_name, args.policy_spec, scenarios_from_pairs(non_b2), csv_path, mode="crn_7d", n_steps=2016, workers=6, policy_kwargs=kw)
        rows = run_batch(args.policy_name, args.policy_spec, scenarios_from_pairs(b2_only), csv_path, mode="crn_7d", n_steps=2016, workers=4, policy_kwargs=kw)
        _summarize_7d(rows, base_7d, args.policy_name)
    elif args.stage == "stress":
        base_30d = _load_base_30d()
        csv_path = EXP_DIR / "tier1" / "stress_3x30d.csv"
        rows = run_batch(args.policy_name, args.policy_spec, scenarios_from_pairs(STRESS_3), csv_path, mode="gateway", n_steps=8640, workers=3, policy_kwargs=kw)
        print(f"\n=== STRESS 3x30d SUMMARY: {args.policy_name} ===")
        for r in rows:
            sc = r["scenario"]
            b = base_30d[sc]
            dr = float(r["total_r"]) - b["total_r"]
            dcmf = float(r["total_cmf"]) - b["total_cmf"]
            dw = [float(r[f"w{k}_r"]) - b[f"w{k}_r"] for k in (1, 2, 3, 4)]
            print(f"  {sc:28s} dR={dr:+.5f} dCmf={dcmf:+.5f} W1..4={[round(x, 4) for x in dw]} W3+W4={dw[2]+dw[3]:+.5f} ms={r['mean_ms_step']}")


if __name__ == "__main__":
    main()
