"""Gate 3 One-Shot Locked OOD 12x30d Evaluation (CrownV6_Base_0RL vs CleanV3_Comp2)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
CODE_DIR = REPO_DIR / "experiment_logs" / "exp_score_drop_20261211" / "code"
OOD_MANIFEST = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211/ood/ood_manifest.json")
OOD_CSV = Path("/home/meoluoi/sbc_persist/exp_score_drop_20261211/ood/ood_12x30d.csv")

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from score_runner import run_batch


def main() -> None:
    manifest = json.loads(OOD_MANIFEST.read_text(encoding="utf-8"))
    meta_by_sc = {item["scenario"]: item for item in manifest["scenarios"]}
    scenarios: list[tuple[str, str, Path]] = [
        (item["building"], item["weather"], Path(item["scenario_dir"]))
        for item in manifest["scenarios"]
    ]
    print(f"[OOD] Loaded {len(scenarios)} locked OOD scenarios from {OOD_MANIFEST}", flush=True)

    run_batch(
        policy_name="CrownV6_Base_0RL",
        policy_spec="CrownV6_Base_0RL",
        scenarios=scenarios,
        csv_path=OOD_CSV,
        mode="gateway",
        n_steps=8640,
        workers=4,
        policy_kwargs={},
    )

    comp2_kw = {
        "enable_h1_multi_occ": True,
        "enable_h3_flow_return": True,
        "enable_h4_adaptive_precond": True,
    }
    run_batch(
        policy_name="CleanV3_Comp2",
        policy_spec="clean_v3_hypotheses:CleanV3Policy",
        scenarios=scenarios,
        csv_path=OOD_CSV,
        mode="gateway",
        n_steps=8640,
        workers=4,
        policy_kwargs=comp2_kw,
    )

    rows = list(csv.DictReader(open(OOD_CSV, "r", encoding="utf-8")))
    base = {r["scenario"]: r for r in rows if r["policy_name"] == "CrownV6_Base_0RL"}
    cand = {r["scenario"]: r for r in rows if r["policy_name"] == "CleanV3_Comp2"}

    drs, dcmfs, cold_drs, warm_drs, ashp_drs, def_drs = [], [], [], [], [], []
    wks: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    print(f"\n{'OOD Scenario':32s} | {'Scale':14s} | {'Clim':4s} | {'Heat':17s} | {'dR':>8s} | {'dCmf':>8s} | {'W1..W4'}")
    print("-" * 115)
    for item in manifest["scenarios"]:
        sc = item["scenario"]
        b, c = base[sc], cand[sc]
        dr = float(c["total_r"]) - float(b["total_r"])
        dc = float(c["total_cmf"]) - float(b["total_cmf"])
        w1 = float(c["w1_r"]) - float(b["w1_r"])
        w2 = float(c["w2_r"]) - float(b["w2_r"])
        w3 = float(c["w3_r"]) - float(b["w3_r"])
        w4 = float(c["w4_r"]) - float(b["w4_r"])
        drs.append(dr)
        dcmfs.append(dc)
        wks[1].append(w1)
        wks[2].append(w2)
        wks[3].append(w3)
        wks[4].append(w4)
        if item["climate_group"] == "cold":
            cold_drs.append(dr)
        else:
            warm_drs.append(dr)
        if item["heat_source"] == "AirSourceHeatPump":
            ashp_drs.append(dr)
        if item["scale"] != "train_scale":
            def_drs.append(dr)
        print(
            f"{sc:32s} | {item['scale']:14s} | {item['climate_group']:4s} | {item['heat_source']:17s} | "
            f"{dr:+8.4f} | {dc:+8.4f} | {w1:+.3f}/{w2:+.3f}/{w3:+.3f}/{w4:+.3f}"
        )

    mean_dr = float(np.mean(drs))
    trim1 = float(np.mean(sorted(drs)[:-1]))
    sum_dcmf = float(np.sum(dcmfs))
    cold_mean = float(np.mean(cold_drs))
    warm_mean = float(np.mean(warm_drs))
    ashp_min = float(np.min(ashp_drs))
    def_mean = float(np.mean(def_drs)) if def_drs else 0.0
    gate3_pass = (
        mean_dr > 0.0
        and trim1 > 0.0
        and sum_dcmf >= 0.0
        and cold_mean >= 0.0
        and warm_mean >= 0.0
        and ashp_min >= -0.01
    )
    summary: dict[str, Any] = {
        "policy": "CleanV3_Comp2",
        "n": len(drs),
        "mean_dR": round(mean_dr, 5),
        "trim_best1_mean_dR": round(trim1, 5),
        "median_dR": round(float(np.median(drs)), 5),
        "W_L_T": f"{sum(x > 1e-6 for x in drs)}/{sum(x < -1e-6 for x in drs)}/{sum(abs(x) <= 1e-6 for x in drs)}",
        "sum_dCmf": round(sum_dcmf, 5),
        "min_dCmf": round(float(np.min(dcmfs)), 5),
        "cold_mean_dR": round(cold_mean, 5),
        "warm_mean_dR": round(warm_mean, 5),
        "ashp_min_dR": round(ashp_min, 5),
        "default_ranges_mean_dR": round(def_mean, 5),
        "weekly_mean_dR": {w: round(float(np.mean(v)), 5) for w, v in wks.items()},
        "GATE3_PASS": gate3_pass,
    }
    print("\n[SUMMARY_OOD_12X30D]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
