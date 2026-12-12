"""Parallel Paired Per-Step CRN Ablation Runner on Modal for Crown v6 & CleanV3 x Crown (01_full6).

Uses the EXACT blake2s per-step CRN seeding & phase-energy diagnostics from
notebooks/crown_meo_30d/audit.py so every score is bit-for-bit comparable with
wave_crown_v7_physics and wave_crown_meo.

Usage (from Windows PowerShell in c:\\Users\\dphong\\ML_SBC):
    # 1. Fast end-to-end smoke test (2 scenarios x 288 steps, ~20s)
    .\\.venv_modal\\Scripts\\modal.exe run modal_ablation_crown.py --sweep smoke --suite smoke

    # 2. Group A Priority 1-4 sensitivity sweep on 8 representative scenarios x 7 days (~3-5 min)
    .\\.venv_modal\\Scripts\\modal.exe run modal_ablation_crown.py --sweep group_a_all --suite canary8 --base crown_v6

    # 3. Full 30 scenarios x 30 days (8640 steps) CRN verification (~20-25 min)
    .\\.venv_modal\\Scripts\\modal.exe run modal_ablation_crown.py --sweep group_a_priority3 --suite full30 --base crown_v6
"""
from __future__ import annotations

import csv
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

REPO_DIR = Path(__file__).resolve().parent
DATA_MOUNT = "/data"

app = modal.App("sbc-crown-crn-ablation")
vol = modal.Volume.from_name("sbc-data-vol")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy==2.0.2",
        "scipy==1.16.3",
        "pandas==2.3.3",
        "gin-config==0.5.0",
        "gymnasium==1.2.0",
        "absl-py==2.5.1",
        "pydantic==2.14.4",
        "protobuf==7.36.2",
        "pyarrow==26.0.1",
        "pyyaml==6.0.4",
        "holidays==0.110",
        "numba==0.60.0",
        "pytz==2026.6",
        "matplotlib==3.11.2",
        "seaborn==0.13.2",
        "plotly==5.24.1",
        "opencv-python-headless==5.1.0.95",
        "scikit-learn==1.9.1",
    )
    .env(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
        }
    )
    .add_local_file(str(REPO_DIR / "physics_foundation.py"), "/app/physics_foundation.py")
    .add_local_file(str(REPO_DIR / "smooth_physics_foundation.py"), "/app/smooth_physics_foundation.py")
    .add_local_file(str(REPO_DIR / "nextgen_physics_base.py"), "/app/nextgen_physics_base.py")
    .add_local_file(str(REPO_DIR / "nextgen_boost_policies.py"), "/app/nextgen_boost_policies.py")
    .add_local_file(str(REPO_DIR / "nextgen_apex_hybrid.py"), "/app/nextgen_apex_hybrid.py")
    .add_local_file(str(REPO_DIR / "nextgen_crown_v4.py"), "/app/nextgen_crown_v4.py")
    .add_local_file(str(REPO_DIR / "nextgen_crown_v5.py"), "/app/nextgen_crown_v5.py")
    .add_local_file(str(REPO_DIR / "nextgen_crown_v6.py"), "/app/nextgen_crown_v6.py")
    .add_local_file(
        str(REPO_DIR / "experiment_logs/exp_score_drop_20261211/code/clean_v3_hypotheses.py"),
        "/app/clean_v3_hypotheses.py",
    )
    .add_local_file(
        str(REPO_DIR / "notebooks/crown_meo_30d/audit.py"),
        "/app/ml_audit.py",
    )
)

SMOKE_2 = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
]

CANARY_8 = [
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_2/fairbanks_2",
    "building_train_4/denver_2",
    "building_train_4/singapore_3",
    "building_train_5/singapore_4",
    "building_train_7/fairbanks_7",
    "building_train_8/atlanta_1",
]

CSV_FIELDS = [
    "policy_name",
    "base_kind",
    "scenario",
    "steps",
    "score",
    "total_reward",
    "comfort_regret",
    "energy_cost",
    "carbon",
    "gas_kWh",
    "cooling_kWh",
    "fan_kWh",
    "pump_kWh",
    "released_zone_steps",
    "occupied_release_zone_steps",
    "mean_ms_step",
    "wall_sec",
    "overrides_json",
]


def _get_sweep_variants(sweep: str) -> list[tuple[str, dict[str, Any]]]:
    """Return list of (variant_name, parameter_overrides) matching Report Section 5.2 Group A."""
    p1 = [
        ("p1_lead_1.25", {"y_coldstart_min_lead_h": 1.25}),
        ("p1_lead_2.00", {"y_coldstart_min_lead_h": 2.00}),
        ("p1_plant_140k", {"y_coldstart_plant_w": 140000.0}),
        ("p1_plant_220k", {"y_coldstart_plant_w": 220000.0}),
    ]
    p2 = [
        ("p2_ysafety_0.88", {"y_safety": 0.88}),
        ("p2_ysafety_0.96", {"y_safety": 0.96}),
        ("p2_ymaxlead_3.0", {"y_max_lead_hours": 3.0}),
        ("p2_ymaxlead_4.5", {"y_max_lead_hours": 4.5}),
    ]
    p3 = [
        ("p3_occmin_4", {"occ_min_samples": 4}),
        ("p3_occmin_6", {"occ_min_samples": 6}),
        ("p3_occ_cold_6.0", {"occ_release_cold_k": 6.0}),
        ("p3_occ_cold_8.0", {"occ_release_cold_k": 8.0}),
    ]
    p4 = [
        ("p4_df_oat_-10", {"deepfreeze_precharge_oat_c": -10.0}),
        ("p4_df_oat_0", {"deepfreeze_precharge_oat_c": 0.0}),
        ("p4_h1b_oat_4", {"final_step_oat_c": 4.0}),
        ("p4_h1b_oat_12", {"final_step_oat_c": 12.0}),
    ]
    presets = {
        "smoke": [("base", {}), ("occ_cold_6.0", {"occ_release_cold_k": 6.0})],
        "group_a_priority1": [("base", {})] + p1,
        "group_a_priority2": [("base", {})] + p2,
        "group_a_priority3": [("base", {})] + p3,
        "group_a_priority4": [("base", {})] + p4,
        "group_a_all": [("base", {})] + p1 + p2 + p3 + p4,
        "p3_30d_confirm": [
            ("base", {}),
            ("p3_occmin_4", {"occ_min_samples": 4}),
            ("p3_occ_cold_8.0", {"occ_release_cold_k": 8.0}),
        ],
    }
    if sweep not in presets:
        raise ValueError(f"Unknown sweep {sweep!r}. Choose from: {sorted(presets)}")
    return presets[sweep]


def _discover_scenarios(suite: str) -> tuple[list[str], int]:
    if suite == "smoke":
        return SMOKE_2, 288
    if suite == "canary8":
        return CANARY_8, 2016
    base = REPO_DIR / "smart_buildings" / "training_scenarios"
    all30 = sorted(
        p.parent.relative_to(base).as_posix()
        for p in base.glob("building_train_*/*/config.gin")
    )
    if len(all30) != 30:
        raise ValueError(f"Expected 30 training scenarios under {base}, found {len(all30)}")
    if suite == "full30_7d":
        return all30, 2016
    if suite == "full30":
        return all30, 8640
    raise ValueError(f"Unknown suite {suite!r}. Choose from: smoke, canary8, full30_7d, full30")


@app.function(image=image, volumes={DATA_MOUNT: vol}, cpu=1.0, memory=2048, timeout=3600)
def eval_one(item: dict[str, Any]) -> dict[str, Any]:
    for p in (DATA_MOUNT, "/app"):
        if p not in sys.path:
            sys.path.insert(0, p)

    import ml_audit

    base_kind = str(item["base_kind"])
    policy_name = str(item["policy_name"])
    overrides = dict(item["overrides"])
    scenario = str(item["scenario"])
    steps = int(item["steps"])

    if base_kind == "crown_v6":
        from nextgen_crown_v6 import NextGenCrownV6Policy

        base_cls = NextGenCrownV6Policy
        base_defaults = dict(NextGenCrownV6Policy.DEFAULTS)
    elif base_kind == "full6":
        from clean_v3_hypotheses import CleanV3Policy

        base_cls = CleanV3Policy
        base_defaults = dict(
            CleanV3Policy.DEFAULTS,
            occ_release_cold_k=6.0,
            enable_h1_multi_occ=True,
            enable_h3_flow_return=True,
            enable_h4_adaptive_precond=True,
        )
    else:
        raise ValueError(f"Unsupported base_kind: {base_kind}")

    class AblationCandidate(base_cls):
        name = policy_name
        DEFAULTS = dict(base_defaults, **overrides)

    root = Path(DATA_MOUNT)
    config = root / "smart_buildings" / "training_scenarios" / scenario / "config.gin"
    t0 = time.perf_counter()
    rows = ml_audit.rollout(root, config, AblationCandidate, steps)
    wall_sec = time.perf_counter() - t0

    tot_steps = sum(int(r["steps"]) for r in rows)
    tot_reward = math.fsum(float(r["reward"]) for r in rows)
    score = abs(tot_reward / max(1, tot_steps))
    action_ms_sum = math.fsum(float(r["action_ms_sum"]) for r in rows)

    out = {
        "policy_name": policy_name,
        "base_kind": base_kind,
        "scenario": scenario,
        "steps": tot_steps,
        "score": f"{score:.12f}",
        "total_reward": f"{tot_reward:.8f}",
        "comfort_regret": f"{math.fsum(float(r['comfort_regret']) for r in rows):.8f}",
        "energy_cost": f"{math.fsum(float(r['energy_cost']) for r in rows):.8f}",
        "carbon": f"{math.fsum(float(r['carbon']) for r in rows):.8f}",
        "gas_kWh": f"{math.fsum(float(r['gas_kWh']) for r in rows):.6f}",
        "cooling_kWh": f"{math.fsum(float(r['cooling_kWh']) for r in rows):.6f}",
        "fan_kWh": f"{math.fsum(float(r['fan_kWh']) for r in rows):.6f}",
        "pump_kWh": f"{math.fsum(float(r['pump_kWh']) for r in rows):.6f}",
        "released_zone_steps": int(sum(int(r["released_zone_steps"]) for r in rows)),
        "occupied_release_zone_steps": int(sum(int(r["occupied_release_zone_steps"]) for r in rows)),
        "mean_ms_step": f"{(action_ms_sum / max(1, tot_steps)):.4f}",
        "wall_sec": f"{wall_sec:.2f}",
        "overrides_json": json.dumps(overrides, sort_keys=True),
    }
    gc.collect()
    return out


def _print_summary(csv_path: Path, base_kind: str, steps: int) -> None:
    rows = [
        r for r in csv.DictReader(open(csv_path, "r", encoding="utf-8"))
        if r["base_kind"] == base_kind and int(r["steps"]) == steps
    ]
    by_pol: dict[str, dict[str, float]] = defaultdict(dict)
    ms_pol: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_pol[r["policy_name"]][r["scenario"]] = float(r["score"])
        ms_pol[r["policy_name"]].append(float(r["mean_ms_step"]))

    ref = by_pol.get("base", {})
    if not ref:
        return
    print(f"\n=== Paired CRN Summary ({base_kind}, steps={steps}, n_scen={len(ref)}) ===")
    print(f"{'Policy':22s} | {'Score (lower=better)':>20s} | {'Gain vs base':>14s} | {'W/T/L':>9s} | {'Worst':>13s} | {'ms/st':>6s}")
    print("-" * 100)
    ranked = sorted(by_pol.items(), key=lambda kv: sum(kv[1].values()) / max(1, len(kv[1])))
    for pol, sc_map in ranked:
        common = sorted(set(ref) & set(sc_map))
        if not common:
            continue
        mean_sc = sum(sc_map[s] for s in common) / len(common)
        gains = [ref[s] - sc_map[s] for s in common]
        mean_g = sum(gains) / len(gains)
        w = sum(1 for g in gains if g > 1e-12)
        t = sum(1 for g in gains if abs(g) <= 1e-12)
        l = sum(1 for g in gains if g < -1e-12)
        worst = min(gains)
        ms = sum(ms_pol[pol]) / max(1, len(ms_pol[pol]))
        print(f"{pol:22s} | {mean_sc:20.12f} | {mean_g:+14.9f} | {w:2d}/{t:2d}/{l:2d} | {worst:+13.9f} | {ms:6.2f}")


@app.local_entrypoint()
def main(
    sweep: str = "smoke",
    suite: str = "smoke",
    base: str = "crown_v6",
    csv_out: str = "",
) -> None:
    variants = _get_sweep_variants(sweep)
    scenarios, steps = _discover_scenarios(suite)
    out_path = Path(csv_out) if csv_out else (REPO_DIR / "experiment_logs" / "modal_ablations" / f"{base}_{sweep}_{suite}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, str, str, int]] = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["policy_name"], r["base_kind"], r["scenario"], int(r["steps"])))

    items = []
    for pname, overrides in variants:
        for sc in scenarios:
            if (pname, base, sc, steps) not in done:
                items.append(
                    {
                        "policy_name": pname,
                        "base_kind": base,
                        "scenario": sc,
                        "steps": steps,
                        "overrides": overrides,
                    }
                )

    if not items:
        print(f"[modal_ablation] All {len(variants) * len(scenarios)} runs already cached in {out_path}")
    else:
        print(
            f"[modal_ablation] Launching {len(items)} parallel Modal containers "
            f"(base={base}, sweep={sweep}, suite={suite}, steps={steps})...",
            flush=True,
        )
        write_hdr = not out_path.exists() or out_path.stat().st_size == 0
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_hdr:
                writer.writeheader()
                f.flush()
            for row in eval_one.map(items, order_outputs=False):
                writer.writerow(row)
                f.flush()
                print(
                    f"  done {row['policy_name']:18s} | {row['scenario']:28s} | "
                    f"score={row['score']} | ms={row['mean_ms_step']} | wall={row['wall_sec']}s",
                    flush=True,
                )

    _print_summary(out_path, base, steps)
