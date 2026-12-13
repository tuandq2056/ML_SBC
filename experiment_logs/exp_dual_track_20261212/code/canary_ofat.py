"""Fast OFAT Canary runner for Track A, B, and C against CrownV6 and CleanV3_Comp2 baselines."""
from __future__ import annotations

import argparse
import csv
import gc
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import gin
import numpy as np

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
DATA_DIR = Path("/home/meoluoi/sbc_persist/data")
SCEN_ROOT = DATA_DIR / "smart_buildings" / "training_scenarios"
CODE_A = REPO_DIR / "experiment_logs" / "exp_score_drop_20261211" / "code"
CODE_B = REPO_DIR / "experiment_logs" / "exp_clean_slate_v5_20261211" / "code"
CODE_NEW = REPO_DIR / "experiment_logs" / "exp_dual_track_20261212" / "code"

CANARY_5 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "phoenix_1"),
    ("building_train_4", "singapore_3"),
    ("building_train_1", "phoenix_5"),
]

CANARY_FULL_8 = CANARY_5 + [
    ("building_train_2", "fairbanks_2"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_8", "atlanta_1"),
]

# Known 7d gateway-seeded baselines from task-3684 + gap_audit_summary
BASE_7D = {
    "building_train_1/fairbanks_1": {"crown_v6": -77.41172, "clean_v3": -77.19340},
    "building_train_4/denver_2": {"crown_v6": -6.09980, "clean_v3": -6.07760},
    "building_train_5/phoenix_1": {"crown_v6": -2.77840, "clean_v3": -2.76480},
    "building_train_4/singapore_3": {"crown_v6": -12.97927, "clean_v3": -12.97370},
    "building_train_1/phoenix_5": {"crown_v6": -24.35156, "clean_v3": -24.34180},
}


def _build_policy(variant: str, meta, aspec):
    from clean_v4_track_a import CleanV4TrackAPolicy
    from clean_v5_track_b import CleanV5TrackBPolicy
    from nextgen_crown_v6 import NextGenCrownV6Policy

    if variant == "CrownV6_Base":
        return NextGenCrownV6Policy(building_meta_data=meta, action_spec=aspec)
    if variant == "A0_OccRelax6":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0)
    if variant == "A1_GPUOcc_Relax6":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0, enable_h1_multi_occ=False, enable_gpu_occ=True)
    if variant == "A1b_GPUOcc_PlusH1":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0, enable_h1_multi_occ=True, enable_gpu_occ=True)
    if variant == "A1c_SafeGPUOcc":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0, enable_h1_multi_occ=True, enable_gpu_occ=True, gpu_occ_conserve=True, gpu_occ_empty_thresh=0.98)
    if variant == "A2_EarlyCold":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0, enable_early_cold_ramp=True)
    if variant == "A2_EarlyCold65":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0, enable_early_cold_ramp=True, early_max_lead_h=6.5, early_window_h=6.5)
    if variant == "A2b_IdleWater313":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0, idle_freeze_floor_k=313.0)
    if variant == "A3_WarmPreCool05":
        return CleanV4TrackAPolicy(meta, aspec, enable_warm_precool=True, warm_precool_k=0.50)
    if variant == "A3b_WarmPreCool08":
        return CleanV4TrackAPolicy(meta, aspec, enable_warm_precool=True, warm_precool_k=0.80)
    if variant == "A4_CoolMP":
        return CleanV4TrackAPolicy(meta, aspec, enable_cool_mp=True)
    if variant == "A_Combo_NoGPU":
        return CleanV4TrackAPolicy(meta, aspec, occ_release_cold_k=6.0, enable_early_cold_ramp=True, enable_warm_precool=True, warm_precool_k=0.50)
    if variant == "B1_CleanV5_Fixed":
        return CleanV5TrackBPolicy(meta, aspec, use_gpu_occ_setnet=True, use_adaptive_heat_rate=True, use_water_precharge=True, active_recovery_steps=1.0)
    if variant == "B1_CleanV5_OccOff":
        return CleanV5TrackBPolicy(meta, aspec, use_gpu_occ_setnet=False, use_adaptive_heat_rate=True, use_water_precharge=True, active_recovery_steps=1.0)
    if variant == "C1_V3_Res010":
        return CleanV4TrackAPolicy(meta, aspec, enable_gpu_residual=True, gpu_res_scale=0.10)
    raise ValueError(f"Unknown variant: {variant}")


def _worker(args: tuple[str, str, str, int]) -> dict:
    variant, bldg, clim, n_steps = args
    for p in (str(DATA_DIR), str(REPO_DIR), str(CODE_A), str(CODE_B), str(CODE_NEW)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(str(DATA_DIR))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    gin.clear_config()
    sc_dir = SCEN_ROOT / bldg / clim
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res
    meta = create_building_meta_data(env, sc_dir)
    pol = _build_policy(variant, meta, env.action_spec())
    pol.reset()

    tot_r = 0.0
    tot_cmf = 0.0
    times: list[float] = []
    t_wall0 = time.perf_counter()
    for _ in range(int(n_steps)):
        t0 = time.perf_counter()
        act = pol.get_action(obs)
        times.append((time.perf_counter() - t0) * 1000.0)
        obs, r, term, trunc, _ = env.step(act)
        tot_r += float(r)
        try:
            rr = env.reward_function.compute_reward(env.building.reward_info)
            tot_cmf += -float(getattr(rr, "normalized_productivity_regret", 0.0))
        except Exception:
            pass
        if term or trunc:
            break

    scen = f"{bldg}/{clim}"
    ref_v6 = BASE_7D.get(scen, {}).get("crown_v6", np.nan)
    ref_v3 = BASE_7D.get(scen, {}).get("clean_v3", np.nan)
    row = {
        "variant": variant,
        "scenario": scen,
        "n_steps": int(n_steps),
        "total_r": round(tot_r, 6),
        "total_cmf": round(tot_cmf, 6),
        "dR_vs_v6": round(tot_r - ref_v6, 6) if np.isfinite(ref_v6) else "",
        "dR_vs_v3": round(tot_r - ref_v3, 6) if np.isfinite(ref_v3) else "",
        "mean_ms": round(sum(times) / max(1, len(times)), 4),
        "wall_sec": round(time.perf_counter() - t_wall0, 2),
    }
    del env, pol
    gc.collect()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--full8", action="store_true")
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="canary_ofat.csv")
    args = ap.parse_args()

    out_csv = REPO_DIR / "experiment_logs" / "exp_dual_track_20261212" / "results" / args.out
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    existing: set[tuple[str, str]] = set()
    rows_prev: list[dict] = []
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing.add((r["variant"], r["scenario"]))
                rows_prev.append(r)

    scens = CANARY_FULL_8 if args.full8 else CANARY_5
    todo = [(v, b, c, args.steps) for v in args.variants for (b, c) in scens if (v, f"{b}/{c}") not in existing]
    if not todo:
        print("All requested tasks already in CSV.")
        return

    fields = ["variant", "scenario", "n_steps", "total_r", "total_cmf", "dR_vs_v6", "dR_vs_v3", "mean_ms", "wall_sec"]
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not rows_prev:
            w.writeheader()
        with mp.Pool(min(args.workers, len(todo))) as pool:
            for row in pool.imap_unordered(_worker, todo):
                w.writerow(row)
                f.flush()
                print(
                    f"{row['variant']:18s} | {row['scenario']:28s} | R={row['total_r']:9.4f} | "
                    f"dV6={str(row['dR_vs_v6']):>8s} | dV3={str(row['dR_vs_v3']):>8s} | "
                    f"Cmf={row['total_cmf']:7.3f} | {row['mean_ms']:6.2f}ms",
                    flush=True,
                )


if __name__ == "__main__":
    main()
