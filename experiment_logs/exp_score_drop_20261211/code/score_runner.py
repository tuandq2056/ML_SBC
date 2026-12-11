"""Evaluation runner for exp_score_drop_20261211 (Canary 8x7d, Tier 1 30x7d, Tier 2 18x30d)."""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import importlib
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
DATA_DIR = Path("/home/meoluoi/sbc_persist/data")
SCEN_ROOT = DATA_DIR / "smart_buildings" / "training_scenarios"
CODE_DIR_NEW = REPO_DIR / "experiment_logs" / "exp_score_drop_20261211" / "code"
CODE_DIR_OLD = REPO_DIR / "experiment_logs" / "exp_overnight_20261211" / "code"
BASE_7D_PKL = Path("/home/meoluoi/sbc_persist/exp23_fast/base_all30_crown_v6_2016.pkl.gz")
BASE_30D_CSV = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211/tier2/base_tier2_18x30d.csv")

CANARY_8 = [
    ("building_train_1", "phoenix_5"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_5", "singapore_4"),
    ("building_train_4", "denver_2"),
    ("building_train_8", "atlanta_1"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_8", "fairbanks_8"),
]

TIER2_18 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_1", "denver_7"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_7", "phoenix_3"),
    ("building_train_7", "atlanta_8"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_2", "atlanta_3"),
    ("building_train_2", "singapore_1"),
    ("building_train_5", "denver_3"),
    ("building_train_5", "singapore_4"),
    ("building_train_5", "phoenix_1"),
    ("building_train_4", "atlanta_5"),
    ("building_train_4", "denver_2"),
    ("building_train_4", "singapore_3"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "atlanta_1"),
    ("building_train_8", "singapore_7"),
]

FOLD_MAP = {
    "building_train_1": 0,
    "building_train_7": 0,
    "building_train_2": 1,
    "building_train_5": 1,
    "building_train_4": 2,
    "building_train_8": 2,
}

CSV_FIELDS = [
    "policy_name",
    "scenario",
    "building",
    "weather",
    "fold",
    "mode",
    "n_steps",
    "total_r",
    "total_cmf",
    "w1_r",
    "w2_r",
    "w3_r",
    "w4_r",
    "mean_ms_step",
    "wall_sec",
]


def discover_all_30(root: Path = SCEN_ROOT) -> list[tuple[str, str, Path]]:
    out: list[tuple[str, str, Path]] = []
    for b in sorted(FOLD_MAP.keys()):
        bdir = root / b
        if not bdir.is_dir():
            continue
        for wdir in sorted(bdir.iterdir()):
            if wdir.is_dir() and (wdir / "config.gin").exists():
                out.append((b, wdir.name, wdir))
    return out


def scenarios_from_pairs(pairs: list[tuple[str, str]], root: Path = SCEN_ROOT) -> list[tuple[str, str, Path]]:
    return [(b, w, root / b / w) for b, w in pairs]


def _step_crn_seed(scen_label: str, st: int) -> int:
    base_h = zlib.crc32(str(scen_label).encode("utf-8")) & 0x3FFFFFFF
    return int((base_h + (int(st) + 2) * 1000003) & 0x7FFFFFFF)


def _seed_step_crn(scen_label: str, st: int, seed_kernel_fn) -> None:
    s = _step_crn_seed(scen_label, st)
    random.seed(s)
    np.random.seed(s)
    seed_kernel_fn(s)


def _load_policy_cls(spec: str):
    if spec == "CrownV6_Base_0RL":
        from nextgen_crown_v6 import NextGenCrownV6Policy
        return NextGenCrownV6Policy
    if ":" not in spec:
        raise ValueError(f"Policy spec must be 'CrownV6_Base_0RL' or 'module:ClassName', got {spec}")
    mod_name, cls_name = spec.split(":", 1)
    for d in (str(CODE_DIR_NEW), str(CODE_DIR_OLD), str(REPO_DIR)):
        if d not in sys.path:
            sys.path.insert(0, d)
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def _worker_eval(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        policy_name,
        policy_spec,
        policy_kwargs,
        scen_dir_str,
        building,
        weather,
        mode,
        n_steps,
    ) = args
    for p in (str(DATA_DIR), str(REPO_DIR), str(CODE_DIR_OLD), str(CODE_DIR_NEW)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(str(DATA_DIR))

    import gin
    gin.clear_config()
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    try:
        from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    except Exception:
        def _seed_kernel_rng(_s):
            return None

    sc_dir = Path(scen_dir_str)
    scen_label = f"{building}/{weather}"
    t_wall0 = time.perf_counter()

    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    res_reset = env.reset()
    obs = res_reset[0] if isinstance(res_reset, tuple) else res_reset
    bldg_meta = create_building_meta_data(env, sc_dir)
    aspec = env.action_spec()

    cls = _load_policy_cls(policy_spec)
    kw = dict(policy_kwargs or {})
    try:
        pol = cls(building_meta_data=bldg_meta, action_spec=aspec, **kw)
    except TypeError:
        pol = cls(building_meta_data=bldg_meta, action_spec=aspec)
        if kw and hasattr(pol, "parameters") and isinstance(pol.parameters, dict):
            pol.parameters.update(kw)
    if hasattr(pol, "reset"):
        pol.reset()

    n_steps = int(n_steps)
    total_r = 0.0
    total_cmf = 0.0
    w_buckets = [0.0, 0.0, 0.0, 0.0]
    pol_times: list[float] = []

    for st in range(n_steps):
        t0 = time.perf_counter()
        act = pol.get_action(obs)
        pol_times.append((time.perf_counter() - t0) * 1000.0)
        if mode == "crn_7d":
            _seed_step_crn(scen_label, st, _seed_kernel_rng)
        obs, r, _, _, _ = env.step(act)
        rf = float(r)
        total_r += rf
        w_buckets[min(3, st // 2016)] += rf
        try:
            rr = env.reward_function.compute_reward(env.building.reward_info)
            total_cmf += float(rr.normalized_productivity_regret)
        except Exception:
            pass

    wall_sec = time.perf_counter() - t_wall0
    del env, pol
    gc.collect()
    return {
        "policy_name": policy_name,
        "scenario": scen_label,
        "building": building,
        "weather": weather,
        "fold": FOLD_MAP.get(building, -1),
        "mode": mode,
        "n_steps": n_steps,
        "total_r": f"{total_r:.8f}",
        "total_cmf": f"{total_cmf:.8f}",
        "w1_r": f"{w_buckets[0]:.8f}",
        "w2_r": f"{w_buckets[1]:.8f}",
        "w3_r": f"{w_buckets[2]:.8f}",
        "w4_r": f"{w_buckets[3]:.8f}",
        "mean_ms_step": f"{(sum(pol_times) / max(1, len(pol_times))):.4f}",
        "wall_sec": f"{wall_sec:.2f}",
    }


def run_batch(
    policy_name: str,
    policy_spec: str,
    scenarios: list[tuple[str, str, Path]],
    csv_path: Path,
    mode: str = "gateway",
    n_steps: int = 8640,
    workers: int = 6,
    policy_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done.add((r["policy_name"], r["scenario"]))

    pending = [
        (policy_name, policy_spec, policy_kwargs or {}, str(sc_dir), b, w, mode, int(n_steps))
        for b, w, sc_dir in scenarios
        if (policy_name, f"{b}/{w}") not in done
    ]
    if not pending:
        print(f"[score_runner] {policy_name}: all {len(scenarios)} scenarios already in {csv_path}")
        return [r for r in rows if r["policy_name"] == policy_name]

    has_heavy = any("building_train_2" in item[4] or "ood_" in item[4] for item in pending)
    eff_workers = min(4 if has_heavy else 6, max(1, int(workers)), len(pending))
    print(f"[score_runner] Running {len(pending)}/{len(scenarios)} scenarios for {policy_name} (mode={mode}, n_steps={n_steps}, workers={eff_workers})", flush=True)

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    ctx = mp.get_context("spawn")
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
            f.flush()
        if eff_workers == 1:
            for item in pending:
                res = _worker_eval(item)
                writer.writerow(res)
                f.flush()
                rows.append(res)
                print(f"  done {res['scenario']} R={res['total_r']} Cmf={res['total_cmf']} ms={res['mean_ms_step']} t={res['wall_sec']}s", flush=True)
        else:
            with ctx.Pool(processes=eff_workers) as pool:
                for res in pool.imap_unordered(_worker_eval, pending):
                    writer.writerow(res)
                    f.flush()
                    rows.append(res)
                    print(f"  done {res['scenario']} R={res['total_r']} Cmf={res['total_cmf']} ms={res['mean_ms_step']} t={res['wall_sec']}s", flush=True)
    return [r for r in rows if r["policy_name"] == policy_name]


def _load_base_7d() -> dict[str, dict[str, float]]:
    with gzip.open(BASE_7D_PKL, "rb") as f:
        data = pickle.load(f)
    items = data.values() if isinstance(data, dict) else data
    return {
        str(item["scenario"]): {
            "total_r": float(np.sum(item["step_r"])),
            "total_cmf": float(np.sum(item["step_cmf"])),
        }
        for item in items
    }


def _load_base_30d() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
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


def summarize_vs_base_7d(csv_path: Path, policy_name: str) -> dict[str, Any]:
    base = _load_base_7d()
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["policy_name"] == policy_name:
                rows.append(r)
    details = []
    per_fold: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for r in rows:
        sc = r["scenario"]
        b = base[sc]
        dr = float(r["total_r"]) - b["total_r"]
        dcmf = float(r["total_cmf"]) - b["total_cmf"]
        fld = int(r["fold"])
        if fld in per_fold:
            per_fold[fld].append(dr)
        details.append((sc, fld, dr, dcmf, float(r["mean_ms_step"])))
    drs = [d[2] for d in details]
    dcmfs = [d[3] for d in details]
    wins = sum(1 for x in drs if x > 1e-6)
    losses = sum(1 for x in drs if x < -1e-6)
    ties = len(drs) - wins - losses
    trim = float(np.mean(sorted(drs)[:-1])) if len(drs) > 1 else float(np.mean(drs))
    fold_means = {f: round(float(np.mean(v)), 5) if v else None for f, v in per_fold.items()}
    details_sorted = sorted(details, key=lambda x: x[2], reverse=True)
    summary = {
        "policy": policy_name,
        "n": len(drs),
        "mean_dR": round(float(np.mean(drs)), 5),
        "trim_best1_mean_dR": round(trim, 5),
        "median_dR": round(float(np.median(drs)), 5),
        "W_L_T": f"{wins}/{losses}/{ties}",
        "min_dR": round(float(np.min(drs)), 5),
        "sum_dCmf": round(float(np.sum(dcmfs)), 5),
        "min_dCmf": round(float(np.min(dcmfs)), 5),
        "fold_means": fold_means,
        "top3": [(x[0], round(x[2], 5), round(x[3], 5)) for x in details_sorted[:3]],
        "bot3": [(x[0], round(x[2], 5), round(x[3], 5)) for x in details_sorted[-3:]],
    }
    print("[SUMMARY_7D]", json.dumps(summary, ensure_ascii=False))
    return summary


def summarize_vs_base_30d(csv_path: Path, policy_name: str) -> dict[str, Any]:
    base = _load_base_30d()
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["policy_name"] == policy_name:
                rows.append(r)
    details = []
    per_fold: dict[int, list[float]] = {0: [], 1: [], 2: []}
    wk_drs: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    w34_drops = []
    for r in rows:
        sc = r["scenario"]
        b = base[sc]
        dr = float(r["total_r"]) - b["total_r"]
        dcmf = float(r["total_cmf"]) - b["total_cmf"]
        dw1 = float(r["w1_r"]) - b["w1_r"]
        dw2 = float(r["w2_r"]) - b["w2_r"]
        dw3 = float(r["w3_r"]) - b["w3_r"]
        dw4 = float(r["w4_r"]) - b["w4_r"]
        wk_drs[1].append(dw1)
        wk_drs[2].append(dw2)
        wk_drs[3].append(dw3)
        wk_drs[4].append(dw4)
        w34_drops.append(min(dw3, dw4))
        fld = int(r["fold"])
        if fld in per_fold:
            per_fold[fld].append(dr)
        details.append((sc, fld, dr, dcmf, dw1, dw2, dw3, dw4))
    drs = [d[2] for d in details]
    dcmfs = [d[3] for d in details]
    wins = sum(1 for x in drs if x > 1e-6)
    losses = sum(1 for x in drs if x < -1e-6)
    ties = len(drs) - wins - losses
    trim = float(np.mean(sorted(drs)[:-1])) if len(drs) > 1 else float(np.mean(drs))
    summary = {
        "policy": policy_name,
        "n": len(drs),
        "mean_dR": round(float(np.mean(drs)), 5),
        "trim_best1_mean_dR": round(trim, 5),
        "median_dR": round(float(np.median(drs)), 5),
        "W_L_T": f"{wins}/{losses}/{ties}",
        "win_rate_WL": round(wins / max(1, wins + losses), 4),
        "min_dR": round(float(np.min(drs)), 5),
        "sum_dCmf": round(float(np.sum(dcmfs)), 5),
        "min_dCmf": round(float(np.min(dcmfs)), 5),
        "fold_means": {f: round(float(np.mean(v)), 5) if v else None for f, v in per_fold.items()},
        "weekly_mean_dR": {w: round(float(np.mean(v)), 5) for w, v in wk_drs.items()},
        "max_scen_W3W4_drop": round(float(np.min(w34_drops)), 5),
    }
    print("[SUMMARY_30D]", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-name", required=True)
    ap.add_argument("--policy-spec", required=True)
    ap.add_argument("--policy-kwargs-json", default="{}")
    ap.add_argument("--suite", choices=["canary8", "tier1_30", "tier2_18"], required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    kwargs = json.loads(args.policy_kwargs_json)
    if args.suite == "canary8":
        scens = scenarios_from_pairs(CANARY_8)
        mode, n_steps = "crn_7d", 2016
    elif args.suite == "tier1_30":
        scens = discover_all_30()
        mode, n_steps = "crn_7d", 2016
    else:
        scens = scenarios_from_pairs(TIER2_18)
        mode, n_steps = "gateway", 8640

    csv_path = Path(args.csv)
    run_batch(
        policy_name=args.policy_name,
        policy_spec=args.policy_spec,
        scenarios=scens,
        csv_path=csv_path,
        mode=mode,
        n_steps=n_steps,
        workers=args.workers,
        policy_kwargs=kwargs,
    )
    if n_steps == 2016:
        summarize_vs_base_7d(csv_path, args.policy_name)
    else:
        summarize_vs_base_30d(csv_path, args.policy_name)


if __name__ == "__main__":
    main()
