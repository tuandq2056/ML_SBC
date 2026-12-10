"""Clean overnight evaluation runner supporting `gateway` and `crn_7d` seeding modes."""
from __future__ import annotations

import csv
import gc
import importlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
DATA_DIR = Path("/home/meoluoi/sbc_persist/data")
EXP_DIR = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211")
SCEN_ROOT = DATA_DIR / "smart_buildings" / "training_scenarios"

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
    code_dir = str(REPO_DIR / "experiment_logs" / "exp_overnight_20261211" / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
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
    for p in (str(DATA_DIR), str(REPO_DIR), str(REPO_DIR / "experiment_logs" / "exp_overnight_20261211" / "code")):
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
        print(f"[eval_runner] {policy_name}: all {len(scenarios)} scenarios already in {csv_path}")
        return [r for r in rows if r["policy_name"] == policy_name]

    has_heavy = any("building_train_2" in item[4] or "ood_" in item[4] for item in pending)
    eff_workers = min(4 if has_heavy else 6, max(1, int(workers)), len(pending))
    print(f"[eval_runner] Running {len(pending)}/{len(scenarios)} scenarios for {policy_name} (mode={mode}, n_steps={n_steps}, workers={eff_workers})")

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


def scenarios_from_pairs(pairs: list[tuple[str, str]], root: Path = SCEN_ROOT) -> list[tuple[str, str, Path]]:
    return [(b, w, root / b / w) for b, w in pairs]
