"""Parallel Ablation & Championship Benchmark for NextGen Crown v4 on Exact SuperLU Simulator.

Features:
- Exact fresh `load_hybrid_environment` per job (100% bit-exact deterministic occupancy RNG).
- Incremental JSONL resume cache (`--cache`) so no completed job is ever lost or recomputed.
- Memory-safe dual-pool scheduling: isolates heavy 85-zone `building_train_2` jobs (`<= 2` concurrent)
  from lighter buildings (`<= workers` concurrent) to prevent Windows SuperLU commit OOM.
- Supports Round 1 (`r1_8`, 8 scenarios x 2016s), Round 2a (`full30`, 30 scenarios x 2016s),
  and Round 2b (`day30`, 6 buildings x 8640s).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import numpy as np

SCENARIOS_R1_8 = [
    "building_train_1/atlanta_2",
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_4/denver_2",
    "building_train_5/singapore_4",
    "building_train_7/phoenix_3",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
]

SCENARIOS_DAY30 = [
    "building_train_1/atlanta_2",
    "building_train_2/fairbanks_2",
    "building_train_4/denver_2",
    "building_train_5/singapore_4",
    "building_train_7/phoenix_3",
    "building_train_8/fairbanks_8",
]

# Reference scores from pthichdoithu.md (2,016 steps, Boiler energy_balance=True)
APEXCROWNS_ZERONN_R1 = {
    "building_train_1/atlanta_2": -1.4638,
    "building_train_1/fairbanks_1": -77.4464,
    "building_train_2/fairbanks_2": -27.4511,
    "building_train_4/denver_2": -6.2482,
    "building_train_5/singapore_4": -10.2412,
    "building_train_7/phoenix_3": -8.7197,
    "building_train_8/fairbanks_8": -28.1785,
    "building_train_8/phoenix_4": -17.6655,
}
APEXCROWNS_ZERONN_MEAN = float(np.mean(list(APEXCROWNS_ZERONN_R1.values())))  # -22.1768


PARAM_PRESETS: dict[str, dict] = {
    # Refined [C1] variants (v2: y_sat_K=0.35, y_min_heat=8, trust learned lead_h directly)
    "c1_v2_hermite": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=True,
        enable_c3_size_margin=False, enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c1_v2_linear": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=False, enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c3_p50_v2": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c3_p35_v2": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=True, size_margin_power=0.35, size_lead_power=0.35,
        enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c4_econ5_v2": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=True, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c4_relax_v2": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=True, enable_c4_relax_band=True, enable_c5_adaptive_gain=False,
    ),
    "c5_gain_v2": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=True, enable_c4_relax_band=False, enable_c5_adaptive_gain=True,
    ),
    "c5_vac6_v2": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=True, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
        vacancy_mode="continuous_cap6",
    ),
    "no_rls_v2": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=True, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
        enable_online_rls=False,
    ),
    "v4_boost_a": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_min_heat=8, y_sat_K=0.45, y_sat_shortfall_K=0.15,
        y_safety=0.95, y_slack_hours=0.10, y_use_hermite=False,
        y_coldstart_fallback=True, y_coldstart_plant_w=160000.0, y_coldstart_mass_mult=2.0,
        y_coldstart_min_lead_h=1.40, y_coldstart_max_lead_hours=3.5,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=False, enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=False, vacancy_mode="poisson", enable_online_rls=True,
    ),
    "v4_boost_b_g80ns": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_min_heat=8, y_sat_K=0.45, y_sat_shortfall_K=0.15,
        y_safety=0.95, y_slack_hours=0.10, y_use_hermite=False,
        y_coldstart_fallback=True, y_coldstart_plant_w=160000.0, y_coldstart_mass_mult=2.0,
        y_coldstart_min_lead_h=1.40, y_coldstart_max_lead_hours=3.5,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=False, enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=True, c5_theta5_only=True,
        adaptive_response_scale=0.80, heating_response_scale=0.80,
        vacancy_mode="poisson", enable_online_rls=True,
    ),
    "v4_clean": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=False,
        enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=False, vacancy_mode="poisson", enable_online_rls=True,
    ),
    "v4_clean_g80": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=False,
        enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=True, c5_theta5_only=True,
        vacancy_mode="poisson", enable_online_rls=True,
    ),
    "v4_clean_norls": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=False,
        enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=True, c5_theta5_only=True,
        vacancy_mode="poisson", enable_online_rls=False,
    ),
    "v4_synth": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50, size_relax_large_only=True,
        enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=True, vacancy_mode="poisson", enable_online_rls=True,
    ),
    "v4_synth_noc3": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=False,
        enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=True, vacancy_mode="poisson", enable_online_rls=True,
    ),
    "v4_synth_relax": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50, size_relax_large_only=True,
        enable_c4_econ5=True, enable_c4_relax_band=True,
        enable_c5_adaptive_gain=True, vacancy_mode="poisson", enable_online_rls=True,
    ),
    "v4_synth_vac6": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50, size_relax_large_only=True,
        enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=True, vacancy_mode="continuous_cap6", enable_online_rls=True,
    ),
    "v4_synth_norls": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_deepfreeze_active_precharge=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50, size_relax_large_only=True,
        enable_c4_econ5=True, enable_c4_relax_band=False,
        enable_c5_adaptive_gain=True, vacancy_mode="poisson", enable_online_rls=False,
    ),
    "c1_s274_v2": dict(
        standby_minimum=274.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, y_use_hermite=False,
        enable_c3_size_margin=False, enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    # [C1] y_safety & slack sensitivity sweeps on top of C2+C1(262K)
    "c1_ysaf85_s00": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.0, enable_c3_size_margin=False,
        enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c1_ysaf85_s15": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.85, y_slack_hours=0.15, enable_c3_size_margin=False,
        enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c1_ysaf90_s00": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.90, y_slack_hours=0.0, enable_c3_size_margin=False,
        enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c1_ysaf95_s00": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.95, y_slack_hours=0.0, enable_c3_size_margin=False,
        enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c1_linear_ramp": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.90, y_slack_hours=0.10, y_use_hermite=False,
        enable_c3_size_margin=False, enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c1_no_fallback": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.90, y_slack_hours=0.10, y_coldstart_fallback=False,
        enable_c3_size_margin=False, enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c1_arr025": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        y_safety=0.90, y_slack_hours=0.10, arrival_lead_hours=0.25,
        enable_c3_size_margin=False, enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c3_p50_freeze": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        size_cold_low_mode="freeze", enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c3_p50_sym": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        size_cold_low_mode="symmetric", enable_c4_econ5=False, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
    ),
    "c4_relax_sym": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=True, enable_c4_relax_band=True, relax_cold_safe=False, enable_c5_adaptive_gain=False,
    ),
    "c5_vac12": dict(
        standby_minimum=262.0, enable_c2_drift_clip=True, enable_c1_ctrly=True,
        enable_c3_size_margin=True, size_margin_power=0.50, size_lead_power=0.50,
        enable_c4_econ5=True, enable_c4_relax_band=False, enable_c5_adaptive_gain=False,
        vacancy_mode="continuous_cap12",
    ),
}


def _resolve_policy(cand_key: str, param_overrides: dict | None = None):
    from nextgen_apex_hybrid import APEX_REGISTRY
    from nextgen_crown_v4 import CROWN_V4_REGISTRY, NextGenCrownV4Policy
    from nextgen_physics_base import NEXTGEN_POLICY_REGISTRY

    if cand_key in CROWN_V4_REGISTRY:
        return CROWN_V4_REGISTRY[cand_key], param_overrides
    if cand_key in APEX_REGISTRY:
        return APEX_REGISTRY[cand_key], param_overrides
    if cand_key in NEXTGEN_POLICY_REGISTRY:
        return NEXTGEN_POLICY_REGISTRY[cand_key], param_overrides
    if cand_key == "arm5":
        return NEXTGEN_POLICY_REGISTRY["arm5_nextgen_sym_precool"], param_overrides
    if cand_key in PARAM_PRESETS:
        merged = dict(PARAM_PRESETS[cand_key])
        if param_overrides:
            merged.update(param_overrides)
        return NextGenCrownV4Policy, merged
    raise KeyError(f"Unknown candidate: {cand_key}")


def _run_one(args):
    sc, cand_key, steps, repo_dir, extra_params = args
    os.chdir(repo_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    import gin
    gin.clear_config()
    from smart_buildings import evaluate as ev

    cfg_dir = Path(repo_dir) / "smart_buildings" / "training_scenarios" / sc
    env = ev.load_hybrid_environment(cfg_dir / "config.gin")
    env.metrics_path = None
    meta = ev.create_building_meta_data(env, cfg_dir)
    cls, params = _resolve_policy(cand_key, extra_params)
    pol = cls(meta, env.action_space, parameters=params) if params else cls(meta, env.action_space)
    obs, _ = env.reset()

    total_r = 0.0
    total_cmf = 0.0
    total_eng = 0.0
    total_crb = 0.0
    inner = getattr(env, "_env", getattr(env, "env", env))
    if hasattr(inner, "reward_function") and hasattr(inner.reward_function, "compute_reward"):
        _orig_cr = inner.reward_function.compute_reward
        def _wrapped_cr(ri):
            nonlocal total_cmf, total_eng, total_crb
            rr = _orig_cr(ri)
            total_cmf += float(rr.normalized_productivity_regret)
            total_eng += float(rr.normalized_energy_cost)
            total_crb += float(rr.normalized_carbon_emission)
            return rr
        inner.reward_function.compute_reward = _wrapped_cr

    pol_ms = 0.0
    t_wall = time.perf_counter()
    actual_steps = 0
    for _ in range(steps):
        t0 = time.perf_counter()
        act = pol.get_action(obs)
        pol_ms += (time.perf_counter() - t0) * 1000.0
        obs, r, term, trunc, _info = env.step(act)
        total_r += float(r)
        actual_steps += 1
        if term or trunc:
            break
    wall_s = time.perf_counter() - t_wall
    del pol, meta, env
    gc.collect()
    return {
        "scenario": sc,
        "cand": cand_key,
        "steps": actual_steps,
        "total_r": total_r,
        "mae": abs(total_r) / max(actual_steps, 1),
        "cmf": total_cmf,
        "eng": total_eng,
        "crb": total_crb,
        "ms_per_step": pol_ms / max(actual_steps, 1),
        "wall_s": wall_s,
    }


def _cache_key(cand: str, sc: str, steps: int, extra_tag: str) -> str:
    return f"{cand}|{sc}|{steps}|{extra_tag}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["r1_8", "full30", "day30"], default="r1_8")
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--heavy-workers", type=int, default=2)
    ap.add_argument("--cands", type=str, required=True)
    ap.add_argument("--csv-out", type=str, default="")
    ap.add_argument("--cache", type=str, default="experiment_logs/wave_crown_v4/bench_cache.jsonl")
    ap.add_argument("--extra-json", type=str, default="")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    repo_dir = str(Path(__file__).resolve().parent)
    extra_params = json.loads(args.extra_json) if args.extra_json else None
    extra_tag = json.dumps(extra_params, sort_keys=True) if extra_params else ""

    if args.suite == "r1_8":
        scens = SCENARIOS_R1_8
    elif args.suite == "day30":
        scens = SCENARIOS_DAY30
    else:
        sc_root = Path(repo_dir) / "smart_buildings" / "training_scenarios"
        scens = sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in sc_root.rglob("config.gin"))

    cands = [c.strip() for c in args.cands.split(",") if c.strip()]

    cache_path = Path(repo_dir) / args.cache if args.cache else None
    cached: dict[str, dict] = {}
    if cache_path and cache_path.exists() and not args.no_cache:
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cached[rec["_key"]] = rec
            except Exception:
                continue

    res = {}
    pending_light = []
    pending_heavy = []
    for ck in cands:
        for sc in scens:
            k = _cache_key(ck, sc, args.steps, extra_tag)
            if k in cached:
                res[(ck, sc)] = cached[k]
            else:
                item = (sc, ck, args.steps, repo_dir, extra_params)
                if sc.startswith("building_train_2/"):
                    pending_heavy.append(item)
                else:
                    pending_light.append(item)

    total_jobs = len(cands) * len(scens)
    n_pending = len(pending_light) + len(pending_heavy)
    print(
        f"Suite={args.suite} steps={args.steps} | {len(cands)} cands x {len(scens)} scens = {total_jobs} total "
        f"({total_jobs - n_pending} cached, {len(pending_light)} light + {len(pending_heavy)} heavy B2 to run)",
        flush=True,
    )

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    done = total_jobs - n_pending

    def _record(r: dict):
        nonlocal done
        res[(r["cand"], r["scenario"])] = r
        done += 1
        if cache_path and not args.no_cache:
            rec = dict(r)
            rec["_key"] = _cache_key(r["cand"], r["scenario"], args.steps, extra_tag)
            with cache_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec) + "\n")
        print(
            f"  [{done:3d}/{total_jobs}] {r['cand']:<20} {r['scenario']:<28} "
            f"R={r['total_r']:8.4f} cmf={r['cmf']:6.3f} ms={r['ms_per_step']:.2f} ({r['wall_s']:.1f}s)",
            flush=True,
        )

    # If only 1 heavy B2 job and <= 5 light jobs (e.g. day30), run together in 1 pool (~6 GB RAM total)
    if len(pending_heavy) == 1 and len(pending_light) <= 5:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(pending_light) + 1) as ex:
            futs = [ex.submit(_run_one, t) for t in (pending_heavy + pending_light)]
            for fut in concurrent.futures.as_completed(futs):
                _record(fut.result())
        pending_light = []
        pending_heavy = []

    # Phase A: light buildings on `workers` processes (NO max_tasks_per_child: avoids Py3.12 Windows deadlock)
    if pending_light:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_one, t) for t in pending_light]
            for fut in concurrent.futures.as_completed(futs):
                _record(fut.result())

    # Phase B: heavy 85-zone building_train_2 on `heavy_workers` (<= 2 processes -> guaranteed zero OOM)
    if pending_heavy:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.heavy_workers) as ex:
            futs = [ex.submit(_run_one, t) for t in pending_heavy]
            for fut in concurrent.futures.as_completed(futs):
                _record(fut.result())

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.1f}s\n", flush=True)

    ref_key = "apex_v3_mpc_clean" if "apex_v3_mpc_clean" in cands else cands[0]
    ref_mean = float(np.mean([res[(ref_key, s)]["total_r"] for s in scens]))

    short_names = [f"{s.split('/')[0][-1]}/{s.split('/')[1][:5]}" for s in scens]
    if len(scens) <= 8:
        hdr = (
            f"{'Candidate':<22} {'MeanR':>9} {'dRef':>8} {'dZeroNN':>8} {'MAE':>8} {'ms/st':>6} | "
            + " ".join(f"{sn:>8}" for sn in short_names)
        )
    else:
        hdr = f"{'Candidate':<22} {'MeanR':>9} {'dRef':>8} {'MAE':>8} {'Cmf':>8} {'Eng':>8} {'Crb':>8} {'ms/st':>6}"
    print(hdr)
    print("-" * len(hdr))

    for ck in cands:
        vals = [res[(ck, s)]["total_r"] for s in scens]
        mean_r = float(np.mean(vals))
        mean_mae = float(np.mean([res[(ck, s)]["mae"] for s in scens]))
        mean_cmf = float(np.mean([res[(ck, s)]["cmf"] for s in scens]))
        mean_eng = float(np.mean([res[(ck, s)]["eng"] for s in scens]))
        mean_crb = float(np.mean([res[(ck, s)]["crb"] for s in scens]))
        ms = float(np.mean([res[(ck, s)]["ms_per_step"] for s in scens]))
        d_ref = mean_r - ref_mean
        if len(scens) <= 8:
            d_znn = (mean_r - APEXCROWNS_ZERONN_MEAN) if args.suite == "r1_8" else 0.0
            per_s = " ".join(f"{res[(ck, s)]['total_r']:8.4f}" for s in scens)
            print(f"{ck:<22} {mean_r:9.4f} {d_ref:+8.4f} {d_znn:+8.4f} {mean_mae:8.6f} {ms:6.2f} | {per_s}", flush=True)
        else:
            print(
                f"{ck:<22} {mean_r:9.4f} {d_ref:+8.4f} {mean_mae:8.6f} {mean_cmf:8.4f} "
                f"{mean_eng:8.3f} {mean_crb:8.3f} {ms:6.2f}",
                flush=True,
            )

    if args.suite == "r1_8":
        znn_per = " ".join(f"{APEXCROWNS_ZERONN_R1[s]:8.4f}" for s in scens)
        print(
            f"{'ApexCrownZeroNN(ref)':<22} {APEXCROWNS_ZERONN_MEAN:9.4f} "
            f"{APEXCROWNS_ZERONN_MEAN - ref_mean:+8.4f} {'+0.0000':>8} "
            f"{abs(APEXCROWNS_ZERONN_MEAN)/args.steps:8.6f} {'-':>6} | {znn_per}",
            flush=True,
        )

    if args.csv_out:
        out_p = Path(repo_dir) / args.csv_out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["cand", "scenario", "steps", "total_r", "mae", "cmf", "eng", "crb", "ms_per_step", "wall_s"],
            )
            w.writeheader()
            for ck in cands:
                for s in scens:
                    row = {k: res[(ck, s)][k] for k in w.fieldnames}
                    w.writerow(row)
        print(f"\nSaved CSV to {out_p}", flush=True)


if __name__ == "__main__":
    main()
