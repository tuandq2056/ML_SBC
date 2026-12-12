"""Parallel Modal evaluator matching score_runner.py bit-for-bit."""
from __future__ import annotations

import csv
import gc
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import modal

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
DATA_MOUNT = "/data"

app = modal.App("sbc-dual-track-eval")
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
        "matplotlib==3.11.2",
        "protobuf==7.36.2",
        "pyarrow==26.0.1",
        "pyyaml==6.0.4",
        "holidays==0.110",
        "numba==0.60.0",
        "pytz==2026.6",
        "scikit-learn==1.9.1",
        "plotly==5.24.1",
        "seaborn==0.13.2",
        "opencv-python-headless==5.1.0.95",
    )
    .env(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
        }
    )
    .add_local_file(str(REPO_DIR / "physics_foundation.py"), "/app/repo/physics_foundation.py")
    .add_local_file(str(REPO_DIR / "smooth_physics_foundation.py"), "/app/repo/smooth_physics_foundation.py")
    .add_local_file(str(REPO_DIR / "nextgen_physics_base.py"), "/app/repo/nextgen_physics_base.py")
    .add_local_file(str(REPO_DIR / "nextgen_boost_policies.py"), "/app/repo/nextgen_boost_policies.py")
    .add_local_file(str(REPO_DIR / "nextgen_apex_hybrid.py"), "/app/repo/nextgen_apex_hybrid.py")
    .add_local_file(str(REPO_DIR / "nextgen_crown_v4.py"), "/app/repo/nextgen_crown_v4.py")
    .add_local_file(str(REPO_DIR / "nextgen_crown_v5.py"), "/app/repo/nextgen_crown_v5.py")
    .add_local_file(str(REPO_DIR / "nextgen_crown_v6.py"), "/app/repo/nextgen_crown_v6.py")
    .add_local_dir(str(REPO_DIR / "wm_lab"), "/app/repo/wm_lab", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(REPO_DIR / "experiment_logs/exp_score_drop_20261211/code"), "/app/code_old", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(REPO_DIR / "experiment_logs/exp_clean_slate_v5_20261211/code"), "/app/code_v5", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(REPO_DIR / "experiment_logs/exp_dual_track_20261212/code"), "/app/code_new", ignore=["__pycache__", "*.pyc"])
)

FOLD_MAP = {
    "building_train_1": 0,
    "building_train_5": 0,
    "building_train_2": 1,
    "building_train_7": 1,
    "building_train_4": 2,
    "building_train_8": 2,
}

CANARY_5 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "phoenix_1"),
    ("building_train_4", "singapore_3"),
    ("building_train_1", "phoenix_5"),
]

CANARY_8 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_4", "singapore_3"),
    ("building_train_4", "denver_2"),
    ("building_train_5", "singapore_4"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_8", "atlanta_1"),
]

CANARY_10 = CANARY_8 + [
    ("building_train_7", "denver_5"),
    ("building_train_1", "atlanta_2"),
]

TIER2_18 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "denver_7"),
    ("building_train_1", "phoenix_5"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_2", "atlanta_3"),
    ("building_train_2", "singapore_1"),
    ("building_train_4", "denver_2"),
    ("building_train_4", "atlanta_5"),
    ("building_train_4", "singapore_3"),
    ("building_train_5", "denver_3"),
    ("building_train_5", "phoenix_1"),
    ("building_train_5", "singapore_4"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_7", "phoenix_3"),
    ("building_train_7", "atlanta_8"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "atlanta_1"),
    ("building_train_8", "singapore_7"),
]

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


@app.function(image=image, volumes={DATA_MOUNT: vol}, cpu=1.0, memory=2048, timeout=3600)
def eval_scenario(item: dict[str, Any]) -> dict[str, Any]:
    import importlib
    import gin
    import numpy as np

    for p in (DATA_MOUNT, "/app/code_new", "/app/code_v5", "/app/code_old", "/app/repo"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(DATA_MOUNT)

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    try:
        from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    except Exception:
        def _seed_kernel_rng(_s):
            return None

    policy_name = str(item["policy_name"])
    policy_spec = str(item["policy_spec"])
    policy_kwargs = dict(item.get("policy_kwargs") or {})
    if "gpu_occ_weights" in policy_kwargs and not Path(policy_kwargs["gpu_occ_weights"]).exists():
        policy_kwargs["gpu_occ_weights"] = "/data/weights/nb2/occ_wm_best_weights.npz"
    if "gpu_res_weights" in policy_kwargs and not Path(policy_kwargs["gpu_res_weights"]).exists():
        policy_kwargs["gpu_res_weights"] = "/data/weights/nb1/best_residual_actor_numpy.npz"

    building = str(item["building"])
    weather = str(item["weather"])
    rel_dir = str(item["rel_dir"])
    mode = str(item["mode"])
    n_steps = int(item["n_steps"])
    scen_label = f"{building}/{weather}"
    sc_dir = Path(DATA_MOUNT) / rel_dir

    gin.clear_config()
    t_wall0 = time.perf_counter()
    gin_path = sc_dir / "config.gin"
    gin_txt = gin_path.read_text(encoding="utf-8")
    if "/home/meoluoi/sbc_persist/" in gin_txt:
        gin_txt = gin_txt.replace(
            "/home/meoluoi/sbc_persist/exp_v4_cooling_broad_20261211/ood_v4",
            f"{DATA_MOUNT}/ood_v4",
        ).replace("/home/meoluoi/sbc_persist/data", DATA_MOUNT)
        tmp_gin = Path(f"/tmp/{building}_{weather}_config.gin")
        tmp_gin.write_text(gin_txt, encoding="utf-8")
        gin_path = tmp_gin
    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    res_reset = env.reset()
    obs = res_reset[0] if isinstance(res_reset, tuple) else res_reset
    bldg_meta = create_building_meta_data(env, sc_dir)
    aspec = env.action_spec()

    if policy_spec == "CrownV6_Base_0RL":
        from nextgen_crown_v6 import NextGenCrownV6Policy
        cls = NextGenCrownV6Policy
    else:
        mod_name, cls_name = policy_spec.split(":", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)

    try:
        pol = cls(building_meta_data=bldg_meta, action_spec=aspec, **policy_kwargs)
    except TypeError:
        pol = cls(building_meta_data=bldg_meta, action_spec=aspec)
        if policy_kwargs and hasattr(pol, "parameters") and isinstance(pol.parameters, dict):
            pol.parameters.update(policy_kwargs)
    if hasattr(pol, "reset"):
        pol.reset()

    # Override weight path defaults when running GPU policies inside Modal
    if hasattr(pol, "parameters"):
        if pol.parameters.get("enable_gpu_occ") or pol.parameters.get("enable_gpu_residual"):
            pass

    total_r = 0.0
    total_cmf = 0.0
    w_buckets = [0.0, 0.0, 0.0, 0.0]
    pol_times: list[float] = []

    for st in range(n_steps):
        t0 = time.perf_counter()
        act = pol.get_action(obs)
        pol_times.append((time.perf_counter() - t0) * 1000.0)
        if mode == "crn_7d":
            s = _step_crn_seed(scen_label, st)
            random.seed(s)
            np.random.seed(s)
            _seed_kernel_rng(s)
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
        "fold": int(item.get("fold", FOLD_MAP.get(building, -1))),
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


def _discover_scenarios(suite: str) -> list[dict[str, Any]]:
    local_root = Path("/home/meoluoi/sbc_persist/data/smart_buildings/training_scenarios")
    if suite == "canary5":
        pairs = CANARY_5
        mode, n_steps = "crn_7d", 2016
    elif suite == "canary8":
        pairs = CANARY_8
        mode, n_steps = "crn_7d", 2016
    elif suite == "canary10":
        pairs = CANARY_10
        mode, n_steps = "crn_7d", 2016
    elif suite == "tier1_30":
        pairs = []
        for b in sorted(FOLD_MAP.keys()):
            bdir = local_root / b
            if bdir.is_dir():
                for wdir in sorted(bdir.iterdir()):
                    if wdir.is_dir() and (wdir / "config.gin").exists():
                        pairs.append((b, wdir.name))
        mode, n_steps = "crn_7d", 2016
    elif suite == "tier2_18":
        pairs = TIER2_18
        mode, n_steps = "gateway", 8640
    elif suite == "cold_fix3":
        pairs = [
            ("building_train_1", "fairbanks_1"),
            ("building_train_2", "fairbanks_2"),
            ("building_train_5", "phoenix_1"),
        ]
        mode, n_steps = "gateway", 8640
    elif suite == "diag7":
        pairs = [
            ("building_train_1", "fairbanks_1"),
            ("building_train_2", "fairbanks_2"),
            ("building_train_5", "phoenix_1"),
            ("building_train_7", "phoenix_3"),
            ("building_train_7", "atlanta_8"),
            ("building_train_8", "fairbanks_8"),
            ("building_train_4", "singapore_3"),
        ]
        mode, n_steps = "gateway", 8640
    elif suite == "ood_diag4":
        import json
        mf = json.loads(Path("/home/meoluoi/sbc_persist/exp_v4_cooling_broad_20261211/ood_v4/ood_manifest.json").read_text(encoding="utf-8"))
        keep = {"denver_4", "minneapolis_5", "singapore_2", "atlanta_4"}
        return [
            {
                "building": item["building"],
                "weather": item["weather"],
                "rel_dir": f"ood_v4/ood_scenarios/{item['building']}/{item['weather']}",
                "fold": -1,
                "mode": "gateway",
                "n_steps": 8640,
            }
            for item in mf["scenarios"]
            if item["weather"] in keep
        ]
    elif suite == "ood_v4":
        import json
        mf = json.loads(Path("/home/meoluoi/sbc_persist/exp_v4_cooling_broad_20261211/ood_v4/ood_manifest.json").read_text(encoding="utf-8"))
        return [
            {
                "building": item["building"],
                "weather": item["weather"],
                "rel_dir": f"ood_v4/ood_scenarios/{item['building']}/{item['weather']}",
                "fold": -1,
                "mode": "gateway",
                "n_steps": 8640,
            }
            for item in mf["scenarios"]
        ]
    elif suite == "all30":
        return _discover_scenarios("ood_v4") + _discover_scenarios("tier2_18")
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    return [
        {
            "building": b,
            "weather": w,
            "rel_dir": f"smart_buildings/training_scenarios/{b}/{w}",
            "fold": FOLD_MAP.get(b, -1),
            "mode": mode,
            "n_steps": n_steps,
        }
        for b, w in pairs
    ]


@app.local_entrypoint()
def main(
    policy_name: str,
    policy_spec: str,
    suite: str,
    csv_out: str,
    policy_kwargs_json: str = "{}",
) -> None:
    kwargs = json.loads(policy_kwargs_json)
    scens = _discover_scenarios(suite)
    csv_path = Path(csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, str]] = set()
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["policy_name"], r["scenario"]))

    items = []
    for s in scens:
        label = f"{s['building']}/{s['weather']}"
        if (policy_name, label) not in done:
            items.append(
                {
                    "policy_name": policy_name,
                    "policy_spec": policy_spec,
                    "policy_kwargs": kwargs,
                    **s,
                }
            )

    if not items:
        print(f"[modal_eval] {policy_name}: all scenarios already present in {csv_path}")
    else:
        print(f"[modal_eval] Dispatching {len(items)} containers on Modal for {policy_name} ({suite})...", flush=True)
        write_hdr = not csv_path.exists() or csv_path.stat().st_size == 0
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_hdr:
                writer.writeheader()
                f.flush()
            for row in eval_scenario.map(items, order_outputs=False):
                writer.writerow(row)
                f.flush()
                print(
                    f"  done {row['scenario']:28s} R={row['total_r']} Cmf={row['total_cmf']} ms={row['mean_ms_step']} wall={row['wall_sec']}s",
                    flush=True,
                )

    sys.path.insert(0, str(REPO_DIR / "experiment_logs/exp_score_drop_20261211/code"))
    from score_runner import summarize_vs_base_7d, summarize_vs_base_30d

    if items and items[0]["n_steps"] == 2016 or suite in ("canary8", "tier1_30"):
        summarize_vs_base_7d(csv_path, policy_name)
    else:
        summarize_vs_base_30d(csv_path, policy_name)
