"""Parallel paired counterfactual block collector on Modal for SafeAWRLayer2Policy.

Collects real 6-hour (72-step) blocks with 12D features and paired counterfactual
rewards (delta_r = block_r - base_r) across tier2_18 (18 scenarios x 8 configs = 144 containers).
"""
from __future__ import annotations

import csv
import gc
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import modal

if "/app/code_new" not in sys.path and Path("/app/code_new").exists():
    sys.path.insert(0, "/app/code_new")
from modal_eval import DATA_MOUNT, _discover_scenarios, app, image, vol

FIELDS = [
    "scenario", "building", "weather", "block_idx", "variant",
    "mean_feat_12d", "delta_sat", "delta_water", "delta_p_ratio",
    "block_r", "block_cmf", "base_r", "base_cmf", "delta_r", "delta_cmf",
]

VARIANTS = [
    ("base", 0.0, 0.0, 0.0),
    ("sat_p1", 1.0, 0.0, 0.0),
    ("sat_m1", -1.0, 0.0, 0.0),
    ("water_p2", 0.0, 2.0, 0.0),
    ("water_m2", 0.0, -2.0, 0.0),
    ("press_p5", 0.0, 0.0, 0.05),
    ("press_m5", 0.0, 0.0, -0.05),
    ("combo_mild", 0.5, -1.0, 0.02),
]

BLOCK_STEPS = 72  # 6 hours at 5 min/step -> 120 blocks per 30-day episode


@app.function(
    image=image,
    volumes={DATA_MOUNT: vol},
    cpu=1.0,
    memory=2048,
    timeout=3600,
)
def collect_paired_scenario(item: dict[str, Any]) -> dict[str, Any]:
    import gin
    import numpy as np

    for p in (DATA_MOUNT, "/app/code_new", "/app/code_v5", "/app/code_old", "/app/repo"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(DATA_MOUNT)

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    building = str(item["building"])
    weather = str(item["weather"])
    rel_dir = str(item["rel_dir"])
    variant = str(item["variant"])
    ds, dw, dp = float(item["ds"]), float(item["dw"]), float(item["dp"])
    n_steps = int(item.get("n_steps", 8640))

    sc_dir = Path(DATA_MOUNT) / rel_dir
    gin.clear_config()
    gin_path = sc_dir / "config.gin"
    gin_txt = gin_path.read_text(encoding="utf-8")
    if "/home/meoluoi/sbc_persist/" in gin_txt:
        gin_txt = gin_txt.replace(
            "/home/meoluoi/sbc_persist/exp_v4_cooling_broad_20261211/ood_v4",
            f"{DATA_MOUNT}/ood_v4",
        ).replace("/home/meoluoi/sbc_persist/data", DATA_MOUNT)
        tmp_gin = Path(f"/tmp/{building}_{weather}_{variant}_config.gin")
        tmp_gin.write_text(gin_txt, encoding="utf-8")
        gin_path = tmp_gin
    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    res_reset = env.reset()
    obs = res_reset[0] if isinstance(res_reset, tuple) else res_reset
    bldg_meta = create_building_meta_data(env, sc_dir)
    aspec = env.action_spec()

    mod = importlib.import_module("awr_layer2_policy")
    pol = mod.SafeAWRLayer2Policy(
        building_meta_data=bldg_meta,
        action_spec=aspec,
        fixed_delta_sat=ds,
        fixed_delta_water=dw,
        fixed_delta_pressure_ratio=dp,
    )
    pol.reset()

    blocks = []
    feat_acc = np.zeros(12, dtype=np.float64)
    feat_cnt = 0
    blk_r = 0.0
    blk_cmf = 0.0
    total_r = 0.0
    total_cmf = 0.0
    t0 = time.perf_counter()

    for st in range(n_steps):
        act = pol.get_action(obs)
        obs, r, _, _, _ = env.step(act)
        rf = float(r)
        blk_r += rf
        total_r += rf
        try:
            rr = env.reward_function.compute_reward(env.building.reward_info)
            cmf = float(rr.normalized_productivity_regret)
            blk_cmf += cmf
            total_cmf += cmf
        except Exception:
            pass
        if hasattr(pol, "_last_feat") and pol._last_feat is not None:
            feat_acc += pol._last_feat
            feat_cnt += 1

        if (st + 1) % BLOCK_STEPS == 0:
            mf = (feat_acc / max(1, feat_cnt)).tolist()
            blocks.append({
                "block_idx": (st + 1) // BLOCK_STEPS - 1,
                "mean_feat": [round(float(x), 5) for x in mf],
                "block_r": blk_r,
                "block_cmf": blk_cmf,
            })
            feat_acc[:] = 0.0
            feat_cnt = 0
            blk_r = 0.0
            blk_cmf = 0.0

    wall = time.perf_counter() - t0
    print(f"  {variant:12s} | {building}/{weather:12s} | R={total_r:.5f} | Cmf={total_cmf:.4f} | blks={len(blocks)} | {wall:.1f}s")
    del env, pol
    gc.collect()
    return {
        "scenario": f"{building}/{weather}",
        "building": building,
        "weather": weather,
        "variant": variant,
        "ds": ds,
        "dw": dw,
        "dp": dp,
        "total_r": total_r,
        "total_cmf": total_cmf,
        "blocks": blocks,
    }


@app.local_entrypoint()
def collect_main(
    suite: str = "tier2_18",
    csv_out: str = "experiment_logs/exp_dual_track_20261212/results/awr_paired_tier2_18_modal.csv",
):
    scens = _discover_scenarios(suite)
    items = []
    for s in scens:
        for vname, ds, dw, dp in VARIANTS:
            items.append({
                "building": s["building"],
                "weather": s["weather"],
                "rel_dir": s["rel_dir"],
                "n_steps": int(s.get("n_steps", 8640)),
                "variant": vname,
                "ds": ds,
                "dw": dw,
                "dp": dp,
            })
    print(f"[modal_collect_awr] Dispatching {len(items)} containers for {suite}...")
    results = list(collect_paired_scenario.map(items, order_outputs=False))
    by_scen: dict[str, dict[str, Any]] = {}
    for res in results:
        by_scen.setdefault(res["scenario"], {})[res["variant"]] = res

    out_path = Path(csv_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for scen_label in sorted(by_scen.keys()):
            group = by_scen[scen_label]
            base = group.get("base")
            if not base:
                continue
            base_blks = {b["block_idx"]: b for b in base["blocks"]}
            for vname, ds, dw, dp in VARIANTS:
                res = group.get(vname)
                if not res:
                    continue
                for b in res["blocks"]:
                    bb = base_blks.get(b["block_idx"])
                    if not bb:
                        continue
                    writer.writerow({
                        "scenario": scen_label,
                        "building": res["building"],
                        "weather": res["weather"],
                        "block_idx": b["block_idx"],
                        "variant": vname,
                        "mean_feat_12d": json.dumps(b["mean_feat"]),
                        "delta_sat": ds,
                        "delta_water": dw,
                        "delta_p_ratio": dp,
                        "block_r": f"{b['block_r']:.8f}",
                        "block_cmf": f"{b['block_cmf']:.8f}",
                        "base_r": f"{bb['block_r']:.8f}",
                        "base_cmf": f"{bb['block_cmf']:.8f}",
                        "delta_r": f"{(b['block_r'] - bb['block_r']):.8f}",
                        "delta_cmf": f"{(b['block_cmf'] - bb['block_cmf']):.8f}",
                    })
                    n_rows += 1
    print(f"[modal_collect_awr] Wrote {n_rows} real paired 6h-block rows -> {out_path}")
