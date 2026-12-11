"""SOTA Data Collector for ML_SBC: Procedural Breadth (UED) + Multi-Behavior + VaGraM/CoDA.

Implements four research-backed principles without dirty train-set augmentation:
1. Procedural Breadth & UED Climate Curriculum (arXiv:2610.18511, PAIRED/ACCEL):
   Generates fresh buildings (seeds >= 500, stratified materials, zero overlap with
   building_train_1..8) paired ONLY with weather strips absent from training_set.yaml,
   emphasizing high-regret boundary climates (fairbanks, minneapolis, phoenix, singapore).
2. Unbiased Multi-Behavior Pool (ExORL / B2RL):
   Combines distinct un-tuned controllers (NextGenCrownV6Policy + PIDWaterResetPolicy)
   so transitions are not locked to a single policy manifold.
3. VaGraM Decision-Critical Windows + CoDA Factored Single-AHU Counterfactuals:
   Zero noise during night_idle; targeted coherent OU exploration concentrated in
   prestart, day_active (1 AHU perturbed per 30-min block), and afternoon_dep (load-shedding
   bias on 1 AHU to expose energy-vs-comfort trade-offs cleanly).
4. Complete V3 Markov arrays (27D state, 9D lossless act, ep_last_state, z_occ, z_cmf_regret,
   step_window_tag, step_perturbed_ahu).
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gin
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nextgen_crown_v6 import NextGenCrownV6Policy
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.run_floor_generator import build_config
from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
from smart_buildings.smart_control.utils.materials import draw_materials
from smart_buildings.smart_control.utils.scenario_generator import (
    check_zone_floor_areas,
    generate_scenario_from_config,
    list_weather_presets,
    load_scenario_from_parts,
    scenario_config_from_dict,
)
from wm_lab.schema import BuildingSchema


def _unused_weathers() -> list[str]:
    ts = yaml.safe_load((PROJECT_ROOT / "smart_buildings/training_set.yaml").read_text(encoding="utf-8"))
    used = {s["weather"] for s in ts.get("scenarios", [])}
    return sorted(w for w in list_weather_presets() if w not in used)


def prepare_procedural_scenarios(
    out_dir: Path,
    n_buildings: int = 8,
    weathers_per_building: int = 2,
    start_seed: int = 500,
    ued_curriculum: bool = True,
    max_zones: int = 90,
) -> list[Path]:
    """Generate fresh procedural buildings + unused weather scenarios disjoint from dev set."""
    bdir = out_dir / "buildings"
    sdir = out_dir / "scenarios"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    # Oversample seeds until we get n_buildings passing check_zone_floor_areas and zone budget
    raw_seeds = list(range(start_seed, start_seed + n_buildings * 5))
    digest = hashlib.sha256(repr(raw_seeds).encode()).digest()
    mats = draw_materials(random.Random(int.from_bytes(digest[:8], "big")), len(raw_seeds))

    import re

    kept_scens: list[Path] = []
    unused = _unused_weathers()
    if ued_curriculum:
        priority_order = [
            "fairbanks_3", "phoenix_2", "minneapolis_1", "singapore_2",
            "fairbanks_6", "phoenix_7", "minneapolis_4", "singapore_5",
            "denver_1", "atlanta_4", "minneapolis_2", "minneapolis_6",
            "denver_4", "atlanta_7", "minneapolis_3", "minneapolis_5",
            "minneapolis_7", "minneapolis_8",
        ]
        pool = [w for w in priority_order if w in unused] + [w for w in unused if w not in priority_order]
    else:
        pool = unused

    w_dir = PROJECT_ROOT / "smart_buildings/weather"
    wi = 0
    kept_bldgs = 0
    for sd, mt in zip(raw_seeds, mats):
        if kept_bldgs >= n_buildings:
            break
        cfg = build_config(sd, f"proc_bldg_{sd:04d}", "composite", mt)
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
        except ValueError:
            continue
        yp = bdir / f"{cfg['name']}.yaml"
        yp.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")

        # Generate first weather pair and verify exact n_zones from config.gin
        w0 = pool[wi % len(pool)]
        sc_cfg0 = load_scenario_from_parts(str(yp), str(w_dir / f"{w0}.yaml"), output_base_dir=str(sdir))
        res0 = generate_scenario_from_config(sc_cfg0)
        sc_path0 = Path(res0["output_dir"])
        gin_txt = (sc_path0 / "config.gin").read_text(encoding="utf-8")
        n_z = len(set(re.findall(r"room_\d+", gin_txt)))
        if max_zones > 0 and n_z > max_zones:
            shutil.rmtree(sc_path0.parent, ignore_errors=True)
            yp.unlink(missing_ok=True)
            continue

        kept_bldgs += 1
        wi += 1
        kept_scens.append(sc_path0)
        for _ in range(1, weathers_per_building):
            w_name = pool[wi % len(pool)]
            wi += 1
            sc_cfg = load_scenario_from_parts(str(yp), str(w_dir / f"{w_name}.yaml"), output_base_dir=str(sdir))
            res = generate_scenario_from_config(sc_cfg)
            kept_scens.append(Path(res["output_dir"]))
        print(f"  + {cfg['name']}: zones={n_z}, floors={cfg['floor_plan']['num_floors']}, AHUs>={cfg['ahu']['num_ahus']}", flush=True)

    return kept_scens


class CoDAVaGraMWrapper:
    """Wraps an unbiased base policy (Crown v6 or PIDWaterReset) with VaGraM-windowed CoDA counterfactuals."""

    def __init__(self, base_kind: str, meta, spec, schema: BuildingSchema, coda_active: bool, seed: int) -> None:
        self.base_kind = base_kind
        if base_kind == "crown_v6":
            self.base = NextGenCrownV6Policy(meta, spec)
        elif base_kind == "pid_water":
            self.base = PIDWaterResetPolicy(meta, spec)
        else:
            raise ValueError(f"Unknown unbiased base: {base_kind}")
        self.schema = schema
        self.coda_active = coda_active
        self.rng = np.random.default_rng(seed)

        n_c = int(meta["n_continuous_action"])
        n_d = int(meta["n_discrete_action"])
        self._ou = np.zeros(n_c, dtype=np.float32)
        self._hold_cnt = np.zeros(n_d, dtype=np.int64)
        self._hold_val = np.zeros(n_d, dtype=np.int32)
        self._fidx = {str(n): i for i, n in enumerate(meta["observation_field_names"])}
        self._start_h = float(meta.get("morning_start_hour", 6.0))
        self._end_h = float(meta.get("evening_start_hour", 19.0))
        self._cmf_now = self._fidx.get("comfort_mode_now", -1)
        self._cmf_soon = self._fidx.get("comfort_mode_soon", -1)
        self._hod_s = self._fidx.get("hod_sin_000", -1)
        self._hod_c = self._fidx.get("hod_cos_000", -1)

    def _window_tag(self, obs: np.ndarray, st: int) -> int:
        # 0=night_idle, 1=prestart, 2=day_active, 3=afternoon_dep
        now = bool(obs[self._cmf_now] > 0.5) if self._cmf_now >= 0 else False
        soon = bool(obs[self._cmf_soon] > 0.5) if self._cmf_soon >= 0 else False
        if not now and not soon:
            return 0
        if not now and soon:
            return 1
        if self._hod_s >= 0 and self._hod_c >= 0:
            hr = (math.atan2(float(obs[self._hod_s]), float(obs[self._hod_c])) % (2.0 * math.pi)) * 12.0 / math.pi
        else:
            hr = (self._start_h + st / 12.0) % 24.0
        elapsed = (hr - self._start_h) % 24.0
        return 3 if elapsed >= 6.5 else 2

    def get_action(self, obs: np.ndarray, st: int) -> tuple[dict[str, np.ndarray], int, int]:
        act = self.base.get_action(obs)
        win_tag = self._window_tag(obs, st)
        if not self.coda_active or win_tag == 0:
            return act, win_tag, -1

        cont = np.asarray(act["continuous_action"], dtype=np.float32).copy()
        disc = np.asarray(act["discrete_action"], dtype=np.int32).copy()

        # OU temporal persistence (rho=0.80 -> ~25m), stationary std=0.06
        rho, sigma = 0.80, 0.06
        innov_scale = float(np.sqrt(1.0 - rho * rho)) * sigma
        self._ou = rho * self._ou + innov_scale * self.rng.normal(0.0, 1.0, size=cont.shape).astype(np.float32)

        # CoDA: select ONE AHU every 6 steps (30 min) for factored local intervention
        k_ahus = self.schema.n_ahu
        target_ahu = (st // 6) % max(1, k_ahus)
        z_mask = self.schema.zone_ahu == target_ahu

        # Active mask on continuous indices belonging ONLY to target_ahu + its zones (+ water on prestart)
        act_mask = np.zeros_like(cont, dtype=bool)
        if k_ahus > 0:
            act_mask[self.schema.temp_indices[target_ahu]] = True
            act_mask[self.schema.pressure_indices[target_ahu]] = True
            act_mask[self.schema.recirc_indices[target_ahu]] = True
        act_mask[self.schema.damper_act_idx[z_mask]] = True
        act_mask[self.schema.reheat_act_idx[z_mask]] = True
        if win_tag == 1 and self.schema.water_temp_idx is not None:
            act_mask[self.schema.water_temp_idx] = True

        # Afternoon departure window adds mild load-shedding bias (-0.04 on selected AHU dampers/reheat/press)
        bias = np.zeros_like(cont, dtype=np.float32)
        if win_tag == 3:
            bias[self.schema.damper_act_idx[z_mask]] = -0.04
            bias[self.schema.reheat_act_idx[z_mask]] = -0.05
            if k_ahus > 0:
                bias[self.schema.pressure_indices[target_ahu]] = -0.04

        if self.rng.random() < 0.65:
            cont[act_mask] = np.clip(cont[act_mask] + self._ou[act_mask] + bias[act_mask], -1.0, 1.0)

        # Rare safe discrete exploration strictly on target_ahu (never kills central boiler pump indiscriminately)
        if k_ahus > 0:
            if self._hold_cnt[target_ahu] > 0:
                disc[target_ahu] = self._hold_val[target_ahu]
                self._hold_cnt[target_ahu] -= 1
            elif self.rng.random() < 0.015:
                fl = 1 - int(disc[target_ahu])
                self._hold_val[target_ahu] = fl
                self._hold_cnt[target_ahu] = 1
                disc[target_ahu] = fl

        return {"continuous_action": cont, "discrete_action": disc}, win_tag, target_ahu


def _rollout_sota(task: tuple[str, str, bool, int, int]) -> dict:
    scen_str, base_kind, coda_active, n_steps, seed = task
    scen_dir = Path(scen_str)

    gin.clear_config()
    env = load_hybrid_environment(scen_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    np.random.seed(42)
    _seed_kernel_rng(42)
    obs, _ = env.reset()

    meta = create_building_meta_data(env, scen_dir)
    spec = env.action_spec()
    schema = BuildingSchema(meta, spec)
    pol = CoDAVaGraMWrapper(base_kind, meta, spec, schema, coda_active=coda_active, seed=seed)

    v = schema.n_zones
    z_states = np.empty((n_steps, v, 27), dtype=np.float32)
    z_acts = np.empty((n_steps, v, 9), dtype=np.float32)
    z_next_temps = np.empty((n_steps, v), dtype=np.float32)
    z_occ = np.empty((n_steps, v), dtype=np.float32)
    z_cmf_reg = np.empty((n_steps, v), dtype=np.float32)
    step_rew = np.empty((n_steps,), dtype=np.float32)
    step_cmf = np.empty((n_steps,), dtype=np.float32)
    step_eng = np.empty((n_steps,), dtype=np.float32)
    step_win = np.empty((n_steps,), dtype=np.int32)
    step_p_ahu = np.empty((n_steps,), dtype=np.int32)

    tot_r = 0.0
    cur_z = schema.extract_zone_state_v3(obs)
    for st in range(n_steps):
        act, win_tag, pert_ahu = pol.get_action(obs, st)
        z_act = schema.action_to_zone_matrix_v3(act)

        np.random.seed(1000 + st)
        _seed_kernel_rng(1000 + st)
        next_obs, rew, _, _, _ = env.step(act)

        info = env.building.reward_info
        rr = env.reward_function.compute_reward(info)
        next_z = schema.extract_zone_state_v3(next_obs)
        occ_vec, reg_vec = schema.extract_zone_comfort_regret(info)

        z_states[st] = cur_z
        z_acts[st] = z_act
        z_next_temps[st] = next_z[:, 0]
        z_occ[st] = occ_vec
        z_cmf_reg[st] = reg_vec
        step_rew[st] = float(rew)
        step_cmf[st] = float(rr.normalized_productivity_regret)
        step_eng[st] = float(rr.normalized_energy_cost) + float(rr.normalized_carbon_emission)
        step_win[st] = win_tag
        step_p_ahu[st] = pert_ahu
        tot_r += float(rew)
        cur_z = next_z
        obs = next_obs

    beh = f"{base_kind}_{'coda_vagram' if coda_active else 'anchor'}"
    return {
        "scenario": f"{scen_dir.parent.name}/{scen_dir.name}",
        "building": scen_dir.parent.name,
        "weather": scen_dir.name,
        "base_kind": base_kind,
        "behavior": beh,
        "coda_active": coda_active,
        "total_r": tot_r,
        "z_state": z_states.reshape(-1, 27),
        "z_act": z_acts.reshape(-1, 9),
        "z_next_temp": z_next_temps.reshape(-1),
        "z_occ": z_occ.reshape(-1),
        "z_cmf_regret": z_cmf_reg.reshape(-1),
        "ep_last_state": cur_z.astype(np.float32),
        "step_rew": step_rew,
        "step_cmf": step_cmf,
        "step_eng": step_eng,
        "step_window_tag": step_win,
        "step_perturbed_ahu": step_p_ahu,
        "ep_n_steps": np.array([n_steps], dtype=np.int32),
        "ep_n_zones": np.array([v], dtype=np.int32),
        "ep_n_ahu": np.array([schema.n_ahu], dtype=np.int32),
        "ep_zone_ahu": schema.zone_ahu.astype(np.int32),
        "ep_total_r": np.array([tot_r], dtype=np.float32),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="SOTA Procedural Multi-Behavior CoDA/VaGraM Data Collector.")
    p.add_argument("--n-buildings", type=int, default=6, help="Fresh procedural buildings (seeds >= 500)")
    p.add_argument("--weathers-per-bldg", type=int, default=2, help="Unused weather strips per procedural building")
    p.add_argument("--start-seed", type=int, default=500)
    p.add_argument("--max-zones", type=int, default=90, help="Keep procedural buildings within shipped <=90 zone envelope")
    p.add_argument("--steps", type=int, default=864)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--proc-dir", type=str, default="/tmp/ml_sbc_sota_proc")
    p.add_argument("--out-dir", type=str, default="wm_lab/data")
    p.add_argument("--stem", type=str, default="sota_proc_v1")
    args = p.parse_args()

    t0 = time.time()
    scens = prepare_procedural_scenarios(
        Path(args.proc_dir),
        n_buildings=args.n_buildings,
        weathers_per_building=args.weathers_per_bldg,
        start_seed=args.start_seed,
        ued_curriculum=True,
        max_zones=args.max_zones,
    )
    print(f"Prepared {len(scens)} disjoint procedural scenarios ({len(scens)} total) in {time.time() - t0:.1f}s", flush=True)

    # 4-tier Unbiased Multi-Behavior + CoDA/VaGraM Pool
    tiers = [
        ("crown_v6", False),
        ("crown_v6", True),
        ("pid_water", False),
        ("pid_water", True),
    ]
    tasks = [
        (str(sc), bk, ca, args.steps, 2000 + 10 * si + ti)
        for si, sc in enumerate(scens)
        for ti, (bk, ca) in enumerate(tiers)
    ]

    t1 = time.time()
    print(f"Rolling out {len(tasks)} episodes (steps={args.steps}, workers={args.workers})...", flush=True)
    ctx = mp.get_context("spawn")
    res_map = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        fut_to_idx = {ex.submit(_rollout_sota, tk): idx for idx, tk in enumerate(tasks)}
        for done_cnt, fut in enumerate(as_completed(fut_to_idx), 1):
            idx = fut_to_idx[fut]
            r = fut.result()
            res_map[idx] = r
            print(f"  [{done_cnt}/{len(tasks)}] {r['scenario']} | {r['behavior']} | R={r['total_r']:.3f} ({time.time() - t1:.0f}s)", flush=True)
    res = [res_map[i] for i in range(len(tasks))]

    # Regret ratio relative to each scenario's own best anchor & own base anchor
    best_by_sc = {}
    anc_by_sc_base = {}
    for r in res:
        if not r["coda_active"]:
            anc_by_sc_base[(r["scenario"], r["base_kind"])] = r["total_r"]
            if r["scenario"] not in best_by_sc or r["total_r"] > best_by_sc[r["scenario"]]:
                best_by_sc[r["scenario"]] = r["total_r"]

    deltas_vs_own = np.array([
        (anc_by_sc_base[(r["scenario"], r["base_kind"])] - r["total_r"]) / (abs(anc_by_sc_base[(r["scenario"], r["base_kind"])]) + 1e-6)
        for r in res
    ], dtype=np.float32)

    merged = {
        k: np.concatenate([r[k] for r in res], axis=0)
        for k in (
            "z_state", "z_act", "z_next_temp", "z_occ", "z_cmf_regret", "ep_last_state",
            "step_rew", "step_cmf", "step_eng", "step_window_tag", "step_perturbed_ahu",
            "ep_n_steps", "ep_n_zones", "ep_n_ahu", "ep_zone_ahu", "ep_total_r",
        )
    }
    merged["state_version"] = np.array([3], dtype=np.int32)
    merged["ep_delta_tau"] = deltas_vs_own
    merged["ep_behavior"] = np.asarray([r["behavior"] for r in res])
    merged["ep_base_kind"] = np.asarray([r["base_kind"] for r in res])
    merged["ep_coda_active"] = np.asarray([int(r["coda_active"]) for r in res], dtype=np.int32)
    merged["ep_scenario"] = np.asarray([r["scenario"] for r in res])
    merged["ep_building"] = np.asarray([r["building"] for r in res])
    merged["ep_weather"] = np.asarray([r["weather"] for r in res])
    # Assign deterministic procedural folds (modulo building index) for multi-fold splits if needed
    bldgs_sorted = sorted({r["building"] for r in res})
    bmap = {b: i % 3 for i, b in enumerate(bldgs_sorted)}
    merged["ep_fold"] = np.asarray([bmap[r["building"]] for r in res], dtype=np.int32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.stem}.npz"
    np.savez(out_path, **merged)

    coda_mask = merged["ep_coda_active"] == 1
    d_coda = deltas_vs_own[coda_mask]
    win_tags = merged["step_window_tag"]
    summary = {
        "stem": args.stem,
        "procedural_buildings": len(bldgs_sorted),
        "scenarios": len(scens),
        "episodes": len(res),
        "zone_samples": int(len(merged["z_next_temp"])),
        "behaviors": sorted({r["behavior"] for r in res}),
        "window_pct": {
            "night_idle": round(float(100.0 * (win_tags == 0).mean()), 2),
            "prestart": round(float(100.0 * (win_tags == 1).mean()), 2),
            "day_active": round(float(100.0 * (win_tags == 2).mean()), 2),
            "afternoon_dep": round(float(100.0 * (win_tags == 3).mean()), 2),
        },
        "coda_vs_own_base": {
            "mean_delta_tau": float(d_coda.mean()),
            "pct_better_than_own": float(100.0 * (d_coda < 0).mean()),
            "pct_near_opt_band": float(100.0 * ((d_coda >= -0.05) & (d_coda <= 0.35)).mean()),
            "pct_collapsed_gt_050": float(100.0 * (d_coda > 0.50).mean()),
        },
        "wall_sec": float(time.time() - t1),
    }
    audit_path = out_dir / f"{args.stem}_meta.json"
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({summary['zone_samples']:,} zone rows) in {summary['wall_sec']:.1f}s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
