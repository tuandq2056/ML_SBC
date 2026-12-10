"""Step 1 Discovery Loop (<= 7d, workers <= 4) with incremental JSON saves."""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
DATA_DIR = Path("/home/meoluoi/sbc_persist/data")
EXP_DIR = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211")
DISC_DIR = EXP_DIR / "discovery"
SCEN_ROOT = DATA_DIR / "smart_buildings" / "training_scenarios"

for p in (str(DATA_DIR), str(REPO_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_runner import _seed_step_crn

OOF_12 = [
    ("building_train_1", "fairbanks_1", 0),
    ("building_train_1", "phoenix_5", 0),
    ("building_train_7", "fairbanks_7", 0),
    ("building_train_7", "phoenix_3", 0),
    ("building_train_2", "fairbanks_2", 1),
    ("building_train_2", "singapore_1", 1),
    ("building_train_5", "denver_3", 1),
    ("building_train_5", "singapore_4", 1),
    ("building_train_4", "denver_2", 2),
    ("building_train_4", "singapore_3", 2),
    ("building_train_8", "fairbanks_8", 2),
    ("building_train_8", "atlanta_1", 2),
]

ORACLE_6 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_5", "denver_3"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_4", "denver_2"),
]

COLDSTART_3 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_7", "fairbanks_7"),
]

BREAKDOWN_5 = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_2", "fairbanks_2"),
    ("building_train_7", "fairbanks_7"),
    ("building_train_5", "denver_3"),
    ("building_train_8", "fairbanks_8"),
]


def _extract_gt_occ(env, room_names: list[str]) -> np.ndarray:
    ri = env.building.reward_info
    z_infos = ri.zone_reward_infos
    out = np.zeros(len(room_names), dtype=np.float32)
    for i, rn in enumerate(room_names):
        zi = z_infos.get(rn)
        if zi is not None:
            out[i] = float(getattr(zi, "average_occupancy", 0.0))
    return out


def _get_hod(pol, obs_arr: np.ndarray, st: int) -> float:
    f_idx = getattr(pol, "field_index", {})
    s_i = f_idx.get("hod_sin_000")
    c_i = f_idx.get("hod_cos_000")
    if s_i is not None and c_i is not None:
        ang = math.atan2(float(obs_arr[s_i]), float(obs_arr[c_i]))
        return ((ang / (2.0 * math.pi)) % 1.0) * 24.0
    return (st * 5.0 / 60.0 + 6.0) % 24.0


def _init_env(sc_dir: Path):
    os.chdir(str(DATA_DIR))
    import gin
    gin.clear_config()
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    try:
        from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    except Exception:
        def _seed_kernel_rng(_s):
            return None

    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    res_reset = env.reset()
    obs = res_reset[0] if isinstance(res_reset, tuple) else res_reset
    bldg_meta = create_building_meta_data(env, sc_dir)
    aspec = env.action_spec()
    return env, obs, bldg_meta, aspec, _seed_kernel_rng


def _run_traj_and_breakdown_worker(args: tuple[str, str, int, int]) -> dict[str, Any]:
    b, w, fold, n_steps = args
    sc_dir = SCEN_ROOT / b / w
    scen = f"{b}/{w}"
    from nextgen_crown_v6 import NextGenCrownV6Policy

    env, obs, meta, aspec, sk = _init_env(sc_dir)
    pol = NextGenCrownV6Policy(building_meta_data=meta, action_spec=aspec)
    pol.reset()

    room_names = [zid.replace("VAV_", "room_") for zid in pol.zone_ids]
    n_z = len(room_names)
    n_c = int(np.prod(aspec["continuous_action"].shape))
    n_d = int(np.prod(aspec["discrete_action"].shape))

    T_zones = np.zeros((n_steps, n_z), dtype=np.float32)
    T_next = np.zeros((n_steps, n_z), dtype=np.float32)
    actions = np.zeros((n_steps, n_c + n_d), dtype=np.float32)
    num_occ = np.zeros(n_steps, dtype=np.float32)
    oat = np.zeros(n_steps, dtype=np.float32)
    cmode = np.zeros(n_steps, dtype=np.float32)
    hod = np.zeros(n_steps, dtype=np.float32)
    dow_s = np.zeros(n_steps, dtype=np.float32)
    dow_c = np.zeros(n_steps, dtype=np.float32)
    sw_obs = np.zeros(n_steps, dtype=np.float32)
    sw_cmd = np.zeros(n_steps, dtype=np.float32)
    zone_avg_occ = np.zeros((n_steps, n_z), dtype=np.float32)

    buckets = {k: {"elec_cost": 0.0, "gas_cost": 0.0, "carbon": 0.0, "prod": 0.0, "reward": 0.0, "steps": 0}
               for k in ("00_06", "06_12", "12_13", "13_19", "19_24")}

    z_idx = np.asarray(pol.zone_obs, dtype=int)
    oat_idx = pol.outside_obs[0] if getattr(pol, "outside_obs", None) else None
    cm_idx = pol.comfort_now_index
    sw_obs_idx = getattr(pol, "water_sensor", None)
    sw_act_idx = pol.water_indices[0] if getattr(pol, "water_indices", None) else None
    f_idx = getattr(pol, "field_index", {})
    dow_s_idx = f_idx.get("dow_sin_000")
    dow_c_idx = f_idx.get("dow_cos_000")

    base_r_5d = 0.0
    base_cmf_5d = 0.0
    base_r_7d = 0.0
    base_cmf_7d = 0.0
    tp = fp = fn = tn = 0

    for st in range(n_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        T_zones[st] = obs_arr[z_idx]
        num_occ[st] = float(obs_arr[pol.occupancy_index]) if pol.occupancy_index is not None else 0.0
        oat[st] = float(obs_arr[oat_idx]) if oat_idx is not None else 293.15
        cmode[st] = float(obs_arr[cm_idx]) if cm_idx is not None else 0.0
        h = _get_hod(pol, obs_arr, st)
        hod[st] = h
        if dow_s_idx is not None:
            dow_s[st] = float(obs_arr[dow_s_idx])
        if dow_c_idx is not None:
            dow_c[st] = float(obs_arr[dow_c_idx])
        if sw_obs_idx is not None:
            sw_obs[st] = float(obs_arr[sw_obs_idx])

        act = pol.get_action(obs)
        c_act = np.asarray(act["continuous_action"], dtype=np.float32).reshape(-1)
        d_act = np.asarray(act["discrete_action"], dtype=np.float32).reshape(-1)
        actions[st] = np.concatenate([c_act, d_act])
        if sw_act_idx is not None:
            sw_cmd[st] = float(c_act[sw_act_idx])

        _seed_step_crn(scen, st, sk)
        obs_n, r, _, _, _ = env.step(act)
        obs_n_arr = np.asarray(obs_n, dtype=float).reshape(-1)
        T_next[st] = obs_n_arr[z_idx]
        gt = _extract_gt_occ(env, room_names)
        zone_avg_occ[st] = gt

        rr = env.reward_function.compute_reward(env.building.reward_info)
        rf = float(r)
        cmf_f = float(getattr(rr, "normalized_productivity_regret", 0.0))
        base_r_7d += rf
        base_cmf_7d += cmf_f
        if st < 1440:
            base_r_5d += rf
            base_cmf_5d += cmf_f

        mode = bool(obs_arr[cm_idx] > 0.5) if cm_idx is not None else False
        if mode and h >= 13.0:
            pred_empty = np.asarray(pol._occ_released, dtype=bool)
            true_empty = gt <= 1e-6
            tp += int(np.sum(pred_empty & true_empty))
            fp += int(np.sum(pred_empty & (~true_empty)))
            fn += int(np.sum((~pred_empty) & true_empty))
            tn += int(np.sum((~pred_empty) & (~true_empty)))

        if h < 6.0:
            bk = "00_06"
        elif h < 12.0:
            bk = "06_12"
        elif h < 13.0:
            bk = "12_13"
        elif h < 19.0:
            bk = "13_19"
        else:
            bk = "19_24"
        bdict = buckets[bk]
        bdict["elec_cost"] += float(getattr(rr, "electricity_energy_cost", 0.0))
        bdict["gas_cost"] += float(getattr(rr, "natural_gas_energy_cost", 0.0))
        bdict["carbon"] += float(getattr(rr, "carbon_emitted", 0.0))
        bdict["prod"] += cmf_f
        bdict["reward"] += rf
        bdict["steps"] += 1
        obs = obs_n

    dT = T_next[1:] - T_zones[1:]
    damper_act_idx = np.asarray(pol.damper_indices, dtype=int)
    valve_act_idx = np.asarray(pol.valve_indices, dtype=int)
    mean_damp_curr = actions[1:, damper_act_idx].mean(axis=1)
    mean_damp_lag = actions[:-1, damper_act_idx].mean(axis=1)
    mean_valv_curr = actions[1:, valve_act_idx].mean(axis=1)
    mean_valv_lag = actions[:-1, valve_act_idx].mean(axis=1)
    X_curr = np.column_stack([np.ones(n_steps - 1), mean_damp_curr, mean_valv_curr, oat[1:] - T_zones[1:].mean(axis=1), cmode[1:]])
    X_lag = np.column_stack([np.ones(n_steps - 1), mean_damp_lag, mean_valv_lag, oat[1:] - T_zones[1:].mean(axis=1), cmode[1:]])
    y = dT.mean(axis=1)
    b_curr, *_ = np.linalg.lstsq(X_curr, y, rcond=None)
    b_lag, *_ = np.linalg.lstsq(X_lag, y, rcond=None)
    mae_curr = float(np.mean(np.abs(y - X_curr @ b_curr)))
    mae_lag = float(np.mean(np.abs(y - X_lag @ b_lag)))

    zone_areas = np.asarray(pol.zone_area, dtype=np.float32)
    ahu_ids = np.asarray(pol.zone_ahu, dtype=np.int32)
    occ_stats = dict(getattr(pol, "_occ_stats", {}))

    del env, pol
    gc.collect()
    return {
        "scenario": scen,
        "fold": fold,
        "base_r_5d": float(base_r_5d),
        "base_cmf_5d": float(base_cmf_5d),
        "base_r_7d": float(base_r_7d),
        "base_cmf_7d": float(base_cmf_7d),
        "occ_tp": tp,
        "occ_fp": fp,
        "occ_fn": fn,
        "occ_tn": tn,
        "occ_precision": float(tp / max(1, tp + fp)),
        "occ_recall": float(tp / max(1, tp + fn)),
        "occ_stats": occ_stats,
        "mae_curr_action": mae_curr,
        "mae_lag_action": mae_lag,
        "buckets": buckets,
        "traj": {
            "T_zones": T_zones,
            "T_next": T_next,
            "actions": actions,
            "num_occ": num_occ,
            "oat": oat,
            "cmode": cmode,
            "hod": hod,
            "dow_s": dow_s,
            "dow_c": dow_c,
            "sw_obs": sw_obs,
            "sw_cmd": sw_cmd,
            "zone_avg_occ": zone_avg_occ,
            "zone_areas": zone_areas,
            "ahu_ids": ahu_ids,
        },
    }


def _run_oracle_only_worker(args: tuple[str, str, int]) -> dict[str, Any]:
    b, w, n_steps = args
    sc_dir = SCEN_ROOT / b / w
    scen = f"{b}/{w}"
    from nextgen_crown_v6 import NextGenCrownV6Policy

    class _AfternoonOracleV6(NextGenCrownV6Policy):
        def reset(self):
            super().reset()
            self._oracle_empty = np.zeros(self.n_zones, dtype=bool)
            self._oracle_hod = 6.0

        def set_oracle_state(self, empty_mask: np.ndarray, hod_val: float) -> None:
            self._oracle_empty = np.asarray(empty_mask, dtype=bool).copy()
            self._oracle_hod = float(hod_val)

        def _ensure_occ_sensed(self, obs_arr: np.ndarray):
            if self._occ_sensed_step == self.step_count:
                return
            self._occ_sensed_step = self.step_count
            if self._oracle_hod >= 13.0:
                self._occ_released = self._oracle_empty.copy()
                self._occ_leaving = True
                self._occ_day_off = False
                self._occ_sense_dead = False
                self._refresh_active_released_flag(obs_arr)
            else:
                self._occ_released[:] = False
                self._occ_active_released[:] = False

    env, obs, meta, aspec, sk = _init_env(sc_dir)
    pol_o = _AfternoonOracleV6(building_meta_data=meta, action_spec=aspec)
    pol_o.reset()
    room_names = [zid.replace("VAV_", "room_") for zid in pol_o.zone_ids]
    orc_r = 0.0
    orc_cmf = 0.0
    prev_true_empty = np.zeros(len(room_names), dtype=bool)
    for st in range(n_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        hod = _get_hod(pol_o, obs_arr, st)
        pol_o.set_oracle_state(prev_true_empty, hod)
        act = pol_o.get_action(obs)
        _seed_step_crn(scen, st, sk)
        obs, r, _, _, _ = env.step(act)
        orc_r += float(r)
        rr = env.reward_function.compute_reward(env.building.reward_info)
        orc_cmf += float(rr.normalized_productivity_regret)
        gt = _extract_gt_occ(env, room_names)
        prev_true_empty = gt <= 1e-6
    del env, pol_o
    gc.collect()
    return {"scenario": scen, "oracle_r": float(orc_r), "oracle_cmf": float(orc_cmf)}


def _run_coldstart_only_worker(args: tuple[str, str, int]) -> dict[str, Any]:
    b, w, n_steps = args
    sc_dir = SCEN_ROOT / b / w
    scen = f"{b}/{w}"
    from nextgen_crown_v6 import NextGenCrownV6Policy

    env, obs, meta, aspec, sk = _init_env(sc_dir)
    pol = NextGenCrownV6Policy(building_meta_data=meta, action_spec=aspec)
    pol.parameters["arrival_lead_hours"] = 0.0
    pol.reset()
    tot_r = 0.0
    tot_cmf = 0.0
    for st in range(n_steps):
        act = pol.get_action(obs)
        _seed_step_crn(scen, st, sk)
        obs, r, _, _, _ = env.step(act)
        tot_r += float(r)
        rr = env.reward_function.compute_reward(env.building.reward_info)
        tot_cmf += float(rr.normalized_productivity_regret)
    del env, pol
    gc.collect()
    return {"scenario": scen, "lead0_r": float(tot_r), "lead0_cmf": float(tot_cmf)}


def _check_ashp_latency() -> dict[str, Any]:
    from build_ood_12x30d import _patch_gin_to_ashp
    from nextgen_crown_v6 import NextGenCrownV6Policy

    probe_dir = Path("/tmp/ashp_probe_b4_dv2")
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    shutil.copytree(SCEN_ROOT / "building_train_4" / "denver_2", probe_dir)
    _patch_gin_to_ashp(probe_dir / "config.gin")

    env, obs, meta, aspec, sk = _init_env(probe_dir)
    pol = NextGenCrownV6Policy(building_meta_data=meta, action_spec=aspec)
    pol.reset()
    first_3k_step = -1
    detected_step = -1
    sw_obs_idx = getattr(pol, "water_sensor", None)
    sw_act_idx = pol.water_indices[0] if getattr(pol, "water_indices", None) else None
    for st in range(576):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        act = pol.get_action(obs)
        if first_3k_step < 0 and sw_obs_idx is not None and sw_act_idx is not None:
            cmd_w = float(act["continuous_action"][sw_act_idx])
            obs_w = float(obs_arr[sw_obs_idx])
            if abs(cmd_w - obs_w) >= 3.0:
                first_3k_step = st
        if detected_step < 0 and getattr(pol, "_is_tank_boiler", None) is False:
            detected_step = st
        _seed_step_crn("ashp_probe", st, sk)
        obs, _, _, _, _ = env.step(act)
    del env, pol
    shutil.rmtree(probe_dir, ignore_errors=True)
    return {"first_3k_gap_step": first_3k_step, "v6_ashp_detected_step": detected_step}


def main() -> None:
    t0 = time.perf_counter()
    DISC_DIR.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    print("[Step 1] 1. Trajectory OOF + Base OccSense + Cost Breakdown (12x7d, workers=4)", flush=True)
    with ctx.Pool(processes=4) as pool:
        traj_res = pool.map(_run_traj_and_breakdown_worker, [(b, w, f, 2016) for b, w, f in OOF_12])

    base_map = {item["scenario"]: item for item in traj_res}
    npz_payload = {}
    summary_items = []
    breakdown_5 = {}
    bd_set = {f"{b}/{w}" for b, w in BREAKDOWN_5}
    for item in traj_res:
        sc = item["scenario"].replace("/", "__")
        summary_items.append({
            "scenario": item["scenario"],
            "fold": item["fold"],
            "base_r_7d": item["base_r_7d"],
            "base_cmf_7d": item["base_cmf_7d"],
            "occ_precision": item["occ_precision"],
            "occ_recall": item["occ_recall"],
            "occ_tp": item["occ_tp"],
            "occ_fp": item["occ_fp"],
            "occ_fn": item["occ_fn"],
            "occ_stats": item["occ_stats"],
            "mae_curr_action": item["mae_curr_action"],
            "mae_lag_action": item["mae_lag_action"],
        })
        if item["scenario"] in bd_set:
            breakdown_5[item["scenario"]] = item["buckets"]
        for k, arr in item["traj"].items():
            npz_payload[f"{sc}__{k}"] = arr

    npz_path = DISC_DIR / "oof_traj_7d.npz"
    np.savez_compressed(npz_path, **npz_payload)
    print(f"  saved {npz_path}", flush=True)

    print("[Step 1] 2. Afternoon-Only Oracle (6x5d=1440 steps, workers=4)", flush=True)
    with ctx.Pool(processes=4) as pool:
        orc_raw = pool.map(_run_oracle_only_worker, [(b, w, 1440) for b, w in ORACLE_6])
    oracle_res = []
    for o in orc_raw:
        bm = base_map[o["scenario"]]
        oracle_res.append({
            "scenario": o["scenario"],
            "base_r_5d": bm["base_r_5d"],
            "oracle_r_5d": o["oracle_r"],
            "oracle_gain_5d": float(o["oracle_r"] - bm["base_r_5d"]),
            "oracle_dcmf_5d": float(o["oracle_cmf"] - bm["base_cmf_5d"]),
            "occ_precision_7d": bm["occ_precision"],
            "occ_recall_7d": bm["occ_recall"],
        })

    print("[Step 1] 3. Cold-start arrival_lead=0.0 (3x7d, workers=3)", flush=True)
    with ctx.Pool(processes=3) as pool:
        cs_raw = pool.map(_run_coldstart_only_worker, [(b, w, 2016) for b, w in COLDSTART_3])
    cs_res = []
    for c in cs_raw:
        bm = base_map[c["scenario"]]
        cs_res.append({
            "scenario": c["scenario"],
            "lead0_dR_7d": float(c["lead0_r"] - bm["base_r_7d"]),
            "lead0_dCmf_7d": float(c["lead0_cmf"] - bm["base_cmf_7d"]),
        })

    print("[Step 1] 4. ASHP early detection latency probe (48h)", flush=True)
    ashp_res = _check_ashp_latency()

    metrics = {
        "oracle_6_5d": oracle_res,
        "coldstart_3_7d": cs_res,
        "ashp_probe_48h": ashp_res,
        "causal_lag_and_occ_12_7d": summary_items,
        "breakdown_5_7d": breakdown_5,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (DISC_DIR / "discovery_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Step 1] Done in {metrics['elapsed_sec']}s -> {DISC_DIR / 'discovery_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
