"""Adversarial Leak Map, Isolated Hypothesis Ablation & Key-Snapshot RL Oracle Auditor for NextGen Crown v4.

Designed to run cleanly on Kaggle CPU (4 workers, 0 GPU needed) and answer with exact numbers:
1. WHERE does `NextGenCrownV4Policy` (Public LB 0.00971) still lose reward (by climate, building, 8 daily phases, and hour)?
2. DO our 4 isolated adversarial fixes improve over `Crown v4`, and WHERE specifically (`Δcmf`, `Δeng`, `Δcrb` per scenario & phase)?
3. AT EACH KEY SNAPSHOT POSITION (4-hour = 48-step horizon), WHICH RL action axis has real positive Oracle headroom vs dead-end zero/negative effect?
"""
from __future__ import annotations

import concurrent.futures
import copy
import gc
import importlib
import json
import math
import multiprocessing
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import numpy as np
import pandas as pd

try:
    from scipy.sparse.linalg import SuperLU as _SuperLU
except Exception:  # pragma: no cover
    _SuperLU = None

from nextgen_crown_v4 import NextGenCrownV4Policy

SCENARIOS_AUDIT_8 = [
    "building_train_1/atlanta_2",
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_4/denver_2",
    "building_train_5/singapore_4",
    "building_train_7/phoenix_3",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
]

SCENARIOS_SNAPSHOT_5 = [
    "building_train_1/atlanta_2",
    "building_train_2/fairbanks_2",
    "building_train_4/denver_2",
    "building_train_7/phoenix_3",
    "building_train_5/singapore_4",
]


# ==============================================================================
# 1. ISOLATED ADVERSARIAL CANDIDATE POLICIES ON TOP OF CROWN V4
# ==============================================================================
class CrownV4_Fix1_PhysColdStart(NextGenCrownV4Policy):
    """[Hypothesis 1] Replace hardcoded `y_coldstart_plant_w = 180 kW` with per-group physical VAV/coil capacity."""

    name = "v4_fix1_phys_coldstart"

    def reset(self):
        super().reset()
        self._cur_max_flow = np.full(self.n_zones, 2.0, dtype=float)

    def _band(self, obs, temperature):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        mf = np.full(self.n_zones, 2.0, dtype=float)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            fr = obs_arr[self.zone_flow_obs[valid]]
            mf[valid] = np.where(np.isfinite(fr) & (fr > 0.0), fr, 2.0)
        self._cur_max_flow = np.clip(mf, 0.01, 100.0)
        return super()._band(obs_arr, temperature)

    def _ctrly_coldstart_lead_hours_group(self, grp_idx: int, tg: float, to: float, target: float) -> float:
        gap = max(0.0, float(target) - float(tg))
        late_gap = float(self.parameters.get("late_start_gap_K", 6.0))
        if gap <= late_gap:
            return 0.0
        grp = self.groups[grp_idx]
        if not grp.size:
            return 0.0
        area_g = self.zone_area[grp]
        ua_g = self.zone_ua[grp]
        c_grp = float(np.sum(3800.0 * area_g + 21000.0 * np.sqrt(area_g)))
        ua_grp = float(np.sum(ua_g))
        # Physical per-zone heating power at design airflow (accounting for 30% cold outside air mix & 0.55 AHU diversity)
        mixed_est = 0.70 * float(tg) + 0.30 * float(to)
        coil_cap_z = self._max_water_cap * max(342.0 - mixed_est, 5.0)
        air_cap_z = self._cur_max_flow[grp] * self.AIR_CAPACITY * max(self.MAX_DISCHARGE_K - float(target), 2.0)
        # Net deliverable sensible heat into zones after warming 30% outdoor air up to `tg`
        oa_tax_z = 0.30 * self._cur_max_flow[grp] * self.AIR_CAPACITY * max(float(tg) - float(to), 0.0)
        q_zone_Max = np.maximum(np.minimum(air_cap_z, np.maximum(coil_cap_z - oa_tax_z, 0.0)), 500.0)
        q_grp_plant = max(10000.0, 0.55 * float(np.sum(q_zone_Max)))
        mass_mult = max(1.0, float(self.parameters.get("y_coldstart_mass_mult", 2.0)))
        q_net = max(5000.0, q_grp_plant - 0.5 * ua_grp * max(float(target) - float(to), 0.0))
        r_prior = float(np.clip((q_net * 3600.0) / max(mass_mult * c_grp, 1e5), 1.8, 25.0))
        lead = gap / r_prior
        min_lead = float(self.parameters.get("y_coldstart_min_lead_h", 1.65))
        if lead <= min_lead:
            return 0.0
        max_lead = float(self.parameters.get("y_coldstart_max_lead_hours", 3.5))
        return float(np.clip(lead, 1.0, max_lead))

    def _apply_ctrly_morning_start(self, obs_arr, temperature, low, high, soon):
        # Temporarily swap _ctrly_coldstart_lead_hours per group during fallback check
        orig_fn = self._ctrly_coldstart_lead_hours
        state = {"idx": 0}
        orig_gmean = self._gmean

        def _tracked_gmean(values, i):
            state["idx"] = i
            return orig_gmean(values, i)

        def _grp_fb(tg, to, target):
            return self._ctrly_coldstart_lead_hours_group(state["idx"], tg, to, target)

        self._gmean = _tracked_gmean
        self._ctrly_coldstart_lead_hours = _grp_fb
        try:
            return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)
        finally:
            self._gmean = orig_gmean
            self._ctrly_coldstart_lead_hours = orig_fn


class CrownV4_Fix2a_S200Always(NextGenCrownV4Policy):
    """[Hypothesis 2a] Un-tested `standby_minimum = 200.0 K` 24/7."""

    name = "v4_fix2a_s200_always"
    DEFAULTS = dict(NextGenCrownV4Policy.DEFAULTS, standby_minimum=200.0)


class CrownV4_Fix2b_WeekendS200(NextGenCrownV4Policy):
    """[Hypothesis 2b] `200.0 K` on Friday night & Saturday (>14h before Monday), `262.0 K` on Sun/weekday nights."""

    name = "v4_fix2b_wknd200_sun262"

    def _is_deep_weekend_off(self, obs_arr: np.ndarray) -> bool:
        ds_idx = self.field_index.get("dow_sin_000")
        dc_idx = self.field_index.get("dow_cos_000")
        if ds_idx is None or dc_idx is None or ds_idx >= obs_arr.size or dc_idx >= obs_arr.size:
            return False
        s_val, c_val = float(obs_arr[ds_idx]), float(obs_arr[dc_idx])
        if not (np.isfinite(s_val) and np.isfinite(c_val)) or (abs(s_val) + abs(c_val) < 1e-6):
            return False
        rad = math.atan2(s_val, c_val) % (2.0 * math.pi)
        dow = int(round(rad * 7.0 / (2.0 * math.pi))) % 7  # Mon=0..Thu=3, Fri=4, Sat=5, Sun=6
        hr = float(self._hour(obs_arr))
        if dow == 4 and hr >= self.end_hour:
            return True  # Friday evening
        if dow == 5:
            return True  # All Saturday
        if dow == 6 and hr < 14.0:
            return True  # Sunday before 14:00 (still >16h before Monday 06:00)
        return False

    def _band(self, obs, temperature):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        orig_sb = self.parameters["standby_minimum"]
        if self._is_deep_weekend_off(obs_arr):
            self.parameters["standby_minimum"] = 200.0
        try:
            return super()._band(obs_arr, temperature)
        finally:
            self.parameters["standby_minimum"] = orig_sb


class CrownV4_Fix3_TOUAndEOD(NextGenCrownV4Policy):
    """[Hypothesis 3] Weekday Pre-TOU gentle precool (10:30-12:00) + final 20m EOD gentle coast."""

    name = "v4_fix3_tou_eod"

    def _band(self, obs, temperature):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        low, high, mode = super()._band(obs_arr, temperature)
        if not mode or getattr(self, "_cur_step_empty_relaxed", False):
            return low, high, mode

        hr = float(self.plan_hour)
        if not np.isfinite(hr):
            return low, high, mode

        low = low.copy()
        high = high.copy()
        is_wkday = self._is_confirmed_weekday(obs_arr)

        # 1. Pre-TOU gentle precool (10:30-12:00 on hot weekdays when OAT >= 24C and cooling active)
        if is_wkday and (10.5 <= hr < 12.0) and self._cur_oat_c >= 24.0:
            warm_z = temperature > (self.comfort_band[1] - 0.5)
            if np.any(warm_z):
                target_pc = np.maximum(low + 0.20, high - 0.25)
                rec = 2.0
                step_pc = np.maximum(target_pc, temperature - np.maximum(temperature - target_pc, 0.0) / rec)
                high = np.where(warm_z, np.minimum(high, step_pc), high)

        # 2. Final 20-min EOD gentle coast (18:40-19:00): relax internal safety margin toward 0.008 K inside comfort_band
        rem_close = (self.end_hour - hr) % 24.0
        if 0.0 < rem_close <= (20.0 / 60.0):
            high = np.minimum(self.comfort_band[1] - 0.008, high + 0.025)
            if self._cur_oat_c >= 5.0:
                low = np.maximum(self.comfort_band[0] + 0.008, low - 0.025)

        return low, high, mode


VERIFY_CANDIDATES = {
    "nextgen_crown_v4": NextGenCrownV4Policy,
    "v4_fix1_phys_coldstart": CrownV4_Fix1_PhysColdStart,
    "v4_fix2a_s200_always": CrownV4_Fix2a_S200Always,
    "v4_fix2b_wknd200_sun262": CrownV4_Fix2b_WeekendS200,
    "v4_fix3_tou_eod": CrownV4_Fix3_TOUAndEOD,
}


# ==============================================================================
# 2. PHASE & HOURLY LEAK AUDITOR + ISOLATED ABLATION RUNNER
# ==============================================================================
def _classify_phase(pol, obs_arr: np.ndarray, mode: bool, soon: bool, occ: float, hr: float) -> str:
    is_wkday = pol._is_confirmed_weekday(obs_arr)
    if mode:
        if getattr(pol, "_cur_step_empty_relaxed", False) or occ <= 0.0:
            return "8_empty_workday"
        if hr < 12.0:
            return "5_occ_morn_06_12_18c"
        if hr < 18.0:
            return "6_occ_peak_12_18_20c"
        return "7_occ_eod_18_19"
    if soon:
        return "4_soon_05_06"
    if getattr(pol, "_ctrly_any_started", False) or (is_wkday and 2.0 <= hr < 5.0):
        return "3_predawn_02_05"
    if not is_wkday:
        return "1_wknd_unocc"
    return "2_wkday_night"


def _audit_single_job(args):
    cand_name, scen_rel, code_dir_str, data_root_str, n_steps = args
    for p in (data_root_str, code_dir_str):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(data_root_str)
    import gin
    gin.clear_config()
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    import crown_v4_verifier as cv

    t0 = time.perf_counter()
    sc_path = Path(data_root_str) / "smart_buildings" / "training_scenarios" / scen_rel
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()

    cls = cv.VERIFY_CANDIDATES[cand_name]
    pol = cls(bldg_meta, aspec)

    phase_acc: dict[str, dict[str, float]] = {}
    hour_acc: dict[int, dict[str, float]] = {}
    tot_r = tot_cmf = tot_eng = tot_crb = 0.0

    for _ in range(n_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        hr = float(pol._hour(obs_arr))
        hr_i = int(math.floor(hr)) % 24
        mode = bool(obs_arr[pol.comfort_now_index] > 0.5) if pol.comfort_now_index is not None else False
        soon = bool(obs_arr[pol.comfort_soon_index] > 0.5) if pol.comfort_soon_index is not None else False
        occ = float(obs_arr[pol.occupancy_index]) if pol.occupancy_index is not None else 0.0

        act = pol.get_action(obs_arr)
        ph = _classify_phase(pol, obs_arr, mode, soon, occ, hr)
        ahu_on = float(np.mean(act["discrete_action"][:-1]))

        obs, r, _, _, _ = env.step(act)
        ri = env.building.reward_info
        rr = env.reward_function.compute_reward(ri)
        cmf = float(rr.normalized_productivity_regret)
        eng = float(rr.normalized_energy_cost)
        crb = float(rr.normalized_carbon_emission)
        fan_kw = sum(a.blower_electrical_energy_rate for a in ri.air_handler_reward_infos.values()) * 0.001
        chill_kw = abs(sum(a.air_conditioning_electrical_energy_rate for a in ri.air_handler_reward_infos.values())) * 0.001
        gas_kw = sum(b.natural_gas_heating_energy_rate for b in ri.boiler_reward_infos.values()) * 0.001

        tot_r += float(r)
        tot_cmf += cmf
        tot_eng += eng
        tot_crb += crb

        pa = phase_acc.setdefault(ph, {"steps": 0.0, "r": 0.0, "cmf": 0.0, "eng": 0.0, "crb": 0.0, "gas_kw": 0.0, "chill_kw": 0.0, "fan_kw": 0.0, "ahu_on": 0.0})
        pa["steps"] += 1.0
        pa["r"] += float(r)
        pa["cmf"] += cmf
        pa["eng"] += eng
        pa["crb"] += crb
        pa["gas_kw"] += gas_kw
        pa["chill_kw"] += chill_kw
        pa["fan_kw"] += fan_kw
        pa["ahu_on"] += ahu_on

        ha = hour_acc.setdefault(hr_i, {"steps": 0.0, "r": 0.0, "cmf": 0.0, "eng": 0.0, "crb": 0.0})
        ha["steps"] += 1.0
        ha["r"] += float(r)
        ha["cmf"] += cmf
        ha["eng"] += eng
        ha["crb"] += crb

    del env, pol
    gc.collect()
    return {
        "cand": cand_name,
        "scenario": scen_rel,
        "climate": scen_rel.split("/")[-1].split("_")[0],
        "steps": n_steps,
        "total_r": tot_r,
        "cmf": tot_cmf,
        "eng": tot_eng,
        "crb": tot_crb,
        "phases": phase_acc,
        "hours": hour_acc,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def run_part1_leak_and_ablation(
    code_dir: Path,
    data_root: Path,
    out_dir: Path,
    scenarios: list[str] = SCENARIOS_AUDIT_8,
    candidates: list[str] | None = None,
    n_steps: int = 2016,
    n_workers: int = 4,
):
    if candidates is None:
        candidates = list(VERIFY_CANDIDATES.keys())

    # Only run cold-only standby candidates on cold/shoulder climates (atlanta/phoenix/singapore never approach 262K!)
    # For non-cold climates, copy nextgen_crown_v4 result to save ~30% CPU time with 0.000000 mathematical difference!
    cold_only_cands = {"v4_fix2a_s200_always", "v4_fix2b_wknd200_sun262"}
    cold_climates = {"fairbanks", "denver"}

    jobs = []
    skipped_pairs = []
    for c in candidates:
        for s in scenarios:
            clim = s.split("/")[-1].split("_")[0]
            if c in cold_only_cands and clim not in cold_climates:
                skipped_pairs.append((c, s))
            else:
                jobs.append((c, s, str(code_dir), str(data_root), n_steps))

    print(f"=== PART 1: CROWN V4 LEAK MAP & ISOLATED ABLATION ({len(jobs)} jobs + {len(skipped_pairs)} exact warm-climate copies, {n_workers} workers) ===", flush=True)
    t0 = time.perf_counter()
    results = []
    ctx = multiprocessing.get_context("fork" if os.name != "nt" else "spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futs = {ex.submit(_audit_single_job, j): j for j in jobs}
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            print(f"  [{idx:02d}/{len(jobs)}] {res['cand']:24s} | {res['scenario']:28s} | r={res['total_r']:8.4f} ({res['wall_s']}s, wall={(time.perf_counter()-t0)/60:.1f}m)", flush=True)

    base_by_scen = {r["scenario"]: r for r in results if r["cand"] == "nextgen_crown_v4"}
    for c, s in skipped_pairs:
        cp = copy.deepcopy(base_by_scen[s])
        cp["cand"] = c
        results.append(cp)

    # 1. Summary Table: R1_8 Mean + Unweighted 5-Climate Balanced Mean (True LB Proxy)
    df_scen = pd.DataFrame([{k: v for k, v in r.items() if k not in ("phases", "hours")} for r in results])
    df_scen.to_csv(out_dir / "crown_v4_ablation_scenarios.csv", index=False)

    piv = df_scen.pivot(index="scenario", columns="cand", values="total_r")
    base_col = piv["nextgen_crown_v4"]
    clim_piv = df_scen.pivot_table(index="climate", columns="cand", values="total_r", aggfunc="mean")

    sum_rows = []
    for c in candidates:
        sub = df_scen[df_scen["cand"] == c]
        diff = piv[c] - base_col
        clim_mean = float(clim_piv[c].mean())
        base_clim_mean = float(clim_piv["nextgen_crown_v4"].mean())
        sum_rows.append({
            "candidate": c,
            "R1_8_mean": round(float(piv[c].mean()), 4),
            "gain_R1_8": round(float(diff.mean()), 4),
            "Clim5_Bal_Mean": round(clim_mean, 4),
            "gain_Clim5_LB": round(clim_mean - base_clim_mean, 4),
            "W/L": f"{int((diff > 1e-4).sum())}/{int((diff < -1e-4).sum())}",
            "worst_scen": round(float(diff.min()), 4),
            "cmf": round(float(sub["cmf"].mean()), 4),
            "eng": round(float(sub["eng"].mean()), 4),
            "crb": round(float(sub["crb"].mean()), 4),
        })
    print("\n" + "=" * 105)
    print("[BANG 1] TONG HOP DOI CHUNG VS NEXTGEN CROWN V4 (LB 0.00971)")
    print("  * Clim5_Bal_Mean = Trung binh can bang 20%/khi hau (tranh ao giac 3/8 Fairbanks cua R1_8)")
    print("=" * 105)
    print(pd.DataFrame(sum_rows).to_string(index=False))

    print("\n--- CHENH LECH TUNG KICH BAN SO VOI CROWN V4 (total_r) ---")
    diff_tbl = piv[candidates].sub(base_col, axis=0)
    diff_tbl.insert(0, "crown_v4_base", base_col)
    print(diff_tbl.round(4).to_string())

    # 2. Phase Leak Map of Crown v4 across all 8 scenarios
    ph_rows = []
    for r in results:
        for ph, d in r["phases"].items():
            ph_rows.append({
                "cand": r["cand"], "scenario": r["scenario"], "climate": r["climate"], "phase": ph,
                "steps": d["steps"], "r": d["r"], "cmf": d["cmf"], "eng": d["eng"], "crb": d["crb"],
                "gas_kw_avg": d["gas_kw"] / max(d["steps"], 1.0),
                "chill_kw_avg": d["chill_kw"] / max(d["steps"], 1.0),
                "fan_kw_avg": d["fan_kw"] / max(d["steps"], 1.0),
                "ahu_on_pct": 100.0 * d["ahu_on"] / max(d["steps"], 1.0),
            })
    df_ph = pd.DataFrame(ph_rows)
    df_ph.to_csv(out_dir / "crown_v4_phase_leaks.csv", index=False)

    v4_ph = df_ph[df_ph["cand"] == "nextgen_crown_v4"].groupby("phase").agg(
        steps=("steps", "sum"), r_sum=("r", "sum"), cmf_sum=("cmf", "sum"),
        eng_sum=("eng", "sum"), crb_sum=("crb", "sum"),
        gas_kW=("gas_kw_avg", "mean"), chill_kW=("chill_kw_avg", "mean"),
        fan_kW=("fan_kw_avg", "mean"), ahu_on_pct=("ahu_on_pct", "mean"),
    )
    tot_loss = float(v4_ph["r_sum"].sum())
    v4_ph["loss_%"] = 100.0 * v4_ph["r_sum"] / tot_loss if abs(tot_loss) > 1e-9 else 0.0
    print("\n" + "=" * 105)
    print(f"[BANG 2] BAN DO LO RO CUA NEXTGEN CROWN V4 THEO 8 PHA TRONG NGAY (Tong 8 kich ban = {tot_loss:.4f})")
    print("=" * 105)
    print(v4_ph[["steps", "r_sum", "loss_%", "cmf_sum", "eng_sum", "crb_sum", "gas_kW", "chill_kW", "fan_kW", "ahu_on_pct"]].round(3).to_string())

    # Show WHERE each non-base candidate gained or lost by phase
    ph_piv = df_ph.pivot_table(index="phase", columns="cand", values="r", aggfunc="sum")
    ph_diff = ph_piv[candidates[1:]].sub(ph_piv["nextgen_crown_v4"], axis=0)
    print("\n--- CHENH LECH DIEM THEO PHA (TOT HON / KEM HON O DAU SO VOI CROWN V4?) ---")
    print(ph_diff.round(4).to_string())
    return df_scen, df_ph


# ==============================================================================
# 3. KEY-POSITION SNAPSHOT COUNTERFACTUAL RL ORACLE AUDITOR (4-HOUR HORIZON)
# ==============================================================================
def _collect_superlu_memo(obj, seen=None, memo=None):
    if seen is None:
        seen, memo = set(), {}
    oid = id(obj)
    if oid in seen:
        return memo
    seen.add(oid)
    if _SuperLU is not None and isinstance(obj, _SuperLU):
        memo[oid] = obj
        return memo
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_superlu_memo(v, seen, memo)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _collect_superlu_memo(v, seen, memo)
    elif hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            _collect_superlu_memo(v, seen, memo)
    return memo


def _clone_env_fast(env):
    return copy.deepcopy(env, _collect_superlu_memo(env))


# 11 isolated RL counterfactual actions held for `hold_steps` (default 12 steps = 60 min) over a 48-step (4h) horizon
RL_COUNTERFACTUAL_ARMS: dict[str, dict[str, Any]] = {
    "00_base_zero":       {"pa": [0.0, 0.0],   "aa": 0.0,   "extra": None,          "hold": 12},
    "01_precond_-0.35h":  {"pa": [-1.0, 0.0],  "aa": 0.0,   "extra": None,          "hold": 18},
    "02_precond_+0.50h":  {"pa": [0.50, 0.0],  "aa": 0.0,   "extra": None,          "hold": 18},
    "03_precond_+1.00h":  {"pa": [1.00, 0.0],  "aa": 0.0,   "extra": None,          "hold": 18},
    "04_tank_-6K":        {"pa": [0.0, -1.0],  "aa": 0.0,   "extra": None,          "hold": 12},
    "05_tank_+6K":        {"pa": [0.0, 0.60],  "aa": 0.0,   "extra": None,          "hold": 12},
    "06_tank_+10K":       {"pa": [0.0, 1.00],  "aa": 0.0,   "extra": None,          "hold": 12},
    "07_ahu_band_-0.30K": {"pa": [0.0, 0.0],   "aa": -0.46, "extra": None,          "hold": 12},
    "08_ahu_band_-0.60K": {"pa": [0.0, 0.0],   "aa": -0.92, "extra": None,          "hold": 12},
    "09_ahu_band_+0.30K": {"pa": [0.0, 0.0],   "aa": +0.46, "extra": None,          "hold": 12},
    "10_NEW_relax_0.025K":{"pa": [0.0, 0.0],   "aa": 0.0,   "extra": "relax_025",   "hold": 12},
    "11_NEW_eod_coast":   {"pa": [0.0, -1.0],  "aa": 0.0,   "extra": "eod_coast",   "hold": 12},
}


def _snapshot_scenario_worker(args):
    scen_rel, code_dir_str, data_root_str, rollout_steps, horizon = args
    for p in (data_root_str, code_dir_str):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(data_root_str)
    import gin
    gin.clear_config()
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    try:
        from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    except Exception:
        def _seed_kernel_rng(_s):
            return None

    sc_path = Path(data_root_str) / "smart_buildings" / "training_scenarios" / scen_rel
    climate = scen_rel.split("/")[-1].split("_")[0]
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()
    pol = NextGenCrownV4Policy(bldg_meta, aspec)

    captured: dict[str, dict[str, Any]] = {}
    base_trace: list[float] = []

    for st in range(rollout_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        hr = float(pol._hour(obs_arr))
        is_wkday = pol._is_confirmed_weekday(obs_arr)
        mode = bool(obs_arr[pol.comfort_now_index] > 0.5) if pol.comfort_now_index is not None else False
        soon = bool(obs_arr[pol.comfort_soon_index] > 0.5) if pol.comfort_soon_index is not None else False
        n_heat_ready = bool(np.any(pol._n_heat >= 8))

        if st <= rollout_steps - horizon - 1 and is_wkday:
            pos_hits = []
            # 1. First Cold-Start Weekday Pre-Dawn (03:30 AM before CtrlY has learned)
            if "P1_FIRST_PREDAWN_0330" not in captured and abs(hr - 3.5) < 0.04:
                pos_hits.append("P1_FIRST_PREDAWN_0330")
            # 2. Subsequent Learned Weekday Pre-Dawn (03:30 AM on a later weekday >=20h after P1)
            elif (
                "P2_LEARNED_PREDAWN_0330" not in captured
                and "P1_FIRST_PREDAWN_0330" in captured
                and (st - captured["P1_FIRST_PREDAWN_0330"]["step"] >= 240)
                and abs(hr - 3.5) < 0.04
            ):
                pos_hits.append("P2_LEARNED_PREDAWN_0330")
            # 3. Morning comfort_mode_soon (05:00 AM, after first day)
            if "P3_MORNING_SOON_0500" not in captured and st >= 144 and soon and (not mode) and abs(hr - 5.0) < 0.04:
                pos_hits.append("P3_MORNING_SOON_0500")
            # 4. Pre-TOU Peak (10:30 AM, 90m before 20c electricity & peak carbon)
            if "P4_PRE_TOU_1030" not in captured and st >= 144 and mode and abs(hr - 10.5) < 0.04:
                pos_hits.append("P4_PRE_TOU_1030")
            # 5. Afternoon Peak Cooling/Load (14:00 PM at 20c TOU + 104.7 kg/MWh carbon)
            if "P5_PEAK_20C_1400" not in captured and st >= 144 and mode and abs(hr - 14.0) < 0.04:
                pos_hits.append("P5_PEAK_20C_1400")
            # 6. Pre-Close EOD Window (18:15 PM, 45m before 19:00 close)
            if "P6_EOD_1815" not in captured and st >= 144 and mode and abs(hr - 18.25) < 0.04:
                pos_hits.append("P6_EOD_1815")

            if pos_hits:
                snap = {
                    "step": st,
                    "hour": round(hr, 2),
                    "obs": obs_arr.copy(),
                    "pol": copy.deepcopy(pol),
                    "env": _clone_env_fast(env),
                    "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(),
                }
                for phit in pos_hits:
                    captured[phit] = snap

        act = pol.get_action(obs_arr)
        obs, r, _, _, _ = env.step(act)
        base_trace.append(float(r))

    rows = []
    for pos_name, snap in sorted(captured.items()):
        s0 = snap["step"]
        uninterrupted_r = float(sum(base_trace[s0: s0 + horizon]))
        b_seed = 90000 + s0

        base_branch = None
        for arm_name, spec in RL_COUNTERFACTUAL_ARMS.items():
            random.setstate(snap["py_rng"])
            np.random.set_state(snap["np_rng"])
            _seed_kernel_rng(b_seed)
            env_b = _clone_env_fast(snap["env"])
            pol_b = copy.deepcopy(snap["pol"])
            obs_b = snap["obs"].copy()

            hold_n = int(spec["hold"])
            extra = spec["extra"]
            orig_band_fn = pol_b._band

            if extra == "relax_025":
                def _relaxed_band(o, temp, _orig=orig_band_fn, _pb=pol_b):
                    lo, hi, md = _orig(o, temp)
                    if md and not getattr(_pb, "_cur_step_empty_relaxed", False):
                        hi = np.minimum(_pb.comfort_band[1] - 0.006, hi + 0.025)
                        if _pb._cur_oat_c >= 10.0:
                            lo = np.maximum(_pb.comfort_band[0] + 0.006, lo - 0.025)
                    return lo, hi, md
                pol_b._band = _relaxed_band
            elif extra == "eod_coast":
                def _eod_band(o, temp, _orig=orig_band_fn, _pb=pol_b):
                    lo, hi, md = _orig(o, temp)
                    hr_now = float(_pb.plan_hour)
                    rem = (_pb.end_hour - hr_now) % 24.0 if np.isfinite(hr_now) else 99.0
                    if md and (0.0 < rem <= 0.50):
                        hi = np.minimum(_pb.comfort_band[1] - 0.005, hi + 0.030)
                        lo = np.maximum(_pb.comfort_band[0] + 0.005, lo - 0.030)
                    return lo, hi, md
                pol_b._band = _eod_band

            tot_r = tot_cmf = tot_eng = tot_crb = 0.0
            for k in range(horizon):
                if k < hold_n:
                    pol_b.set_rl_macro_action(spec["pa"], [spec["aa"]] * max(pol_b.num_ahus, 1))
                else:
                    pol_b.set_rl_macro_action([0.0, 0.0], [0.0] * max(pol_b.num_ahus, 1))
                    if pol_b._band is not orig_band_fn:
                        pol_b._band = orig_band_fn
                act_b = pol_b.get_action(obs_b)
                obs_b, r_b, _, _, _ = env_b.step(act_b)
                obs_b = np.asarray(obs_b, dtype=float).reshape(-1)
                rr = env_b.reward_function.compute_reward(env_b.building.reward_info)
                tot_r += float(r_b)
                tot_cmf += float(rr.normalized_productivity_regret)
                tot_eng += float(rr.normalized_energy_cost)
                tot_crb += float(rr.normalized_carbon_emission)

            if arm_name == "00_base_zero":
                base_branch = (tot_r, tot_cmf, tot_eng, tot_crb, abs(tot_r - uninterrupted_r))

            rows.append({
                "scenario": scen_rel,
                "climate": climate,
                "position": pos_name,
                "step": s0,
                "hour": snap["hour"],
                "rl_arm": arm_name,
                "tot_r": tot_r,
                "d_tot": tot_r - base_branch[0],
                "d_cmf": tot_cmf - base_branch[1],
                "d_eng": tot_eng - base_branch[2],
                "d_crb": tot_crb - base_branch[3],
                "parity_err": base_branch[4],
            })
            del env_b, pol_b
        snap["env"] = None
        gc.collect()

    del env, pol, captured
    gc.collect()
    return rows


def run_part2_snapshot_rl_oracle(
    code_dir: Path,
    data_root: Path,
    out_dir: Path,
    scenarios: list[str] = SCENARIOS_SNAPSHOT_5,
    rollout_steps: int = 1152,
    horizon: int = 48,
    n_workers: int = 4,
):
    print(f"\n=== PART 2: KEY-SNAPSHOT RL COUNTERFACTUAL ORACLE AUDIT ({len(scenarios)} climates x 6 positions x {len(RL_COUNTERFACTUAL_ARMS)} RL arms, horizon={horizon} steps = {horizon*5//60}h) ===", flush=True)
    t0 = time.perf_counter()
    tasks = [(s, str(code_dir), str(data_root), rollout_steps, horizon) for s in scenarios]
    all_rows = []
    ctx = multiprocessing.get_context("fork" if os.name != "nt" else "spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futs = {ex.submit(_snapshot_scenario_worker, t): t[0] for t in tasks}
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rlist = fut.result()
            all_rows.extend(rlist)
            sc = futs[fut]
            print(f"  [{idx}/{len(tasks)}] Snapshot audit done: {sc} ({len(rlist)//len(RL_COUNTERFACTUAL_ARMS)} positions, {(time.perf_counter()-t0):.1f}s)", flush=True)

    df_sn = pd.DataFrame(all_rows)
    df_sn.to_csv(out_dir / "crown_v4_rl_snapshot_oracle.csv", index=False)

    max_par = float(df_sn["parity_err"].max()) if len(df_sn) else 0.0
    print(f"\nClone Parity Verification: max |branch_base - uninterrupted_base| = {max_par:.8f}")

    # Best Oracle RL action at each (position, scenario)
    non_base = df_sn[df_sn["rl_arm"] != "00_base_zero"]
    best_idx = non_base.groupby(["position", "scenario"])["d_tot"].idxmax()
    df_best = non_base.loc[best_idx].sort_values(["position", "scenario"])
    print("\n" + "=" * 110)
    print("[BANG 3A] ORACLE TOT NHAT TAI TUNG SNAPSHOT POSITION (RL CO DAT AN TIEN O DAU VA BAO NHIEU?)")
    print("=" * 110)
    print(df_best[["position", "scenario", "hour", "rl_arm", "d_tot", "d_cmf", "d_eng", "d_crb"]].round(5).to_string(index=False))

    # Position x RL-Arm Matrix (mean d_tot across 5 climates)
    mat = non_base.pivot_table(index="rl_arm", columns="position", values="d_tot", aggfunc="mean")
    mat["max_pos_gain"] = mat.max(axis=1)
    mat["best_pos"] = mat.drop(columns=["max_pos_gain"]).idxmax(axis=1)
    print("\n" + "=" * 110)
    print("[BANG 3B] MA TRAN DO NHAY TRUC HANH DONG RL x VI TRI SNAPSHOT (mean d_tot qua 5 khi hau)")
    print("=" * 110)
    print(mat.round(5).to_string())
    return df_sn
