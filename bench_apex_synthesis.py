"""Stage-A/B Empirical Synthesis Ablation: Apex v2 + Arm 8/9/10 Components.

Tests each orthogonal upgrade on top of `apex_base_clean` (NextGenCleanApexBasePolicy)
using the exact official SuperLU simulator in parallel across CPU workers.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import numpy as np

from nextgen_apex_hybrid import (
    NextGenApexV3CleanBasePolicy,
    NextGenApexV3FrostSafeBasePolicy,
    NextGenCleanApexBasePolicy,
    _ApexCoreMixin,
)
from nextgen_boost_policies import NextGenOnlineResidualPolicy, NextGenRewardAlignedPolicy
from nextgen_physics_base import (
    NextGenCleanBasePolicy,
    NextGenMPCShieldFixedPolicy,
    NextGenPenguinPrecoolPolicy,
    NextGenSymmetricPhysicsPolicy,
)


class _SafeNightPurgeMixin:
    """Orthogonal Night Economizer Purge (from Arm 9c PenguinPrecool) with strict 0-chiller guard."""

    PC_GATE_C = 11.0
    PC_ECON_K = 2.0
    PC_BELOW_HI_K = 0.5
    PC_STEP_K = 0.25
    PC_ALPHA = 0.5
    PC_WINDOW_HOURS = 5.0

    def reset(self):
        super().reset()
        self._pc_frozen = False
        self._pc_overcool_mornings = 0
        self._pc_need_ema = None
        self._pc_day_max_oat_c = -99.0
        self._pc_prev_day_max_oat_c = None
        self._pc_day_max_cool_excess = 0.0
        self._pc_was_mode = False
        self._pc_precool_active_night = False

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        oat_c = float(getattr(self, "_cur_oat_c", 15.0))
        if oat_c > self._pc_day_max_oat_c:
            self._pc_day_max_oat_c = oat_c

        mean_t = float(np.nanmean(temperature)) if temperature.size else 295.0
        max_t = float(np.nanmax(temperature)) if temperature.size else 295.0
        min_t = float(np.nanmin(temperature)) if temperature.size else 295.0
        cb_lo = float(self.comfort_band[0])
        cb_hi = float(self.comfort_band[1])

        if mode and not self._pc_was_mode:
            if self._pc_precool_active_night and min_t < (cb_lo + 0.3):
                self._pc_overcool_mornings += 1
                if self._pc_overcool_mornings >= 2:
                    self._pc_frozen = True
            self._pc_precool_active_night = False
            self._pc_day_max_cool_excess = 0.0
        elif (not mode) and self._pc_was_mode:
            self._pc_prev_day_max_oat_c = self._pc_day_max_oat_c
            self._pc_day_max_oat_c = oat_c
            if self._pc_need_ema is None:
                self._pc_need_ema = self._pc_day_max_cool_excess
            else:
                self._pc_need_ema = (
                    self.PC_ALPHA * self._pc_day_max_cool_excess
                    + (1.0 - self.PC_ALPHA) * self._pc_need_ema
                )
        self._pc_was_mode = bool(mode)

        if mode or self._pc_frozen:
            if mode:
                excess = max(0.0, max_t - (cb_hi - 0.25))
                if excess > self._pc_day_max_cool_excess:
                    self._pc_day_max_cool_excess = excess
            return low, high, mode

        remaining = (self.start_hour - getattr(self, "plan_hour", 12.0)) % 24.0
        horizon = float(self.parameters["precondition_hours"])
        if not (horizon < remaining <= horizon + self.PC_WINDOW_HOURS):
            return low, high, mode

        ref_oat_c = (
            self._pc_prev_day_max_oat_c
            if self._pc_prev_day_max_oat_c is not None
            else self._pc_day_max_oat_c
        )
        warm_gate = ref_oat_c >= self.PC_GATE_C
        need_gate = (
            (self._pc_need_ema > 0.0)
            if (self._pc_need_ema is not None)
            else (ref_oat_c >= 18.0 or mean_t > cb_hi - 0.5)
        )
        if not (warm_gate and need_gate):
            return low, high, mode

        oat_k = oat_c + 273.15
        if oat_k > (mean_t - self.PC_ECON_K):
            return low, high, mode

        target_standby_max = max(cb_hi - self.PC_BELOW_HI_K, max_t - self.PC_STEP_K, cb_lo + 0.5)
        # Strict 0-chiller guarantee: outside air must be cooler than target by >= 1.5K
        if oat_k > (target_standby_max - 1.5) or target_standby_max >= float(np.max(high)):
            return low, high, mode

        self._pc_precool_active_night = True
        new_high = np.minimum(high, np.maximum(low + 0.1, target_standby_max))
        return low, new_high, mode


class _EODTankDischargeMixin:
    """End-Of-Day Tank-Boiler Free-Discharge: drain stored tank heat in last 45m before closing."""

    EOD_COAST_HOURS = 0.75
    EOD_TANK_BUFFER_K = 1.5

    def _water_target(self):
        target = float(super()._water_target())
        if (
            self._is_tank_boiler is True
            and getattr(self, "plan_mode", False)
            and target > 310.05
        ):
            rem_to_end = (self.end_hour - getattr(self, "plan_hour", 12.0)) % 24.0
            observed = float(np.clip(self.water_target_observed, 310.0, 350.0))
            req = float(
                np.clip(
                    self.required_water_target if np.isfinite(self.required_water_target) else 350.0,
                    310.0,
                    350.0,
                )
            )
            if (
                0.0 < rem_to_end <= self.EOD_COAST_HOURS
                and observed >= max(self.TANK_MIN_HEATING_TARGET_K, req) + self.EOD_TANK_BUFFER_K
            ):
                self.held_water_target = None
                self._prev_water_cmd = 310.0
                return 310.0
        return target


class ApexPlusMPCFixed(
    _ApexCoreMixin, NextGenRewardAlignedPolicy, NextGenOnlineResidualPolicy, NextGenMPCShieldFixedPolicy
):
    name = "apex_mpc_fixed"


class ApexPlusNightPurge(_SafeNightPurgeMixin, NextGenCleanApexBasePolicy):
    name = "apex_night_purge"


class ApexPlusStandby200(NextGenCleanApexBasePolicy):
    name = "apex_standby200"
    DEFAULTS = dict(NextGenCleanApexBasePolicy.DEFAULTS, standby_minimum=200.0)


class ApexPlusEODTank(_EODTankDischargeMixin, NextGenCleanApexBasePolicy):
    name = "apex_eod_tank"


class ApexFullSynthesis(_EODTankDischargeMixin, _SafeNightPurgeMixin, ApexPlusMPCFixed):
    name = "apex_mpc_night_eod"


class ApexFullSynthesisS200(ApexFullSynthesis):
    name = "apex_mpc_night_eod_s200"
    DEFAULTS = dict(ApexFullSynthesis.DEFAULTS, standby_minimum=200.0)


class ApexV3Standby200(NextGenApexV3CleanBasePolicy):
    name = "apex_v3_s200"
    DEFAULTS = dict(NextGenApexV3CleanBasePolicy.DEFAULTS, standby_minimum=200.0)


CANDIDATES = {
    "arm5": NextGenSymmetricPhysicsPolicy,
    "apex_base_clean": NextGenCleanApexBasePolicy,
    "arm10_clean_base": NextGenCleanBasePolicy,
    "apex_v3_mpc_clean": NextGenApexV3CleanBasePolicy,
    "apex_v3_mpc_s274": NextGenApexV3FrostSafeBasePolicy,
    "apex_v3_s200": ApexV3Standby200,
    "apex_mpc_fixed": ApexPlusMPCFixed,
    "apex_night_purge": ApexPlusNightPurge,
    "apex_standby200": ApexPlusStandby200,
    "apex_eod_tank": ApexPlusEODTank,
    "apex_mpc_night_eod": ApexFullSynthesis,
    "apex_mpc_night_eod_s200": ApexFullSynthesisS200,
}

SCENARIOS_FAST = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_5/singapore_4",
    "building_train_7/phoenix_3",
    "building_train_8/atlanta_1",
    "building_train_8/fairbanks_8",
]

SCENARIOS_FULL = [
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_4/denver_2",
    "building_train_5/singapore_4",
    "building_train_7/phoenix_3",
    "building_train_8/atlanta_1",
]


def _run_one(args):
    sc, cand_key, steps, repo_dir = args
    os.chdir(repo_dir)
    import gin
    gin.clear_config()
    from smart_buildings import evaluate as ev

    cfg_dir = Path(repo_dir) / "smart_buildings" / "training_scenarios" / sc
    env = ev.load_hybrid_environment(cfg_dir / "config.gin")
    env.metrics_path = None
    meta = ev.create_building_meta_data(env, cfg_dir)
    cls = CANDIDATES[cand_key]
    pol = cls(meta, env.action_space)
    obs, _ = env.reset()

    total_r = 0.0
    total_cmf = 0.0
    total_eng = 0.0
    total_crb = 0.0
    pol_ms = 0.0
    t_wall = time.perf_counter()
    for _ in range(steps):
        t0 = time.perf_counter()
        act = pol.get_action(obs)
        pol_ms += (time.perf_counter() - t0) * 1000.0
        obs, r, term, trunc, info = env.step(act)
        total_r += float(r)
        # Try extracting breakdown if present on env
        if hasattr(env, "_last_reward_response") and env._last_reward_response is not None:
            rr = env._last_reward_response
            total_cmf += float(rr.normalized_productivity_regret)
            total_eng += float(rr.normalized_energy_cost)
            total_crb += float(rr.normalized_carbon_emission)
        if term or trunc:
            break
    wall_s = time.perf_counter() - t_wall
    return {
        "scenario": sc,
        "cand": cand_key,
        "total_r": total_r,
        "mae": abs(total_r) / steps,
        "cmf": total_cmf,
        "eng": total_eng,
        "crb": total_crb,
        "ms_per_step": pol_ms / steps,
        "wall_s": wall_s,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=864)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cands", type=str, default="arm5,apex_base_clean,arm10_clean_base,apex_mpc_fixed,apex_night_purge,apex_standby200,apex_eod_tank,apex_mpc_night_eod")
    ap.add_argument("--suite", choices=["fast", "full"], default="fast")
    args = ap.parse_args()

    repo_dir = str(Path(__file__).resolve().parent)
    cands = [c.strip() for c in args.cands.split(",") if c.strip()]
    scens = SCENARIOS_FAST if args.suite == "fast" else SCENARIOS_FULL

    tasks = [(sc, ck, args.steps, repo_dir) for ck in cands for sc in scens]
    print(f"Running {len(cands)} cands x {len(scens)} scens = {len(tasks)} jobs ({args.steps} steps) on {args.workers} workers...", flush=True)
    t0 = time.perf_counter()
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_run_one, tasks):
            res[(r["cand"], r["scenario"])] = r

    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s\n", flush=True)
    ref_key = "apex_base_clean" if "apex_base_clean" in cands else cands[0]
    header = f"{'Candidate':<24} {'MeanR':>10} {'dApex':>9} {'dArm5':>9} {'ms/st':>7} | " + " ".join(f"{s.split('/')[1][:7]:>9}" for s in scens)
    print(header)
    print("-" * len(header))
    ref_mean = float(np.mean([res[(ref_key, s)]["total_r"] for s in scens]))
    arm5_mean = float(np.mean([res[("arm5", s)]["total_r"] for s in scens])) if "arm5" in cands else ref_mean

    for ck in cands:
        vals = [res[(ck, s)]["total_r"] for s in scens]
        mean_r = float(np.mean(vals))
        ms = float(np.mean([res[(ck, s)]["ms_per_step"] for s in scens]))
        d_ref = mean_r - ref_mean
        d_arm5 = mean_r - arm5_mean
        per_s = " ".join(f"{res[(ck, s)]['total_r'] - res[(ref_key, s)]['total_r']:+9.4f}" for s in scens)
        print(f"{ck:<24} {mean_r:10.4f} {d_ref:+9.4f} {d_arm5:+9.4f} {ms:7.3f} | {per_s}", flush=True)


if __name__ == "__main__":
    main()
