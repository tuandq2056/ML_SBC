"""Phase-Factored Semi-MDP Options with Paired Control-Variate GePPO (`smdp_options_v4`).

Theoretical Foundation (Sutton, Precup & Singh 1999 SMDP Options + Control Variates + Queeney et al. NeurIPS 2021 GePPO):
- Low-level 5-min closed-loop controller $\\pi_0$: `NextGenCrownV4Policy` (`0.00971` Public LB; 2R2C ARX + Online RLS +
  `CtrlY` Group RLS + 5-Step Hard-Shielded MPC + Zero-Burner `310 K` Free-Coast + Tank-vs-ASHP).
- High-level Semi-MDP Supervisory Policy $\\pi_\\theta = (\\pi_{\\theta_1}, \\pi_{\\theta_2}, \\pi_{\\theta_3})$ over 4 disjoint daily renewal windows:
  1. `O1_PRECOND` (`rem_open ~ 4.0h -> elapsed = 1.5h`): 1 decision/morning before `CtrlY` locks; Squashed Gaussian
     $a_1 = \\tanh(u_1) \\in (-1, 1) \\mapsto \\Delta h_{\\text{precond}} \\in (-0.35\\text{h}, +1.0\\text{h})$.
  2. `O2_OCC_MORN` (`07:30 -> 12:00`) & `O2_OCC_PEAK` (`12:00 -> rem_close = 0.75h`): 1 decision per tariff regime;
     factored Squashed Gaussian $a_{\\text{tank}} = \\tanh(u_0) \\in (-1, 1)$ & Logistic-Normal $a_{\\text{relax}} = \\sigma(-3 + u_1) \\in (0, 1)$.
  3. `O3_EOD_COAST` (`rem_close = 0.75h -> end_hour + 0.25h`): 1 decision before closing; factored $(a_{\\text{eod\\_tank}}, a_{\\text{eod\\_relax}})$.
  4. `P0_PASSIVE` (Night, Weekends, Empty Holidays): strict $\\pi_0$ identity ($u \\equiv 0$).
- Zero-Variance Exogenous Cancellation & Exact Metric Alignment:
  * Exact deterministic $\\pi_0$ per-step rewards $r_{s,t}^{\\text{base}}$ serve as Paired Control Variates ($\\Delta r_m = R_m(\\pi_\\theta) - R_m(\\pi_0)$),
    eliminating neural Critic $V_\\phi(s)$ approximation error while preserving raw unweighted competition reward units.
  * Compact Linear + Low-Rank Residual Option Networks (`544` total parameters, `< 6 KB` pure-NumPy JSON, `0 PyTorch` at inference)
    optimized via Per-Factor Clipped GePPO + Exact Closed-Form Reference KL Anchor toward $\\pi_0$.
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
import multiprocessing
import os
import pickle
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

try:
    from scipy.sparse.linalg import SuperLU as _SuperLU
except Exception:  # pragma: no cover
    _SuperLU = None

from nextgen_apex_hybrid import NextGenApexV3CleanBasePolicy
try:
    from nextgen_crown_v4 import NextGenCrownV4Policy
except ImportError:  # pragma: no cover
    NextGenCrownV4Policy = None
try:
    from nextgen_crown_v5 import NextGenCrownV5Policy
except ImportError:  # pragma: no cover
    NextGenCrownV5Policy = None
try:
    from nextgen_crown_v6 import (
        CrownV4_PlusModeStep,
        CrownV4_PlusMultiPressure2,
        CrownV4_PlusOccSense,
        CrownV6_PlusMP2AndModeStep,
        NextGenCrownV6Policy,
    )
except ImportError:  # pragma: no cover
    NextGenCrownV6Policy = None
    CrownV4_PlusOccSense = None
    CrownV4_PlusMultiPressure2 = None
    CrownV4_PlusModeStep = None
    CrownV6_PlusMP2AndModeStep = None

BASE_POLICY_MAP = {
    "apex_v3": NextGenApexV3CleanBasePolicy,
}
if NextGenCrownV4Policy is not None:
    BASE_POLICY_MAP["crown_v4"] = NextGenCrownV4Policy
if NextGenCrownV5Policy is not None:
    BASE_POLICY_MAP["crown_v5"] = NextGenCrownV5Policy
if NextGenCrownV6Policy is not None:
    BASE_POLICY_MAP["crown_v6"] = NextGenCrownV6Policy
    BASE_POLICY_MAP["v4_plus_occsense"] = CrownV4_PlusOccSense
    BASE_POLICY_MAP["v4_plus_mp2"] = CrownV4_PlusMultiPressure2
    BASE_POLICY_MAP["v4_plus_modestep"] = CrownV4_PlusModeStep
    BASE_POLICY_MAP["crown_v6_full"] = CrownV6_PlusMP2AndModeStep

# Entity-factored v3 physical dimensions (building-size agnostic)
ZONE_FEAT_DIM = 10
ZONE_EMB_DIM = 24
AHU_RAW_DIM = 9                                       # 6 weather/load + 3 CtrlY group states
AHU_IN_DIM = AHU_RAW_DIM + 2 * ZONE_EMB_DIM           # 9 + 48 = 57
AHU_EMB_DIM = 32
PLANT_RAW_DIM = 16                                    # 14 base + is_weekday + pump_dp_norm (with weekend-true TOU)
PLANT_IN_DIM = PLANT_RAW_DIM + 2 * ZONE_EMB_DIM + 2 * AHU_EMB_DIM  # 16 + 48 + 64 = 128
PLANT_HID1_DIM = 48
PLANT_HID2_DIM = 32
PLANT_ACT_DIM = 2
MACRO_STEPS = 6  # Default 30 min hold (6..12 steps = 30..60 min)

# Legacy constants preserved for compatibility
STATE_DIM = 24
ACT_DIM = 3
HIDDEN_DIM = 64

# Material-Balanced 3-Fold unseen-building splits
MATERIAL_BALANCED_FOLDS = {
    0: {"building_train_1", "building_train_7"},
    1: {"building_train_2", "building_train_5"},  # Default Holdout Split (2 unseen buildings = 10 scenarios)
    2: {"building_train_4", "building_train_8"},
}

_TOU_ELEC = np.array([
    16, 16, 16, 16, 16, 16, 18, 18, 18, 18, 18, 18,
    20, 20, 20, 20, 20, 20, 20, 16, 16, 16, 16, 16,
], dtype=np.float64)
_CARBON_HR = np.array([
    88.20, 87.79, 87.88, 87.83, 88.00, 88.20, 89.71, 93.98,
    98.86, 100.79, 101.39, 101.78, 102.59, 103.44, 104.14, 104.74,
    102.07, 97.04, 93.58, 92.46, 91.73, 90.69, 89.77, 89.00,
], dtype=np.float64)


def _safe_float(val: float, fallback: float = 0.0) -> float:
    return float(val) if np.isfinite(val) else fallback


def compute_active_masks(pol: NextGenApexV3CleanBasePolicy, obs_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute binary physical active masks `(mask_plant_2d, mask_ahu_K)` in `{0.0, 1.0}`.

    Ensures RL neither injects exploration noise nor accumulates dead `log_prob` gradients on
    time steps where an actuator hook is physically a no-op.
    """
    n_ahus = max(int(pol.num_ahus), 1)
    mode = bool(pol.comfort_now_index is not None and obs_arr[pol.comfort_now_index] > 0.5)
    soon = bool(pol.comfort_soon_index is not None and obs_arr[pol.comfort_soon_index] > 0.5)
    is_wkday = bool(pol._is_confirmed_weekday(obs_arr)) if hasattr(pol, "_is_confirmed_weekday") else True

    hr = _safe_float(pol._hour(obs_arr), (pol.start_hour + pol.step_count / 12.0) % 24.0)
    rem_open = (pol.start_hour - hr) % 24.0
    elapsed = (hr - pol.start_hour) % 24.0
    rem_close = (pol.end_hour - hr) % 24.0

    outside_ahu = np.array([
        pol._temperature(obs_arr, i, "outside_air_temperature_sensor", 290.0)
        for i in pol.outside_obs
    ], dtype=np.float64)
    oat_c = (float(np.mean(outside_ahu)) - 273.15) if outside_ahu.size else float(getattr(pol, "_cur_oat_c", 15.0))

    # 1. mask_p[0] (`rl_precond_delta_h`): active strictly in pre-dawn weekday window before CtrlY locks all groups
    y_started = getattr(pol, "_y_started", None)
    all_started = bool(y_started is not None and len(y_started) > 0 and np.all(y_started))
    precond_active = (
        (not mode)
        and (
            (is_wkday and (1.0 < rem_open <= 4.5) and (not all_started))
            or (soon and (rem_open > 0.25))
        )
    )

    # 2. mask_p[1] (`rl_tank_bias_k`): active strictly when heating plant is active or cold morning precharge
    pump_dp = float(getattr(pol, "_last_pump_dp", 0.0))
    last_reheat = float(np.sum(pol.history[-1]["reheat"])) if getattr(pol, "history", None) else 0.0
    recent_heat = (pol.step_count - getattr(pol, "last_heating_step", -999)) <= 6
    tank_active = (
        (mode and (pump_dp > 0.05 or last_reheat > 10.0 or recent_heat or oat_c < 8.0))
        or (soon and (not mode) and oat_c < 13.0)
    )
    mask_p = np.array([1.0 if precond_active else 0.0, 1.0 if tank_active else 0.0], dtype=np.float32)

    # 3. mask_a[k] (`rl_ahu_relax_k` / `ahu_net`): active strictly during settled occupied / EOD on non-violating groups
    mask_a = np.zeros(n_ahus, dtype=np.float32)
    empty_relaxed = bool(getattr(pol, "_cur_step_empty_relaxed", False))
    if mode and (not empty_relaxed) and (elapsed >= 1.0 or (0.0 < rem_close <= 0.75)):
        zt = pol._zone_temperatures(obs_arr)
        cb_lo, cb_hi = float(pol.comfort_band[0]), float(pol.comfort_band[1])
        for k in range(n_ahus):
            grp = pol.groups[k] if k < len(pol.groups) else np.empty(0, dtype=int)
            if grp.size and zt.size:
                tg = zt[grp]
                if not bool(np.any((tg < cb_lo) | (tg > cb_hi))):
                    mask_a[k] = 1.0

    return mask_p, mask_a


def extract_entity_macro_state(
    pol: NextGenApexV3CleanBasePolicy,
    obs_arr: np.ndarray,
    prev_oat_c: float | None,
    macro_steps: int = MACRO_STEPS,
) -> tuple[dict[str, Any], float]:
    """Extract building-agnostic entity-factored v3 state `(zone_x, ahu_x, plant_x, groups)`."""
    zt = pol._zone_temperatures(obs_arr)
    n_zones = max(int(pol.n_zones), 1)
    n_ahus = max(int(pol.num_ahus), 1)
    cb_lo, cb_hi = float(pol.comfort_band[0]), float(pol.comfort_band[1])

    outside_ahu = np.array([
        pol._temperature(obs_arr, i, "outside_air_temperature_sensor", 290.0)
        for i in pol.outside_obs
    ], dtype=np.float64)
    if outside_ahu.size == 0:
        outside_ahu = np.full(n_ahus, 290.0, dtype=np.float64)
    oat_k = float(np.mean(outside_ahu))
    oat_c = oat_k - 273.15
    hours_per_macro = max(float(macro_steps) / 12.0, 1.0 / 12.0)
    d_oat = 0.0 if prev_oat_c is None else (oat_c - prev_oat_c) / hours_per_macro

    mode = 1.0 if (pol.comfort_now_index is not None and obs_arr[pol.comfort_now_index] > 0.5) else 0.0
    soon = 1.0 if (pol.comfort_soon_index is not None and obs_arr[pol.comfort_soon_index] > 0.5) else 0.0
    is_wkday = bool(pol._is_confirmed_weekday(obs_arr)) if hasattr(pol, "_is_confirmed_weekday") else True

    # --- 1. Per-zone physical features (Z, 10) ---
    if zt.size:
        outside_z = outside_ahu[pol.zone_ahu] if outside_ahu.size >= n_ahus else np.full(zt.size, oat_k)
        slow_t = pol.slow_temperature if getattr(pol, "slow_temperature", None) is not None else zt
        ref_obs = getattr(pol, "reference_observer", pol)
        if getattr(ref_obs, "slow_temperature", None) is None:
            ref_obs.slow_temperature = slow_t.copy()
        try:
            free = ref_obs._free_drift(zt, outside_z, bool(mode > 0.5))
        except Exception:
            free = np.zeros_like(zt)
        resp = np.asarray(pol.theta[:, 5], dtype=np.float64)
        err = np.where(np.isfinite(pol.model_error), np.maximum(pol.model_error, 0.0), 0.05)
        area_log = np.log1p(np.clip(pol.zone_area, 0.0, 1e5)) / 5.0
        ol_corr = np.zeros_like(zt)
        if hasattr(pol, "_ol_cur_feat") and pol._ol_cur_feat is not None and hasattr(pol, "_online_predict"):
            try:
                ol_corr = pol._online_alpha() * pol._online_predict(pol._ol_cur_feat)
            except Exception:
                ol_corr = np.zeros_like(zt)
        out_flag = ((zt < cb_lo) | (zt > cb_hi)).astype(np.float64)

        zone_x = np.column_stack([
            (zt - cb_lo) / 5.0,
            (cb_hi - zt) / 5.0,
            (slow_t - zt) / 5.0,
            free / 2.0,
            (outside_z - zt) / 20.0,
            resp,
            err * 10.0,
            area_log,
            ol_corr * 2.0,
            out_flag,
        ]).astype(np.float32)
    else:
        zone_x = np.zeros((1, ZONE_FEAT_DIM), dtype=np.float32)
    zone_x = np.clip(np.nan_to_num(zone_x, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    # --- 2. Per-AHU physical + CtrlY convergence features (K, 9) ---
    ahu_x = np.zeros((n_ahus, AHU_RAW_DIM), dtype=np.float32)
    groups_clean: list[np.ndarray] = []
    n_heat_arr = getattr(pol, "_n_heat", None)
    y_started_arr = getattr(pol, "_y_started", None)
    y_min_h = max(1, int(pol.parameters.get("y_min_heat", 8))) if hasattr(pol, "parameters") else 8

    for k in range(n_ahus):
        grp = pol.groups[k] if k < len(pol.groups) else np.empty(0, dtype=int)
        groups_clean.append(np.asarray(grp, dtype=np.int64))
        ok_k = float(outside_ahu[k]) if k < outside_ahu.size else oat_k
        ok_c = ok_k - 273.15
        if grp.size and zt.size:
            tg = zt[grp]
            mean_tg = float(np.mean(tg))
            max_cool = float(np.max(np.maximum(tg - cb_hi, 0.0)))
            max_heat = float(np.max(np.maximum(cb_lo - tg, 0.0)))
        else:
            mean_tg = 295.0
            max_cool = 0.0
            max_heat = 0.0

        # CtrlY state: linearly separates Day-1 cold-start (-1.0) vs Learned CtrlY (+1.0)
        if n_heat_arr is not None and k < len(n_heat_arr):
            nh = int(n_heat_arr[k])
            ctrly_conv = 1.0 if nh >= y_min_h else (float(nh) / float(y_min_h) - 1.0)
        else:
            ctrly_conv = -1.0
        if hasattr(pol, "_ctrly_heat_rate") and k < len(getattr(pol, "_heat_w", [])):
            hrate_norm = (float(pol._ctrly_heat_rate(k, mean_tg, ok_k)) - 0.5) / 1.5
        else:
            hrate_norm = 0.0
        yst_flag = 1.0 if (y_started_arr is not None and k < len(y_started_arr) and bool(y_started_arr[k])) else 0.0

        ahu_x[k] = np.array([
            (ok_c - 15.0) / 20.0,
            d_oat / 3.0,
            (ok_k - mean_tg) / 20.0,
            max_cool / 5.0,
            max_heat / 5.0,
            math.log1p(float(grp.size)) / 4.0,
            ctrly_conv,
            hrate_norm,
            yst_flag,
        ], dtype=np.float32)
    ahu_x = np.clip(np.nan_to_num(ahu_x, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    # --- 3. Building-level plant/schedule/true-TOU/carbon/pump features (16,) ---
    tank_k, water_valid = pol._tank_observation(obs_arr)
    is_tank = getattr(pol, "_is_tank_boiler", None)
    tank_type_sign = 1.0 if is_tank is True else (-1.0 if is_tank is False else 0.0)

    hr = _safe_float(pol._hour(obs_arr), (pol.start_hour + pol.step_count / 12.0) % 24.0)
    hr_idx = int(math.floor(hr)) % 24
    sin_h = math.sin(2.0 * math.pi * hr / 24.0)
    cos_h = math.cos(2.0 * math.pi * hr / 24.0)
    occ_raw = _safe_float(obs_arr[pol.occupancy_index], 0.0) if pol.occupancy_index is not None else 0.0
    occ_norm = math.log1p(max(occ_raw, 0.0)) / 5.0
    rem_open = ((pol.start_hour - hr) % 24.0) / 12.0 - 1.0
    rem_close = ((pol.end_hour - hr) % 24.0) / 12.0 - 1.0
    # True simulator TOU price: weekends are flat 16c/kWh -> tou_norm = 0.0!
    tou_norm = ((_TOU_ELEC[hr_idx] - 16.0) / 4.0) if is_wkday else 0.0
    carb_norm = (_CARBON_HR[hr_idx] - 87.8) / 17.0
    wkday_sign = 1.0 if is_wkday else -1.0
    pump_dp_norm = _safe_float(getattr(pol, "_last_pump_dp", 0.0), 0.0) / 20.0

    plant_x = np.array([
        (tank_k - 325.0) / 15.0,
        1.0 if water_valid else 0.0,
        tank_type_sign,
        (oat_c - 15.0) / 20.0,
        d_oat / 3.0,
        sin_h,
        cos_h,
        mode,
        soon,
        occ_norm,
        rem_open,
        rem_close,
        tou_norm,
        carb_norm,
        wkday_sign,
        pump_dp_norm,
    ], dtype=np.float32)
    plant_x = np.clip(np.nan_to_num(plant_x, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    return {"zone_x": zone_x, "ahu_x": ahu_x, "plant_x": plant_x, "groups": groups_clean}, oat_c


class EntityFactoredNumpyActor:
    """Zero-PyTorch Pure-NumPy Entity-Factored Actor (`v3` default; backward-compatible with `v2`)."""

    def __init__(self, weights: dict[str, Any]):
        self.arch = str(weights.get("arch", "entity_factored_v3"))
        self.macro_steps = int(weights.get("macro_steps", MACRO_STEPS))
        self.z_w1 = np.asarray(weights["z_w1"], dtype=np.float32)
        self.z_b1 = np.asarray(weights["z_b1"], dtype=np.float32)
        self.z_w2 = np.asarray(weights["z_w2"], dtype=np.float32)
        self.z_b2 = np.asarray(weights["z_b2"], dtype=np.float32)

        self.a_w1 = np.asarray(weights["a_w1"], dtype=np.float32)
        self.a_b1 = np.asarray(weights["a_b1"], dtype=np.float32)
        self.a_w2 = np.asarray(weights["a_w2"], dtype=np.float32)
        self.a_b2 = np.asarray(weights["a_b2"], dtype=np.float32)

        self.p_w1 = np.asarray(weights["p_w1"], dtype=np.float32)
        self.p_b1 = np.asarray(weights["p_b1"], dtype=np.float32)
        self.p_w2 = np.asarray(weights["p_w2"], dtype=np.float32)
        self.p_b2 = np.asarray(weights["p_b2"], dtype=np.float32)
        self.p_w3 = np.asarray(weights["p_w3"], dtype=np.float32)
        self.p_b3 = np.asarray(weights["p_b3"], dtype=np.float32)

    def act(self, state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return `(plant_action_2d, ahu_actions_K)` in `[-1, 1]`."""
        zone_x = np.asarray(state["zone_x"], dtype=np.float32)
        ahu_x = np.asarray(state["ahu_x"], dtype=np.float32)
        plant_x = np.asarray(state["plant_x"], dtype=np.float32)
        groups = state["groups"]

        hz = np.tanh(zone_x @ self.z_w1 + self.z_b1)
        hz = np.tanh(hz @ self.z_w2 + self.z_b2)
        z_glob = np.concatenate([hz.mean(axis=0), hz.max(axis=0)], axis=0)

        n_ahus = ahu_x.shape[0]
        emb_z = hz.shape[1]
        z_ahu = np.zeros((n_ahus, 2 * emb_z), dtype=np.float32)
        for k, grp in enumerate(groups[:n_ahus]):
            if len(grp) > 0:
                sub = hz[grp]
                z_ahu[k, :emb_z] = sub.mean(axis=0)
                z_ahu[k, emb_z:] = sub.max(axis=0)

        # Support both v3 (9 raw AHU dims) and legacy v2 (6 raw AHU dims)
        need_a_raw = self.a_w1.shape[0] - 2 * emb_z
        ahu_raw_use = ahu_x[:, :need_a_raw] if ahu_x.shape[1] >= need_a_raw else np.pad(ahu_x, ((0, 0), (0, need_a_raw - ahu_x.shape[1])))
        a_in = np.concatenate([ahu_raw_use, z_ahu], axis=1)
        ha = np.tanh(a_in @ self.a_w1 + self.a_b1)
        ahu_act = np.tanh(ha @ self.a_w2 + self.a_b2).reshape(-1)
        a_glob = np.concatenate([ha.mean(axis=0), ha.max(axis=0)], axis=0)

        need_p_raw = self.p_w1.shape[0] - z_glob.shape[0] - a_glob.shape[0]
        plant_raw_use = plant_x[:need_p_raw] if plant_x.shape[0] >= need_p_raw else np.pad(plant_x, (0, need_p_raw - plant_x.shape[0]))
        p_in = np.concatenate([plant_raw_use, z_glob, a_glob], axis=0)
        hp = np.tanh(p_in @ self.p_w1 + self.p_b1)
        hp = np.tanh(hp @ self.p_w2 + self.p_b2)
        plant_act = np.tanh(hp @ self.p_w3 + self.p_b3).reshape(-1)
        return plant_act, ahu_act


def make_zero_init_entity_weights(macro_steps: int = MACRO_STEPS, seed: int = 42) -> dict[str, Any]:
    """Create a valid Zero-Init Entity-Factored v3 weights dict (output == 0 identically)."""
    rng = np.random.default_rng(seed)

    def _ortho(in_d: int, out_d: int, gain: float = math.sqrt(2.0)):
        m = rng.standard_normal((in_d, out_d)).astype(np.float32)
        q, r = np.linalg.qr(m if in_d >= out_d else m.T)
        d = np.sign(np.diag(r))
        q = q * d[None, :]
        w = q if in_d >= out_d else q.T
        return (w * gain).astype(np.float32)

    def _r(arr: np.ndarray):
        return np.round(arr.astype(np.float64), 5).tolist()

    return {
        "arch": "entity_factored_v3",
        "macro_steps": int(macro_steps),
        "z_w1": _r(_ortho(ZONE_FEAT_DIM, ZONE_EMB_DIM)),
        "z_b1": np.zeros(ZONE_EMB_DIM, dtype=np.float64).tolist(),
        "z_w2": _r(_ortho(ZONE_EMB_DIM, ZONE_EMB_DIM)),
        "z_b2": np.zeros(ZONE_EMB_DIM, dtype=np.float64).tolist(),
        "a_w1": _r(_ortho(AHU_IN_DIM, AHU_EMB_DIM)),
        "a_b1": np.zeros(AHU_EMB_DIM, dtype=np.float64).tolist(),
        "a_w2": np.zeros((AHU_EMB_DIM, 1), dtype=np.float64).tolist(),
        "a_b2": np.zeros(1, dtype=np.float64).tolist(),
        "p_w1": _r(_ortho(PLANT_IN_DIM, PLANT_HID1_DIM)),
        "p_b1": np.zeros(PLANT_HID1_DIM, dtype=np.float64).tolist(),
        "p_w2": _r(_ortho(PLANT_HID1_DIM, PLANT_HID2_DIM)),
        "p_b2": np.zeros(PLANT_HID2_DIM, dtype=np.float64).tolist(),
        "p_w3": np.zeros((PLANT_HID2_DIM, PLANT_ACT_DIM), dtype=np.float64).tolist(),
        "p_b3": np.zeros(PLANT_ACT_DIM, dtype=np.float64).tolist(),
    }


class PureNumpyActor:
    """Legacy flat Pure-NumPy MLP actor (24 -> 64 -> 64 -> 3) retained for backward compatibility."""

    def __init__(self, weights: dict):
        self.w1 = np.asarray(weights["w1"], dtype=np.float32)
        self.b1 = np.asarray(weights["b1"], dtype=np.float32)
        self.w2 = np.asarray(weights["w2"], dtype=np.float32)
        self.b2 = np.asarray(weights["b2"], dtype=np.float32)
        self.w3 = np.asarray(weights["w3"], dtype=np.float32)
        self.b3 = np.asarray(weights["b3"], dtype=np.float32)

    def act(self, state: np.ndarray) -> np.ndarray:
        h = np.tanh(state @ self.w1 + self.b1)
        h = np.tanh(h @ self.w2 + self.b2)
        return np.tanh(h @ self.w3 + self.b3)


class HierarchicalRLInferencePolicy(NextGenApexV3CleanBasePolicy):
    """Deployable Pure-NumPy Entity-Factored Hierarchical RL Policy on Apex v3 Base (0 PyTorch)."""

    name = "apex_v3_hierarchical_ppo"
    WEIGHTS_DICT: dict | None = None
    DEFAULT_MACRO_STEPS: int = MACRO_STEPS

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        parameters=None,
        weights: dict | None = None,
        macro_steps: int | None = None,
    ):
        w = weights if weights is not None else self.WEIGHTS_DICT
        self._actor = EntityFactoredNumpyActor(w) if w is not None else None
        if macro_steps is not None:
            self._macro_steps = max(1, int(macro_steps))
        elif self._actor is not None:
            self._macro_steps = max(1, int(self._actor.macro_steps))
        else:
            self._macro_steps = max(1, int(self.DEFAULT_MACRO_STEPS))
        super().__init__(building_meta_data, action_spec, parameters=parameters)

    def reset(self):
        super().reset()
        self._macro_step_idx = 0
        self._prev_oat_c = None

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        if self._actor is not None and (self._macro_step_idx % self._macro_steps == 0):
            st, self._prev_oat_c = extract_entity_macro_state(
                self, flat_obs, self._prev_oat_c, macro_steps=self._macro_steps
            )
            mp, ma = compute_active_masks(self, flat_obs)
            p_act, a_act = self._actor.act(st)
            self.set_rl_macro_action(p_act * mp, a_act * ma)
        self._macro_step_idx += 1
        return super().get_action(flat_obs)


# ==============================================================================
# PHASE-FACTORED SEMI-MDP OPTIONS (`smdp_options_v4` & `smdp_options_v5` — 0 PyTorch Pure-NumPy)
# ==============================================================================
O1_DIM = 10               # v4: O1_PRECOND dimensionless physical + CtrlY context
O2_DIM = 12               # v4: O2_OCCUPIED (Morning & Peak) plant/margin + Markov _relax context
O3_DIM = 10               # v4: O3_EOD_COAST free-drift + tank surplus + margin context
O1_V5_DIM = 16            # v5: + log_n_zones, log_c_tot, prev_day_occ_peak, noise_mad, prev_arr_deficit, free_drift
O2_V5_DIM = 18            # v5: + occ_ratio, v6_released_frac, noise_mad, morn_peak_sign, free_drift, zone_center_pos
O3_V5_DIM = 14            # v5: + occ_ratio, v6_released_frac, noise_mad, drift_to_close_slack
SMDP_HID_DIM = 12         # Compact low-rank nonlinear residual bottleneck
RELAX_PRIOR_LOGIT = -0.35 # v5: zero_anchor=0.0 at mu_res=0 while reaching ~0.34 at mu_res=+0.8 (responsive gradient)
GUARD_PRIOR_LOGIT = -1.8  # v5: noise-adaptive comfort guard prior (zero_anchor = 0.0 at mu_res=0)


def _ortho_np(rng: np.random.Generator, in_d: int, out_d: int, gain: float = 1.0) -> np.ndarray:
    m = rng.standard_normal((in_d, out_d)).astype(np.float32)
    q, r = np.linalg.qr(m if in_d >= out_d else m.T)
    d = np.sign(np.diag(r))
    d = np.where(d == 0.0, 1.0, d)
    q = q * d[None, :]
    w = q if in_d >= out_d else q.T
    return (w * gain).astype(np.float32)


def make_zero_init_smdp_weights(seed: int = 42, arch: str = "smdp_options_v4") -> dict[str, Any]:
    """Create a Zero-Init `smdp_options_v4` or `smdp_options_v5` pure-NumPy dict (bit-for-bit Base identity)."""
    rng = np.random.default_rng(seed)

    def _r(arr: np.ndarray):
        return np.round(arr.astype(np.float64), 6).tolist()

    def _head(in_d: int, out_d: int) -> dict[str, Any]:
        return {
            "w_lin": np.zeros((in_d, out_d), dtype=np.float64).tolist(),
            "b_out": np.zeros(out_d, dtype=np.float64).tolist(),
            "w1": _r(_ortho_np(rng, in_d, SMDP_HID_DIM, gain=1.0)),
            "b1": np.zeros(SMDP_HID_DIM, dtype=np.float64).tolist(),
            "w2": np.zeros((SMDP_HID_DIM, out_d), dtype=np.float64).tolist(),
        }

    if arch == "smdp_options_v5":
        return {
            "arch": "smdp_options_v5",
            "zero_init_identity": True,
            "zero_anchor_relax": True,
            "macro_steps": MACRO_STEPS,
            "relax_prior": float(RELAX_PRIOR_LOGIT),
            "guard_prior": float(GUARD_PRIOR_LOGIT),
            "o1_day1": _head(O1_V5_DIM, 1),
            "o1_lrn": _head(O1_V5_DIM, 1),
            "o2_morn": _head(O2_V5_DIM, 3),
            "o2_peak": _head(O2_V5_DIM, 3),
            "o3": _head(O3_V5_DIM, 3),
        }

    return {
        "arch": "smdp_options_v4",
        "zero_init_identity": True,
        "zero_anchor_relax": True,
        "macro_steps": MACRO_STEPS,
        "relax_prior": -3.0,
        "o1": _head(O1_DIM, 1),
        "o2": _head(O2_DIM, 2),
        "o3": _head(O3_DIM, 2),
    }


def _decode_dow(pol, obs_arr: np.ndarray) -> int:
    """Decode day-of-week `0=Mon .. 6=Sun` (`-1` if unavailable) from `dow_sin_000`/`dow_cos_000`."""
    fmap = getattr(pol, "field_index", {})
    ds_idx = fmap.get("dow_sin_000")
    dc_idx = fmap.get("dow_cos_000")
    if ds_idx is None or dc_idx is None or ds_idx >= obs_arr.size or dc_idx >= obs_arr.size:
        return -1
    sv, cv = float(obs_arr[ds_idx]), float(obs_arr[dc_idx])
    if not (math.isfinite(sv) and math.isfinite(cv)) or (abs(sv) + abs(cv) < 1e-6):
        return -1
    rad = math.atan2(sv, cv) % (2.0 * math.pi)
    return int(round(rad * 7.0 / (2.0 * math.pi))) % 7


def _compute_ahu_calm_shield(pol, obs_arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Return `(headroom_mask_ahu_K, calm_zone_frac)` grading per-AHU relaxation by occupied comfort headroom."""
    n_ahus = max(int(pol.num_ahus), 1)
    mask_a = np.zeros(n_ahus, dtype=np.float32)
    zt = pol._zone_temperatures(obs_arr)
    if zt.size == 0:
        return mask_a, 0.0
    cb_lo, cb_hi = float(pol.comfort_band[0]), float(pol.comfort_band[1])
    err_arr = np.where(np.isfinite(pol.model_error), np.maximum(pol.model_error, 0.0), 1.0)
    rel_z = getattr(pol, "_occ_active_released", None)
    has_rel = rel_z is not None and len(rel_z) == zt.size and bool(np.any(rel_z))
    occ_mask = ~rel_z if has_rel else np.ones(zt.size, dtype=bool)
    calm_z = occ_mask & (zt >= cb_lo + 0.015) & (zt <= cb_hi - 0.015) & (err_arr <= 0.06)
    n_occ = max(int(np.sum(occ_mask)), 1)
    calm_frac = float(np.sum(calm_z)) / float(n_occ)
    if not np.any(calm_z):
        return mask_a, calm_frac
    for k in range(n_ahus):
        grp = pol.groups[k] if k < len(pol.groups) else np.empty(0, dtype=int)
        if grp.size:
            occ_grp = grp[occ_mask[grp]]
            if occ_grp.size:
                tg = zt[occ_grp]
                if (not bool(np.any((tg < cb_lo) | (tg > cb_hi)))) and bool(np.any(calm_z[grp])):
                    min_margin = float(min(np.min(tg - cb_lo), np.min(cb_hi - tg)))
                    mask_a[k] = float(np.clip((min_margin - 0.015) / 0.12, 0.25, 1.0))
    return mask_a, calm_frac


def compute_smdp_option_mask(pol, obs_arr: np.ndarray, opt_type: str, include_guard: bool = False) -> np.ndarray:
    """Compute binary physical active mask for Option `o1*`, `o2`, or `o3`."""
    outside_ahu = np.array([
        pol._temperature(obs_arr, i, "outside_air_temperature_sensor", 290.0)
        for i in pol.outside_obs
    ], dtype=np.float64)
    oat_c = (float(np.mean(outside_ahu)) - 273.15) if outside_ahu.size else _safe_float(getattr(pol, "_cur_oat_c", 15.0), 15.0)

    if opt_type == "o1_day1":
        # Day-1 cold-start is handled strictly by Base Crown v5/v6 H1b (avoids non-monotonic CtrlY ramp cliff)
        return np.array([0.0], dtype=np.float32)

    if opt_type in ("o1", "o1_lrn"):
        y_started = getattr(pol, "_y_started", None)
        all_started = bool(y_started is not None and len(y_started) > 0 and np.all(y_started))
        is_wkday = bool(pol._is_confirmed_weekday(obs_arr)) if hasattr(pol, "_is_confirmed_weekday") else True
        if opt_type == "o1_lrn":
            if _decode_dow(pol, obs_arr) == 0:
                return np.array([0.0], dtype=np.float32)
            zt_m = pol._zone_temperatures(obs_arr)
            warm_gap_max = float(np.max(np.maximum(zt_m - float(pol.comfort_band[1]), 0.0))) if zt_m.size else 0.0
            if oat_c >= 22.0 or (oat_c >= 12.0 and warm_gap_max > 0.1):
                return np.array([0.0], dtype=np.float32)
        return np.array([1.0 if (is_wkday and not all_started) else 0.0], dtype=np.float32)

    pump_dp = _safe_float(getattr(pol, "_last_pump_dp", 0.0), 0.0)
    last_reheat = float(np.sum(pol.history[-1]["reheat"])) if getattr(pol, "history", None) else 0.0
    recent_heat = (pol.step_count - getattr(pol, "last_heating_step", -999)) <= 6
    mask_a, calm_frac = _compute_ahu_calm_shield(pol, obs_arr)
    relax_ok = 1.0 if float(np.max(mask_a)) > 0.1 else 0.0
    rel_z = getattr(pol, "_occ_active_released", None)
    all_rel = rel_z is not None and len(rel_z) == int(pol.n_zones) and bool(np.all(rel_z))
    guard_ok = 0.0 if (getattr(pol, "_cur_step_empty_relaxed", False) or all_rel) else 1.0

    if include_guard and opt_type in ("o2", "o2_morn", "o2_peak", "o3"):
        zt_m = pol._zone_temperatures(obs_arr)
        has_rel_m = rel_z is not None and len(rel_z) == zt_m.size and bool(np.any(rel_z))
        zt_occ_m = zt_m[~rel_z] if (has_rel_m and bool(np.any(~rel_z))) else zt_m
        min_occ_margin = (
            float(min(np.min(zt_occ_m - float(pol.comfort_band[0])), np.min(float(pol.comfort_band[1]) - zt_occ_m)))
            if zt_occ_m.size
            else 0.0
        )
    else:
        min_occ_margin = 0.0

    if opt_type in ("o2", "o2_morn", "o2_peak"):
        # In smdp_options_v5 (include_guard=True), lock O2 tank_bias (= 0.0) and only allow O2 relax
        # when occupied zones have genuine comfort headroom (>= 0.24 K) so near-wall buildings stay untouched.
        tank_ok = 0.0 if include_guard else (1.0 if (pump_dp > 0.05 or last_reheat > 10.0 or recent_heat or oat_c < 8.0) else 0.0)
        if include_guard:
            o2_relax_ok = 1.0 if (relax_ok > 0.5 and calm_frac >= 0.55 and min_occ_margin >= 0.24) else 0.0
            return np.array([tank_ok, o2_relax_ok, guard_ok], dtype=np.float32)
        return np.array([tank_ok, relax_ok], dtype=np.float32)

    tank_k, water_valid = pol._tank_observation(obs_arr)
    is_tank = getattr(pol, "_is_tank_boiler", None)
    eod_tank_ok = 0.0 if include_guard else (
        1.0 if ((is_tank is not False) and ((is_tank is True and water_valid and tank_k > 314.0) or pump_dp > 0.05 or recent_heat)) else 0.0
    )
    if include_guard:
        # Focus O3 purely on gentle EOD coast when comfort margin >= 0.18 K (never poke near-wall phoenix_6).
        o3_relax_ok = 1.0 if (relax_ok > 0.5 and calm_frac >= 0.35 and min_occ_margin >= 0.18) else 0.0
        return np.array([0.0, o3_relax_ok, 0.0], dtype=np.float32)
    return np.array([eod_tank_ok, relax_ok], dtype=np.float32)


def _compute_free_drift_arr(
    pol,
    zt: np.ndarray,
    slow_t: np.ndarray,
    outside_ahu: np.ndarray,
    oat_k: float,
) -> np.ndarray:
    """Estimate per-zone free thermal drift rate cleanly without mutating uninitialized slow_temperature."""
    n_ahus = max(int(getattr(pol, "num_ahus", 1)), 1)
    outside_z = outside_ahu[pol.zone_ahu] if outside_ahu.size >= n_ahus else np.full(zt.size, oat_k)
    ref_obs = getattr(pol, "reference_observer", pol)
    if getattr(ref_obs, "slow_temperature", None) is None:
        ref_obs.slow_temperature = slow_t.copy()
    try:
        return np.asarray(ref_obs._free_drift(zt, outside_z, True), dtype=np.float64)
    except Exception:
        return np.zeros_like(zt, dtype=np.float64)


def extract_smdp_option_context(
    pol,
    obs_arr: np.ndarray,
    opt_type: str,
    prev_oat_c: float | None,
    dt_hours: float = 1.0,
    arch: str = "smdp_options_v4",
    prev_day_occ_peak: float = 0.0,
    cur_occ_peak: float = 0.0,
    prev_arr_deficit: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Extract dimensionless, Markov-sufficient physical + POMDP context for SMDP Options (`v4` or `v5`)."""
    zt = pol._zone_temperatures(obs_arr)
    if zt.size == 0:
        zt = np.full(max(int(pol.n_zones), 1), 294.0, dtype=np.float64)
    cb_lo, cb_hi = float(pol.comfort_band[0]), float(pol.comfort_band[1])
    n_ahus = max(int(pol.num_ahus), 1)
    n_zones = max(int(pol.n_zones), 1)
    is_v5 = str(arch) == "smdp_options_v5"

    outside_ahu = np.array([
        pol._temperature(obs_arr, i, "outside_air_temperature_sensor", 290.0)
        for i in pol.outside_obs
    ], dtype=np.float64)
    if outside_ahu.size == 0:
        outside_ahu = np.full(n_ahus, 290.0, dtype=np.float64)
    oat_k = _safe_float(float(np.mean(outside_ahu)), 290.0)
    oat_c = oat_k - 273.15
    d_oat = 0.0 if prev_oat_c is None else (oat_c - prev_oat_c) / max(float(dt_hours), 1.0 / 12.0)

    slow_t = pol.slow_temperature if getattr(pol, "slow_temperature", None) is not None else zt
    tank_k, water_valid = pol._tank_observation(obs_arr)
    tank_k = _safe_float(float(tank_k), 325.0)
    is_tank = getattr(pol, "_is_tank_boiler", None)
    tank_sign = 1.0 if is_tank is True else (-1.0 if is_tank is False else 0.0)

    hr = _safe_float(pol._hour(obs_arr), (pol.start_hour + pol.step_count / 12.0) % 24.0)
    hr_idx = int(math.floor(hr)) % 24
    is_wkday = bool(pol._is_confirmed_weekday(obs_arr)) if hasattr(pol, "_is_confirmed_weekday") else True
    tou_norm = ((_TOU_ELEC[hr_idx] - 16.0) / 4.0) if is_wkday else 0.0
    carb_norm = (_CARBON_HR[hr_idx] - 87.8) / 17.0

    # Shared POMDP belief & thermal noise features inspired by Crown v6 / nmindui
    noise_mad_norm = _safe_float(getattr(pol, "_cur_noise_mad", 0.05), 0.05) * 10.0
    occ_raw = _safe_float(obs_arr[pol.occupancy_index], 0.0) if pol.occupancy_index is not None else 0.0
    peak_ref = max(float(cur_occ_peak), float(getattr(pol, "_occ_peak", 0.0)), float(prev_day_occ_peak), 1.0)
    occ_ratio = float(np.clip(max(occ_raw, 0.0) / peak_ref, 0.0, 1.5))
    rel_z = getattr(pol, "_occ_active_released", None)
    has_rel = rel_z is not None and len(rel_z) == zt.size
    v6_released_frac = float(np.mean(rel_z)) if has_rel else 0.0
    zt_occ = zt[~rel_z] if (has_rel and bool(np.any(~rel_z))) else zt
    free_arr = _compute_free_drift_arr(pol, zt, slow_t, outside_ahu, oat_k) if (is_v5 or opt_type == "o3") else None
    free_mean_norm = (float(np.mean(free_arr)) / 0.5) if free_arr is not None else 0.0
    prev_arr_deficit_norm = float(np.clip(prev_arr_deficit, 0.0, 4.0)) / 2.0

    if opt_type in ("o1", "o1_day1", "o1_lrn"):
        gap_cold = np.maximum(cb_lo - zt, 0.0)
        gap_warm = np.maximum(zt - cb_hi, 0.0)
        gap_mean = float(np.mean(gap_cold)) / 5.0
        gap_max = float(np.max(gap_cold)) / 8.0
        warm_mean = float(np.mean(gap_warm)) / 4.0
        mass_lag = float(np.mean(slow_t - zt)) / 3.0

        dow = _decode_dow(pol, obs_arr)
        post_wknd_sign = 1.0 if dow == 0 else -1.0

        n_heat_arr = getattr(pol, "_n_heat", None)
        y_min_h = max(1, int(pol.parameters.get("y_min_heat", 8))) if hasattr(pol, "parameters") else 8
        max_nh = int(np.max(n_heat_arr)) if (n_heat_arr is not None and len(n_heat_arr) > 0) else 0
        ctrly_prog = 2.0 * min(float(max_nh) / float(y_min_h), 1.0) - 1.0

        margin = float(pol.parameters.get("comfort_margin", 0.08)) if hasattr(pol, "parameters") else 0.08
        target_sc = cb_lo + margin
        fb_max = 0.0
        lrn_max = 0.0
        tg_means: list[float] = []
        for k, grp in enumerate(pol.groups):
            tg = float(np.mean(zt[grp])) if grp.size else float(np.mean(zt))
            tg_means.append(tg)
            ok_k = float(outside_ahu[k]) if k < outside_ahu.size else oat_k
            if hasattr(pol, "_ctrly_coldstart_lead_hours"):
                try:
                    fb_max = max(fb_max, float(pol._ctrly_coldstart_lead_hours(tg, ok_k, target_sc)))
                except Exception:
                    pass
            rdy = bool(n_heat_arr is not None and k < len(n_heat_arr) and int(n_heat_arr[k]) >= y_min_h)
            if rdy and hasattr(pol, "_ctrly_lead_steps"):
                try:
                    lrn_max = max(lrn_max, float(pol._ctrly_lead_steps(k, tg, ok_k, target_sc, 43)) / 12.0)
                except Exception:
                    pass
        lead_req_norm = max(fb_max, lrn_max) / 3.5
        ahu_tg_spread = (max(tg_means) - min(tg_means)) / 4.0 if len(tg_means) >= 2 else 0.0
        feat7 = tank_sign if opt_type == "o1_lrn" else post_wknd_sign
        feat9 = ahu_tg_spread if opt_type == "o1_lrn" else (post_wknd_sign * gap_mean)
        base10 = [
            (oat_c - 5.0) / 15.0,
            d_oat / 3.0,
            gap_mean,
            gap_max,
            warm_mean,
            mass_lag,
            lead_req_norm,
            feat7,
            ctrly_prog,
            feat9,
        ]
        if is_v5:
            z_area = np.asarray(getattr(pol, "zone_area", np.full(n_zones, 50.0)), dtype=np.float64)
            c_tot_mj = float(np.sum(3800.0 * z_area + 21000.0 * np.sqrt(np.maximum(z_area, 1.0)))) / 1e6
            base10.extend([
                math.log1p(float(n_zones)) / 4.5,
                (math.log1p(max(c_tot_mj, 0.0)) - 2.0) / 2.0,
                math.log1p(max(float(prev_day_occ_peak), 0.0)) / 5.0,
                noise_mad_norm,
                prev_arr_deficit_norm,
                free_mean_norm,
            ])
        raw = np.array(base10, dtype=np.float32)
    elif opt_type in ("o2", "o2_morn", "o2_peak"):
        pump_dp = _safe_float(getattr(pol, "_last_pump_dp", 0.0), 0.0)
        err_arr = np.where(np.isfinite(pol.model_error), np.maximum(pol.model_error, 0.0), 0.05)
        _, calm_frac = _compute_ahu_calm_shield(pol, obs_arr)
        relax_arr = getattr(pol, "_relax", None)
        relax_mean = float(np.mean(relax_arr)) / 0.04 if (relax_arr is not None and len(relax_arr) > 0) else 0.0
        zt_occ_std_norm = float(np.std(zt_occ)) / 1.5 if zt_occ.size >= 2 else 0.0
        hist = getattr(pol, "history", None)
        last_h = hist[-1] if hist else None
        last_reheat_kw = float(np.sum(last_h["reheat"])) * 0.001 if (last_h and "reheat" in last_h) else 0.0
        if last_h and "supply" in last_h:
            recirc_max = float(getattr(pol, "MAX_RECIRCULATION", 0.7))
            out_ref = last_h["outside"] if ("outside" in last_h and np.shape(last_h["outside"]) == zt.shape) else oat_k
            cool_ref = last_h["mixed"] if "mixed" in last_h else (recirc_max * zt + (1.0 - recirc_max) * out_ref)
            if np.shape(last_h["supply"]) == np.shape(cool_ref):
                cool_active = bool(np.any(last_h["supply"] < cool_ref - 0.1))
            else:
                cool_active = bool(float(np.mean(last_h["supply"])) < float(np.mean(cool_ref)) - 0.1)
        else:
            cool_active = False
        reheat_conflict_norm = min(last_reheat_kw / 25.0, 2.0) if cool_active else (last_reheat_kw / 50.0)
        slot11 = zt_occ_std_norm if is_v5 else relax_mean
        base12 = [
            (oat_c - 15.0) / 15.0,
            d_oat / 3.0,
            tou_norm,
            carb_norm,
            tank_sign,
            (tank_k - 328.0) / 15.0,
            pump_dp / 20.0,
            float(np.min(zt_occ - cb_lo)) / 1.5,
            float(np.min(cb_hi - zt_occ)) / 1.5,
            calm_frac,
            float(np.mean(err_arr)) * 10.0,
            slot11,
        ]
        if is_v5:
            half_w = max(0.5 * (cb_hi - cb_lo), 0.5)
            zone_center_pos = (float(np.mean(zt_occ)) - 0.5 * (cb_lo + cb_hi)) / half_w
            base12.extend([occ_ratio, v6_released_frac, noise_mad_norm, reheat_conflict_norm, free_mean_norm, zone_center_pos])
        raw = np.array(base12, dtype=np.float32)
    else:
        free = free_arr if free_arr is not None else np.zeros_like(zt, dtype=np.float64)
        _, calm_frac = _compute_ahu_calm_shield(pol, obs_arr)
        tank_surplus = ((tank_k - 315.0) / 25.0) if (is_tank is True and water_valid) else 0.0
        base10 = [
            (oat_c - 15.0) / 15.0,
            float(np.mean(free)) / 0.5,
            float(np.min(free)) / 0.5,
            float(np.max(free)) / 0.5,
            float(np.min(zt_occ - cb_lo)) / 1.0,
            float(np.min(cb_hi - zt_occ)) / 1.0,
            calm_frac,
            tank_surplus,
            tou_norm,
            math.log1p(max(occ_raw, 0.0)) / 5.0,
        ]
        if is_v5:
            free_occ = free[~rel_z] if (has_rel and bool(np.any(~rel_z))) else free
            proj_eod = zt_occ + 9.0 * free_occ
            drift_to_close_slack = float(np.min(np.minimum(proj_eod - cb_lo, cb_hi - proj_eod)))
            base10.extend([occ_ratio, v6_released_frac, noise_mad_norm, drift_to_close_slack])
        raw = np.array(base10, dtype=np.float32)

    x_clean = np.clip(np.nan_to_num(raw, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0).astype(np.float32)
    return x_clean, oat_c


class SMDPOptionNumpyActor:
    """Pure-NumPy 3/4-Option Semi-MDP Actor (`smdp_options_v4` & `smdp_options_v5`, 0 PyTorch)."""

    def __init__(self, weights: dict[str, Any]):
        self.arch = str(weights.get("arch", "smdp_options_v4"))
        self.is_v5 = self.arch == "smdp_options_v5"
        self.zero_init_identity = bool(weights.get("zero_init_identity", False))
        self.zero_anchor_relax = bool(weights.get("zero_anchor_relax", False))
        self.relax_prior = float(weights.get("relax_prior", RELAX_PRIOR_LOGIT))
        self.guard_prior = float(weights.get("guard_prior", GUARD_PRIOR_LOGIT))
        def _to_np_head(hw: dict[str, Any]) -> dict[str, np.ndarray]:
            return {
                fn: np.asarray(hw[fn], dtype=np.float32)
                for fn in ("w_lin", "b_out", "w1", "b1", "w2")
            }

        self.heads: dict[str, dict[str, np.ndarray]] = {}
        if self.is_v5:
            for k in ("o1_day1", "o1_lrn", "o3"):
                self.heads[k] = _to_np_head(weights[k])
            if ("o2_morn" in weights) and ("o2_peak" in weights):
                self.heads["o2_morn"] = _to_np_head(weights["o2_morn"])
                self.heads["o2_peak"] = _to_np_head(weights["o2_peak"])
            else:
                # Backward-compat alias for older 4-head smdp_options_v5 checkpoints with shared "o2"
                o2_dict = _to_np_head(weights["o2"])
                self.heads["o2"] = o2_dict
                self.heads["o2_morn"] = o2_dict
                self.heads["o2_peak"] = o2_dict
        else:
            for k in ("o1", "o2", "o3"):
                self.heads[k] = _to_np_head(weights[k])

    def latent_mean(self, opt_type: str, x: np.ndarray) -> np.ndarray:
        h = self.heads[opt_type]
        in_d = int(h["w_lin"].shape[0])
        xv = np.asarray(x, dtype=np.float32).reshape(-1)[:in_d]
        raw = xv @ h["w_lin"] + h["b_out"] + np.tanh(xv @ h["w1"] + h["b1"]) @ h["w2"]
        mu_res = 3.5 * np.tanh(raw / 3.5)
        if opt_type in ("o1", "o1_day1", "o1_lrn"):
            return mu_res.astype(np.float32)
        if mu_res.size >= 3:
            return np.array([
                mu_res[0],
                self.relax_prior + mu_res[1],
                self.guard_prior + mu_res[2],
            ], dtype=np.float32)
        return np.array([mu_res[0], self.relax_prior + mu_res[1]], dtype=np.float32)

    @staticmethod
    def _zero_anchored_sigmoid(logit: float, prior: float, zero_anchor: bool) -> float:
        sig = 1.0 / (1.0 + math.exp(-float(np.clip(logit, -15.0, 15.0))))
        if not zero_anchor:
            return sig
        s0 = 1.0 / (1.0 + math.exp(-float(np.clip(prior, -15.0, 15.0))))
        return max(0.0, (sig - s0) / max(1.0 - s0, 1e-8))

    @classmethod
    def squash_latent_with_prior(
        cls,
        opt_type: str,
        u: np.ndarray,
        relax_prior: float = RELAX_PRIOR_LOGIT,
        zero_anchor_relax: bool = False,
        guard_prior: float = GUARD_PRIOR_LOGIT,
    ) -> np.ndarray:
        uv = np.asarray(u, dtype=np.float32).reshape(-1)
        if opt_type in ("o1", "o1_day1", "o1_lrn"):
            return np.array([math.tanh(float(np.clip(uv[0], -8.0, 8.0)))], dtype=np.float32)
        a0 = math.tanh(float(np.clip(uv[0], -8.0, 8.0)))
        a1 = cls._zero_anchored_sigmoid(float(uv[1]), relax_prior, zero_anchor_relax)
        if uv.size >= 3:
            a2 = cls._zero_anchored_sigmoid(float(uv[2]), guard_prior, True)
            return np.array([a0, a1, a2], dtype=np.float32)
        return np.array([a0, a1], dtype=np.float32)

    def squash_latent(self, opt_type: str, u: np.ndarray) -> np.ndarray:
        return self.squash_latent_with_prior(
            opt_type,
            u,
            relax_prior=self.relax_prior,
            zero_anchor_relax=self.zero_anchor_relax,
            guard_prior=self.guard_prior,
        )

    def sample_or_act(
        self,
        opt_type: str,
        x: np.ndarray,
        deterministic: bool = True,
        std_vec: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(action_squashed, latent_u, latent_mu)`."""
        mu = self.latent_mean(opt_type, x)
        if deterministic and self.zero_init_identity:
            zeros = np.zeros_like(mu, dtype=np.float32)
            return zeros, mu, mu
        if deterministic or std_vec is None or rng is None:
            u = mu.copy()
        else:
            eps = rng.normal(0.0, 1.0, size=mu.shape).astype(np.float32)
            u = (mu + np.asarray(std_vec, dtype=np.float32) * eps).astype(np.float32)
        act = self.squash_latent(opt_type, u)
        return act, u, mu


class SMDPOptionRuntime:
    """Canonical 4-Regime Daily Semi-MDP Scheduler shared identically across Training, Val & Inference."""

    def __init__(
        self,
        actor: SMDPOptionNumpyActor | None,
        base_key: str = "crown_v4",
        deterministic: bool = True,
        std_map: dict[str, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
        record_events: bool = False,
        online_adapt: bool | None = None,
    ):
        self.actor = actor
        self.base_key = str(base_key)
        self.deterministic = bool(deterministic)
        self.std_map = std_map or {}
        self.rng = rng
        self.record_events = bool(record_events)
        self.online_adapt = bool(deterministic) if online_adapt is None else bool(online_adapt)
        self.reset()

    def reset(self):
        self.logical_opt = "PASSIVE"
        self.cur_pa = np.zeros(2, dtype=np.float32)
        self.cur_rel = 0.0
        self.cur_guard = 0.0
        self.eod_settle_rem = 0
        self.hr0_offset: float | None = None
        self.cur_day_idx = -1
        self.cur_day_occ_peak = 0.0
        self.prev_day_occ_peak = 0.0
        self.cur_day_arr_deficit = 0.0
        self.prev_arr_deficit = 0.0
        self.cur_day_arr_recorded = False
        self.occ_peak_seen = 0.0
        self.prev_ctx_oat: float | None = None
        self.last_ctx_step = 0
        self.open_event: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        # Test-Time Online Safe Calibration state (per-building, causal, Pure NumPy)
        self.opt_trust: dict[str, float] = {
            "o1_lrn": 0.35,
            "o2_morn": 0.30,
            "o2_peak": 0.30,
            "o3": 0.45,
        }
        self.opt_viols: dict[str, int] = {"o1_lrn": 0, "o2_morn": 0, "o2_peak": 0, "o3": 0}
        self.ahu_trust: np.ndarray | None = None
        self.ahu_viols: np.ndarray | None = None
        self.cur_opt_key: str | None = None
        self.cur_opt_steps = 0
        self.cur_opt_viol_hit = False
        self.cur_opt_min_margin = 9.9
        self.last_o1_intervened = False

    def _close_open_event(self, st: int):
        if (
            self.online_adapt
            and self.cur_opt_key in self.opt_trust
            and self.cur_opt_key != "o1_lrn"
            and self.cur_opt_steps >= 6
            and (not self.cur_opt_viol_hit)
            and self.cur_opt_min_margin >= 0.04
        ):
            self.opt_trust[self.cur_opt_key] = min(1.0, self.opt_trust[self.cur_opt_key] + 0.12)
            if self.ahu_trust is not None:
                self.ahu_trust = np.minimum(1.0, self.ahu_trust + 0.05)
        self.cur_opt_key = None
        self.cur_opt_steps = 0
        self.cur_opt_viol_hit = False
        self.cur_opt_min_margin = 9.9
        if self.open_event is not None:
            self.open_event["t_end"] = int(st)
            self.events.append(self.open_event)
            self.open_event = None

    def step_before_action(self, pol, obs_arr: np.ndarray, st: int = 0):
        # Synchronize v6 Thermal OccSense belief state before RL observes context/masks
        if hasattr(pol, "_ensure_occ_sensed"):
            pol._ensure_occ_sensed(obs_arr)

        n_ahus = max(int(pol.num_ahus), 1)
        if self.ahu_trust is None or self.ahu_trust.size != n_ahus:
            self.ahu_trust = np.ones(n_ahus, dtype=np.float32)
            self.ahu_viols = np.zeros(n_ahus, dtype=np.int32)
        if pol.occupancy_index is not None and pol.occupancy_index < obs_arr.size:
            occ_now = _safe_float(obs_arr[pol.occupancy_index], 0.0)
            if occ_now > 0.0:
                self.occ_peak_seen = max(self.occ_peak_seen, occ_now)
                self.cur_day_occ_peak = max(self.cur_day_occ_peak, occ_now)

        if self.actor is None or (self.deterministic and self.actor.zero_init_identity):
            _apply_policy_macro_action(pol, np.zeros(2, dtype=np.float32), np.zeros(n_ahus, dtype=np.float32), self.base_key)
            return

        mode = bool(pol.comfort_now_index is not None and obs_arr[pol.comfort_now_index] > 0.5)
        soon = bool(pol.comfort_soon_index is not None and obs_arr[pol.comfort_soon_index] > 0.5)
        is_wkday = bool(pol._is_confirmed_weekday(obs_arr)) if hasattr(pol, "_is_confirmed_weekday") else True
        empty_rel = bool(getattr(pol, "_cur_step_empty_relaxed", False))
        hr = _safe_float(pol._hour(obs_arr), (pol.start_hour + pol.step_count / 12.0) % 24.0)
        if self.hr0_offset is None:
            self.hr0_offset = (hr - float(st) / 12.0) % 24.0
        abs_hours = self.hr0_offset + float(st) / 12.0
        cal_day = int(math.floor((abs_hours + 1e-6) / 24.0))
        if self.cur_day_idx < 0:
            self.cur_day_idx = cal_day
        elif cal_day != self.cur_day_idx:
            self.prev_day_occ_peak = self.cur_day_occ_peak
            self.cur_day_occ_peak = 0.0
            self.prev_arr_deficit = self.cur_day_arr_deficit
            self.cur_day_arr_deficit = 0.0
            self.cur_day_arr_recorded = False
            self.last_o1_intervened = False
            self.cur_day_idx = cal_day
        day_end_st = int(round(((cal_day + 1) * 24.0 - self.hr0_offset) * 12.0))
        rem_open = (pol.start_hour - hr) % 24.0
        elapsed = (hr - pol.start_hour) % 24.0
        rem_close = (pol.end_hour - hr) % 24.0

        sub_stage = "PASSIVE"
        target_logical = "PASSIVE"
        if mode and not empty_rel:
            if not self.cur_day_arr_recorded:
                zt_arr = pol._zone_temperatures(obs_arr)
                arr_gaps = np.maximum(float(pol.comfort_band[0]) - zt_arr, 0.0) if zt_arr.size else np.zeros(1)
                self.cur_day_arr_deficit = float(np.mean(arr_gaps))
                arr_max = float(np.max(arr_gaps))
                if self.online_adapt and self.last_o1_intervened:
                    if arr_max > 0.20:
                        self.opt_trust["o1_lrn"] = 0.0
                    elif arr_max > 0.02 or self.cur_day_arr_deficit > self.prev_arr_deficit + 0.005:
                        self.opt_viols["o1_lrn"] += 1
                        self.opt_trust["o1_lrn"] = 0.0 if self.opt_viols["o1_lrn"] >= 2 else self.opt_trust["o1_lrn"] * 0.25
                    elif arr_max <= 0.005:
                        self.opt_trust["o1_lrn"] = min(1.0, self.opt_trust["o1_lrn"] + 0.15)
                self.cur_day_arr_recorded = True
            self.eod_settle_rem = 3
            if 0.0 < rem_close <= 0.75:
                target_logical = "O3"
                sub_stage = "O3_ACTIVE"
            elif elapsed < 1.50:
                if self.logical_opt == "O1":
                    target_logical = "O1"
                    sub_stage = "O1_SETTLE"
                else:
                    target_logical = "PASSIVE"
                    sub_stage = "PASSIVE"
            elif hr < 12.0:
                target_logical = "O2_MORN"
                sub_stage = "O2_ACTIVE"
            else:
                target_logical = "O2_PEAK"
                sub_stage = "O2_ACTIVE"
        else:
            if empty_rel:
                self.eod_settle_rem = 0
                if self.open_event is not None and self.open_event["opt_type"].startswith("o1"):
                    self.open_event["mask"][:] = 0.0
                target_logical = "PASSIVE"
                sub_stage = "P8_EMPTY"
            elif self.eod_settle_rem > 0 and self.logical_opt == "O3":
                self.eod_settle_rem -= 1
                target_logical = "O3"
                sub_stage = "O3_SETTLE"
            elif is_wkday and (0.0 < rem_open <= 4.10):
                if rem_open <= 1.0 + 1e-3 and pol.comfort_soon_index is not None and not soon:
                    if self.open_event is not None and self.open_event["opt_type"].startswith("o1"):
                        self.open_event["mask"][:] = 0.0
                    target_logical = "PASSIVE"
                    sub_stage = "P8_EMPTY"
                else:
                    target_logical = "O1"
                    sub_stage = "O1_ACTIVE"

        if target_logical != self.logical_opt:
            self._close_open_event(st)
            self.logical_opt = target_logical
            self.cur_pa = np.zeros(2, dtype=np.float32)
            self.cur_rel = 0.0
            self.cur_guard = 0.0

            if sub_stage in ("O1_ACTIVE", "O2_ACTIVE", "O3_ACTIVE"):
                is_mon = _decode_dow(pol, obs_arr) == 0
                if target_logical == "O1":
                    if self.actor.is_v5:
                        opt_key = "o1_day1" if is_mon else "o1_lrn"
                    else:
                        opt_key = "o1"
                    ptag = "O1_PRECOND_DAY1" if is_mon else "O1_PRECOND_LRN"
                elif target_logical.startswith("O2"):
                    if self.actor.is_v5:
                        opt_key = "o2_morn" if target_logical == "O2_MORN" else "o2_peak"
                    else:
                        opt_key = "o2"
                    ptag = "O2_OCC_MORN" if target_logical == "O2_MORN" else "O2_OCC_PEAK"
                else:
                    opt_key = "o3"
                    ptag = "O3_EOD_COAST"

                dt_h = max((st - self.last_ctx_step) / 12.0, 1.0 / 12.0)
                x_ctx, self.prev_ctx_oat = extract_smdp_option_context(
                    pol,
                    obs_arr,
                    opt_key,
                    self.prev_ctx_oat,
                    dt_hours=dt_h,
                    arch=self.actor.arch,
                    prev_day_occ_peak=self.prev_day_occ_peak,
                    cur_occ_peak=self.occ_peak_seen,
                    prev_arr_deficit=self.prev_arr_deficit,
                )
                self.last_ctx_step = st
                mask = compute_smdp_option_mask(pol, obs_arr, opt_key, include_guard=self.actor.is_v5)
                s_vec = self.std_map.get(opt_key)
                act, u_lat, mu_lat = self.actor.sample_or_act(
                    opt_key, x_ctx, deterministic=self.deterministic, std_vec=s_vec, rng=self.rng
                )

                self.cur_opt_key = opt_key
                self.cur_opt_steps = 0
                self.cur_opt_viol_hit = False
                self.cur_opt_min_margin = 9.9
                trust_k = float(self.opt_trust.get(opt_key, 1.0)) if self.online_adapt else 1.0

                act_rec = (act * mask).astype(np.float32, copy=True)
                if opt_key.startswith("o1"):
                    raw_a0 = float(act[0] * mask[0]) * trust_k
                    if opt_key == "o1_lrn" and abs(raw_a0) > 1e-8:
                        zt_chk = pol._zone_temperatures(obs_arr)
                        cold_gap_max = float(np.max(np.maximum(float(pol.comfort_band[0]) - zt_chk, 0.0))) if zt_chk.size else 0.0
                        oat_now = float(self.prev_ctx_oat)
                        if (oat_now < 0.0 or cold_gap_max >= 1.5) and raw_a0 < 0.0:
                            # Never delay freezing mornings (Per-AHU DeepFreeze handles early start cleanly)
                            raw_a0 = 0.0
                        elif oat_now >= 8.0 and cold_gap_max < 0.8 and raw_a0 > 0.0:
                            raw_a0 = 0.0
                    act_rec[0] = float(raw_a0)
                    if opt_key == "o1_lrn":
                        self.last_o1_intervened = abs(raw_a0) > 1e-4
                    eff_a0 = (0.15 * raw_a0) if (opt_key == "o1_lrn" and raw_a0 >= 0.0) else raw_a0
                    self.cur_pa = np.array([eff_a0, 0.0], dtype=np.float32)
                    self.cur_rel = 0.0
                    self.cur_guard = 0.0
                else:
                    self.cur_pa = np.array([0.0, float(act[0] * mask[0])], dtype=np.float32)
                    raw_rel = float(act[1] * mask[1]) * trust_k
                    rel_cap = 0.35
                    if self.actor.is_v5 and raw_rel > rel_cap:
                        raw_rel = rel_cap
                    act_rec[1] = float(raw_rel)
                    self.cur_rel = raw_rel
                    self.cur_guard = float(act[2] * mask[2]) if (act.size >= 3 and mask.size >= 3) else 0.0

                if self.record_events:
                    self.open_event = {
                        "opt_type": opt_key,
                        "phase_tag": ptag,
                        "t_start": int(st),
                        "t_end": int(st) + 1,
                        "day_idx": int(cal_day),
                        "day_end_st": int(day_end_st),
                        "scenario_climate": "",
                        "x": x_ctx,
                        "u": u_lat,
                        "act": act_rec,
                        "mask": mask,
                        "behav_mu": mu_lat,
                        "behav_std": np.asarray(s_vec if s_vec is not None else np.ones_like(mu_lat) * 0.1, dtype=np.float32),
                    }

        if sub_stage in ("O1_SETTLE", "O3_SETTLE", "PASSIVE", "P8_EMPTY"):
            pa_use = np.zeros(2, dtype=np.float32)
            aa_use = np.zeros(n_ahus, dtype=np.float32)
            aa_guard_use = np.zeros(n_ahus, dtype=np.float32)
        else:
            pa_use = self.cur_pa
            if self.online_adapt and self.cur_rel > 1e-6 and mode and not empty_rel:
                zt_live = pol._zone_temperatures(obs_arr)
                if zt_live.size:
                    cb_lo, cb_hi = float(pol.comfort_band[0]), float(pol.comfort_band[1])
                    rel_z = getattr(pol, "_occ_active_released", None)
                    has_rel = rel_z is not None and len(rel_z) == zt_live.size
                    self.cur_opt_steps += 1
                    any_viol = False
                    for ak in range(n_ahus):
                        grp = pol.groups[ak] if ak < len(pol.groups) else np.empty(0, dtype=int)
                        if not grp.size:
                            continue
                        occ_grp = grp[~rel_z[grp]] if has_rel else grp
                        if not occ_grp.size:
                            continue
                        tg = zt_live[occ_grp]
                        viol_k = float(np.max(np.maximum(cb_lo - tg, 0.0) + np.maximum(tg - cb_hi, 0.0)))
                        margin_k = float(min(np.min(tg - cb_lo), np.min(cb_hi - tg)))
                        self.cur_opt_min_margin = min(self.cur_opt_min_margin, margin_k)
                        if viol_k > 1e-4:
                            any_viol = True
                            self.ahu_viols[ak] += 1
                            self.ahu_trust[ak] = 0.0 if self.ahu_viols[ak] >= 2 else self.ahu_trust[ak] * 0.25
                        elif margin_k < 0.015:
                            self.ahu_trust[ak] = self.ahu_trust[ak] * 0.85
                    if any_viol:
                        self.cur_opt_viol_hit = True
                        if self.cur_opt_key in self.opt_trust:
                            self.opt_viols[self.cur_opt_key] += 1
                            self.opt_trust[self.cur_opt_key] = (
                                0.0
                                if self.opt_viols[self.cur_opt_key] >= 2
                                else self.opt_trust[self.cur_opt_key] * 0.40
                            )
                        self.cur_rel = 0.0
            if self.cur_rel > 1e-6 and mode and not empty_rel:
                ma_step, _ = _compute_ahu_calm_shield(pol, obs_arr)
                if self.online_adapt and self.ahu_trust is not None:
                    ma_step = ma_step * self.ahu_trust
                aa_use = (self.cur_rel * ma_step).astype(np.float32)
            else:
                aa_use = np.zeros(n_ahus, dtype=np.float32)
            if self.cur_guard > 1e-6 and mode and not empty_rel:
                rel_z = getattr(pol, "_occ_active_released", None)
                has_rel = rel_z is not None and len(rel_z) == int(pol.n_zones)
                mg = np.ones(n_ahus, dtype=np.float32)
                if has_rel:
                    for ak in range(n_ahus):
                        grp = pol.groups[ak] if ak < len(pol.groups) else np.empty(0, dtype=int)
                        if grp.size == 0 or bool(np.all(rel_z[grp])):
                            mg[ak] = 0.0
                aa_guard_use = (self.cur_guard * mg).astype(np.float32)
            else:
                aa_guard_use = np.zeros(n_ahus, dtype=np.float32)

        _apply_policy_macro_action(pol, pa_use, aa_use, self.base_key, aa_guard=aa_guard_use)

    def finalize(self, total_steps: int) -> list[dict[str, Any]]:
        self._close_open_event(total_steps)
        return self.events


if NextGenCrownV4Policy is not None:
    class CrownV4HierarchicalRLPolicy(NextGenCrownV4Policy):
        """Deployable Pure-NumPy Semi-MDP Options / Entity-Factored RL Policy on NextGen Crown v4 Base (0 PyTorch)."""

        name = "crown_v4_hierarchical_ppo"
        BASE_POLICY_KEY: str = "crown_v4"
        WEIGHTS_DICT: dict | None = None
        DEFAULT_MACRO_STEPS: int = MACRO_STEPS

        def __init__(
            self,
            building_meta_data,
            action_spec=None,
            parameters=None,
            weights: dict | None = None,
            macro_steps: int | None = None,
        ):
            w = weights if weights is not None else self.WEIGHTS_DICT
            self._arch = str(w.get("arch", "smdp_options_v4")) if isinstance(w, dict) else "none"
            self._smdp_actor = (
                SMDPOptionNumpyActor(w)
                if (isinstance(w, dict) and self._arch in ("smdp_options_v4", "smdp_options_v5"))
                else None
            )
            self._smdp_runtime = (
                SMDPOptionRuntime(self._smdp_actor, base_key=self.BASE_POLICY_KEY, deterministic=True)
                if self._smdp_actor is not None
                else None
            )
            self._actor = (
                EntityFactoredNumpyActor(w)
                if (isinstance(w, dict) and self._arch in ("entity_factored_v3", "entity_factored_v2"))
                else None
            )
            if macro_steps is not None:
                self._macro_steps = max(1, int(macro_steps))
            elif isinstance(w, dict) and "macro_steps" in w:
                self._macro_steps = max(1, int(w["macro_steps"]))
            else:
                self._macro_steps = max(1, int(self.DEFAULT_MACRO_STEPS))
            super().__init__(building_meta_data, action_spec, parameters=parameters)

        def reset(self):
            super().reset()
            self._macro_step_idx = 0
            self._prev_oat_c = None
            n_a = max(int(getattr(self, "num_ahus", 1)), 1)
            self._ahu_lead_bias_h = np.zeros(n_a, dtype=float)
            self._df_last_mode = False
            if self._smdp_runtime is not None:
                self._smdp_runtime.reset()

        def _is_adaptive_rl_active(self) -> bool:
            if self._smdp_actor is None or self._smdp_runtime is None:
                return False
            if not bool(self.parameters.get("enable_per_ahu_deepfreeze", True)):
                return False
            return not (self._smdp_runtime.deterministic and self._smdp_actor.zero_init_identity)

        def _apply_ctrly_morning_start(self, obs_arr, temperature, low, high, soon):
            if (not self._is_adaptive_rl_active()) or float(getattr(self, "_cur_oat_c", 15.0)) >= -10.0:
                return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)

            n_g = len(self.groups)
            if self._ahu_lead_bias_h is None or self._ahu_lead_bias_h.size != max(n_g, 1):
                self._ahu_lead_bias_h = np.zeros(max(n_g, 1), dtype=float)

            hr = float(self.plan_hour)
            if not np.isfinite(hr):
                self._ctrly_any_started = False
                return low
            remaining = (self.start_hour - hr) % 24.0
            window = float(self.parameters.get("y_window_hours", 4.5))
            is_weekday = self._is_confirmed_weekday(obs_arr)
            if (
                remaining > window
                or remaining <= 1e-6
                or not (is_weekday or soon)
                or (self.comfort_soon_index is not None and remaining <= 1.0 + 1e-3 and not soon)
            ):
                self._y_started = None
                self._ctrly_any_started = False
                return low

            if self._y_started is None:
                self._y_started = np.zeros(n_g, dtype=bool)
                self._y_t0 = np.zeros(n_g, dtype=float)
                self._y_h = np.ones(n_g, dtype=float)

            out_g = self._group_outside_temps(obs_arr)
            margin = float(self.parameters.get("comfort_margin", 0.08))
            target_scalar = self.comfort_band[0] + margin
            max_lead_h = float(self.parameters.get("y_max_lead_hours", 3.5))
            cap = int(max_lead_h * 12.0) + 1
            y_safety = float(self.parameters.get("y_safety", 0.92))
            y_slack_base = float(self.parameters.get("y_slack_hours", 0.05)) + float(self.rl_precond_delta_h)
            arr_lead = max(0.0, float(self.parameters.get("arrival_lead_hours", 0.5)))
            use_hermite = bool(self.parameters.get("y_use_hermite", False))
            use_fallback = bool(self.parameters.get("y_coldstart_fallback", True))
            recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))

            if self._c3_enabled:
                w_arr = np.maximum(self._size_w_margin, 1.0) if self._cur_oat_c < 14.0 else self._size_w_margin
            else:
                w_arr = np.ones(self.n_zones, dtype=float)
            full = self.comfort_band[0] + margin * w_arr
            clamp = np.minimum(full, temperature + np.maximum((full - temperature) / recovery, 0.0))

            result = low.copy()
            for i, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                tg = self._gmean(temperature, i)
                if not np.isfinite(tg):
                    continue
                tmin = float(np.nanmin(temperature[grp]))
                deep_cold = np.isfinite(tmin) and (tmin - 273.15 < 8.0)
                blend_i = 0.50 if deep_cold else 0.0
                tg_trig = (1.0 - blend_i) * tg + blend_i * tmin if np.isfinite(tmin) else tg
                y_slack_i = y_slack_base + (float(self._ahu_lead_bias_h[i]) if (deep_cold and i < self._ahu_lead_bias_h.size) else 0.0)

                if not self._y_started[i]:
                    if self._ctrly_ready(i):
                        lead_h = self._ctrly_lead_steps(i, tg_trig, out_g[i], target_scalar, cap) / 12.0
                        if (not soon) and lead_h <= 1.0:
                            lead_h = 0.0
                        eff_req = min(max_lead_h, max(0.0, y_safety * lead_h + y_slack_i))
                        if (lead_h > 0.0 or y_slack_i > 0.2) and eff_req > 1.0 and remaining <= eff_req:
                            self._y_started[i] = True
                            self._y_t0[i] = tg_trig
                            self._y_h[i] = max(remaining - arr_lead, 1.0 / 12.0)
                    elif use_fallback and is_weekday:
                        fb_lead_h = self._ctrly_coldstart_lead_hours(tg_trig, out_g[i], target_scalar)
                        if fb_lead_h > 0.0 or y_slack_i > 0.2:
                            eff_req = min(max_lead_h, max(0.0, y_safety * max(fb_lead_h, 0.9) + y_slack_i))
                            if eff_req > 1.0 and remaining <= eff_req:
                                self._y_started[i] = True
                                self._y_t0[i] = tg_trig
                                self._y_h[i] = max(remaining - arr_lead, 1.0 / 12.0)

                r = low[grp].copy()
                if self._y_started[i]:
                    prog = float(np.clip(1.0 - (remaining - arr_lead) / max(self._y_h[i], 1.0 / 12.0), 0.0, 1.0))
                    shaped = (3.0 * prog ** 2 - 2.0 * prog ** 3) if use_hermite else prog
                    want = self._y_t0[i] + shaped * (full[grp] - self._y_t0[i])
                    want = np.minimum(want, temperature[grp] + np.maximum((want - temperature[grp]) / recovery, 0.0))
                    r = np.maximum(r, want)
                    if arr_lead > 0.0:
                        lead_zone = remaining <= arr_lead * self._size_w_lead[grp]
                        r = np.where(lead_zone, np.maximum(r, clamp[grp]), r)

                result[grp] = np.minimum(high[grp] - 0.05, r)

            self._ctrly_any_started = bool(np.any(self._y_started))
            return result

        def _band(self, obs, temperature):
            low, high, mode = super()._band(obs, temperature)
            if self._is_adaptive_rl_active():
                if mode and (not self._df_last_mode) and float(getattr(self, "_cur_oat_c", 15.0)) < -10.0:
                    cb_lo = float(self.comfort_band[0])
                    if self._ahu_lead_bias_h is None or self._ahu_lead_bias_h.size != max(len(self.groups), 1):
                        self._ahu_lead_bias_h = np.zeros(max(len(self.groups), 1), dtype=float)
                    for i, grp in enumerate(self.groups):
                        if grp.size and i < self._ahu_lead_bias_h.size:
                            deficit = max(0.0, cb_lo - float(np.nanmin(temperature[grp])))
                            if deficit > 0.15:
                                self._ahu_lead_bias_h[i] = min(1.0, self._ahu_lead_bias_h[i] + 0.15 * min(deficit, 4.0))
                            else:
                                self._ahu_lead_bias_h[i] = max(0.0, self._ahu_lead_bias_h[i] * 0.85)
                self._df_last_mode = bool(mode)
            return low, high, mode

        def get_action(self, obs):
            flat_obs = np.asarray(obs, dtype=float).reshape(-1)
            if self._smdp_runtime is not None and not getattr(self, "_external_smdp_driver", False):
                self._smdp_runtime.step_before_action(self, flat_obs, st=self._macro_step_idx)
            elif self._actor is not None and (self._macro_step_idx % self._macro_steps == 0):
                st, self._prev_oat_c = extract_entity_macro_state(
                    self, flat_obs, self._prev_oat_c, macro_steps=self._macro_steps
                )
                p_act, a_act = self._actor.act(st)
                if self._actor.arch == "entity_factored_v2":
                    self.set_rl_macro_action(p_act, ahu_band_actions=a_act)
                else:
                    mp, ma = compute_active_masks(self, flat_obs)
                    self.set_rl_macro_action(
                        p_act * mp,
                        ahu_band_actions=None,
                        ahu_relax_actions=a_act * ma,
                    )
            self._macro_step_idx += 1
            return super().get_action(flat_obs)
else:  # pragma: no cover
    CrownV4HierarchicalRLPolicy = None


if CrownV4HierarchicalRLPolicy is not None and NextGenCrownV5Policy is not None:
    class CrownV5HierarchicalRLPolicy(CrownV4HierarchicalRLPolicy, NextGenCrownV5Policy):
        """Deployable Pure-NumPy Semi-MDP Options / Entity-Factored RL Policy on NextGen Crown v5 Base (0 PyTorch)."""

        name = "crown_v5_hierarchical_ppo"
        BASE_POLICY_KEY: str = "crown_v5"

    NextGenCrownV5PPOCandidate = CrownV5HierarchicalRLPolicy
else:  # pragma: no cover
    CrownV5HierarchicalRLPolicy = None
    NextGenCrownV5PPOCandidate = None


if CrownV4HierarchicalRLPolicy is not None and NextGenCrownV6Policy is not None:
    class CrownV6HierarchicalRLPolicy(CrownV4HierarchicalRLPolicy, NextGenCrownV6Policy):
        """Deployable Pure-NumPy Semi-MDP Options / Entity-Factored RL Policy on NextGen Crown v6 Base (0 PyTorch)."""

        name = "crown_v6_hierarchical_ppo"
        BASE_POLICY_KEY: str = "crown_v6"

    NextGenCrownV6PPOCandidate = CrownV6HierarchicalRLPolicy
else:  # pragma: no cover
    CrownV6HierarchicalRLPolicy = None
    NextGenCrownV6PPOCandidate = None


_RL_POLICY_CLS_MAP: dict[str, Any] = {}
if CrownV4HierarchicalRLPolicy is not None:
    _RL_POLICY_CLS_MAP["crown_v4"] = CrownV4HierarchicalRLPolicy
if CrownV5HierarchicalRLPolicy is not None:
    _RL_POLICY_CLS_MAP["crown_v5"] = CrownV5HierarchicalRLPolicy
if CrownV6HierarchicalRLPolicy is not None:
    _RL_POLICY_CLS_MAP["crown_v6"] = CrownV6HierarchicalRLPolicy


def _build_policy_for_worker(base_key: str, bldg_meta, aspec, runtime=None):
    """Instantiate unified RL policy wrapper in workers when SMDP runtime is active so Train/Val match Submit 1:1."""
    if runtime is not None and str(base_key) in _RL_POLICY_CLS_MAP:
        pol = _RL_POLICY_CLS_MAP[str(base_key)](bldg_meta, aspec, weights=None)
        pol._smdp_actor = runtime.actor
        pol._smdp_runtime = runtime
        pol._external_smdp_driver = True
        return pol
    base_cls = BASE_POLICY_MAP.get(str(base_key), NextGenCrownV4Policy or NextGenApexV3CleanBasePolicy)
    return base_cls(bldg_meta, aspec)


def _apply_policy_macro_action(pol, pa: np.ndarray, aa: np.ndarray, base_key: str, aa_guard: np.ndarray | None = None):
    if hasattr(pol, "rl_comfort_guard_k"):
        pol.set_rl_macro_action(pa, ahu_band_actions=None, ahu_relax_actions=aa, ahu_guard_actions=aa_guard)
    elif base_key in ("crown_v4", "crown_v5", "crown_v6", "v4_plus_occsense", "v4_plus_mp2", "v4_plus_modestep", "crown_v6_full") and hasattr(pol, "rl_ahu_relax_k"):
        pol.set_rl_macro_action(pa, ahu_band_actions=None, ahu_relax_actions=aa)
    else:
        pol.set_rl_macro_action(pa, aa)


# ==============================================================================
# STAGE 1: LEAK-FREE SNAPSHOT COUNTERFACTUAL ORACLE WARM-START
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


def _snapshot_warmstart_worker(args):
    """Capture active decision snapshots on ONE training scenario & find exact 3h Counterfactual Oracle targets."""
    scen_dir_str, repo_str, data_root_str, rollout_steps, horizon, macro_steps, base_key = args
    for p in (data_root_str, repo_str):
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

    sc_path = Path(scen_dir_str)
    climate = sc_path.name.split("_")[0]
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()
    base_cls = BASE_POLICY_MAP.get(str(base_key), NextGenCrownV4Policy or NextGenApexV3CleanBasePolicy)
    pol = base_cls(bldg_meta, aspec)

    captured: dict[str, dict[str, Any]] = {}
    prev_oat = None
    hold_n = min(12, horizon)

    for st in range(rollout_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        if st % macro_steps == 0:
            state_d, prev_oat = extract_entity_macro_state(pol, obs_arr, prev_oat, macro_steps=macro_steps)
        else:
            state_d = None

        hr = float(pol._hour(obs_arr))
        rem_open = (pol.start_hour - hr) % 24.0
        rem_close = (pol.end_hour - hr) % 24.0
        is_wkday = pol._is_confirmed_weekday(obs_arr) if hasattr(pol, "_is_confirmed_weekday") else True
        mode = bool(obs_arr[pol.comfort_now_index] > 0.5) if pol.comfort_now_index is not None else False
        soon = bool(obs_arr[pol.comfort_soon_index] > 0.5) if pol.comfort_soon_index is not None else False

        if st <= rollout_steps - horizon - 1 and is_wkday:
            pos_key = None
            if "P1_PREDAWN" not in captured and abs(rem_open - 2.5) < 0.04:
                pos_key = "P1_PREDAWN"
            elif (
                "P2_PREDAWN" not in captured
                and "P1_PREDAWN" in captured
                and (st - captured["P1_PREDAWN"]["step"] >= 240)
                and abs(rem_open - 2.5) < 0.04
            ):
                pos_key = "P2_PREDAWN"
            elif "P3_SOON" not in captured and st >= 144 and soon and (not mode) and abs(rem_open - 1.0) < 0.04:
                pos_key = "P3_SOON"
            elif "P4_MORN" not in captured and st >= 144 and mode and abs(hr - 10.5) < 0.04:
                pos_key = "P4_MORN"
            elif "P5_PEAK" not in captured and st >= 144 and mode and abs(hr - 14.0) < 0.04:
                pos_key = "P5_PEAK"
            elif "P6_EOD" not in captured and st >= 144 and mode and abs(rem_close - 0.75) < 0.04:
                pos_key = "P6_EOD"

            if pos_key is not None:
                if state_d is None:
                    state_d, prev_oat = extract_entity_macro_state(pol, obs_arr, prev_oat, macro_steps=macro_steps)
                mp, ma = compute_active_masks(pol, obs_arr)
                if float(mp.sum() + ma.sum()) > 0.5:
                    captured[pos_key] = {
                        "step": st,
                        "state": state_d,
                        "mp": mp,
                        "ma": ma,
                        "obs": obs_arr.copy(),
                        "pol": copy.deepcopy(pol),
                        "env": _clone_env_fast(env),
                        "py_rng": random.getstate(),
                        "np_rng": np.random.get_state(),
                    }

        act = pol.get_action(obs_arr)
        obs, _, _, _, _ = env.step(act)

    def _eval_branch(snap, pa_vec, aa_scalar, b_seed):
        random.setstate(snap["py_rng"])
        np.random.set_state(snap["np_rng"])
        _seed_kernel_rng(b_seed)
        env_b = _clone_env_fast(snap["env"])
        pol_b = copy.deepcopy(snap["pol"])
        obs_b = snap["obs"].copy()
        n_ahus = max(pol_b.num_ahus, 1)
        tot_r = tot_cmf = 0.0
        for k in range(horizon):
            if k < hold_n:
                _apply_policy_macro_action(
                    pol_b,
                    np.asarray(pa_vec, dtype=np.float32) * snap["mp"],
                    np.full(n_ahus, float(aa_scalar), dtype=np.float32) * snap["ma"],
                    base_key,
                )
            else:
                _apply_policy_macro_action(pol_b, np.zeros(2, dtype=np.float32), np.zeros(n_ahus, dtype=np.float32), base_key)
            act_b = pol_b.get_action(obs_b)
            obs_b, r_b, _, _, _ = env_b.step(act_b)
            obs_b = np.asarray(obs_b, dtype=float).reshape(-1)
            rr = env_b.reward_function.compute_reward(env_b.building.reward_info)
            tot_r += float(r_b)
            tot_cmf += float(rr.normalized_productivity_regret)
        del env_b, pol_b
        return tot_r, tot_cmf

    samples = []
    for pos_key, snap in sorted(captured.items()):
        b_seed = 77000 + snap["step"]
        r0, cmf0 = _eval_branch(snap, [0.0, 0.0], -0.25, b_seed)
        mp, ma = snap["mp"], snap["ma"]
        n_ahus = ma.shape[0]

        best_p0, gain_p0 = 0.0, 0.0
        if mp[0] > 0.5:
            for cand_p0 in (-1.0, -0.5, 0.5, 0.85):
                rc, cmfc = _eval_branch(snap, [cand_p0, 0.0], -0.25, b_seed)
                dr = rc - r0
                if dr > gain_p0 + 2e-4 and (cmfc - cmf0) >= -0.09:
                    gain_p0 = dr
                    best_p0 = cand_p0

        best_p1, gain_p1 = 0.0, 0.0
        if mp[1] > 0.5:
            for cand_p1 in (-1.0, 0.6, 1.0):
                rc, cmfc = _eval_branch(snap, [best_p0, cand_p1], -0.25, b_seed)
                dr = rc - (r0 + gain_p0)
                if dr > gain_p1 + 2e-4 and (cmfc - cmf0) >= -1e-3:
                    gain_p1 = dr
                    best_p1 = cand_p1

        # Default target -0.25 sits safely inside <=0 zero-relax deadzone unless relaxation strictly wins with 0 comfort loss
        best_aa, gain_aa = -0.25, 0.0
        if float(ma.sum()) > 0.5:
            for cand_aa in (0.55, 0.95):
                rc, cmfc = _eval_branch(snap, [best_p0, best_p1], cand_aa, b_seed)
                dr = rc - (r0 + gain_p0 + gain_p1)
                if dr > gain_aa + 1.5e-4 and (cmfc - cmf0) >= -2e-4:
                    gain_aa = dr
                    best_aa = cand_aa

        samples.append({
            "climate": climate,
            "pos": pos_key,
            "zone_x": snap["state"]["zone_x"],
            "ahu_x": snap["state"]["ahu_x"],
            "plant_x": snap["state"]["plant_x"],
            "groups": [g.tolist() for g in snap["state"]["groups"]],
            "mp": mp,
            "ma": ma,
            "target_pa": np.array([best_p0, best_p1], dtype=np.float32),
            "target_aa": np.full(n_ahus, best_aa, dtype=np.float32),
            "gain": float(gain_p0 + gain_p1 + gain_aa),
        })
        snap["env"] = None
        gc.collect()

    del env, pol, captured
    gc.collect()
    return samples


# ==============================================================================
# STAGE 2: ACTIVE-MASKED PARALLEL ROLLOUT WORKER & PPO TRAINER
# ==============================================================================
def _rollout_worker(args):
    """Collect one multi-day trajectory with Active Action Masking."""
    (
        scen_dir_str,
        repo_str,
        data_root_str,
        weights_np,
        log_std_p_np,
        log_std_a_val,
        n_steps,
        macro_steps,
        deterministic,
        seed,
        base_key,
    ) = args
    for p in (data_root_str, repo_str):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(data_root_str)
    import gin
    gin.clear_config()
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    rng = np.random.default_rng(seed)
    sc_path = Path(scen_dir_str)
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()

    base_cls = BASE_POLICY_MAP.get(str(base_key), NextGenCrownV4Policy or NextGenApexV3CleanBasePolicy)
    pol = base_cls(bldg_meta, aspec)
    actor = EntityFactoredNumpyActor(weights_np) if weights_np is not None else None
    std_p = (
        np.exp(np.asarray(log_std_p_np, dtype=np.float32))
        if log_std_p_np is not None
        else np.zeros(PLANT_ACT_DIM, dtype=np.float32)
    )
    std_a = float(math.exp(float(log_std_a_val))) if log_std_a_val is not None else 0.0

    macro_steps = max(1, int(macro_steps))
    n_macro = max(1, int(n_steps) // macro_steps)
    n_zones = max(int(pol.n_zones), 1)
    n_ahus = max(int(pol.num_ahus), 1)

    zone_states = np.zeros((n_macro, n_zones, ZONE_FEAT_DIM), dtype=np.float32)
    ahu_states = np.zeros((n_macro, n_ahus, AHU_RAW_DIM), dtype=np.float32)
    plant_states = np.zeros((n_macro, PLANT_RAW_DIM), dtype=np.float32)
    plant_actions = np.zeros((n_macro, PLANT_ACT_DIM), dtype=np.float32)
    ahu_actions = np.zeros((n_macro, n_ahus), dtype=np.float32)
    plant_masks = np.zeros((n_macro, PLANT_ACT_DIM), dtype=np.float32)
    ahu_masks = np.zeros((n_macro, n_ahus), dtype=np.float32)
    rewards = np.zeros(n_macro, dtype=np.float32)
    macro_cmf = np.zeros(n_macro, dtype=np.float32)
    macro_phases: list[str] = []
    groups_list = [np.asarray(g, dtype=np.int64) for g in pol.groups]
    prev_oat = None

    def _macro_phase_tag(obs_v: np.ndarray) -> str:
        hr_v = _safe_float(pol._hour(obs_v), (pol.start_hour + pol.step_count / 12.0) % 24.0)
        rem_open_v = (pol.start_hour - hr_v) % 24.0
        rem_close_v = (pol.end_hour - hr_v) % 24.0
        mode_v = bool(pol.comfort_now_index is not None and obs_v[pol.comfort_now_index] > 0.5)
        soon_v = bool(pol.comfort_soon_index is not None and obs_v[pol.comfort_soon_index] > 0.5)
        wk_v = bool(pol._is_confirmed_weekday(obs_v)) if hasattr(pol, "_is_confirmed_weekday") else True
        if mode_v:
            if getattr(pol, "_cur_step_empty_relaxed", False):
                return "P8_EMPTY"
            if 0.0 < rem_close_v <= 0.75:
                return "P6_EOD_18_19"
            if hr_v < 12.0:
                return "P4_MORN_06_12"
            return "P5_PEAK_12_18"
        if soon_v:
            return "P3_SOON_05_06"
        if wk_v and (1.0 < rem_open_v <= 4.5):
            nh_arr = getattr(pol, "_n_heat", None)
            y_min_h = max(1, int(pol.parameters.get("y_min_heat", 8))) if hasattr(pol, "parameters") else 8
            ready = bool(nh_arr is not None and len(nh_arr) > 0 and np.any(nh_arr >= y_min_h))
            return "P2_PREDAWN_LRN" if ready else "P1_PREDAWN_DAY1"
        return "P0_NIGHT_WKND"

    total_r = 0.0
    for m in range(n_macro):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        st, prev_oat = extract_entity_macro_state(pol, obs_arr, prev_oat, macro_steps=macro_steps)
        mp, ma = compute_active_masks(pol, obs_arr)
        macro_phases.append(_macro_phase_tag(obs_arr))
        zone_states[m] = st["zone_x"]
        ahu_states[m] = st["ahu_x"]
        plant_states[m] = st["plant_x"]
        plant_masks[m] = mp
        ahu_masks[m] = ma

        if actor is None:
            pa = np.zeros(PLANT_ACT_DIM, dtype=np.float32)
            aa = np.zeros(n_ahus, dtype=np.float32)
        else:
            p_mean, a_mean = actor.act(st)
            if deterministic:
                raw_pa = p_mean.astype(np.float32)
                raw_aa = a_mean.astype(np.float32)
            else:
                raw_pa = np.clip(p_mean + rng.normal(0.0, std_p).astype(np.float32), -1.0, 1.0)
                raw_aa = np.clip(a_mean + rng.normal(0.0, std_a, size=a_mean.shape).astype(np.float32), -1.0, 1.0)
            pa = raw_pa * mp
            aa = raw_aa * ma

        plant_actions[m] = pa
        ahu_actions[m] = aa
        _apply_policy_macro_action(pol, pa, aa, str(base_key))

        r_macro = 0.0
        cmf_macro = 0.0
        for _ in range(macro_steps):
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            act = pol.get_action(obs_arr)
            obs, r, _, _, _ = env.step(act)
            r_macro += float(r)
            try:
                rr = env.reward_function.compute_reward(env.building.reward_info)
                cmf_macro += float(rr.normalized_productivity_regret)
            except Exception:
                pass
        rewards[m] = r_macro
        macro_cmf[m] = cmf_macro
        total_r += r_macro

    del env, pol
    gc.collect()
    return {
        "scenario": f"{sc_path.parts[-2]}/{sc_path.parts[-1]}",
        "building": sc_path.parts[-2],
        "climate": sc_path.name.split("_")[0],
        "zone_states": zone_states,
        "ahu_states": ahu_states,
        "plant_states": plant_states,
        "groups": [g.tolist() for g in groups_list],
        "plant_actions": plant_actions,
        "ahu_actions": ahu_actions,
        "plant_masks": plant_masks,
        "ahu_masks": ahu_masks,
        "rewards": rewards,
        "macro_cmf": macro_cmf,
        "macro_phases": macro_phases,
        "total_r": total_r,
    }


def _step_crn_seed(scen_label: str, st: int) -> int:
    """Deterministic per-(scenario, step) seed guaranteeing strict Common Random Numbers across Base, RL & CF arms."""
    base_h = zlib.crc32(str(scen_label).encode("utf-8")) & 0x3FFFFFFF
    return int((base_h + (int(st) + 2) * 1000003) & 0x7FFFFFFF)


def _seed_step_crn(scen_label: str, st: int, seed_kernel_fn) -> None:
    s = _step_crn_seed(scen_label, st)
    random.seed(s)
    np.random.seed(s)
    seed_kernel_fn(s)


def _smdp_rollout_worker(args):
    """Execute one episode under `SMDPOptionRuntime` (or Base when `weights_np is None`) with strict CRN seeding."""
    scen_dir_str, repo_str, data_root_str, weights_np, std_map_np, n_steps, deterministic, seed, base_key = args
    for p in (data_root_str, repo_str):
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

    rng = np.random.default_rng(seed)
    sc_path = Path(scen_dir_str)
    scen_label = f"{sc_path.parts[-2]}/{sc_path.parts[-1]}"
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    _seed_step_crn(scen_label, -1, _seed_kernel_rng)
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()

    actor = SMDPOptionNumpyActor(weights_np) if weights_np is not None else None
    runtime = (
        SMDPOptionRuntime(
            actor,
            base_key=str(base_key),
            deterministic=bool(deterministic),
            std_map=std_map_np,
            rng=rng,
            record_events=True,
        )
        if actor is not None
        else None
    )
    pol = _build_policy_for_worker(str(base_key), bldg_meta, aspec, runtime=runtime)

    n_steps = int(n_steps)
    step_r = np.zeros(n_steps, dtype=np.float64)
    step_cmf = np.zeros(n_steps, dtype=np.float64)
    for st in range(n_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        if runtime is not None:
            runtime.step_before_action(pol, obs_arr, st=st)
        act = pol.get_action(obs_arr)
        _seed_step_crn(scen_label, st, _seed_kernel_rng)
        obs, r, _, _, _ = env.step(act)
        step_r[st] = float(r)
        try:
            rr = env.reward_function.compute_reward(env.building.reward_info)
            step_cmf[st] = float(rr.normalized_productivity_regret)
        except Exception:
            pass

    events = runtime.finalize(n_steps) if runtime is not None else []
    del env, pol
    gc.collect()
    return {
        "scenario": scen_label,
        "building": sc_path.parts[-2],
        "climate": sc_path.name.split("_")[0],
        "step_r": step_r,
        "step_cmf": step_cmf,
        "total_r": float(np.sum(step_r)),
        "events": events,
    }


def _smdp_cf_oracle_worker(args):
    """Collect exact CRN-paired Multi-Arm Counterfactual returns at SMDP option boundaries on ONE training scenario."""
    scen_dir_str, repo_str, data_root_str, rollout_steps, base_key, arch = args
    for p in (data_root_str, repo_str):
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

    sc_path = Path(scen_dir_str)
    scen_label = f"{sc_path.parts[-2]}/{sc_path.parts[-1]}"
    climate = sc_path.name.split("_")[0]
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    _seed_step_crn(scen_label, -1, _seed_kernel_rng)
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()

    w_zero_act = make_zero_init_smdp_weights(seed=0, arch=str(arch))
    w_zero_act["zero_init_identity"] = False
    runtime = SMDPOptionRuntime(
        SMDPOptionNumpyActor(w_zero_act),
        base_key=str(base_key),
        deterministic=True,
        record_events=True,
    )
    pol = _build_policy_for_worker(str(base_key), bldg_meta, aspec, runtime=runtime)

    n_steps = int(rollout_steps)
    step_r = np.zeros(n_steps, dtype=np.float64)
    step_cmf = np.zeros(n_steps, dtype=np.float64)
    pending_cf: list[dict[str, Any]] = []

    def _sim_branch(h_arm: int, init_pa: np.ndarray, init_rel: float, obs_start: np.ndarray, st0: int) -> tuple[float, float]:
        env_b = _clone_env_fast(env)
        pol_b = copy.deepcopy(pol)
        rt_b = pol_b._smdp_runtime if getattr(pol_b, "_smdp_runtime", None) is not None else copy.deepcopy(runtime)
        obs_b = obs_start.copy()
        rt_b.cur_pa = init_pa.astype(np.float32, copy=True)
        rt_b.cur_rel = float(init_rel)
        n_ah = max(int(pol_b.num_ahus), 1)
        mode_b = bool(pol_b.comfort_now_index is not None and obs_b[pol_b.comfort_now_index] > 0.5)
        empty_b = bool(getattr(pol_b, "_cur_step_empty_relaxed", False))
        if rt_b.cur_rel > 1e-6 and mode_b and not empty_b:
            ma_s, _ = _compute_ahu_calm_shield(pol_b, obs_b)
            aa_s = (rt_b.cur_rel * ma_s).astype(np.float32)
        else:
            aa_s = np.zeros(n_ah, dtype=np.float32)
        _apply_policy_macro_action(pol_b, rt_b.cur_pa, aa_s, str(base_key))

        tot_r = 0.0
        tot_cmf = 0.0
        for k in range(h_arm):
            if k > 0:
                rt_b.step_before_action(pol_b, obs_b, st=st0 + k)
            act_b = pol_b.get_action(obs_b)
            _seed_step_crn(scen_label, st0 + k, _seed_kernel_rng)
            obs_next, r_b, _, _, _ = env_b.step(act_b)
            obs_b = np.asarray(obs_next, dtype=float).reshape(-1)
            tot_r += float(r_b)
            try:
                rr_b = env_b.reward_function.compute_reward(env_b.building.reward_info)
                tot_cmf += float(rr_b.normalized_productivity_regret)
            except Exception:
                pass
        del env_b, pol_b, rt_b
        return tot_r, tot_cmf

    for st in range(n_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        prev_ev = runtime.open_event
        runtime.step_before_action(pol, obs_arr, st=st)
        cur_ev = runtime.open_event

        if cur_ev is not None and cur_ev is not prev_ev:
            opt_k = str(cur_ev["opt_type"])
            cal_day = int(cur_ev["day_idx"])
            day_ok = (cal_day in (2, 3)) if n_steps >= 600 else (cal_day >= 1)
            m_ev = cur_ev["mask"]
            if day_ok:
                if opt_k == "o1_lrn" and m_ev[0] > 0.5:
                    h_arm = min(114, n_steps - st)
                    if h_arm >= 24:
                        zt_chk = pol._zone_temperatures(obs_arr)
                        cold_gap_max = float(np.max(np.maximum(float(pol.comfort_band[0]) - zt_chk, 0.0))) if zt_chk.size else 0.0
                        oat_now = float(runtime.prev_ctx_oat)
                        is_freeze = oat_now < -5.0 or cold_gap_max >= 1.5
                        no_pos_precond = oat_now >= -5.0
                        knots = [-0.80, -0.40, -0.14, 0.0, 0.65]
                        arm_res: dict[float, tuple[str, Any]] = {}
                        for a_k in knots:
                            if abs(a_k) < 1e-9:
                                arm_res[a_k] = ("BASE", 0.0)
                            elif is_freeze and a_k < -0.15:
                                arm_res[a_k] = ("PENALTY", -0.015 * abs(a_k))
                            elif no_pos_precond and a_k > 0.0:
                                arm_res[a_k] = ("BASE", 0.0)
                            else:
                                eff_a0 = (0.15 * a_k) if a_k >= 0.0 else a_k
                                pa_init = np.array([eff_a0, 0.0], dtype=np.float32)
                                arm_res[a_k] = ("SIM", _sim_branch(h_arm, pa_init, 0.0, obs_arr, st))
                        pending_cf.append({
                            "opt_type": opt_k,
                            "x": cur_ev["x"].copy(),
                            "t0": st,
                            "h_arm": h_arm,
                            "knots": knots,
                            "arm_res": arm_res,
                        })
                elif opt_k in ("o2_morn", "o2_peak", "o3") and m_ev.size > 1 and m_ev[1] > 0.5:
                    h_target = 57 if opt_k == "o2_morn" else (78 if opt_k == "o2_peak" else 15)
                    h_arm = min(h_target, n_steps - st)
                    if h_arm >= 8:
                        knots = [0.0, 0.15, 0.35, 0.70]
                        arm_res = {0.0: ("BASE", 0.0)}
                        pa_zero = np.zeros(2, dtype=np.float32)
                        for rel_v in (0.15, 0.35, 0.70):
                            arm_res[rel_v] = ("SIM", _sim_branch(h_arm, pa_zero, rel_v, obs_arr, st))
                        pending_cf.append({
                            "opt_type": opt_k,
                            "x": cur_ev["x"].copy(),
                            "t0": st,
                            "h_arm": h_arm,
                            "knots": knots,
                            "arm_res": arm_res,
                        })

        act = pol.get_action(obs_arr)
        _seed_step_crn(scen_label, st, _seed_kernel_rng)
        obs, r, _, _, _ = env.step(act)
        step_r[st] = float(r)
        try:
            rr = env.reward_function.compute_reward(env.building.reward_info)
            step_cmf[st] = float(rr.normalized_productivity_regret)
        except Exception:
            pass

    out_records: list[dict[str, Any]] = []
    for item in pending_cf:
        t0, h_arm = int(item["t0"]), int(item["h_arm"])
        b_r = float(np.sum(step_r[t0 : t0 + h_arm]))
        b_cmf = float(np.sum(step_cmf[t0 : t0 + h_arm]))
        dr_list, dcmf_list = [], []
        for a_k in item["knots"]:
            kind, payload = item["arm_res"][a_k]
            if kind == "BASE":
                dr_list.append(0.0)
                dcmf_list.append(0.0)
            elif kind == "PENALTY":
                dr_list.append(float(payload))
                dcmf_list.append(float(payload))
            else:
                ar_r, ar_c = payload
                dr_list.append(float(ar_r - b_r))
                dcmf_list.append(float(ar_c - b_cmf))
        out_records.append({
            "scenario": scen_label,
            "climate": climate,
            "opt_type": item["opt_type"],
            "x": item["x"],
            "knots": np.asarray(item["knots"], dtype=np.float32),
            "dr": np.asarray(dr_list, dtype=np.float32),
            "dcmf": np.asarray(dcmf_list, dtype=np.float32),
        })

    del env, pol
    gc.collect()
    return out_records


def _fit_smdp_counterfactual_policy(
    model,
    cf_records: list[dict[str, Any]],
    device,
    steps: int = 320,
    lr_cf: float = 0.015,
    log_fn=None,
) -> dict[str, Any]:
    """Optimize SMDP heads directly on CRN-paired Multi-Arm Counterfactual reward curves via 7-pt Gauss-Hermite."""
    import torch

    gh_z = torch.tensor(
        [-3.7504397, -2.3667594, -1.1544054, 0.0, 1.1544054, 2.3667594, 3.7504397],
        dtype=torch.float32,
        device=device,
    )
    gh_w = torch.tensor(
        [0.00054826886, 0.030757124, 0.24012318, 0.45714286, 0.24012318, 0.030757124, 0.00054826886],
        dtype=torch.float32,
        device=device,
    )
    s0_rel = 1.0 / (1.0 + math.exp(-float(model.relax_prior)))
    summary: dict[str, Any] = {}

    for opt_k in tuple(model.heads.keys()):
        if opt_k == "o1_day1":
            continue
        recs = [r for r in cf_records if r["opt_type"] == opt_k]
        if len(recs) < 2:
            continue

        knots_np = np.asarray(recs[0]["knots"], dtype=np.float32)
        dr_np = np.stack([r["dr"] for r in recs]).astype(np.float64)
        dc_np = np.stack([r["dcmf"] for r in recs]).astype(np.float64)
        x_np = np.stack([r["x"] for r in recs]).astype(np.float32)

        # Risk-averse Zero-Comfort-Debt utility: 2.0x downside loss, 4.0x comfort excess penalty beyond 0.001, and >2e-5 hurdle
        cmf_excess = np.maximum(0.0, -dc_np - 0.001)
        u_np = np.where(dr_np >= 0.0, dr_np - 4.0 * cmf_excess, 2.0 * dr_np - 4.0 * cmf_excess)
        nonzero_mask = np.abs(knots_np) > 1e-8
        u_np[:, nonzero_mask] -= 2.0e-5

        best_arm_u = np.max(u_np, axis=1)
        n_pos = int(np.sum(best_arm_u > 1e-6))

        # Climate-balanced per-scenario normalization so cooling (+0.002) & heating (+0.020) share clean gradient
        scen_max: dict[str, float] = {}
        for idx_r, r in enumerate(recs):
            sn = str(r["scenario"])
            scen_max[sn] = max(scen_max.get(sn, 0.0), float(np.max(np.abs(u_np[idx_r]))))
        w_np = np.array(
            [1.0 / math.sqrt(max(scen_max.get(str(r["scenario"]), 1e-3), 0.0012)) for r in recs],
            dtype=np.float32,
        )
        w_np = w_np / max(float(np.mean(w_np)), 1e-6)
        u_scale = max(float(np.percentile(np.abs(u_np), 85)), 5.0e-4)

        x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
        u_mat = torch.tensor(u_np / u_scale, dtype=torch.float32, device=device)
        u_raw_mat = torch.tensor(dr_np, dtype=torch.float32, device=device)
        w_t = torch.tensor(w_np, dtype=torch.float32, device=device)

        head = model.heads[opt_k]
        opt_cf = torch.optim.Adam(head.parameters(), lr=float(lr_cf), eps=1e-5)
        is_o1 = opt_k.startswith("o1")
        sig_rob = 0.12 if is_o1 else 0.18

        model.train()
        for st_i in range(int(steps)):
            lr_cur = float(lr_cf) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * float(st_i) / float(max(steps, 1)))))
            for pg in opt_cf.param_groups:
                pg["lr"] = lr_cur

            opt_cf.zero_grad()
            x_in = x_t + 0.06 * torch.randn_like(x_t) if st_i < int(steps * 0.85) else x_t
            mu_lat, mu_res = model.forward_latent(opt_k, x_in)

            if is_o1:
                u_q = mu_lat[:, 0:1] + sig_rob * gh_z[None, :]
                a_q = torch.tanh(torch.clamp(u_q, -8.0, 8.0))
                act_ch_res = mu_res[:, 0]
                inact_pen = torch.tensor(0.0, device=device)
            else:
                u_q = mu_lat[:, 1:2] + sig_rob * gh_z[None, :]
                sig_q = torch.sigmoid(u_q)
                a_q = torch.clamp((sig_q - s0_rel) / max(1.0 - s0_rel, 1e-8), 0.0, 0.85)
                act_ch_res = mu_res[:, 1]
                # Keep inactive tank (ch 0) and comfort_guard (ch 2) cleanly anchored at 0.0 during Stage 1
                inact_pen = 0.05 * (mu_res[:, 0] ** 2).mean() + (
                    0.05 * (mu_res[:, 2] ** 2).mean() if mu_res.shape[1] >= 3 else 0.0
                )

            a_cl = torch.clamp(a_q, float(knots_np[0]), float(knots_np[-1]))
            interp_q = torch.zeros_like(a_cl)
            for m in range(len(knots_np) - 1):
                k0, k1 = float(knots_np[m]), float(knots_np[m + 1])
                in_seg = (a_cl >= k0) & (a_cl <= k1) if m == len(knots_np) - 2 else ((a_cl >= k0) & (a_cl < k1))
                alpha = (a_cl - k0) / max(k1 - k0, 1e-8)
                val_seg = (1.0 - alpha) * u_mat[:, m : m + 1] + alpha * u_mat[:, m + 1 : m + 2]
                interp_q = torch.where(in_seg, val_seg, interp_q)

            exp_u = (interp_q * gh_w[None, :]).sum(dim=1)
            # Favor clean linear physics laws over high-capacity MLP memorization across the 4 train buildings
            reg_loss = (
                6e-4 * (head.w_lin ** 2).sum()
                + 5e-5 * (head.b_out ** 2).sum()
                + 4e-3 * (head.w2 ** 2).sum()
                + 3e-4 * ((head.w1 - head.w1_init) ** 2).sum()
                + 2e-4 * (act_ch_res ** 2).mean()
                + inact_pen
            )
            loss = -(w_t * exp_u).mean() + reg_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt_cf.step()

        model.eval()
        with torch.no_grad():
            mu_det, _ = model.forward_latent(opt_k, x_t)
            if is_o1:
                a_det = torch.tanh(torch.clamp(mu_det[:, 0], -8.0, 8.0))
            else:
                a_det = torch.clamp((torch.sigmoid(mu_det[:, 1]) - s0_rel) / max(1.0 - s0_rel, 1e-8), 0.0, 0.85)
            a_cl_d = torch.clamp(a_det, float(knots_np[0]), float(knots_np[-1]))
            dr_det = torch.zeros_like(a_cl_d)
            for m in range(len(knots_np) - 1):
                k0, k1 = float(knots_np[m]), float(knots_np[m + 1])
                in_seg = (a_cl_d >= k0) & (a_cl_d <= k1) if m == len(knots_np) - 2 else ((a_cl_d >= k0) & (a_cl_d < k1))
                alpha = (a_cl_d - k0) / max(k1 - k0, 1e-8)
                dr_seg = (1.0 - alpha) * u_raw_mat[:, m] + alpha * u_raw_mat[:, m + 1]
                dr_det = torch.where(in_seg, dr_seg, dr_det)
            a_np = a_det.detach().cpu().numpy()
            est_sum_dr = float(dr_det.sum().item())
            oracle_sum_dr = float(np.sum(np.maximum(np.max(dr_np, axis=1), 0.0)))
            summary[opt_k] = {
                "n": len(recs),
                "n_pos": n_pos,
                "act_mean": float(np.mean(a_np)),
                "act_max": float(np.max(np.abs(a_np))),
                "est_sum_dr": est_sum_dr,
                "oracle_sum_dr": oracle_sum_dr,
            }
            if log_fn is not None:
                log_fn(
                    f"    [Stage1 CF {opt_k:8s}] n={len(recs):2d} (win_states={n_pos:2d}) "
                    f"| act_mean={np.mean(a_np):+.3f} |abs|_max={np.max(np.abs(a_np)):.3f} "
                    f"| trn_cf_gain={est_sum_dr:+.4f} / oracle_ceil={oracle_sum_dr:+.4f}"
                )
    return summary


def _eval_val_snapshots_worker(args):
    """Capture frozen SMDP Renewal-Boundary snapshots on an unseen scenario & compare Base vs RL Option decisions."""
    scen_dir_str, repo_str, data_root_str, weights_np, rollout_steps, horizon, macro_steps, base_key = args
    for p in (data_root_str, repo_str):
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

    sc_path = Path(scen_dir_str)
    scen_label = f"{sc_path.parts[-2]}/{sc_path.parts[-1]}"
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    _seed_step_crn(scen_label, -1, _seed_kernel_rng)
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()
    base_cls = BASE_POLICY_MAP.get(str(base_key), NextGenCrownV4Policy or NextGenApexV3CleanBasePolicy)
    pol = base_cls(bldg_meta, aspec)

    is_smdp = isinstance(weights_np, dict) and weights_np.get("arch") in ("smdp_options_v4", "smdp_options_v5")
    smdp_actor = SMDPOptionNumpyActor(weights_np) if is_smdp else None
    legacy_actor = EntityFactoredNumpyActor(weights_np) if (weights_np is not None and not is_smdp) else None

    captured: dict[str, dict[str, Any]] = {}
    for st in range(int(rollout_steps)):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        hr = float(pol._hour(obs_arr))
        rem_open = (pol.start_hour - hr) % 24.0
        elapsed = (hr - pol.start_hour) % 24.0
        rem_close = (pol.end_hour - hr) % 24.0
        is_wkday = pol._is_confirmed_weekday(obs_arr) if hasattr(pol, "_is_confirmed_weekday") else True
        mode = bool(obs_arr[pol.comfort_now_index] > 0.5) if pol.comfort_now_index is not None else False
        empty_rel = bool(getattr(pol, "_cur_step_empty_relaxed", False))

        rem_steps = int(rollout_steps) - st - 1
        if rem_steps >= 12 and is_wkday and not empty_rel:
            pos_key = None
            opt_hor = int(horizon)
            is_mon = _decode_dow(pol, obs_arr) == 0
            if "O1_PRECOND_DAY1" not in captured and (not mode) and is_mon and (3.85 <= rem_open <= 4.10):
                pos_key = "O1_PRECOND_DAY1"
                opt_hor = min(102, rem_steps)  # 8.5h: 02:00 -> 10:30 AM (captures O1 pre-dawn + O2 cold-slab debt)
            elif (
                "O1_PRECOND_LRN" not in captured
                and (not is_mon)
                and (not mode)
                and (3.85 <= rem_open <= 4.10)
            ):
                pos_key = "O1_PRECOND_LRN"
                opt_hor = min(102, rem_steps)
            elif "O2_OCC_MORN" not in captured and st >= 80 and mode and (1.50 <= elapsed <= 1.65) and (rem_close > 0.75):
                pos_key = "O2_OCC_MORN"
                opt_hor = min(54, rem_steps)
            elif "O2_OCC_PEAK" not in captured and st >= 140 and mode and (12.0 <= hr <= 12.15) and (rem_close > 0.75):
                pos_key = "O2_OCC_PEAK"
                opt_hor = min(54, rem_steps)
            elif "O3_EOD_COAST" not in captured and st >= 200 and mode and (0.60 <= rem_close <= 0.75):
                pos_key = "O3_EOD_COAST"
                opt_hor = min(18, rem_steps)

            if pos_key is not None and opt_hor >= 8:
                captured[pos_key] = {
                    "step": st,
                    "hour": round(hr, 2),
                    "horizon": int(opt_hor),
                    "obs": obs_arr.copy(),
                    "pol": copy.deepcopy(pol),
                    "env": _clone_env_fast(env),
                }
        act = pol.get_action(obs_arr)
        _seed_step_crn(scen_label, st, _seed_kernel_rng)
        obs, _, _, _, _ = env.step(act)

    rows = []
    for pos_key, snap in sorted(captured.items()):
        h_use = int(snap["horizon"])
        res_pair = {}
        first_act = (0.0, 0.0, 0.0, 0.0)
        for tag, use_rl in (("base", False), ("rl", True)):
            env_b = _clone_env_fast(snap["env"])
            pol_b = copy.deepcopy(snap["pol"])
            obs_b = snap["obs"].copy()
            rt_b = (
                SMDPOptionRuntime(smdp_actor, base_key=str(base_key), deterministic=True, record_events=True)
                if (use_rl and smdp_actor is not None)
                else None
            )
            prev_oat_b = None
            tot_r = tot_cmf = 0.0
            n_ahus_b = max(pol_b.num_ahus, 1)
            expected_log_opt = (
                "O1" if pos_key.startswith("O1_")
                else ("O2_MORN" if pos_key == "O2_OCC_MORN" else ("O2_PEAK" if pos_key == "O2_OCC_PEAK" else "O3"))
            )
            for k in range(h_use):
                if rt_b is not None:
                    rt_b.step_before_action(pol_b, obs_b, st=snap["step"] + k)
                    if k == 0:
                        pre_h = float(getattr(pol_b, "rl_precond_delta_h", 0.0))
                        tnk_k = float(getattr(pol_b, "rl_tank_bias_k", 0.0))
                        rel_u = float(np.mean(getattr(pol_b, "rl_ahu_relax_k", np.zeros(1))))
                        grd_u = float(np.mean(getattr(pol_b, "rl_comfort_guard_k", np.zeros(1))))
                        first_act = (pre_h, tnk_k, rel_u, grd_u)
                    elif rt_b.logical_opt != expected_log_opt:
                        _apply_policy_macro_action(
                            pol_b,
                            np.zeros(2, np.float32),
                            np.zeros(n_ahus_b, np.float32),
                            str(base_key),
                            aa_guard=np.zeros(n_ahus_b, np.float32),
                        )
                elif use_rl and legacy_actor is not None:
                    if k % max(1, int(macro_steps)) == 0:
                        st_b, prev_oat_b = extract_entity_macro_state(pol_b, obs_b, prev_oat_b, macro_steps=macro_steps)
                        mp, ma = compute_active_masks(pol_b, obs_b)
                        pa, aa = legacy_actor.act(st_b)
                        pa_eff, aa_eff = pa * mp, aa * ma
                        _apply_policy_macro_action(pol_b, pa_eff, aa_eff, str(base_key))
                        if k == 0:
                            first_act = (
                                float(getattr(pol_b, "rl_precond_delta_h", 0.0)),
                                float(getattr(pol_b, "rl_tank_bias_k", 0.0)),
                                float(np.mean(aa_eff)),
                                0.0,
                            )
                else:
                    n_ahus = max(pol_b.num_ahus, 1)
                    _apply_policy_macro_action(
                        pol_b,
                        np.zeros(2, np.float32),
                        np.zeros(n_ahus, np.float32),
                        str(base_key),
                        aa_guard=np.zeros(n_ahus, np.float32),
                    )
                act_b = pol_b.get_action(obs_b)
                _seed_step_crn(scen_label, snap["step"] + k, _seed_kernel_rng)
                obs_b, r_b, _, _, _ = env_b.step(act_b)
                obs_b = np.asarray(obs_b, dtype=float).reshape(-1)
                rr = env_b.reward_function.compute_reward(env_b.building.reward_info)
                tot_r += float(r_b)
                tot_cmf += float(rr.normalized_productivity_regret)
            res_pair[tag] = (tot_r, tot_cmf)
            del env_b, pol_b
        snap["env"] = None
        gc.collect()
        rows.append({
            "scenario": scen_label,
            "position": pos_key,
            "hour": snap["hour"],
            "horizon_m": int(h_use * 5),
            "precond_h": round(first_act[0], 4),
            "tank_bias_K": round(first_act[1], 4),
            "ahu_relax": round(first_act[2], 4),
            "guard_u": round(first_act[3], 4),
            "base_opt_r": round(res_pair["base"][0], 5),
            "rl_opt_r": round(res_pair["rl"][0], 5),
            "delta_r": round(res_pair["rl"][0] - res_pair["base"][0], 5),
            "delta_cmf": round(res_pair["rl"][1] - res_pair["base"][1], 5),
        })
    del env, pol, captured
    gc.collect()
    return rows


def _build_entity_actor_critic_cls():
    """Lazily define PyTorch `EntityFactoredActorCritic` so inference stays 0-torch."""
    import torch
    import torch.nn as nn

    class EntityFactoredActorCritic(nn.Module):
        def __init__(self, macro_steps: int = MACRO_STEPS):
            super().__init__()
            self.macro_steps = int(macro_steps)

            # --- Actor (`zone_net` -> `ahu_net` -> `plant_net`) ---
            self.z_fc1 = nn.Linear(ZONE_FEAT_DIM, ZONE_EMB_DIM)
            self.z_fc2 = nn.Linear(ZONE_EMB_DIM, ZONE_EMB_DIM)
            self.a_fc1 = nn.Linear(AHU_IN_DIM, AHU_EMB_DIM)
            self.a_head = nn.Linear(AHU_EMB_DIM, 1)
            self.p_fc1 = nn.Linear(PLANT_IN_DIM, PLANT_HID1_DIM)
            self.p_fc2 = nn.Linear(PLANT_HID1_DIM, PLANT_HID2_DIM)
            self.p_head = nn.Linear(PLANT_HID2_DIM, PLANT_ACT_DIM)

            # --- Separate Critic (`c_zone_net` -> `c_ahu_net` -> `c_plant_net` -> V) ---
            self.cz_fc1 = nn.Linear(ZONE_FEAT_DIM, ZONE_EMB_DIM)
            self.cz_fc2 = nn.Linear(ZONE_EMB_DIM, ZONE_EMB_DIM)
            self.ca_fc1 = nn.Linear(AHU_IN_DIM, AHU_EMB_DIM)
            self.cp_fc1 = nn.Linear(PLANT_IN_DIM, PLANT_HID1_DIM)
            self.cp_fc2 = nn.Linear(PLANT_HID1_DIM, PLANT_HID2_DIM)
            self.v_head = nn.Linear(PLANT_HID2_DIM, 1)

            for layer in (
                self.z_fc1, self.z_fc2, self.a_fc1, self.p_fc1, self.p_fc2,
                self.cz_fc1, self.cz_fc2, self.ca_fc1, self.cp_fc1, self.cp_fc2,
            ):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(layer.bias)

            # Strict Zero-Init on both actor heads -> bit-for-bit identical to Crown v4 at iter 0
            nn.init.zeros_(self.a_head.weight)
            nn.init.zeros_(self.a_head.bias)
            nn.init.zeros_(self.p_head.weight)
            nn.init.zeros_(self.p_head.bias)
            nn.init.orthogonal_(self.v_head.weight, gain=1.0)
            nn.init.zeros_(self.v_head.bias)

            self.log_std_plant = nn.Parameter(torch.full((PLANT_ACT_DIM,), -1.6))
            self.log_std_ahu = nn.Parameter(torch.tensor(-1.6))

        @staticmethod
        def _pool_zones_to_ahus(hz: torch.Tensor, groups: list[list[int]], n_ahus: int) -> torch.Tensor:
            bsz, _, emb_d = hz.shape
            z_ahu = hz.new_zeros((bsz, n_ahus, 2 * emb_d))
            for k, grp in enumerate(groups[:n_ahus]):
                if len(grp) > 0:
                    sub = hz[:, grp, :]
                    z_ahu[:, k, :emb_d] = sub.mean(dim=1)
                    z_ahu[:, k, emb_d:] = sub.max(dim=1).values
            return z_ahu

        def forward_means(
            self,
            zone_x: torch.Tensor,
            ahu_x: torch.Tensor,
            plant_x: torch.Tensor,
            groups: list[list[int]],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            n_ahus = ahu_x.shape[1]
            hz = torch.tanh(self.z_fc2(torch.tanh(self.z_fc1(zone_x))))
            z_glob = torch.cat([hz.mean(dim=1), hz.max(dim=1).values], dim=-1)
            z_ahu = self._pool_zones_to_ahus(hz, groups, n_ahus)
            ha = torch.tanh(self.a_fc1(torch.cat([ahu_x, z_ahu], dim=-1)))
            ahu_mean = torch.tanh(self.a_head(ha)).squeeze(-1)  # (B, K)
            a_glob = torch.cat([ha.mean(dim=1), ha.max(dim=1).values], dim=-1)
            hp = torch.tanh(self.p_fc2(torch.tanh(self.p_fc1(torch.cat([plant_x, z_glob, a_glob], dim=-1)))))
            plant_mean = torch.tanh(self.p_head(hp))  # (B, 2)
            return plant_mean, ahu_mean

        def forward_trajectory(
            self,
            zone_x: torch.Tensor,
            ahu_x: torch.Tensor,
            plant_x: torch.Tensor,
            groups: list[list[int]],
        ):
            n_ahus = ahu_x.shape[1]
            plant_mean, ahu_mean = self.forward_means(zone_x, ahu_x, plant_x, groups)

            chz = torch.tanh(self.cz_fc2(torch.tanh(self.cz_fc1(zone_x))))
            cz_glob = torch.cat([chz.mean(dim=1), chz.max(dim=1).values], dim=-1)
            cz_ahu = self._pool_zones_to_ahus(chz, groups, n_ahus)
            cha = torch.tanh(self.ca_fc1(torch.cat([ahu_x, cz_ahu], dim=-1)))
            ca_glob = torch.cat([cha.mean(dim=1), cha.max(dim=1).values], dim=-1)
            chp = torch.tanh(self.cp_fc2(torch.tanh(self.cp_fc1(torch.cat([plant_x, cz_glob, ca_glob], dim=-1)))))
            val = self.v_head(chp).squeeze(-1)

            std_p = torch.exp(torch.clamp(self.log_std_plant, -3.5, -0.5))
            std_a = torch.exp(torch.clamp(self.log_std_ahu, -3.5, -0.5))
            dist_p = torch.distributions.Normal(plant_mean, std_p)
            dist_a = torch.distributions.Normal(ahu_mean, std_a)
            return dist_p, dist_a, val

        def export_numpy(self) -> dict[str, Any]:
            def _r(arr: np.ndarray):
                return np.round(arr.astype(np.float64), 6).tolist()

            return {
                "arch": "entity_factored_v3",
                "macro_steps": int(self.macro_steps),
                "z_w1": _r(self.z_fc1.weight.detach().cpu().numpy().T),
                "z_b1": _r(self.z_fc1.bias.detach().cpu().numpy()),
                "z_w2": _r(self.z_fc2.weight.detach().cpu().numpy().T),
                "z_b2": _r(self.z_fc2.bias.detach().cpu().numpy()),
                "a_w1": _r(self.a_fc1.weight.detach().cpu().numpy().T),
                "a_b1": _r(self.a_fc1.bias.detach().cpu().numpy()),
                "a_w2": _r(self.a_head.weight.detach().cpu().numpy().T),
                "a_b2": _r(self.a_head.bias.detach().cpu().numpy()),
                "p_w1": _r(self.p_fc1.weight.detach().cpu().numpy().T),
                "p_b1": _r(self.p_fc1.bias.detach().cpu().numpy()),
                "p_w2": _r(self.p_fc2.weight.detach().cpu().numpy().T),
                "p_b2": _r(self.p_fc2.bias.detach().cpu().numpy()),
                "p_w3": _r(self.p_head.weight.detach().cpu().numpy().T),
                "p_b3": _r(self.p_head.bias.detach().cpu().numpy()),
            }

    return EntityFactoredActorCritic


def compute_climate_normalized_gae(
    trajs: list[dict[str, Any]],
    values_list: list[np.ndarray],
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute Climate-Normalized Reward Scaling + GAE + Per-Climate Advantage Standardization."""
    clim_rewards: dict[str, list[np.ndarray]] = {}
    for tr in trajs:
        clim_rewards.setdefault(str(tr["climate"]), []).append(tr["rewards"].astype(np.float64))

    clim_r_scale = {
        c: max(float(np.std(np.concatenate(rlist))), 1e-3)
        for c, rlist in clim_rewards.items()
    }

    raw_advs: list[np.ndarray] = []
    rets: list[np.ndarray] = []
    for tr, vals_np in zip(trajs, values_list):
        c = str(tr["climate"])
        rew_norm = tr["rewards"].astype(np.float64) / clim_r_scale[c]
        adv = np.zeros_like(rew_norm)
        last_gae = 0.0
        for t in reversed(range(len(rew_norm))):
            next_v = float(vals_np[t + 1]) if t + 1 < len(rew_norm) else float(vals_np[t])
            delta = rew_norm[t] + gamma * next_v - float(vals_np[t])
            last_gae = delta + gamma * gae_lambda * last_gae
            adv[t] = last_gae
        ret = adv + vals_np.astype(np.float64)
        raw_advs.append(adv)
        rets.append(ret)

    clim_adv_buf: dict[str, list[np.ndarray]] = {}
    for tr, adv in zip(trajs, raw_advs):
        clim_adv_buf.setdefault(str(tr["climate"]), []).append(adv)
    clim_stats = {}
    for c, alist in clim_adv_buf.items():
        cat = np.concatenate(alist)
        clim_stats[c] = (float(np.mean(cat)), float(np.std(cat)) + 1e-8)

    norm_advs = [
        (adv - clim_stats[str(tr["climate"])][0]) / clim_stats[str(tr["climate"])][1]
        for tr, adv in zip(trajs, raw_advs)
    ]
    return norm_advs, rets


def _select_train_val_scenarios(
    all_scens: list[Path],
    split_mode: str = "building_fold",
    fold_id: int = 1,
) -> tuple[list[Path], list[Path]]:
    if split_mode == "building_fold":
        val_bldgs = MATERIAL_BALANCED_FOLDS[int(fold_id)]
        val_scens = [s for s in all_scens if s.parts[-2] in val_bldgs]
        train_scens = [s for s in all_scens if s not in val_scens]
        return train_scens, val_scens
    by_clim: dict[str, list[Path]] = {}
    for s in all_scens:
        by_clim.setdefault(s.name.split("_")[0], []).append(s)
    val_set = set()
    for c in sorted(by_clim):
        sc = by_clim[c]
        val_set.add(sc[0])
        if len(sc) > 1:
            val_set.add(sc[len(sc) // 2])
    val_scens = sorted(val_set)
    train_scens = [s for s in all_scens if s not in val_set]
    return train_scens, val_scens


def _fit_warmstart_actor(model, warm_samples: list[dict[str, Any]], device, epochs: int = 220):
    """Advantage-weighted masked supervised distillation of Stage-1 Snapshot Counterfactual Oracle."""
    import torch

    if not warm_samples:
        return 0.0
    actor_params = (
        list(model.z_fc1.parameters()) + list(model.z_fc2.parameters())
        + list(model.a_fc1.parameters()) + list(model.a_head.parameters())
        + list(model.p_fc1.parameters()) + list(model.p_fc2.parameters()) + list(model.p_head.parameters())
    )
    opt_w = torch.optim.Adam(actor_params, lr=1e-3, weight_decay=1e-4)

    clim_gains: dict[str, list[float]] = {}
    for s in warm_samples:
        clim_gains.setdefault(s["climate"], []).append(max(s["gain"], 0.0))
    clim_scale = {c: max(float(np.mean(g)) + float(np.std(g)), 1e-3) for c, g in clim_gains.items()}

    prepared = []
    for s in warm_samples:
        w_adv = 1.0 + 3.0 * min(max(s["gain"], 0.0) / clim_scale[s["climate"]], 4.0)
        prepared.append({
            "zx": torch.tensor(s["zone_x"][None, ...], dtype=torch.float32, device=device),
            "ax": torch.tensor(s["ahu_x"][None, ...], dtype=torch.float32, device=device),
            "px": torch.tensor(s["plant_x"][None, ...], dtype=torch.float32, device=device),
            "groups": s["groups"],
            "mp": torch.tensor(s["mp"][None, ...], dtype=torch.float32, device=device),
            "ma": torch.tensor(s["ma"][None, ...], dtype=torch.float32, device=device),
            "t_pa": torch.tensor(s["target_pa"][None, ...], dtype=torch.float32, device=device),
            "t_aa": torch.tensor(s["target_aa"][None, ...], dtype=torch.float32, device=device),
            "w": float(w_adv),
        })

    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        tot_loss = torch.tensor(0.0, device=device)
        for item in prepared:
            pm, am = model.forward_means(item["zx"], item["ax"], item["px"], item["groups"])
            mp, ma = item["mp"], item["ma"]
            err_p = ((pm - item["t_pa"]) ** 2) * mp + 0.15 * (pm ** 2) * (1.0 - mp)
            err_a = ((am - item["t_aa"]) ** 2) * ma + 0.15 * (am ** 2) * (1.0 - ma)
            tot_loss = tot_loss + item["w"] * (err_p.mean() + err_a.mean())
        loss = tot_loss / float(len(prepared))
        opt_w.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
        opt_w.step()
        last_loss = float(loss.item())
    return last_loss


def _build_smdp_torch_policy_cls(arch: str = "smdp_options_v5"):
    """Lazily define PyTorch `SMDPOptionTorchPolicy` (`v4` or `v5`) so inference stays 0-torch."""
    import torch
    import torch.nn as nn

    class _OptionHead(nn.Module):
        def __init__(self, init_d: dict[str, Any]):
            super().__init__()
            w1_t = torch.tensor(init_d["w1"], dtype=torch.float32)
            in_d, hid_d = w1_t.shape
            out_d = len(init_d["b_out"])
            self.w_lin = nn.Parameter(torch.zeros((in_d, out_d), dtype=torch.float32))
            self.b_out = nn.Parameter(torch.zeros(out_d, dtype=torch.float32))
            self.w1 = nn.Parameter(w1_t.clone())
            self.b1 = nn.Parameter(torch.zeros(hid_d, dtype=torch.float32))
            self.w2 = nn.Parameter(torch.zeros((hid_d, out_d), dtype=torch.float32))
            self.register_buffer("w1_init", w1_t.clone())

        def forward_res(self, x: torch.Tensor) -> torch.Tensor:
            raw = x @ self.w_lin + self.b_out + torch.tanh(x @ self.w1 + self.b1) @ self.w2
            return 3.5 * torch.tanh(raw / 3.5)

        def ridge_penalty(self, ref_head=None) -> torch.Tensor:
            if ref_head is not None:
                return (
                    1e-3 * ((self.w_lin - ref_head.w_lin) ** 2).sum()
                    + 5e-4 * ((self.b_out - ref_head.b_out) ** 2).sum()
                    + 4e-3 * ((self.w2 - ref_head.w2) ** 2).sum()
                    + 5e-4 * ((self.w1 - ref_head.w1) ** 2).sum()
                    + 1e-4 * ((self.w_lin ** 2).sum() + (self.w2 ** 2).sum())
                )
            return (
                1e-3 * (self.w_lin ** 2).sum()
                + 1e-3 * (self.b_out ** 2).sum()
                + 5e-3 * (self.w2 ** 2).sum()
                + 5e-4 * ((self.w1 - self.w1_init) ** 2).sum()
            )

        def export_dict(self) -> dict[str, Any]:
            def _r(arr: np.ndarray):
                return np.round(arr.astype(np.float64), 6).tolist()

            return {
                "w_lin": _r(self.w_lin.detach().cpu().numpy()),
                "b_out": _r(self.b_out.detach().cpu().numpy()),
                "w1": _r(self.w1.detach().cpu().numpy()),
                "b1": _r(self.b1.detach().cpu().numpy()),
                "w2": _r(self.w2.detach().cpu().numpy()),
            }

    default_arch = str(arch)

    class SMDPOptionTorchPolicy(nn.Module):
        def __init__(
            self,
            seed: int = 42,
            arch: str = default_arch,
            relax_prior: float | None = None,
            guard_prior: float = GUARD_PRIOR_LOGIT,
        ):
            super().__init__()
            self.arch = str(arch)
            self.is_v5 = self.arch == "smdp_options_v5"
            init_w = make_zero_init_smdp_weights(seed=seed, arch=self.arch)
            rp = (RELAX_PRIOR_LOGIT if self.is_v5 else -3.0) if relax_prior is None else float(relax_prior)
            self.relax_prior = float(rp)
            self.guard_prior = float(guard_prior)
            head_keys = ("o1_day1", "o1_lrn", "o2_morn", "o2_peak", "o3") if self.is_v5 else ("o1", "o2", "o3")
            self.heads = nn.ModuleDict({k: _OptionHead(init_w[k]) for k in head_keys})

        def forward_latent(self, opt_type: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return `(mu_latent, mu_residual)` matching `SMDPOptionNumpyActor.latent_mean` to `< 1e-6`."""
            mu_res = self.heads[opt_type].forward_res(x)
            if opt_type in ("o1", "o1_day1", "o1_lrn"):
                return mu_res, mu_res
            if mu_res.shape[1] >= 3:
                mu_lat = torch.stack(
                    [mu_res[:, 0], self.relax_prior + mu_res[:, 1], self.guard_prior + mu_res[:, 2]],
                    dim=-1,
                )
            else:
                mu_lat = torch.stack([mu_res[:, 0], self.relax_prior + mu_res[:, 1]], dim=-1)
            return mu_lat, mu_res

        def export_numpy(self, zero_init_identity: bool = False) -> dict[str, Any]:
            out: dict[str, Any] = {
                "arch": self.arch,
                "zero_init_identity": bool(zero_init_identity),
                "zero_anchor_relax": True,
                "macro_steps": MACRO_STEPS,
                "relax_prior": float(self.relax_prior),
            }
            if self.is_v5:
                out["guard_prior"] = float(self.guard_prior)
            for k in self.heads.keys():
                out[k] = self.heads[k].export_dict()
            return out

    return SMDPOptionTorchPolicy


def compute_telescoping_smdp_returns(
    events: list[dict[str, Any]],
    step_r: np.ndarray,
    step_cmf: np.ndarray,
    base_step_r: np.ndarray,
    base_step_cmf: np.ndarray,
    gamma_opt: float = 1.0,
) -> tuple[list[dict[str, Any]], float, float]:
    """Compute exact Paired Control-Variate option differential returns `dr` and same-day SMDP returns `dG`.

    Guarantees telescoping conservation: `sum(ev['dr']) + passive_dr == sum(step_r - base_step_r)`.
    """
    n_total = min(len(step_r), len(base_step_r))
    diff_r = step_r[:n_total] - base_step_r[:n_total]
    diff_cmf = step_cmf[:n_total] - base_step_cmf[:n_total]

    out_evs = [dict(ev) for ev in events]
    accounted_mask = np.zeros(n_total, dtype=bool)
    for idx, ev in enumerate(out_evs):
        t0 = max(0, min(int(ev["t_start"]), n_total))
        next_t0 = int(out_evs[idx + 1]["t_start"]) if idx + 1 < len(out_evs) else n_total
        raw_day_end = int(ev.get("day_end_st", (int(ev["day_idx"]) + 1) * 288))
        day_end = min(max(raw_day_end, t0), n_total)
        acct_end = max(min(int(ev["t_end"]), n_total), min(next_t0, day_end))
        acct_end = max(t0, min(acct_end, n_total))
        accounted_mask[t0:acct_end] = True
        ev["acct_end"] = int(acct_end)
        ev["dr"] = float(np.sum(diff_r[t0:acct_end]))
        ev["dcmf"] = float(np.sum(diff_cmf[t0:acct_end]))

    for idx in reversed(range(len(out_evs))):
        ev = out_evs[idx]
        tail = 0.0
        if idx + 1 < len(out_evs) and int(out_evs[idx + 1]["day_idx"]) == int(ev["day_idx"]):
            tail = float(gamma_opt) * float(out_evs[idx + 1]["dG"])
        ev["dG"] = float(ev["dr"]) + tail

    passive_dr = float(np.sum(diff_r[~accounted_mask]))
    passive_dcmf = float(np.sum(diff_cmf[~accounted_mask]))
    return out_evs, passive_dr, passive_dcmf


def _phys_action_summary(opt_type: str, act_vec: np.ndarray) -> tuple[float, float, float, float]:
    """Convert unit SMDP option actions into physical `(precond_h, tank_K, relax_u, guard_u)`."""
    av = np.asarray(act_vec, dtype=np.float64).reshape(-1)
    if str(opt_type) == "o1_lrn":
        a0 = float(av[0])
        return (a0 * (0.15 if a0 >= 0.0 else 0.35), 0.0, 0.0, 0.0)
    if str(opt_type).startswith("o1"):
        a0 = float(av[0])
        return (a0 * (1.0 if a0 >= 0.0 else 0.35), 0.0, 0.0, 0.0)
    a_t = float(av[0])
    a_r = float(av[1]) if av.size > 1 else 0.0
    a_g = float(av[2]) if av.size > 2 else 0.0
    return (0.0, a_t * (10.0 if a_t >= 0.0 else 6.0), a_r, a_g)


def train_smdp_options(
    repo_dir: Path,
    data_root: Path | None = None,
    n_iters: int = 10,
    n_workers: int = 4,
    batch_scenarios: int | None = 10,
    n_steps: int = 2016,
    train_steps: int | None = 1368,
    lr: float = 2.5e-3,
    gamma_opt: float = 0.55,
    clip_eps: float = 0.20,
    beta_anchor: float = 0.015,
    kl_stop: float = 0.035,
    ppo_epochs: int = 8,
    replay_window: int = 2,
    split_mode: str = "building_fold",
    fold_id: int = 1,
    seed: int = 42,
    out_weights: Path | None = None,
    base_policy: str = "crown_v6",
    arch: str = "smdp_options_v5",
    zero_baseline: bool = True,
    climate_balance: bool = True,
    cosine_lr: bool = True,
    val_every: int | None = None,
    precomputed_val_base: dict[str, dict[str, Any]] | None = None,
    precomputed_trn_base: dict[str, dict[str, Any]] | None = None,
    cf_warmstart: bool = True,
    return_details: bool = False,
) -> Any:
    """Train Phase-Factored SMDP Options (`smdp_options_v4`/`v5`) via Stage-1 CRN Counterfactual + Stage-2 GePPO."""
    import csv
    import torch
    import torch.nn as nn

    if data_root is None:
        data_root = repo_dir
    if train_steps is None:
        train_steps = min(int(n_steps), 1368)
    else:
        train_steps = int(train_steps)
    arch = str(arch)
    is_v5 = arch == "smdp_options_v5"

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    SMDPOptionTorchPolicy = _build_smdp_torch_policy_cls(arch=arch)
    all_scens = sorted([p.parent for p in (data_root / "smart_buildings" / "training_scenarios").rglob("config.gin")])
    train_scens, val_scens = _select_train_val_scenarios(all_scens, split_mode=split_mode, fold_id=fold_id)
    base_key = str(base_policy)
    base_cls = BASE_POLICY_MAP.get(base_key, NextGenCrownV4Policy or NextGenApexV3CleanBasePolicy)

    if out_weights is None:
        out_weights = repo_dir / "hierarchical_ppo_weights.json"
    out_dir = out_weights.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "rl_train_log.txt"
    val_csv_path = out_dir / "rl_val_details.csv"
    opt_csv_path = out_dir / "rl_option_decisions_val.csv"
    snap_csv_path = out_dir / "rl_snapshot_decisions.csv"
    log_path.write_text("", encoding="utf-8")

    def _log(msg: str):
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    model = SMDPOptionTorchPolicy(seed=seed, arch=arch).to(device)
    head_keys = tuple(model.heads.keys())
    n_params = sum(p.numel() for p in model.parameters())
    _log(
        f"Phase-Factored SMDP ({arch} | Base={base_cls.name}, params={n_params}) | device={device} "
        f"| split={split_mode}(f{fold_id}) | train={len(train_scens)} scens ({train_steps}s) "
        f"| val={len(val_scens)} scens ({n_steps}s) | lr={lr:.4g} | zero_base={zero_baseline} "
        f"| clim_bal={climate_balance} | cosine_lr={cosine_lr} | cf_warm={cf_warmstart}"
    )

    mp_method = "fork" if os.name != "nt" else "spawn"
    ctx = multiprocessing.get_context(mp_method)

    # Save strict Zero-Init identity weights initially (0.000000 bit-for-bit Base parity)
    best_weights = model.export_numpy(zero_init_identity=True)
    out_weights.write_text(json.dumps(best_weights, separators=(",", ":")), encoding="utf-8")

    def _scen_label(p: Path) -> str:
        return f"{p.parts[-2]}/{p.parts[-1]}"

    cand_roots = [out_dir, Path(data_root), Path("/kaggle/working")]
    if Path("/kaggle/input").exists():
        cand_roots.extend(sorted([p for p in Path("/kaggle/input").iterdir() if p.is_dir()]))

    cache_fname = f"base_cache_crn_{base_key}_f{fold_id}_v{int(n_steps)}_t{int(train_steps)}.pkl.gz"
    disk_val_cache: dict[str, dict[str, Any]] | None = None
    disk_trn_cache: dict[str, dict[str, Any]] | None = None
    if precomputed_val_base is None or precomputed_trn_base is None:
        for root_c in cand_roots:
            cp = root_c / cache_fname
            if cp.exists():
                try:
                    with gzip.open(cp, "rb") as fh:
                        blob = pickle.load(fh)
                    disk_val_cache = blob.get("val_base_map")
                    disk_trn_cache = blob.get("trn_base_map")
                    _log(f"Loaded CRN Base disk cache from {cp}")
                    break
                except Exception:
                    pass

    eff_val_cache = precomputed_val_base if precomputed_val_base is not None else disk_val_cache
    eff_trn_cache = precomputed_trn_base if precomputed_trn_base is not None else disk_trn_cache

    # --- Step 0a: Exact Deterministic Base Reference on Unseen Validation Buildings ---
    t0 = time.time()
    val_needed = [s for s in val_scens if not (eff_val_cache and _scen_label(s) in eff_val_cache)]
    base_val_map: dict[str, dict[str, Any]] = {}
    if eff_val_cache:
        for s in val_scens:
            lb = _scen_label(s)
            if lb in eff_val_cache:
                base_val_map[lb] = eff_val_cache[lb]
    if val_needed:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            val_base_tasks = [
                (str(s), str(repo_dir), str(data_root), None, None, int(n_steps), True, 0, base_key)
                for s in val_needed
            ]
            for r in ex.map(_smdp_rollout_worker, val_base_tasks):
                base_val_map[r["scenario"]] = r
    val_base_res = [base_val_map[_scen_label(s)] for s in val_scens]
    base_val = float(np.mean([r["total_r"] for r in val_base_res]))
    best_val = base_val
    latest_val = base_val
    best_iter = 0
    best_summary: dict[str, Any] = {
        "wins": 0, "losses": 0, "worst_d": 0.0,
        "mean_pre_h": 0.0, "mean_tank_K": 0.0, "mean_rel_u": 0.0, "mean_grd_u": 0.0,
    }
    cache_tag = "CACHED" if not val_needed else f"{time.time()-t0:.1f}s"
    _log(f"[Iter 00a | VAL BASE {base_cls.name}] val_mean_{n_steps} = {base_val:.4f} ({cache_tag})")
    for r in val_base_res:
        _log(f"    {r['scenario']:30s}: {r['total_r']:8.4f}")

    # --- Step 0b: Exact Deterministic Base Control-Variate Cache on Training Buildings ---
    t_tb = time.time()
    trn_needed = [s for s in train_scens if not (eff_trn_cache and _scen_label(s) in eff_trn_cache)]
    base_trn_map: dict[str, dict[str, Any]] = {}
    if eff_trn_cache:
        for s in train_scens:
            lb = _scen_label(s)
            if lb in eff_trn_cache:
                base_trn_map[lb] = eff_trn_cache[lb]
    if trn_needed:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            trn_base_tasks = [
                (str(s), str(repo_dir), str(data_root), None, None, int(train_steps), True, 0, base_key)
                for s in trn_needed
            ]
            for r in ex.map(_smdp_rollout_worker, trn_base_tasks):
                base_trn_map[r["scenario"]] = r
    trn_base_res = [base_trn_map[_scen_label(s)] for s in train_scens]
    trn_cache_tag = "CACHED" if not trn_needed else f"{time.time()-t_tb:.1f}s"
    _log(
        f"[Iter 00b | TRAIN CONTROL-VARIATE CACHE] {len(trn_base_res)} train scens "
        f"(mean={np.mean([r['total_r'] for r in trn_base_res]):.4f}) [{trn_cache_tag}]"
    )
    if (val_needed or trn_needed) and precomputed_val_base is None and precomputed_trn_base is None:
        cache_out = out_dir / cache_fname
        try:
            with gzip.open(cache_out, "wb", compresslevel=3) as fh:
                pickle.dump({"val_base_map": base_val_map, "trn_base_map": base_trn_map}, fh)
            _log(f"  Saved Base disk cache to {cache_out} ({cache_out.stat().st_size:,} bytes)")
        except Exception:
            pass

    train_by_clim: dict[str, list[Path]] = {}
    for s in train_scens:
        train_by_clim.setdefault(s.name.split("_")[0], []).append(s)
    clim_keys = sorted(train_by_clim.keys())
    n_batch = int(batch_scenarios) if batch_scenarios is not None else max(int(n_workers), 2 * len(clim_keys))
    n_batch = max(1, min(n_batch, len(train_scens)))
    py_rng = random.Random(seed)

    # Build alternating complementary halves so every 2 iterations cover 100% of all 20 train scenarios
    half_queue: list[list[Path]] = []

    def _next_stratified_batch() -> list[Path]:
        nonlocal half_queue
        if len(train_scens) == 20 and n_batch == 10 and len(clim_keys) == 5:
            if not half_queue:
                h_a, h_b = [], []
                for c in clim_keys:
                    pool = list(train_by_clim[c])
                    py_rng.shuffle(pool)
                    h_a.extend(pool[:2])
                    h_b.extend(pool[2:4])
                half_queue.extend([h_a, h_b])
            return half_queue.pop(0)
        chosen: list[Path] = []
        if n_batch >= len(clim_keys):
            per_c = max(1, n_batch // len(clim_keys))
            for c in clim_keys:
                pool = train_by_clim[c]
                chosen.extend(py_rng.sample(pool, k=min(per_c, len(pool))))
            rem = [s for s in train_scens if s not in chosen]
            extra = min(n_batch - len(chosen), len(rem))
            if extra > 0:
                chosen.extend(py_rng.sample(rem, k=extra))
        else:
            chosen = py_rng.sample(train_scens, k=min(n_batch, len(train_scens)))
        return chosen

    probe_scens = [s for s in val_scens if s.name.startswith("fairbanks")][:1] + [
        s for s in val_scens if s.name.startswith("denver")
    ][:1]
    if not probe_scens:
        probe_scens = val_scens[:2]

    val_detail_rows: list[dict[str, Any]] = []
    val_opt_rows: list[dict[str, Any]] = []
    snap_probe_rows: list[dict[str, Any]] = []
    last_probed_iter = 0

    def _run_snapshot_probe(tag: str, w_cand: dict[str, Any]):
        if n_steps < 300 or not probe_scens:
            return
        t_sp = time.time()
        p_roll = min(720, int(n_steps))
        p_tasks = [(str(s), str(repo_dir), str(data_root), w_cand, p_roll, 54, MACRO_STEPS, base_key) for s in probe_scens]
        with ProcessPoolExecutor(max_workers=min(len(p_tasks), n_workers), mp_context=ctx) as ex:
            out_lists = list(ex.map(_eval_val_snapshots_worker, p_tasks))
        _log(f"  [SMDP Snapshot X-Ray @ {tag}] ({time.time()-t_sp:.1f}s):")
        for rlist in out_lists:
            for row in rlist:
                row["tag"] = tag
                snap_probe_rows.append(row)
                _log(
                    f"    {row['scenario']:28s} | {row['position']:16s} ({row['horizon_m']:3d}m) | "
                    f"pre={row['precond_h']:+.3f}h tank={row['tank_bias_K']:+.2f}K rel={row['ahu_relax']:.3f} "
                    f"grd={row.get('guard_u', 0.0):.3f} | d_r={row['delta_r']:+.4f} d_cmf={row['delta_cmf']:+.4f}"
                )
        if snap_probe_rows:
            with snap_csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(snap_probe_rows[0].keys()))
                writer.writeheader()
                writer.writerows(snap_probe_rows)

    def _run_val_gate(tag: str, it_num: int, w_cand: dict[str, Any], run_snapshot_xray: bool = False) -> float:
        nonlocal best_val, best_weights, latest_val, best_iter, best_summary, last_probed_iter
        t_v = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            val_tasks = [
                (str(s), str(repo_dir), str(data_root), w_cand, None, int(n_steps), True, 0, base_key)
                for s in val_scens
            ]
            val_res = list(ex.map(_smdp_rollout_worker, val_tasks))

        val_mean = float(np.mean([r["total_r"] for r in val_res]))
        latest_val = val_mean
        diffs = [r["total_r"] - base_val_map[r["scenario"]]["total_r"] for r in val_res]
        total_dcmf = float(sum(float(np.sum(r["step_cmf"] - base_val_map[r["scenario"]]["step_cmf"])) for r in val_res))
        gain_vs_base = val_mean - base_val
        worst_d = float(min(diffs)) if diffs else 0.0
        wins = sum(1 for d in diffs if d > 1e-5)
        losses = sum(1 for d in diffs if d < -1e-5)
        _log(
            f"  >>> [{tag}] VAL OOF ({len(val_scens)} unseen scens): {val_mean:.4f} "
            f"| gain_vs_{base_cls.name}={gain_vs_base:+.4f} | d_cmf={total_dcmf:+.4f} | W/L={wins}/{losses} | worst={worst_d:+.4f} ({time.time()-t_v:.1f}s)"
        )

        ph_agg: dict[str, dict[str, float]] = {}
        total_passive_dr = 0.0
        total_passive_dcmf = 0.0
        all_pre, all_tnk, all_rel, all_grd = [], [], [], []
        for r in val_res:
            b_ref = base_val_map[r["scenario"]]
            d_s = float(r["total_r"] - b_ref["total_r"])
            evs_tel, p_dr, p_dcmf = compute_telescoping_smdp_returns(
                r["events"], r["step_r"], r["step_cmf"], b_ref["step_r"], b_ref["step_cmf"], gamma_opt=gamma_opt
            )
            total_passive_dr += p_dr
            total_passive_dcmf += p_dcmf

            pre_list, tnk_list, rel_list, grd_list = [], [], [], []
            for ev in evs_tel:
                ph_h, tk_k, rl_u, gd_u = _phys_action_summary(ev["opt_type"], ev["act"])
                m_ev = ev["mask"]
                if str(ev["opt_type"]).startswith("o1") and m_ev[0] > 0.5:
                    pre_list.append(ph_h)
                    all_pre.append(ph_h)
                elif ev["opt_type"] in ("o2", "o2_morn", "o2_peak", "o3"):
                    if m_ev[0] > 0.5:
                        tnk_list.append(tk_k)
                        all_tnk.append(tk_k)
                    if m_ev.size > 1 and m_ev[1] > 0.5:
                        rel_list.append(rl_u)
                        all_rel.append(rl_u)
                    if m_ev.size > 2 and m_ev[2] > 0.5:
                        grd_list.append(gd_u)
                        all_grd.append(gd_u)

                pt = ev["phase_tag"]
                acc = ph_agg.setdefault(
                    pt,
                    {"n": 0.0, "dr": 0.0, "dcmf": 0.0, "pre": 0.0, "n_pre": 0.0, "tnk": 0.0, "n_tnk": 0.0, "rel": 0.0, "n_rel": 0.0, "grd": 0.0, "n_grd": 0.0},
                )
                acc["n"] += 1.0
                acc["dr"] += float(ev["dr"])
                acc["dcmf"] += float(ev["dcmf"])
                if str(ev["opt_type"]).startswith("o1") and m_ev[0] > 0.5:
                    acc["pre"] += ph_h
                    acc["n_pre"] += 1.0
                elif ev["opt_type"] in ("o2", "o2_morn", "o2_peak", "o3"):
                    if m_ev[0] > 0.5:
                        acc["tnk"] += tk_k
                        acc["n_tnk"] += 1.0
                    if m_ev.size > 1 and m_ev[1] > 0.5:
                        acc["rel"] += rl_u
                        acc["n_rel"] += 1.0
                    if m_ev.size > 2 and m_ev[2] > 0.5:
                        acc["grd"] += gd_u
                        acc["n_grd"] += 1.0

                val_opt_rows.append({
                    "tag": tag,
                    "scenario": r["scenario"],
                    "phase_tag": pt,
                    "day_idx": ev["day_idx"],
                    "t_start": ev["t_start"],
                    "acct_end": ev["acct_end"],
                    "precond_h": round(ph_h, 4),
                    "tank_K": round(tk_k, 3),
                    "relax_u": round(rl_u, 4),
                    "guard_u": round(gd_u, 4),
                    "dr": round(float(ev["dr"]), 5),
                    "dcmf": round(float(ev["dcmf"]), 5),
                })

            m_pre = float(np.mean(pre_list)) if pre_list else 0.0
            m_tnk = float(np.mean(tnk_list)) if tnk_list else 0.0
            m_rel = float(np.mean(rel_list)) if rel_list else 0.0
            m_grd = float(np.mean(grd_list)) if grd_list else 0.0
            val_detail_rows.append({
                "tag": tag,
                "scenario": r["scenario"],
                "base_r": round(float(b_ref["total_r"]), 5),
                "rl_r": round(float(r["total_r"]), 5),
                "delta_r": round(d_s, 5),
                "mean_precond_h": round(m_pre, 4),
                "mean_tank_K": round(m_tnk, 3),
                "mean_relax_u": round(m_rel, 4),
                "mean_guard_u": round(m_grd, 4),
            })
            _log(
                f"      {r['scenario']:28s}: d_r={d_s:+.4f} | pre={m_pre:+.3f}h tank={m_tnk:+.2f}K rel={m_rel:.3f} grd={m_grd:.3f}"
            )

        if ph_agg:
            _log("    [SMDP Telescoping Option Diagnostics across unseen scenarios]")
            for ph_k in sorted(ph_agg):
                d = ph_agg[ph_k]
                m_pre = d["pre"] / max(d["n_pre"], 1.0)
                m_tnk = d["tnk"] / max(d["n_tnk"], 1.0)
                m_rel = d["rel"] / max(d["n_rel"], 1.0)
                m_grd = d["grd"] / max(d["n_grd"], 1.0)
                _log(
                    f"      {ph_k:16s} ({int(d['n']):3d} opts): sum_dr={d['dr']:+.4f} sum_dcmf={d['dcmf']:+.4f} "
                    f"| pre={m_pre:+.3f}h tank={m_tnk:+.2f}K rel={m_rel:.3f} grd={m_grd:.3f}"
                )
            _log(f"      {'P0_PASSIVE':16s} (  -     ): sum_dr={total_passive_dr:+.4f} sum_dcmf={total_passive_dcmf:+.4f}")

        if val_detail_rows:
            with val_csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(val_detail_rows[0].keys()))
                writer.writeheader()
                writer.writerows(val_detail_rows)
        if val_opt_rows:
            with opt_csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(val_opt_rows[0].keys()))
                writer.writeheader()
                writer.writerows(val_opt_rows)

        cand_score = val_mean - 0.25 * max(0.0, -worst_d)
        best_score = best_val - 0.25 * max(0.0, -float(best_summary.get("worst_d", 0.0)))
        is_best = (
            (cand_score > best_score + 1e-6)
            and (worst_d >= -0.005)
            and (wins >= losses + 2)
            and (total_dcmf >= -0.003)
        )
        if is_best:
            best_val = val_mean
            best_iter = it_num
            best_weights = w_cand
            best_summary = {
                "wins": wins,
                "losses": losses,
                "worst_d": worst_d,
                "mean_pre_h": float(np.mean(all_pre)) if all_pre else 0.0,
                "mean_tank_K": float(np.mean(all_tnk)) if all_tnk else 0.0,
                "mean_rel_u": float(np.mean(all_rel)) if all_rel else 0.0,
                "mean_grd_u": float(np.mean(all_grd)) if all_grd else 0.0,
            }
            out_weights.write_text(json.dumps(best_weights, separators=(",", ":")), encoding="utf-8")
            _log(f"  >>> NEW BEST saved to {out_weights} ({out_weights.stat().st_size:,} bytes)")

        if run_snapshot_xray:
            _run_snapshot_probe(tag, w_cand)
            last_probed_iter = it_num
        return val_mean

    # --- Step 0c: Stage-1 CRN Counterfactual Multi-Arm Direct Policy Learning ---
    ref_model = None
    if cf_warmstart and is_v5 and int(n_steps) >= 300 and int(train_steps) >= 300 and len(train_scens) > 0:
        cf_steps = min(int(train_steps), 1045)
        cf_cache_fname = f"cf_oracle_crn3_{base_key}_f{fold_id}_t{cf_steps}.pkl.gz"
        cf_records: list[dict[str, Any]] | None = None
        for root_c in cand_roots:
            cp_cf = root_c / cf_cache_fname
            if cp_cf.exists():
                try:
                    with gzip.open(cp_cf, "rb") as fh:
                        cf_records = pickle.load(fh)
                    _log(f"Loaded Stage-1 Counterfactual cache from {cp_cf} ({len(cf_records)} states)")
                    break
                except Exception:
                    cf_records = None
        t_cf = time.time()
        if cf_records is None:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                cf_tasks = [
                    (str(s), str(repo_dir), str(data_root), int(cf_steps), base_key, arch)
                    for s in train_scens
                ]
                cf_lists = list(ex.map(_smdp_cf_oracle_worker, cf_tasks))
            cf_records = [rec for sub in cf_lists for rec in sub]
            try:
                cf_out = out_dir / cf_cache_fname
                with gzip.open(cf_out, "wb", compresslevel=3) as fh:
                    pickle.dump(cf_records, fh)
                _log(f"  Saved Stage-1 Counterfactual cache to {cf_out} ({cf_out.stat().st_size:,} bytes)")
            except Exception:
                pass
        _log(
            f"[Iter 00c | STAGE-1 COUNTERFACTUAL MULTI-ARM DIRECT POLICY LEARNING] "
            f"{len(cf_records)} states ({time.time()-t_cf:.1f}s)"
        )
        _fit_smdp_counterfactual_policy(model, cf_records, device=device, steps=320, lr_cf=0.015, log_fn=_log)
        ref_model = copy.deepcopy(model).eval()
        for p_ref in ref_model.parameters():
            p_ref.requires_grad_(False)
        _run_val_gate("Stage1_CF", -1, model.export_numpy(zero_init_identity=False), run_snapshot_xray=True)

    # Separate Adam optimizer per independent SMDP Option head (Stage 2 Closed-Loop Fine-Tuning)
    opts = {k: torch.optim.Adam(model.heads[k].parameters(), lr=lr, eps=1e-5) for k in head_keys}
    if ref_model is not None:
        sig_sym_0, sig_sym_end = 0.18, 0.09
        sig_rel_0, sig_rel_end = 0.55, 0.25
    else:
        sig_sym_0, sig_sym_end = 0.32, 0.16
        sig_rel_0 = 1.35 if is_v5 else 1.15
        sig_rel_end = 0.60 if is_v5 else 0.55
    if is_v5:
        sigma0_map = {
            "o1_day1": np.array([sig_sym_0], dtype=np.float32),
            "o1_lrn": np.array([sig_sym_0], dtype=np.float32),
            "o2_morn": np.array([sig_sym_0, sig_rel_0, sig_rel_0], dtype=np.float32),
            "o2_peak": np.array([sig_sym_0, sig_rel_0, sig_rel_0], dtype=np.float32),
            "o3": np.array([sig_sym_0, sig_rel_0, sig_rel_0], dtype=np.float32),
        }
    else:
        sigma0_map = {
            "o1": np.array([sig_sym_0], dtype=np.float32),
            "o2": np.array([sig_sym_0, sig_rel_0], dtype=np.float32),
            "o3": np.array([sig_sym_0, sig_rel_0], dtype=np.float32),
        }
    replay_batches: list[list[dict[str, Any]]] = []
    if val_every is None:
        val_every = 5 if n_iters >= 10 else (4 if n_iters >= 8 else max(1, n_iters // 2))
    else:
        val_every = max(1, int(val_every))

    for it in range(1, n_iters + 1):
        t_it = time.time()
        frac = float(it - 1) / max(float(n_iters - 1), 1.0)
        sig_sym = sig_sym_0 * (1.0 - frac) + sig_sym_end * frac
        sig_rel = sig_rel_0 * (1.0 - frac) + sig_rel_end * frac
        if cosine_lr and n_iters > 1:
            lr_now = float(lr) * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * float(it - 1) / float(n_iters))))
            for opt_adam in opts.values():
                for pg in opt_adam.param_groups:
                    pg["lr"] = lr_now

        if is_v5:
            cur_std_map = {
                "o1_day1": np.array([sig_sym], dtype=np.float32),
                "o1_lrn": np.array([sig_sym], dtype=np.float32),
                "o2_morn": np.array([sig_sym, sig_rel, sig_rel], dtype=np.float32),
                "o2_peak": np.array([sig_sym, sig_rel, sig_rel], dtype=np.float32),
                "o3": np.array([sig_sym, sig_rel, sig_rel], dtype=np.float32),
            }
        else:
            cur_std_map = {
                "o1": np.array([sig_sym], dtype=np.float32),
                "o2": np.array([sig_sym, sig_rel], dtype=np.float32),
                "o3": np.array([sig_sym, sig_rel], dtype=np.float32),
            }

        batch_scens = _next_stratified_batch()
        w_roll = model.export_numpy(zero_init_identity=False)
        tasks = [
            (str(s), str(repo_dir), str(data_root), w_roll, cur_std_map, int(train_steps), False, seed + it * 100 + i, base_key)
            for i, s in enumerate(batch_scens)
        ]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            trajs = list(ex.map(_smdp_rollout_worker, tasks))

        iter_events: list[dict[str, Any]] = []
        trn_dr_list: list[float] = []
        for tr in trajs:
            b_ref = base_trn_map[tr["scenario"]]
            trn_dr_list.append(float(tr["total_r"] - b_ref["total_r"]))
            evs_tel, _, _ = compute_telescoping_smdp_returns(
                tr["events"], tr["step_r"], tr["step_cmf"], b_ref["step_r"], b_ref["step_cmf"], gamma_opt=gamma_opt
            )
            for ev in evs_tel:
                ev["scenario_name"] = tr["scenario"]
            iter_events.extend(evs_tel)

        replay_batches.append(iter_events)
        if len(replay_batches) > max(1, int(replay_window)):
            replay_batches.pop(0)
        pool_events = [ev for sub in replay_batches for ev in sub]

        # Soft per-scenario RMS scale balancing so extreme-magnitude cold buildings cannot drown warm climates
        scen_vals: dict[str, list[float]] = {}
        for ev in pool_events:
            scen_vals.setdefault(str(ev.get("scenario_name", "")), []).append(float(ev["dG"]))
        scen_weight_map: dict[str, float] = {}
        for sn, vals in scen_vals.items():
            if climate_balance and vals:
                arr_v = np.asarray(vals, dtype=np.float64)
                rms_s = float(np.sqrt(np.mean(arr_v ** 2)))
                scen_weight_map[sn] = 1.0 / math.sqrt(max(rms_s, 0.015))
            else:
                scen_weight_map[sn] = 1.0

        # Per-Option, Per-Factor Clipped GePPO + Exact Reference KL Anchor + Zero-Baseline RMS
        kl_report: dict[str, float] = {k: 0.0 for k in head_keys}
        cnt_report: dict[str, int] = {k: 0 for k in head_keys}

        for opt_k in head_keys:
            evs_k = [ev for ev in pool_events if ev["opt_type"] == opt_k]
            cnt_report[opt_k] = len(evs_k)
            if not evs_k:
                continue

            x_t = torch.tensor(np.stack([ev["x"] for ev in evs_k]), dtype=torch.float32, device=device)
            u_t = torch.tensor(np.stack([ev["u"] for ev in evs_k]), dtype=torch.float32, device=device)
            m_t = torch.tensor(np.stack([ev["mask"] for ev in evs_k]), dtype=torch.float32, device=device)
            b_mu_t = torch.tensor(np.stack([ev["behav_mu"] for ev in evs_k]), dtype=torch.float32, device=device)
            b_std_t = torch.tensor(np.stack([ev["behav_std"] for ev in evs_k]), dtype=torch.float32, device=device)
            dg_t = torch.tensor([ev["dG"] for ev in evs_k], dtype=torch.float32, device=device)
            w_all_t = torch.tensor(
                [scen_weight_map.get(str(ev.get("scenario_name", "")), 1.0) for ev in evs_k],
                dtype=torch.float32,
                device=device,
            )

            cur_std_t = torch.tensor(cur_std_map[opt_k], dtype=torch.float32, device=device)
            sig0_t = torch.tensor(sigma0_map[opt_k], dtype=torch.float32, device=device)
            n_ch = u_t.shape[1]

            model.eval()
            with torch.no_grad():
                old_mu_t, _ = model.forward_latent(opt_k, x_t)
                ref_mu_t = ref_model.forward_latent(opt_k, x_t)[0] if ref_model is not None else None
                behav_lp_t = -0.5 * ((u_t - b_mu_t) / b_std_t) ** 2 - torch.log(b_std_t)
                old_lp_t = -0.5 * ((u_t - old_mu_t) / cur_std_t) ** 2 - torch.log(cur_std_t)
                rho_ref_t = torch.clamp(torch.exp(torch.clamp(old_lp_t - behav_lp_t, -4.0, 4.0)), 0.5, 2.0)

            model.train()
            opt_adam = opts[opt_k]
            kl_k = 0.0
            ref_head_k = ref_model.heads[opt_k] if ref_model is not None else None
            for _ in range(ppo_epochs):
                opt_adam.zero_grad()
                mu_lat, mu_res = model.forward_latent(opt_k, x_t)
                loss_k = model.heads[opt_k].ridge_penalty(ref_head=ref_head_k)
                any_active = False

                for j in range(n_ch):
                    act_idx = m_t[:, j] > 0.5
                    n_act = int(act_idx.sum().item())
                    if n_act < 2:
                        loss_k = loss_k + 0.01 * (mu_res[:, j] ** 2).mean()
                        continue
                    any_active = True
                    dg_j = dg_t[act_idx]
                    w_j = w_all_t[act_idx]
                    w_j = w_j / torch.clamp(w_j.mean(), min=1e-6)
                    wdg_j = w_j * dg_j
                    if opt_k == "o1_lrn":
                        # Asymmetric risk-sensitive weighting so O1 avoids sub-zero comfort debt on cold buildings
                        wdg_j = torch.where(wdg_j < 0.0, wdg_j * 1.4, wdg_j)
                    # O1 has true zero-action baseline (dG=0 at a=0); O2/O3 inherit morning O1 debt,
                    # so mean-centering prevents constant negative carryover from pushing o2 relax negative.
                    if zero_baseline and opt_k.startswith("o1"):
                        rms_dg = torch.clamp(torch.sqrt((wdg_j ** 2).mean()), min=0.005)
                        adv_j = torch.clamp(wdg_j / rms_dg, -4.0, 4.0)
                    else:
                        std_dg = torch.clamp(wdg_j.std(unbiased=False), min=0.005)
                        adv_j = torch.clamp((wdg_j - wdg_j.mean()) / std_dg, -4.0, 4.0)

                    lp_j = -0.5 * ((u_t[act_idx, j] - mu_lat[act_idx, j]) / cur_std_t[j]) ** 2 - torch.log(cur_std_t[j])
                    ratio_j = torch.exp(torch.clamp(lp_j - behav_lp_t[act_idx, j], -4.0, 4.0))
                    r_ref_j = rho_ref_t[act_idx, j]
                    surr1 = ratio_j * adv_j
                    surr2 = torch.clamp(ratio_j, r_ref_j * (1.0 - clip_eps), r_ref_j * (1.0 + clip_eps)) * adv_j
                    p_loss_j = -torch.min(surr1, surr2).mean()
                    beta_mult = 0.45 if opt_k.startswith("o2") else (0.55 if opt_k == "o3" else 1.0)
                    anc_diff_j = (mu_lat[act_idx, j] - ref_mu_t[act_idx, j]) if ref_mu_t is not None else mu_res[act_idx, j]
                    kl_anc_j = float(beta_anchor) * beta_mult * (0.5 * (anc_diff_j ** 2) / (sig0_t[j] ** 2)).mean()
                    loss_k = loss_k + p_loss_j + kl_anc_j

                loss_k.backward()
                nn.utils.clip_grad_norm_(model.heads[opt_k].parameters(), 0.5)
                opt_adam.step()

                if not any_active:
                    break

                with torch.no_grad():
                    new_mu_t, _ = model.forward_latent(opt_k, x_t)
                    new_lp_t = -0.5 * ((u_t - new_mu_t) / cur_std_t) ** 2 - torch.log(cur_std_t)
                    kl_ch = []
                    for j in range(n_ch):
                        act_idx = m_t[:, j] > 0.5
                        if int(act_idx.sum().item()) >= 2:
                            lr_d = torch.clamp(new_lp_t[act_idx, j] - old_lp_t[act_idx, j], -4.0, 4.0)
                            kl_ch.append(float(((torch.exp(lr_d) - 1.0) - lr_d).mean().item()))
                    kl_k = float(np.mean(kl_ch)) if kl_ch else 0.0
                if kl_k > float(kl_stop):
                    break
            kl_report[opt_k] = kl_k

        buf_str = " ".join(f"{k}={cnt_report[k]}" for k in head_keys)
        kl_str = ",".join(f"{kl_report[k]:.4f}" for k in head_keys)
        _log(
            f"[Iter {it:02d}/{n_iters}] trn_d_r_vs_base={np.mean(trn_dr_list):+.4f} "
            f"| buf=({buf_str}) | kl=({kl_str}) | sig=({sig_sym:.2f},{sig_rel:.2f}) | {time.time()-t_it:.1f}s"
        )

        if (it % val_every == 0) or (it == n_iters):
            run_xray = (it == val_every) or (it == n_iters)
            _run_val_gate(f"Iter {it:02d}", it, model.export_numpy(zero_init_identity=False), run_snapshot_xray=run_xray)

    if best_val > base_val + 1e-6 and best_iter != last_probed_iter:
        _run_snapshot_probe("BEST_SAVED", best_weights)

    if return_details:
        return best_val, base_val, {
            "arch": arch,
            "base_policy": base_key,
            "base_val": base_val,
            "best_val": best_val,
            "latest_val": latest_val,
            "gain_vs_base": best_val - base_val,
            "best_iter": best_iter,
            **best_summary,
            "weights_path": str(out_weights),
            "val_base_map": base_val_map,
            "trn_base_map": base_trn_map,
        }
    return best_val, base_val


def run_rl_ablation_suite(
    repo_dir: Path,
    data_root: Path | None = None,
    out_dir: Path | None = None,
    cases: list[dict[str, Any]] | None = None,
    n_iters: int = 8,
    n_workers: int = 4,
    batch_scenarios: int = 10,
    n_steps: int = 2016,
    train_steps: int = 1080,
    lr: float = 2.5e-3,
    fold_id: int = 1,
    seed: int = 42,
):
    """Run Multi-Case RL Algorithm & Base-Pairing Ablation with Base Rollout Cache Reuse."""
    import pandas as pd

    if out_dir is None:
        out_dir = repo_dir
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = out_dir / "ablation_cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    if cases is None:
        cases = [
            {
                "name": "1_RL_v4_1_on_CrownV4",
                "base_policy": "crown_v4",
                "arch": "smdp_options_v4",
                "zero_baseline": True,
                "climate_balance": True,
                "cosine_lr": True,
                "note": "Legacy v4 3-option + Zero-Baseline RMS + Climate Balance on old Crown v4",
            },
            {
                "name": "2_RL_v5_on_CrownV4",
                "base_policy": "crown_v4",
                "arch": "smdp_options_v5",
                "zero_baseline": True,
                "climate_balance": True,
                "cosine_lr": True,
                "note": "SMDP v5 (split o1 + POMDP Occ/Noise + comfort_guard) on Crown v4 (cached base)",
            },
            {
                "name": "3_RL_v5_on_CrownV5",
                "base_policy": "crown_v5",
                "arch": "smdp_options_v5",
                "zero_baseline": True,
                "climate_balance": True,
                "cosine_lr": True,
                "note": "SMDP v5 paired with Crown v5 (v4 + H1b adaptive cold-start)",
            },
            {
                "name": "4_RL_v5_on_CrownV6",
                "base_policy": "crown_v6",
                "arch": "smdp_options_v5",
                "zero_baseline": True,
                "climate_balance": True,
                "cosine_lr": True,
                "note": "SMDP v5 paired with Crown v6 (v5 + Thermal OccSense)",
            },
        ]

    base_cache_val: dict[str, dict[str, dict[str, Any]]] = {}
    base_cache_trn: dict[str, dict[str, dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    v4_ref_val: float | None = None
    best_overall_val = -1e18
    best_overall_meta: dict[str, Any] | None = None

    for idx, cfg in enumerate(cases, 1):
        cname = str(cfg["name"])
        bpol = str(cfg.get("base_policy", "crown_v6"))
        arch = str(cfg.get("arch", "smdp_options_v5"))
        cdir = cases_dir / cname
        cdir.mkdir(parents=True, exist_ok=True)
        wpath = cdir / "hierarchical_ppo_weights.json"
        print("\n" + "=" * 96, flush=True)
        print(f"[RL ABLATION {idx}/{len(cases)}] {cname} | Base={bpol} | Arch={arch}", flush=True)
        print(f"  {cfg.get('note', '')}", flush=True)
        print("=" * 96, flush=True)

        t_c = time.time()
        best_v, base_v, det = train_smdp_options(
            repo_dir=repo_dir,
            data_root=data_root,
            n_iters=int(cfg.get("n_iters", n_iters)),
            n_workers=n_workers,
            batch_scenarios=batch_scenarios,
            n_steps=n_steps,
            train_steps=train_steps,
            lr=float(cfg.get("lr", lr)),
            fold_id=fold_id,
            seed=seed,
            out_weights=wpath,
            base_policy=bpol,
            arch=arch,
            zero_baseline=bool(cfg.get("zero_baseline", True)),
            climate_balance=bool(cfg.get("climate_balance", True)),
            cosine_lr=bool(cfg.get("cosine_lr", True)),
            precomputed_val_base=base_cache_val.get(bpol),
            precomputed_trn_base=base_cache_trn.get(bpol),
            return_details=True,
        )
        base_cache_val[bpol] = det["val_base_map"]
        base_cache_trn[bpol] = det["trn_base_map"]
        if bpol == "crown_v4" and v4_ref_val is None:
            v4_ref_val = base_v

        row = {
            "case": cname,
            "base_policy": bpol,
            "arch": arch,
            "zero_baseline": bool(cfg.get("zero_baseline", True)),
            "climate_balance": bool(cfg.get("climate_balance", True)),
            "base_val": round(base_v, 5),
            "best_rl_val": round(best_v, 5),
            "latest_rl_val": round(det["latest_val"], 5),
            "rl_gain_vs_own_base": round(best_v - base_v, 5),
            "gain_vs_crown_v4": (round(best_v - v4_ref_val, 5) if v4_ref_val is not None else float("nan")),
            "best_iter": int(det["best_iter"]),
            "W/L_vs_base": f"{det['wins']}/{det['losses']}",
            "worst_scen": round(float(det["worst_d"]), 5),
            "mean_pre_h": round(float(det["mean_pre_h"]), 4),
            "mean_tank_K": round(float(det["mean_tank_K"]), 3),
            "mean_rel_u": round(float(det["mean_rel_u"]), 4),
            "mean_grd_u": round(float(det["mean_grd_u"]), 4),
            "wall_s": round(time.time() - t_c, 1),
        }
        rows.append(row)
        df_sum = pd.DataFrame(rows)
        df_sum.to_csv(out_dir / "ablation_rl_summary.csv", index=False)

        if best_v > best_overall_val:
            best_overall_val = best_v
            best_overall_meta = {**row, "weights_path": str(wpath)}
            (out_dir / "hierarchical_ppo_weights.json").write_text(wpath.read_text(encoding="utf-8"), encoding="utf-8")
            (out_dir / "best_ablation_meta.json").write_text(json.dumps(best_overall_meta, indent=2), encoding="utf-8")

    df_final = pd.DataFrame(rows)
    print("\n" + "=" * 112, flush=True)
    print("[TONG HOP ABLATION RL THUAT TOAN x BASE POLICY TREN FOLD-1 VAL (10 UNSEEN SCENS, 2016 STEPS)]", flush=True)
    print("=" * 112, flush=True)
    print(df_final.to_string(index=False), flush=True)
    if best_overall_meta is not None:
        print(f"\n>>> OVERALL WINNER: {best_overall_meta['case']} (val={best_overall_meta['best_rl_val']:.5f}) saved to {out_dir / 'hierarchical_ppo_weights.json'}", flush=True)
    return df_final


def train_hierarchical_ppo(
    repo_dir: Path,
    data_root: Path | None = None,
    n_iters: int = 10,
    n_workers: int = 8,
    batch_scenarios: int | None = None,
    n_steps: int = 2016,
    train_steps: int | None = 1368,
    macro_steps: int = MACRO_STEPS,
    lr: float = 2.5e-3,
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 8,
    split_mode: str = "building_fold",
    fold_id: int = 1,
    seed: int = 42,
    out_weights: Path | None = None,
    base_policy: str = "crown_v6",
    warmup_from_snapshots: bool = False,
    warm_rollout_steps: int = 1152,
    warm_horizon: int = 36,
    framework: str = "smdp_options",
    arch: str = "smdp_options_v5",
    zero_baseline: bool = True,
    climate_balance: bool = True,
    cosine_lr: bool = True,
    gamma_opt: float = 0.55,
    beta_anchor: float = 0.015,
    kl_stop: float = 0.035,
):
    """Unified RL Trainer Entrypoint — defaults to theoretically grounded & unlocked `smdp_options_v5`."""
    del macro_steps, gamma, gae_lambda, warmup_from_snapshots, warm_rollout_steps, warm_horizon, framework
    lr_eff = float(lr) if float(lr) >= 5e-4 else 2.5e-3
    return train_smdp_options(
        repo_dir=repo_dir,
        data_root=data_root,
        n_iters=n_iters,
        n_workers=n_workers,
        batch_scenarios=batch_scenarios,
        n_steps=n_steps,
        train_steps=train_steps,
        lr=lr_eff,
        gamma_opt=gamma_opt,
        clip_eps=clip_eps,
        beta_anchor=beta_anchor,
        kl_stop=kl_stop,
        ppo_epochs=ppo_epochs,
        split_mode=split_mode,
        fold_id=fold_id,
        seed=seed,
        out_weights=out_weights,
        base_policy=base_policy,
        arch=arch,
        zero_baseline=zero_baseline,
        climate_balance=climate_balance,
        cosine_lr=cosine_lr,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-scenarios", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--train-steps", type=int, default=1368)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--gamma-opt", type=float, default=0.55)
    ap.add_argument("--beta-anchor", type=float, default=0.015)
    ap.add_argument("--kl-stop", type=float, default=0.035)
    ap.add_argument("--split", choices=["building_fold", "scenario"], default="building_fold")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--base-policy", choices=sorted(BASE_POLICY_MAP.keys()), default="crown_v6")
    ap.add_argument("--arch", choices=["smdp_options_v5", "smdp_options_v4"], default="smdp_options_v5")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_smdp_options(
        repo_dir=Path(__file__).resolve().parent,
        n_iters=args.iters,
        n_workers=args.workers,
        batch_scenarios=args.batch_scenarios,
        n_steps=args.steps,
        train_steps=args.train_steps,
        lr=args.lr,
        gamma_opt=args.gamma_opt,
        beta_anchor=args.beta_anchor,
        kl_stop=args.kl_stop,
        split_mode=args.split,
        fold_id=args.fold,
        seed=args.seed,
        base_policy=args.base_policy,
        arch=args.arch,
    )

