"""Entity-Factored Active-Masked Hierarchical Residual RL (2-Stage: Snapshot Warm-Start + Masked PPO).

Designed for `NextGenCrownV4Policy` (Public LB `0.00971`) grounded in the 4-table Kaggle Verification Audit:
- Low-level 5-min controller: `NextGenCrownV4Policy` (`2R2C ARX` + `Online 8-Feat RLS` + `CtrlY` Group RLS +
  `262 K` setback + `-8 K` drift clip + 5% Economizer + Hot-Night Gentle Ramp + `0.80` response prior +
  True Zero-Burner `310 K` Free-Coast + Tank-vs-ASHP + `5-Step Hard-Shielded MPC`).
- High-level Supervisory Layer 3 (`hold = 6` steps = 30 min, 100% Pure-NumPy `< 100 KB`, `0 PyTorch` at inference):
  * `zone_net` (`Z x 10 -> 24`): per-zone comfort margins, `T_slow - T`, `free_drift`, `OAT - T`, `theta[:, 5]`,
    `model_error`, `log(area)`, online RLS residual, violation flag, `[mean, max]` pooled per AHU & globally.
  * `ahu_net` (`K x 9 + 48 -> 32 -> 1`): includes `CtrlY` group convergence (`_n_heat`, `_ctrly_heat_rate`,
    `_y_started`) -> outputs positive-Oracle **Internal-Margin & EOD Coast Relaxation** `rl_ahu_relax_k in [0, 1]^K`
    (eliminating the always-negative band-squeezing axis proven `-0.007..-0.018` in `[BANG 3B]`).
  * `plant_net` (`16 + 48 + 64 -> 48 -> 32 -> 2`): includes true weekday flag, weekend-corrected TOU price (`0` on
    Sat/Sun), and realized pump differential pressure `_last_pump_dp` -> outputs `[rl_precond_delta_h, rl_tank_bias_k]`.
- **Active Action Masking (`compute_active_masks`)**: zeros out inactive actions during rollout & inference AND
  masks inactive dimensions out of PPO `log_prob` / `entropy`, eliminating the 70-85% dead-step gradient noise.
- **2-Stage Training Pipeline**:
  * Stage 1: Leak-free Snapshot Counterfactual Oracle Warm-Start on training buildings (learns opposite-sign
    `P1 +0.5h` vs `P2 -0.35h` preconditioning, high-pump-dp `tank +10K`, and calm-afternoon/EOD `relax` in minutes).
  * Stage 2: Active-Masked On-Policy Clipped PPO with Climate-Normalized GAE on continuous multi-day rollouts.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import multiprocessing
import os
import random
import sys
import time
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

BASE_POLICY_MAP = {
    "apex_v3": NextGenApexV3CleanBasePolicy,
}
if NextGenCrownV4Policy is not None:
    BASE_POLICY_MAP["crown_v4"] = NextGenCrownV4Policy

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


if NextGenCrownV4Policy is not None:
    class CrownV4HierarchicalRLPolicy(NextGenCrownV4Policy):
        """Deployable Pure-NumPy Active-Masked Entity-Factored Hierarchical RL Policy on NextGen Crown v4 Base.

        Uses `entity_factored_v3` positive-Oracle mapping (`ahu_relax_actions` + active masks; falls back
        gracefully to legacy `ahu_band_actions` if loaded with an `entity_factored_v2` JSON).
        """

        name = "crown_v4_hierarchical_ppo"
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


def _apply_policy_macro_action(pol, pa: np.ndarray, aa: np.ndarray, base_key: str):
    if base_key == "crown_v4" and hasattr(pol, "rl_ahu_relax_k"):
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


def _eval_val_snapshots_worker(args):
    """Capture weak-spot snapshots on one scenario once, then evaluate Base vs RL Actor decisions side-by-side."""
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
    obs, _ = env.reset()
    bldg_meta = create_building_meta_data(env, sc_path)
    aspec = env.action_spec()
    base_cls = BASE_POLICY_MAP.get(str(base_key), NextGenCrownV4Policy or NextGenApexV3CleanBasePolicy)
    pol = base_cls(bldg_meta, aspec)
    actor = EntityFactoredNumpyActor(weights_np) if weights_np is not None else None

    captured: dict[str, dict[str, Any]] = {}
    prev_oat = None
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
            if "P1_PREDAWN_DAY1" not in captured and abs(rem_open - 2.5) < 0.04:
                pos_key = "P1_PREDAWN_DAY1"
            elif (
                "P2_PREDAWN_LRN" not in captured
                and "P1_PREDAWN_DAY1" in captured
                and (st - captured["P1_PREDAWN_DAY1"]["step"] >= 240)
                and abs(rem_open - 2.5) < 0.04
            ):
                pos_key = "P2_PREDAWN_LRN"
            elif "P3_SOON_0500" not in captured and st >= 144 and soon and (not mode) and abs(rem_open - 1.0) < 0.04:
                pos_key = "P3_SOON_0500"
            elif "P4_MORN_1030" not in captured and st >= 144 and mode and abs(hr - 10.5) < 0.04:
                pos_key = "P4_MORN_1030"
            elif "P5_PEAK_1400" not in captured and st >= 144 and mode and abs(hr - 14.0) < 0.04:
                pos_key = "P5_PEAK_1400"
            elif "P6_EOD_1815" not in captured and st >= 144 and mode and abs(rem_close - 0.75) < 0.04:
                pos_key = "P6_EOD_1815"

            if pos_key is not None:
                if state_d is None:
                    state_d, prev_oat = extract_entity_macro_state(pol, obs_arr, prev_oat, macro_steps=macro_steps)
                captured[pos_key] = {
                    "step": st,
                    "hour": round(hr, 2),
                    "obs": obs_arr.copy(),
                    "pol": copy.deepcopy(pol),
                    "env": _clone_env_fast(env),
                    "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(),
                }
        act = pol.get_action(obs_arr)
        obs, _, _, _, _ = env.step(act)

    rows = []
    for pos_key, snap in sorted(captured.items()):
        b_seed = 88000 + snap["step"]
        res_pair = {}
        first_act = (0.0, 0.0, 0.0)
        for tag, use_rl in (("base", False), ("rl", True)):
            random.setstate(snap["py_rng"])
            np.random.set_state(snap["np_rng"])
            _seed_kernel_rng(b_seed)
            env_b = _clone_env_fast(snap["env"])
            pol_b = copy.deepcopy(snap["pol"])
            obs_b = snap["obs"].copy()
            prev_oat_b = None
            tot_r = tot_cmf = 0.0
            for k in range(horizon):
                if k % macro_steps == 0:
                    if use_rl and actor is not None:
                        st_b, prev_oat_b = extract_entity_macro_state(pol_b, obs_b, prev_oat_b, macro_steps=macro_steps)
                        mp, ma = compute_active_masks(pol_b, obs_b)
                        pa, aa = actor.act(st_b)
                        pa_eff, aa_eff = pa * mp, aa * ma
                        _apply_policy_macro_action(pol_b, pa_eff, aa_eff, str(base_key))
                        if k == 0:
                            first_act = (float(pa_eff[0]), float(pa_eff[1]), float(np.mean(aa_eff)))
                    else:
                        n_ahus = max(pol_b.num_ahus, 1)
                        _apply_policy_macro_action(pol_b, np.zeros(2, np.float32), np.zeros(n_ahus, np.float32), str(base_key))
                act_b = pol_b.get_action(obs_b)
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
            "p0_precond": round(first_act[0], 4),
            "p1_tank": round(first_act[1], 4),
            "ahu_relax": round(first_act[2], 4),
            "base_3h_r": round(res_pair["base"][0], 5),
            "rl_3h_r": round(res_pair["rl"][0], 5),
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


def train_hierarchical_ppo(
    repo_dir: Path,
    data_root: Path | None = None,
    n_iters: int = 15,
    n_workers: int = 8,
    batch_scenarios: int | None = None,
    n_steps: int = 2016,
    train_steps: int | None = None,
    macro_steps: int = MACRO_STEPS,
    lr: float = 1.5e-4,
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 5,
    split_mode: str = "building_fold",
    fold_id: int = 1,
    seed: int = 42,
    out_weights: Path | None = None,
    base_policy: str = "crown_v4",
    warmup_from_snapshots: bool = False,
    warm_rollout_steps: int = 1152,
    warm_horizon: int = 36,
):
    """Active-Masked Hierarchical RL Trainer with Integrated Weak-Spot Phase & Snapshot Diagnostics."""
    import csv
    import torch
    import torch.nn as nn

    if data_root is None:
        data_root = repo_dir
    if train_steps is None:
        train_steps = min(int(n_steps), 1152)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    EntityFactoredActorCritic = _build_entity_actor_critic_cls()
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
    snap_csv_path = out_dir / "rl_snapshot_decisions.csv"
    log_path.write_text("", encoding="utf-8")

    def _log(msg: str):
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    _log(
        f"Active-Masked Entity RL v3 (Base={base_cls.name}) | device={device} | split={split_mode}(f{fold_id}) "
        f"| train={len(train_scens)} scens ({train_steps}s) | val={len(val_scens)} scens ({n_steps}s) | hold={macro_steps} ({macro_steps*5}m)"
    )

    model = EntityFactoredActorCritic(macro_steps=macro_steps).to(device)
    mp_method = "fork" if os.name != "nt" else "spawn"
    ctx = multiprocessing.get_context(mp_method)
    best_weights = model.export_numpy()
    out_weights.write_text(json.dumps(best_weights, separators=(",", ":")), encoding="utf-8")

    # --- Iteration 0: Deterministic OOF Baseline on Unseen Validation Buildings ---
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        base_tasks = [
            (str(s), str(repo_dir), str(data_root), None, None, None, n_steps, macro_steps, True, 0, base_key)
            for s in val_scens
        ]
        base_res = list(ex.map(_rollout_worker, base_tasks))
    base_val = float(np.mean([r["total_r"] for r in base_res]))
    best_val = base_val
    _log(f"[Iter 00 | BASE {base_cls.name}] val_mean_{n_steps} = {base_val:.4f} ({time.time()-t0:.1f}s)")
    for r in base_res:
        _log(f"    {r['scenario']:30s}: {r['total_r']:8.4f}")

    train_by_clim: dict[str, list[Path]] = {}
    for s in train_scens:
        train_by_clim.setdefault(s.name.split("_")[0], []).append(s)
    clim_keys = sorted(train_by_clim.keys())
    n_batch = int(batch_scenarios) if batch_scenarios is not None else max(int(n_workers), 2 * len(clim_keys))
    n_batch = max(1, min(n_batch, len(train_scens)))
    rng = random.Random(seed)

    val_detail_rows: list[dict[str, Any]] = []
    snap_probe_rows: list[dict[str, Any]] = []

    # Select 2 representative unseen scenarios (cold Fairbanks + shoulder Denver) for frozen snapshot X-ray
    probe_scens = [s for s in val_scens if s.name.startswith("fairbanks")][:1] + [s for s in val_scens if s.name.startswith("denver")][:1]
    if not probe_scens:
        probe_scens = val_scens[:2]

    def _sample_climate_balanced(k_target: int) -> list[Path]:
        chosen: list[Path] = []
        if k_target >= len(clim_keys):
            per_c = max(1, k_target // len(clim_keys))
            for c in clim_keys:
                pool = train_by_clim[c]
                chosen.extend(rng.sample(pool, k=min(per_c, len(pool))))
            rem = [s for s in train_scens if s not in chosen]
            extra = min(k_target - len(chosen), len(rem))
            if extra > 0:
                chosen.extend(rng.sample(rem, k=extra))
        else:
            chosen = rng.sample(train_scens, k=min(k_target, len(train_scens)))
        return chosen

    def _run_snapshot_probe(tag: str, w_cand: dict[str, Any]):
        if n_steps < 400 or not probe_scens:
            return
        t_sp = time.time()
        p_roll = min(1152, int(n_steps))
        p_hor = 36
        p_tasks = [(str(s), str(repo_dir), str(data_root), w_cand, p_roll, p_hor, macro_steps, base_key) for s in probe_scens]
        with ProcessPoolExecutor(max_workers=min(len(p_tasks), n_workers), mp_context=ctx) as ex:
            out_lists = list(ex.map(_eval_val_snapshots_worker, p_tasks))
        _log(f"  [Snapshot X-Ray @ {tag}] ({time.time()-t_sp:.1f}s):")
        for rlist in out_lists:
            for row in rlist:
                row["tag"] = tag
                snap_probe_rows.append(row)
                _log(
                    f"    {row['scenario']:28s} | {row['position']:16s} | "
                    f"act=(pre={row['p0_precond']:+.2f}, tank={row['p1_tank']:+.2f}, rel={row['ahu_relax']:+.2f}) "
                    f"| d_r={row['delta_r']:+.4f} d_cmf={row['delta_cmf']:+.4f}"
                )
        if snap_probe_rows:
            with snap_csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(snap_probe_rows[0].keys()))
                writer.writeheader()
                writer.writerows(snap_probe_rows)

    def _run_val_gate(tag: str, w_cand: dict[str, Any], run_snapshot_xray: bool = False):
        nonlocal best_val, best_weights
        t_v = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            val_tasks = [
                (str(s), str(repo_dir), str(data_root), w_cand, None, None, n_steps, macro_steps, True, 0, base_key)
                for s in val_scens
            ]
            val_res = list(ex.map(_rollout_worker, val_tasks))
        val_mean = float(np.mean([r["total_r"] for r in val_res]))
        diffs = [r["total_r"] - b["total_r"] for r, b in zip(val_res, base_res)]
        gain_vs_base = val_mean - base_val
        worst_d = float(min(diffs)) if diffs else 0.0
        wins = sum(1 for d in diffs if d > 1e-5)
        losses = sum(1 for d in diffs if d < -1e-5)
        _log(
            f"  >>> [{tag}] VAL OOF ({len(val_scens)} unseen scens): {val_mean:.4f} "
            f"| gain_vs_{base_cls.name}={gain_vs_base:+.4f} | W/L={wins}/{losses} | worst={worst_d:+.4f} ({time.time()-t_v:.1f}s)"
        )

        # Zero-overhead Weak-Spot Phase & Action Diagnostic across all 10 unseen scenarios
        ph_agg: dict[str, dict[str, float]] = {}
        for r, b in zip(val_res, base_res):
            d_s = float(r["total_r"] - b["total_r"])
            val_detail_rows.append({
                "tag": tag,
                "scenario": r["scenario"],
                "base_r": round(float(b["total_r"]), 5),
                "rl_r": round(float(r["total_r"]), 5),
                "delta_r": round(d_s, 5),
                "mean_p0": round(float(np.mean(r["plant_actions"][:, 0])), 4),
                "mean_p1": round(float(np.mean(r["plant_actions"][:, 1])), 4),
                "mean_ahu": round(float(np.mean(r["ahu_actions"])), 4),
            })
            _log(f"      {r['scenario']:28s}: d_r={d_s:+.4f} | p0={np.mean(r['plant_actions'][:,0]):+.3f} p1={np.mean(r['plant_actions'][:,1]):+.3f} ahu={np.mean(r['ahu_actions']):+.3f}")

            for m_i, ph_tag in enumerate(r.get("macro_phases", [])):
                acc = ph_agg.setdefault(ph_tag, {"n": 0.0, "dr": 0.0, "dcmf": 0.0, "p0": 0.0, "p1": 0.0, "ahu": 0.0, "act": 0.0})
                acc["n"] += 1.0
                acc["dr"] += float(r["rewards"][m_i] - b["rewards"][m_i])
                acc["dcmf"] += float(r["macro_cmf"][m_i] - b["macro_cmf"][m_i])
                mp_m = r["plant_masks"][m_i]
                ma_m = r["ahu_masks"][m_i]
                if mp_m[0] > 0.5:
                    acc["p0"] += float(r["plant_actions"][m_i, 0])
                    acc["act"] += 1.0
                if mp_m[1] > 0.5:
                    acc["p1"] += float(r["plant_actions"][m_i, 1])
                if float(ma_m.sum()) > 0.5:
                    acc["ahu"] += float(np.mean(r["ahu_actions"][m_i]))

        if ph_agg:
            _log("    [Phase Diagnostics vs Crown v4 across 10 unseen scenarios]")
            for ph_k in sorted(ph_agg):
                d = ph_agg[ph_k]
                n_s = max(d["n"], 1.0)
                _log(
                    f"      {ph_k:16s} ({int(d['n']):4d}m): d_r={d['dr']:+.4f} d_cmf={d['dcmf']:+.4f} "
                    f"| sum_p0={d['p0']:+.2f} mean_p1={d['p1']/n_s:+.3f} mean_ahu={d['ahu']/n_s:+.3f}"
                )

        if val_detail_rows:
            with val_csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(val_detail_rows[0].keys()))
                writer.writeheader()
                writer.writerows(val_detail_rows)

        is_best = (val_mean > best_val + 1e-6) and (worst_d >= -0.08)
        if is_best:
            best_val = val_mean
            best_weights = w_cand
            out_weights.write_text(json.dumps(best_weights, separators=(",", ":")), encoding="utf-8")
            _log(f"  >>> NEW BEST saved to {out_weights} ({out_weights.stat().st_size:,} bytes)")

        if run_snapshot_xray:
            _run_snapshot_probe(tag, w_cand)
        return val_mean

    # --- Optional STAGE 1: Snapshot Counterfactual Oracle Warm-Start (Strictly on Train Buildings + Rollback Guard) ---
    if warmup_from_snapshots and n_steps >= 200:
        zero_state = copy.deepcopy(model.state_dict())
        t_w = time.time()
        warm_scens = _sample_climate_balanced(n_batch)
        w_roll = min(int(warm_rollout_steps), max(int(train_steps), 300))
        w_hor = min(int(warm_horizon), max(12, w_roll // 4))
        _log(f"[Stage 1] Collecting Counterfactual Snapshot Oracles on {len(warm_scens)} train scenarios (roll={w_roll}, hor={w_hor})...")
        w_tasks = [(str(s), str(repo_dir), str(data_root), w_roll, w_hor, macro_steps, base_key) for s in warm_scens]
        warm_samples: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = {ex.submit(_snapshot_warmstart_worker, wt): wt[0] for wt in w_tasks}
            for fut in as_completed(futs):
                warm_samples.extend(fut.result())
        pos_cnt = sum(1 for s in warm_samples if s["gain"] > 1e-4)
        w_loss = _fit_warmstart_actor(model, warm_samples, device, epochs=120)
        _log(f"[Stage 1] Distilled {len(warm_samples)} snapshots ({pos_cnt} positive-Oracle wins, mse={w_loss:.5f}) in {time.time()-t_w:.1f}s")
        if pos_cnt > 0:
            v_warm = _run_val_gate("Stage-1 WarmStart", model.export_numpy(), run_snapshot_xray=False)
            if v_warm <= base_val + 1e-6:
                model.load_state_dict(zero_state)
                _log("  >>> [Stage-1 Rollback] Warm-start did not beat Base on unseen buildings -> reset cleanly to Zero-Init!")
        else:
            model.load_state_dict(zero_state)

    # --- STAGE 2: Cross-Climate Batch-Accumulated Active-Masked PPO ---
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    for it in range(1, n_iters + 1):
        t_it = time.time()
        batch_scens = _sample_climate_balanced(n_batch)
        w_np = model.export_numpy()
        lsp_np = model.log_std_plant.detach().cpu().numpy()
        lsa_np = float(model.log_std_ahu.detach().cpu().item())
        tasks = [
            (str(s), str(repo_dir), str(data_root), w_np, lsp_np, lsa_np, train_steps, macro_steps, False, seed + it * 100 + i, base_key)
            for i, s in enumerate(batch_scens)
        ]

        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            trajs = list(ex.map(_rollout_worker, tasks))

        model.eval()
        traj_tensors = []
        values_list = []
        with torch.no_grad():
            for tr in trajs:
                zx = torch.tensor(tr["zone_states"], dtype=torch.float32, device=device)
                ax = torch.tensor(tr["ahu_states"], dtype=torch.float32, device=device)
                px = torch.tensor(tr["plant_states"], dtype=torch.float32, device=device)
                pa = torch.tensor(tr["plant_actions"], dtype=torch.float32, device=device)
                aa = torch.tensor(tr["ahu_actions"], dtype=torch.float32, device=device)
                mp = torch.tensor(tr["plant_masks"], dtype=torch.float32, device=device)
                ma = torch.tensor(tr["ahu_masks"], dtype=torch.float32, device=device)

                dist_p, dist_a, vals = model.forward_trajectory(zx, ax, px, tr["groups"])
                old_lp = (dist_p.log_prob(pa) * mp).sum(dim=-1) + (dist_a.log_prob(aa) * ma).sum(dim=-1)
                act_dims = mp.sum(dim=-1) + ma.sum(dim=-1)
                values_list.append(vals.cpu().numpy())
                traj_tensors.append({
                    "zx": zx, "ax": ax, "px": px, "pa": pa, "aa": aa, "mp": mp, "ma": ma,
                    "act_dims": act_dims, "groups": tr["groups"], "old_lp": old_lp,
                })

        norm_advs, rets = compute_climate_normalized_gae(
            trajs, values_list, gamma=gamma, gae_lambda=gae_lambda
        )
        for tt, adv_np, ret_np in zip(traj_tensors, norm_advs, rets):
            tt["adv"] = torch.tensor(adv_np, dtype=torch.float32, device=device)
            tt["ret"] = torch.tensor(ret_np, dtype=torch.float32, device=device)

        # Cross-climate batch gradient accumulation: average gradient across ALL scenarios before each optimizer step
        model.train()
        n_traj = max(len(traj_tensors), 1)
        approx_kl_per_dim = 0.0
        for _ in range(ppo_epochs):
            opt.zero_grad()
            for tt in traj_tensors:
                dist_p, dist_a, val = model.forward_trajectory(tt["zx"], tt["ax"], tt["px"], tt["groups"])
                v_loss = 0.5 * ((val - tt["ret"]) ** 2).mean()
                act_mask = tt["act_dims"] > 0.5
                if bool(torch.any(act_mask)):
                    mp_s = tt["mp"][act_mask]
                    ma_s = tt["ma"][act_mask]
                    ad_s = tt["act_dims"][act_mask]
                    lp = (
                        (dist_p.log_prob(tt["pa"])[act_mask] * mp_s).sum(dim=-1)
                        + (dist_a.log_prob(tt["aa"])[act_mask] * ma_s).sum(dim=-1)
                    )
                    ratio = torch.exp(torch.clamp(lp - tt["old_lp"][act_mask], -5.0, 5.0))
                    adv_b = tt["adv"][act_mask]
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                    p_loss = -torch.min(surr1, surr2).mean()
                    ent = (
                        (
                            (dist_p.entropy()[act_mask] * mp_s).sum(dim=-1)
                            + (dist_a.entropy()[act_mask] * ma_s).sum(dim=-1)
                        ) / torch.clamp(ad_s, min=1.0)
                    ).mean()
                    loss = (p_loss + 0.5 * v_loss - 0.002 * ent) / float(n_traj)
                else:
                    loss = (0.5 * v_loss) / float(n_traj)
                loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

            with torch.no_grad():
                kl_vals = []
                for tt in traj_tensors:
                    act_mask = tt["act_dims"] > 0.5
                    if not bool(torch.any(act_mask)):
                        continue
                    dp, da, _ = model.forward_trajectory(tt["zx"], tt["ax"], tt["px"], tt["groups"])
                    new_lp = (dp.log_prob(tt["pa"]) * tt["mp"]).sum(dim=-1) + (da.log_prob(tt["aa"]) * tt["ma"]).sum(dim=-1)
                    log_r = torch.clamp(new_lp[act_mask] - tt["old_lp"][act_mask], -5.0, 5.0)
                    kl_step = (torch.exp(log_r) - 1.0) - log_r
                    kl_vals.append(float((kl_step / torch.clamp(tt["act_dims"][act_mask], min=1.0)).mean().item()))
                approx_kl_per_dim = float(np.mean(kl_vals)) if kl_vals else 0.0
            if approx_kl_per_dim > 0.020:
                break

        act_frac = float(np.mean([
            ((tr["plant_masks"].sum(axis=-1) + tr["ahu_masks"].sum(axis=-1)) > 0.5).mean()
            for tr in trajs
        ]))
        _log(
            f"[Iter {it:02d}/{n_iters}] train_mean={np.mean([t['total_r'] for t in trajs]):.4f} "
            f"| kl/d={approx_kl_per_dim:.4f} | active_steps={act_frac*100:.1f}% "
            f"| std_p={np.exp(model.log_std_plant.detach().cpu().numpy()).round(3)} "
            f"std_a={math.exp(float(model.log_std_ahu.detach().cpu().item())):.3f} | {time.time()-t_it:.1f}s"
        )

        if (it % 3 == 0) or (it == n_iters):
            run_xray = (it == 6) or (it == n_iters)
            _run_val_gate(f"Iter {it:02d}", model.export_numpy(), run_snapshot_xray=run_xray)

    # Run final snapshot X-ray on best saved policy if it wasn't just X-rayed
    if best_val > base_val + 1e-6:
        _run_snapshot_probe("BEST_SAVED", best_weights)

    return best_val, base_val


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-scenarios", type=int, default=None)
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--train-steps", type=int, default=1152)
    ap.add_argument("--hold", type=int, default=MACRO_STEPS)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--split", choices=["building_fold", "scenario"], default="building_fold")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--base-policy", choices=["crown_v4", "apex_v3"], default="crown_v4")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_hierarchical_ppo(
        repo_dir=Path(__file__).resolve().parent,
        n_iters=args.iters,
        n_workers=args.workers,
        batch_scenarios=args.batch_scenarios,
        n_steps=args.steps,
        train_steps=args.train_steps,
        macro_steps=args.hold,
        lr=args.lr,
        split_mode=args.split,
        fold_id=args.fold,
        seed=args.seed,
        base_policy=args.base_policy,
        warmup_from_snapshots=args.warmup,
    )
