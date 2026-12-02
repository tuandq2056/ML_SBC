"""Entity-Factored Hierarchical Residual PPO on NextGen Apex v3 Clean Base.

Architecture (inspired by alexchilton Residual PPO + Shadow Price Theorem):
- Low-level 5-min controller: `NextGenApexV3CleanBasePolicy` (`Apex v2` + `Arm 10a Fixed
  Hard-Comfort-Shielded MPC` + `boost3` Test-Time Online Self-Supervised Thermal Residual RLS).
  Zero `Data v3` distribution shift: trained strictly on-policy directly on the new Base.
- High-level Entity-Factored RL agent (`hold = 6..12` steps = 30-60 min macro-steps):
  * `zone_net` (shared across arbitrary `Z` zones): encodes per-zone physical state
    (comfort margins, slab thermal-mass gradient `T_slow - T`, free drift, OAT gradient,
    online response, model error, floor area, online RLS residual, out-of-band flag) with
    permutation-invariant `[mean, max]` pooling per AHU and globally.
  * `ahu_net` (shared across arbitrary `K` AHUs): combines per-AHU weather/load features
    with pooled `zone_net` embeddings -> per-AHU safe deadband thermal-mass shift
    `band_shift_k[k] in [-0.65, +0.65] K` strictly INSIDE `[low, high]` (Hard Comfort Shield).
  * `plant_net` (building-level multi-hour scheduler): combines tank/TOU/carbon/schedule
    features with pooled `zone_net` + `ahu_net` embeddings -> `[precond_delta_h, tank_bias_k]`
    (never disturbs 310 K zero-burner free-coasting when idle).
- Zero-Init actor heads -> Iteration 0 is bit-for-bit `0.000000` identical to Clean Base.
- Climate-normalized Reward & GAE Advantage (prevents extreme-magnitude Fairbanks from
  drowning mild climates) + Leak-free Building-Disjoint OOF Validation (Material-Balanced 3-Fold).
- Exports compact (~90 KB) pure-NumPy weights (`EntityFactoredNumpyActor`) for zero-PyTorch,
  sub-millisecond Kaggle 9h submission inference.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

from nextgen_apex_hybrid import NextGenApexV3CleanBasePolicy
try:
    from nextgen_crown_v4 import NextGenCrownV4Policy
except ImportError:  # pragma: no cover - backward compatibility with 5-module apex_v3 bundles
    NextGenCrownV4Policy = None

BASE_POLICY_MAP = {
    "apex_v3": NextGenApexV3CleanBasePolicy,
}
if NextGenCrownV4Policy is not None:
    BASE_POLICY_MAP["crown_v4"] = NextGenCrownV4Policy

# Entity-factored fixed physical dimensions (building-size agnostic)
ZONE_FEAT_DIM = 10
ZONE_EMB_DIM = 24
AHU_RAW_DIM = 6
AHU_IN_DIM = AHU_RAW_DIM + 2 * ZONE_EMB_DIM  # 6 + 48 = 54
AHU_EMB_DIM = 32
PLANT_RAW_DIM = 14
PLANT_IN_DIM = PLANT_RAW_DIM + 2 * ZONE_EMB_DIM + 2 * AHU_EMB_DIM  # 14 + 48 + 64 = 126
PLANT_HID1_DIM = 48
PLANT_HID2_DIM = 32
PLANT_ACT_DIM = 2
MACRO_STEPS = 6  # Default 30 min hold (configurable 6..12 steps = 30..60 min)

# Legacy constants preserved for compatibility with older tooling
STATE_DIM = 24
ACT_DIM = 3
HIDDEN_DIM = 64

# Material-Balanced 3-Fold unseen-building splits (from EXPERIMENTS.md)
MATERIAL_BALANCED_FOLDS = {
    0: {"building_train_1", "building_train_7"},
    1: {"building_train_2", "building_train_5"},  # Default Holdout Split
    2: {"building_train_4", "building_train_8"},
}

# Exact PG&E TOU weekday electricity prices (cents/kWh) and SVL carbon rates (kg/MWh)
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


def extract_entity_macro_state(
    pol: NextGenApexV3CleanBasePolicy,
    obs_arr: np.ndarray,
    prev_oat_c: float | None,
    macro_steps: int = MACRO_STEPS,
) -> tuple[dict[str, np.ndarray], float]:
    """Extract building-agnostic entity-factored state `(zone_x, ahu_x, plant_x, groups)`.

    Uses strictly fixed physical scaling constants (no running statistics) so unseen
    buildings with arbitrary `N_zones` and `N_ahus` share identical physical coordinates.
    """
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
        # Test-time online RLS residual contribution (0.0 at t=0 or before warmup)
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

    # --- 2. Per-AHU physical features (K, 6) ---
    ahu_x = np.zeros((n_ahus, AHU_RAW_DIM), dtype=np.float32)
    groups_clean: list[np.ndarray] = []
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
        ahu_x[k] = np.array([
            (ok_c - 15.0) / 20.0,
            d_oat / 3.0,
            (ok_k - mean_tg) / 20.0,
            max_cool / 5.0,
            max_heat / 5.0,
            math.log1p(float(grp.size)) / 4.0,
        ], dtype=np.float32)
    ahu_x = np.clip(np.nan_to_num(ahu_x, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    # --- 3. Building-level plant/schedule/TOU/carbon features (14,) ---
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
    tou_norm = (_TOU_ELEC[hr_idx] - 16.0) / 4.0
    carb_norm = (_CARBON_HR[hr_idx] - 87.8) / 17.0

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
    ], dtype=np.float32)
    plant_x = np.clip(np.nan_to_num(plant_x, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    return {"zone_x": zone_x, "ahu_x": ahu_x, "plant_x": plant_x, "groups": groups_clean}, oat_c


class EntityFactoredNumpyActor:
    """Zero-PyTorch Pure-NumPy Entity-Factored Actor (`zone_net` + `ahu_net` + `plant_net`).

    Handles any unseen building topology (`Z` zones, `K` AHUs) in < 0.1 ms per macro-step
    (< 0.015 ms/step amortized at `hold = 6..12`). Zero `torch` dependency.
    """

    def __init__(self, weights: dict[str, Any]):
        self.arch = str(weights.get("arch", "entity_factored_v2"))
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
        """Return `(plant_action_2d, ahu_band_actions_K)` in `[-1, 1]`."""
        zone_x = np.asarray(state["zone_x"], dtype=np.float32)
        ahu_x = np.asarray(state["ahu_x"], dtype=np.float32)
        plant_x = np.asarray(state["plant_x"], dtype=np.float32)
        groups = state["groups"]

        # 1. Shared zone_net: (Z, 10) -> (Z, 24)
        hz = np.tanh(zone_x @ self.z_w1 + self.z_b1)
        hz = np.tanh(hz @ self.z_w2 + self.z_b2)
        z_glob = np.concatenate([hz.mean(axis=0), hz.max(axis=0)], axis=0)

        # 2. Per-AHU zone pooling + shared ahu_net: (K, 54) -> (K, 32) -> (K,)
        n_ahus = ahu_x.shape[0]
        emb_z = hz.shape[1]
        z_ahu = np.zeros((n_ahus, 2 * emb_z), dtype=np.float32)
        for k, grp in enumerate(groups[:n_ahus]):
            if len(grp) > 0:
                sub = hz[grp]
                z_ahu[k, :emb_z] = sub.mean(axis=0)
                z_ahu[k, emb_z:] = sub.max(axis=0)
        a_in = np.concatenate([ahu_x, z_ahu], axis=1)
        ha = np.tanh(a_in @ self.a_w1 + self.a_b1)
        ahu_act = np.tanh(ha @ self.a_w2 + self.a_b2).reshape(-1)
        a_glob = np.concatenate([ha.mean(axis=0), ha.max(axis=0)], axis=0)

        # 3. plant_net: (126,) -> (48,) -> (32,) -> (2,)
        p_in = np.concatenate([plant_x, z_glob, a_glob], axis=0)
        hp = np.tanh(p_in @ self.p_w1 + self.p_b1)
        hp = np.tanh(hp @ self.p_w2 + self.p_b2)
        plant_act = np.tanh(hp @ self.p_w3 + self.p_b3).reshape(-1)
        return plant_act, ahu_act


def make_zero_init_entity_weights(macro_steps: int = MACRO_STEPS, seed: int = 42) -> dict[str, Any]:
    """Create a valid Zero-Init Entity-Factored weights dict (output == 0 identically)."""
    rng = np.random.default_rng(seed)

    def _ortho(in_d: int, out_d: int, gain: float = math.sqrt(2.0)):
        m = rng.standard_normal((in_d, out_d)).astype(np.float32)
        q, r = np.linalg.qr(m if in_d >= out_d else m.T)
        d = np.sign(np.diag(r))
        q = q * d[None, :]
        w = q if in_d >= out_d else q.T
        return (w * gain).astype(np.float32)

    def _r(arr: np.ndarray):
        return np.round(arr.astype(np.float64), 6).tolist()

    return {
        "arch": "entity_factored_v2",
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
    """Deployable Pure-NumPy Entity-Factored Hierarchical RL Policy (0 PyTorch, hold=6..12).

    Combines:
    - Low-level 5-min `NextGenApexV3CleanBasePolicy` (Apex v2 + Arm 10a Fixed Shielded MPC +
      Test-Time Online Self-Supervised 8-feat RLS thermal residual learner).
    - High-level `EntityFactoredNumpyActor` (`zone_net` + `ahu_net` + `plant_net`) evaluated
      once every `macro_steps` (6..12 steps = 30..60 min) strictly under Hard Comfort Shield.
    """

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
            p_act, a_act = self._actor.act(st)
            self.set_rl_macro_action(p_act, a_act)
        self._macro_step_idx += 1
        return super().get_action(flat_obs)


if NextGenCrownV4Policy is not None:
    class CrownV4HierarchicalRLPolicy(NextGenCrownV4Policy):
        """Deployable Pure-NumPy Entity-Factored Hierarchical RL Policy on NextGen Crown v4 Base (0 PyTorch).

        Combines:
        - Low-level 5-min `NextGenCrownV4Policy` (`2R2C ARX` + `Online 8-Feat RLS` + `CtrlY` Group RLS +
          `262 K` deep setback + `-8 K` drift clip + 5% Economizer + Hot-Night Gentle Ramp + 0.80 response prior +
          True Zero-Burner `310 K` Free-Coast + Tank-vs-ASHP + 5-step Hard-Shielded MPC).
        - High-level `EntityFactoredNumpyActor` (`zone_net` + `ahu_net` + `plant_net`, `< 100 KB`, `0 torch`)
          evaluated once every `macro_steps` (`6..12` steps = `30..60` min) strictly under Hard Comfort Shield
          and Zero-Init Identity.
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
                self.set_rl_macro_action(p_act, a_act)
            self._macro_step_idx += 1
            return super().get_action(flat_obs)
else:  # pragma: no cover
    CrownV4HierarchicalRLPolicy = None


def _rollout_worker(args):
    """Collect one multi-day trajectory on the configured Base (`crown_v4` or `apex_v3`) in a worker process."""
    if len(args) == 11:
        (
            scen_dir_str,
            repo_str,
            data_root_str,
            weights_np,
            log_std_plant_np,
            log_std_ahu_np,
            n_steps,
            macro_steps,
            deterministic,
            seed,
            base_policy_key,
        ) = args
    else:
        (
            scen_dir_str,
            repo_str,
            data_root_str,
            weights_np,
            log_std_plant_np,
            log_std_ahu_np,
            n_steps,
            macro_steps,
            deterministic,
            seed,
        ) = args
        base_policy_key = "crown_v4"
    for p in [data_root_str, repo_str]:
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

    base_cls = BASE_POLICY_MAP.get(str(base_policy_key), NextGenCrownV4Policy)
    pol = base_cls(bldg_meta, aspec)
    actor = EntityFactoredNumpyActor(weights_np) if weights_np is not None else None
    std_p = (
        np.exp(np.clip(np.asarray(log_std_plant_np, dtype=np.float32), -3.5, -0.3))
        if log_std_plant_np is not None
        else np.zeros(PLANT_ACT_DIM, dtype=np.float32)
    )
    std_a = (
        float(np.exp(np.clip(float(log_std_ahu_np), -3.5, -0.3)))
        if log_std_ahu_np is not None
        else 0.0
    )

    n_macro = n_steps // macro_steps
    n_zones = max(int(pol.n_zones), 1)
    n_ahus = max(int(pol.num_ahus), 1)

    zone_states = np.zeros((n_macro, n_zones, ZONE_FEAT_DIM), dtype=np.float32)
    ahu_states = np.zeros((n_macro, n_ahus, AHU_RAW_DIM), dtype=np.float32)
    plant_states = np.zeros((n_macro, PLANT_RAW_DIM), dtype=np.float32)
    plant_actions = np.zeros((n_macro, PLANT_ACT_DIM), dtype=np.float32)
    ahu_actions = np.zeros((n_macro, n_ahus), dtype=np.float32)
    rewards = np.zeros(n_macro, dtype=np.float32)
    groups_list = [np.asarray(g, dtype=np.int64) for g in pol.groups]
    prev_oat = None

    total_r = 0.0
    for m in range(n_macro):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        st, prev_oat = extract_entity_macro_state(pol, obs_arr, prev_oat, macro_steps=macro_steps)
        zone_states[m] = st["zone_x"]
        ahu_states[m] = st["ahu_x"]
        plant_states[m] = st["plant_x"]

        if actor is None:
            pa = np.zeros(PLANT_ACT_DIM, dtype=np.float32)
            aa = np.zeros(n_ahus, dtype=np.float32)
        else:
            p_mean, a_mean = actor.act(st)
            if deterministic:
                pa = p_mean.astype(np.float32)
                aa = a_mean.astype(np.float32)
            else:
                pa = np.clip(p_mean + rng.normal(0.0, std_p).astype(np.float32), -1.0, 1.0)
                aa = np.clip(a_mean + rng.normal(0.0, std_a, size=a_mean.shape).astype(np.float32), -1.0, 1.0)
        plant_actions[m] = pa
        ahu_actions[m] = aa
        pol.set_rl_macro_action(pa, aa)

        r_macro = 0.0
        for _ in range(macro_steps):
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            act = pol.get_action(obs_arr)
            obs, r, _, _, _ = env.step(act)
            r_macro += float(r)
        rewards[m] = r_macro
        total_r += r_macro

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
        "rewards": rewards,
        "total_r": total_r,
    }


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

            # Strict Zero-Init on both actor heads -> bit-for-bit identical to Clean Base at iter 0
            nn.init.zeros_(self.a_head.weight)
            nn.init.zeros_(self.a_head.bias)
            nn.init.zeros_(self.p_head.weight)
            nn.init.zeros_(self.p_head.bias)
            nn.init.orthogonal_(self.v_head.weight, gain=1.0)
            nn.init.zeros_(self.v_head.bias)

            self.log_std_plant = nn.Parameter(torch.full((PLANT_ACT_DIM,), -1.6))
            self.log_std_ahu = nn.Parameter(torch.tensor(-1.8))

        @staticmethod
        def _pool_zones_to_ahus(hz: torch.Tensor, groups: list[list[int]], n_ahus: int) -> torch.Tensor:
            # hz: (B, Z, D) -> z_ahu: (B, K, 2*D)
            bsz, _, emb_d = hz.shape
            z_ahu = hz.new_zeros((bsz, n_ahus, 2 * emb_d))
            for k, grp in enumerate(groups[:n_ahus]):
                if len(grp) > 0:
                    sub = hz[:, grp, :]
                    z_ahu[:, k, :emb_d] = sub.mean(dim=1)
                    z_ahu[:, k, emb_d:] = sub.max(dim=1).values
            return z_ahu

        def forward_trajectory(
            self,
            zone_x: torch.Tensor,
            ahu_x: torch.Tensor,
            plant_x: torch.Tensor,
            groups: list[list[int]],
        ):
            """Vectorized forward pass over a batch of steps from one building topology."""
            n_ahus = ahu_x.shape[1]

            # Actor path
            hz = torch.tanh(self.z_fc2(torch.tanh(self.z_fc1(zone_x))))
            z_glob = torch.cat([hz.mean(dim=1), hz.max(dim=1).values], dim=-1)
            z_ahu = self._pool_zones_to_ahus(hz, groups, n_ahus)
            ha = torch.tanh(self.a_fc1(torch.cat([ahu_x, z_ahu], dim=-1)))
            ahu_mean = torch.tanh(self.a_head(ha)).squeeze(-1)  # (B, K)
            a_glob = torch.cat([ha.mean(dim=1), ha.max(dim=1).values], dim=-1)
            hp = torch.tanh(self.p_fc2(torch.tanh(self.p_fc1(torch.cat([plant_x, z_glob, a_glob], dim=-1)))))
            plant_mean = torch.tanh(self.p_head(hp))  # (B, 2)

            # Critic path
            chz = torch.tanh(self.cz_fc2(torch.tanh(self.cz_fc1(zone_x))))
            cz_glob = torch.cat([chz.mean(dim=1), chz.max(dim=1).values], dim=-1)
            cz_ahu = self._pool_zones_to_ahus(chz, groups, n_ahus)
            cha = torch.tanh(self.ca_fc1(torch.cat([ahu_x, cz_ahu], dim=-1)))
            ca_glob = torch.cat([cha.mean(dim=1), cha.max(dim=1).values], dim=-1)
            chp = torch.tanh(self.cp_fc2(torch.tanh(self.cp_fc1(torch.cat([plant_x, cz_glob, ca_glob], dim=-1)))))
            val = self.v_head(chp).squeeze(-1)  # (B,)

            std_p = torch.exp(torch.clamp(self.log_std_plant, -3.5, -0.3))
            std_a = torch.exp(torch.clamp(self.log_std_ahu, -3.5, -0.3))
            dist_p = torch.distributions.Normal(plant_mean, std_p)
            dist_a = torch.distributions.Normal(ahu_mean, std_a)
            return dist_p, dist_a, val

        def export_numpy(self) -> dict[str, Any]:
            def _r(arr: np.ndarray):
                return np.round(arr.astype(np.float64), 6).tolist()

            return {
                "arch": "entity_factored_v2",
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
    """Compute Climate-Normalized Reward Scaling + GAE + Per-Climate Advantage Standardization.

    Grouping by climate ensures extreme-magnitude Arctic scenarios (`fairbanks`) cannot
    drown out gradients from mild/tropical climates (`atlanta`, `singapore`, `denver`, `phoenix`).
    """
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

    # Standardize Advantage within each climate group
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
        train_scens = [s for s in all_scens if s.parts[-2] not in val_bldgs]
        return train_scens, val_scens
    # Legacy scenario split (2 scenarios per climate)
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


def train_hierarchical_ppo(
    repo_dir: Path,
    data_root: Path | None = None,
    n_iters: int = 12,
    n_workers: int = 8,
    batch_scenarios: int | None = None,
    n_steps: int = 2016,
    macro_steps: int = MACRO_STEPS,
    lr: float = 3e-4,
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
    split_mode: str = "building_fold",
    fold_id: int = 1,
    seed: int = 42,
    out_weights: Path | None = None,
    base_policy: str = "crown_v4",
):
    """Train Entity-Factored Hierarchical Residual PPO on `NextGenCrownV4Policy` (or `apex_v3`)."""
    import torch
    import torch.nn as nn

    if data_root is None:
        data_root = repo_dir
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    EntityFactoredActorCritic = _build_entity_actor_critic_cls()
    all_scens = sorted([p.parent for p in (data_root / "smart_buildings" / "training_scenarios").rglob("config.gin")])
    train_scens, val_scens = _select_train_val_scenarios(all_scens, split_mode=split_mode, fold_id=fold_id)
    base_key = str(base_policy)
    base_cls = BASE_POLICY_MAP.get(base_key, NextGenCrownV4Policy)

    print(
        f"Entity-Factored Hierarchical PPO (Base={base_cls.name}) | device={device} | split={split_mode}(f{fold_id}) "
        f"| train={len(train_scens)} scens | val={len(val_scens)} scens | hold={macro_steps} steps ({macro_steps*5}m)",
        flush=True,
    )

    model = EntityFactoredActorCritic(macro_steps=macro_steps).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    mp_method = "fork" if os.name != "nt" else "spawn"
    ctx = multiprocessing.get_context(mp_method)
    best_weights = model.export_numpy()
    if out_weights is None:
        out_weights = repo_dir / "hierarchical_ppo_weights.json"

    # Iteration-0 deterministic baseline eval
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        base_tasks = [
            (str(s), str(repo_dir), str(data_root), None, None, None, n_steps, macro_steps, True, 0, base_key)
            for s in val_scens
        ]
        base_res = list(ex.map(_rollout_worker, base_tasks))
    base_val = float(np.mean([r["total_r"] for r in base_res]))
    best_val = base_val
    # Always write valid Zero-Init weights so downstream inference never lacks a file
    out_weights.write_text(json.dumps(best_weights, separators=(",", ":")), encoding="utf-8")
    print(f"[Iter 00 | BASE {base_cls.name}] val_mean_{n_steps} = {base_val:.4f} ({time.time()-t0:.1f}s)", flush=True)
    for r in base_res:
        print(f"    {r['scenario']:30s}: {r['total_r']:8.4f}", flush=True)

    # Balanced climate-stratified batch sampler decoupled from CPU worker count
    train_by_clim: dict[str, list[Path]] = {}
    for s in train_scens:
        train_by_clim.setdefault(s.name.split("_")[0], []).append(s)
    clim_keys = sorted(train_by_clim.keys())
    n_batch = int(batch_scenarios) if batch_scenarios is not None else max(int(n_workers), 2 * len(clim_keys))
    n_batch = max(1, min(n_batch, len(train_scens)))
    rng = random.Random(seed)

    for it in range(1, n_iters + 1):
        t_it = time.time()
        batch_scens: list[Path] = []
        # Guarantee balanced climate coverage (at least 1 per climate, up to 2 per climate when n_batch >= 2*K)
        if n_batch >= len(clim_keys):
            per_clim = max(1, n_batch // len(clim_keys))
            for c in clim_keys:
                pool = train_by_clim[c]
                batch_scens.extend(rng.sample(pool, k=min(per_clim, len(pool))))
            rem_pool = [s for s in train_scens if s not in batch_scens]
            extra = min(n_batch - len(batch_scens), len(rem_pool))
            if extra > 0:
                batch_scens.extend(rng.sample(rem_pool, k=extra))
        else:
            batch_scens = rng.sample(train_scens, k=min(n_batch, len(train_scens)))

        w_np = model.export_numpy()
        lsp_np = model.log_std_plant.detach().cpu().numpy()
        lsa_np = float(model.log_std_ahu.detach().cpu().item())
        tasks = [
            (str(s), str(repo_dir), str(data_root), w_np, lsp_np, lsa_np, n_steps, macro_steps, False, seed + it * 100 + i, base_key)
            for i, s in enumerate(batch_scens)
        ]

        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            trajs = list(ex.map(_rollout_worker, tasks))

        # Evaluate old log_probs & critic values per trajectory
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
                dist_p, dist_a, vals = model.forward_trajectory(zx, ax, px, tr["groups"])
                old_lp = dist_p.log_prob(pa).sum(dim=-1) + dist_a.log_prob(aa).sum(dim=-1)
                values_list.append(vals.cpu().numpy())
                traj_tensors.append({
                    "zx": zx, "ax": ax, "px": px, "pa": pa, "aa": aa,
                    "groups": tr["groups"], "old_lp": old_lp,
                    "n_dims": PLANT_ACT_DIM + ax.shape[1],
                })

        norm_advs, rets = compute_climate_normalized_gae(
            trajs, values_list, gamma=gamma, gae_lambda=gae_lambda
        )
        for tt, adv_np, ret_np in zip(traj_tensors, norm_advs, rets):
            tt["adv"] = torch.tensor(adv_np, dtype=torch.float32, device=device)
            tt["ret"] = torch.tensor(ret_np, dtype=torch.float32, device=device)

        # Variable-topology PPO update (minibatch across trajectories)
        model.train()
        mb_steps = 128
        approx_kl_per_dim = 0.0
        for _ in range(ppo_epochs):
            order = list(range(len(traj_tensors)))
            rng.shuffle(order)
            for idx_tr in order:
                tt = traj_tensors[idx_tr]
                n_m = tt["px"].shape[0]
                perm = torch.randperm(n_m, device=device)
                for start in range(0, n_m, mb_steps):
                    sl = perm[start:start + mb_steps]
                    dist_p, dist_a, val = model.forward_trajectory(
                        tt["zx"][sl], tt["ax"][sl], tt["px"][sl], tt["groups"]
                    )
                    lp = dist_p.log_prob(tt["pa"][sl]).sum(dim=-1) + dist_a.log_prob(tt["aa"][sl]).sum(dim=-1)
                    ratio = torch.exp(torch.clamp(lp - tt["old_lp"][sl], -5.0, 5.0))
                    adv_b = tt["adv"][sl]
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                    p_loss = -torch.min(surr1, surr2).mean()
                    v_loss = 0.5 * ((val - tt["ret"][sl]) ** 2).mean()
                    ent = (dist_p.entropy().sum(dim=-1) + dist_a.entropy().mean(dim=-1)).mean()
                    loss = p_loss + 0.5 * v_loss - 0.004 * ent

                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

            with torch.no_grad():
                kl_vals = []
                for tt in traj_tensors:
                    dp, da, _ = model.forward_trajectory(tt["zx"], tt["ax"], tt["px"], tt["groups"])
                    new_lp = dp.log_prob(tt["pa"]).sum(dim=-1) + da.log_prob(tt["aa"]).sum(dim=-1)
                    log_r = torch.clamp(new_lp - tt["old_lp"], -5.0, 5.0)
                    # Schulman unbiased non-negative KL estimator: E[(r - 1) - log r] / n_dims
                    kl_step = (torch.exp(log_r) - 1.0) - log_r
                    kl_vals.append(float((kl_step / float(tt["n_dims"])).mean().item()))
                approx_kl_per_dim = float(np.mean(kl_vals))
            if approx_kl_per_dim > 0.025:
                break

        mean_pa = float(np.mean([np.abs(tr["plant_actions"]).mean() for tr in trajs]))
        mean_aa = float(np.mean([np.abs(tr["ahu_actions"]).mean() for tr in trajs]))
        print(
            f"[Iter {it:02d}/{n_iters}] train_mean={np.mean([t['total_r'] for t in trajs]):.4f} "
            f"| kl/d={approx_kl_per_dim:.4f} | |a_p|={mean_pa:.3f} |a_a|={mean_aa:.3f} "
            f"| std_p={np.exp(model.log_std_plant.detach().cpu().numpy()).round(3)} "
            f"std_a={math.exp(float(model.log_std_ahu.detach().cpu().item())):.3f} | {time.time()-t_it:.1f}s",
            flush=True,
        )

        # Deterministic unseen-building OOF validation every 3 iters (and final iter)
        if (it % 3 == 0) or (it == n_iters):
            w_eval = model.export_numpy()
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                val_tasks = [
                    (str(s), str(repo_dir), str(data_root), w_eval, None, None, n_steps, macro_steps, True, 0, base_key)
                    for s in val_scens
                ]
                val_res = list(ex.map(_rollout_worker, val_tasks))
            val_mean = float(np.mean([r["total_r"] for r in val_res]))
            gain_vs_base = val_mean - base_val
            wins = sum(1 for r, b in zip(val_res, base_res) if r["total_r"] > b["total_r"] + 1e-5)
            losses = sum(1 for r, b in zip(val_res, base_res) if r["total_r"] < b["total_r"] - 1e-5)
            print(
                f"  >>> VAL OOF ({len(val_scens)} unseen scens): {val_mean:.4f} "
                f"| gain_vs_{base_cls.name}={gain_vs_base:+.4f} | W/L={wins}/{losses}",
                flush=True,
            )
            if val_mean > best_val + 1e-6:
                best_val = val_mean
                best_weights = w_eval
                out_weights.write_text(json.dumps(best_weights, separators=(",", ":")), encoding="utf-8")
                print(f"  >>> NEW BEST saved to {out_weights} ({out_weights.stat().st_size:,} bytes)", flush=True)

    return best_val, base_val


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-scenarios", type=int, default=None)
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--hold", type=int, default=MACRO_STEPS)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--split", choices=["building_fold", "scenario"], default="building_fold")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--base-policy", choices=["crown_v4", "apex_v3"], default="crown_v4")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_hierarchical_ppo(
        repo_dir=Path(__file__).resolve().parent,
        n_iters=args.iters,
        n_workers=args.workers,
        batch_scenarios=args.batch_scenarios,
        n_steps=args.steps,
        macro_steps=args.hold,
        lr=args.lr,
        split_mode=args.split,
        fold_id=args.fold,
        seed=args.seed,
        base_policy=args.base_policy,
    )
