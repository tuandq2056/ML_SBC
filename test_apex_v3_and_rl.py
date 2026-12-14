"""Comprehensive Unit, Integration, Safety & Parity Tests for:
1. NextGenRLMixin fixes (`_water_target`, `ACTIVE_STEPDOWN_LIMIT_K`, OAT < 2 C 1-step Reheat Trust-Region).
2. NextGenCleanApexBasePolicy & NextGenApexV3CleanBasePolicy fixes (ASHP crash fix, dynamic ASHP COP,
   Hard Comfort Shield on RL deadband shift, 310K zero-burner preservation).
3. Entity-Factored Hierarchical Residual PPO (`zone_net`, `ahu_net`, `plant_net`):
   - Exact PyTorch vs Pure-NumPy numerical parity (< 1e-5) across variable building topologies & empty AHU groups.
   - Zero-Init bit-for-bit action parity (`0.000000`) vs `NextGenApexV3CleanBasePolicy`.
   - Climate-normalized GAE Advantage invariance to climate magnitude scaling (Fairbanks vs Atlanta).
   - Leak-free Building-Disjoint Fold split verification.
   - 20-step simulator smoke test + NaN/Inf resilience + 1-thread CPU speed sanity.
   - Standalone Kaggle submission & GPU training notebook AST/metadata/zero-torch verification.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from hierarchical_residual_ppo import (
    AHU_RAW_DIM,
    PLANT_RAW_DIM,
    ZONE_FEAT_DIM,
    EntityFactoredNumpyActor,
    HierarchicalRLInferencePolicy,
    _build_entity_actor_critic_cls,
    _select_train_val_scenarios,
    compute_climate_normalized_gae,
    extract_entity_macro_state,
    make_zero_init_entity_weights,
)
from nextgen_apex_hybrid import (
    APEX_REGISTRY,
    NextGenApexParamIQLPolicy,
    NextGenApexV3CleanBasePolicy,
    NextGenCleanApexBasePolicy,
)
from nextgen_rl_v3 import NextGenAHUTwinIQL, NextGenArm5RLPolicy, NextGenParamIQLActor
from smart_buildings import evaluate as ev

ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def env_and_meta():
    cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
    env = ev.load_hybrid_environment(cfg_dir / "config.gin")
    meta = ev.create_building_meta_data(env, cfg_dir)
    return env, meta


# ---------------------------------------------------------------------------
# 1. Bug Fixes: `_water_target`, `ACTIVE_STEPDOWN_LIMIT_K`, ASHP & Reheat Trust-Region
# ---------------------------------------------------------------------------
def test_rl_v3_water_target_override_and_stepdown_constant(env_and_meta):
    env, meta = env_and_meta
    pol = NextGenArm5RLPolicy(meta, env.action_space)
    # Verify dead-code bug is fixed: `_water_target` exists on NextGenRLMixin and `_select_water_target` is gone
    assert "_water_target" in NextGenArm5RLPolicy.__mro__[1].__dict__
    assert "_select_water_target" not in NextGenArm5RLPolicy.__mro__[1].__dict__

    # Trigger active heating path with non-zero RL water shift (previously crashed on ACTIVE_DOWNWARD_STEP_K)
    pol.water_target_observed = 340.0
    pol.water_observation_valid = True
    pol.required_water_target = 330.0
    pol._step_selected_reheat_w = 5000.0
    pol.last_heating_step = pol.step_count
    pol._rl_water_headroom_shift_k = -5.0
    t_out = pol._water_target()
    # Active stepdown limit is 2.0 K from observed=340.0 -> >= 338.0 K
    assert np.isfinite(t_out)
    assert t_out >= 338.0 - 1e-6

    # Verify 310 K zero-burner free-coasting is NEVER disturbed
    pol._step_selected_reheat_w = 0.0
    pol.required_water_target = 310.0
    pol.last_heating_step = -1000
    pol.plan_soon = False
    pol._rl_water_headroom_shift_k = +6.0
    assert pol._water_target() == pytest.approx(310.0)


def test_apex_ashp_no_attribute_error_and_dynamic_cop(env_and_meta):
    """Previously `nextgen_apex_hybrid.py` line 119 crashed with AttributeError on ASHP buildings."""
    env, meta = env_and_meta
    for cls in (NextGenCleanApexBasePolicy, NextGenApexV3CleanBasePolicy, NextGenApexParamIQLPolicy):
        pol = cls(meta, env.action_space)
        # Simulate tankless ASHP detection (`_is_tank_boiler = False`) AND unknown (`None`)
        for plant_flag in (None, False, True):
            pol._is_tank_boiler = plant_flag
            pol.water_target_observed = 340.0
            pol.water_observation_valid = True
            pol.required_water_target = 325.0
            pol._step_selected_reheat_w = 2500.0
            pol.last_heating_step = pol.step_count
            if hasattr(pol, "_rl_water_headroom_shift_k"):
                pol._rl_water_headroom_shift_k = -2.0
            wt = pol._water_target()
            assert 310.0 <= wt <= 350.0
            if plant_flag is True:
                assert wt <= 326.0  # Tank boiler free-discharges toward req (325K)
            else:
                # Unknown or ASHP enforces ACTIVE_STEPDOWN_LIMIT_K (2K) from observed 340K -> 338K
                assert wt >= 338.0 - 1e-6

    # Verify dynamic ASHP COP in Apex v3 matches simulator/air_source_heat_pump.py
    pol3 = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    pol3._is_tank_boiler = False
    pol3._cur_oat_c = -25.0  # COP = max(1.0, 3.2 + (-32)*0.05) = 1.6 -> 1/COP = 0.625
    assert pol3._tou_gas_ratio(12.0) == pytest.approx(1.0 / 1.6, rel=1e-5)
    pol3._cur_oat_c = 7.0  # Nominal COP = 3.2
    assert pol3._tou_gas_ratio(12.0) == pytest.approx(1.0 / 3.2, rel=1e-5)


def test_rl_v3_cold_weather_reheat_trust_region_blocks_gas_explosion(env_and_meta):
    """Verify OAT < 2 C 1-step Reheat Trust-Region locks d_gas <= 20 W even during recovery_ok."""
    import torch

    env, meta = env_and_meta
    qnet = NextGenAHUTwinIQL(35, 3, hidden=16)

    # Monkeypatch score_candidates_cached to strongly reward a high-reheat low-recirc candidate
    class _AdversarialQ:
        def encode_step_cache(self, st):
            return st

        def score_candidates_cached(self, cache, da_t):
            # Massive positive advantage for every candidate except base
            return torch.full((da_t.shape[0],), 10.0, dtype=torch.float32)

    pol = NextGenArm5RLPolicy(meta, env.action_space, ahu_critics=[_AdversarialQ()], lambda_q=500.0)
    obs, _ = env.reset()
    obs_arr = np.asarray(obs, dtype=float).reshape(-1)
    zt = pol._zone_temperatures(obs_arr)
    pol._cur_q_step_caches = [torch.zeros(35)]

    group = pol.groups[0]
    free = np.full(pol.n_zones, -0.3)
    low = np.full(pol.n_zones, 294.5)
    high = np.full(pol.n_zones, 297.5)
    max_flow = np.full(pol.n_zones, 2.0)

    # Arctic outside temp: -25 C = 248.15 K (< 275.15 K)
    # Note: call NextGenSymmetricPhysicsPolicy directly (NOT super(NextGenArm5RLPolicy, pol),
    # which would resolve to NextGenRLMixin itself and make the test tautological!).
    from nextgen_physics_base import NextGenSymmetricPhysicsPolicy

    outside_cold = 248.15
    data_base = NextGenSymmetricPhysicsPolicy._candidate_objectives(
        pol, group, zt, free, low, high, max_flow, outside_cold, 340.0
    )
    data_rl = pol._candidate_objectives(
        group, zt, free, low, high, max_flow, outside_cold, 340.0
    )
    base_idx = int(np.argmin(data_base["objective"]))
    rl_idx = int(np.argmin(data_rl["objective"]))

    reheat_base = float(data_base["reheat"][base_idx].sum())
    reheat_rl = float(data_rl["reheat"][rl_idx].sum())
    recirc_base = float(data_base["recirc"][base_idx])
    recirc_rl = float(data_rl["recirc"][rl_idx])

    assert reheat_rl <= reheat_base + 20.0 + 1e-6, f"Gas spike violated trust region: {reheat_rl} vs {reheat_base}"
    assert recirc_rl >= recirc_base - 0.05 - 1e-6, f"Recirc drop violated cold guard: {recirc_rl} vs {recirc_base}"

    # Verify AHU-Twin-IQL NEVER overrides an OFF base decision into ON at -25 C
    zt_comf = np.full(pol.n_zones, 295.5)
    pol_off = NextGenArm5RLPolicy(meta, env.action_space, ahu_critics=[_AdversarialQ()], lambda_q=5000.0)
    pol_off._cur_q_step_caches = [torch.zeros(35)]
    d_b_off = NextGenSymmetricPhysicsPolicy._candidate_objectives(
        pol_off, group, zt_comf, np.zeros(pol.n_zones), low, high, max_flow, outside_cold, 340.0
    )
    d_r_off = pol_off._candidate_objectives(
        group, zt_comf, np.zeros(pol.n_zones), low, high, max_flow, outside_cold, 340.0
    )
    assert float(d_b_off["off_objective"]) <= float(np.min(d_b_off["objective"]))
    assert float(d_r_off["off_objective"]) <= float(np.min(d_r_off["objective"])), "AHU-Twin-IQL overrode OFF to ON!"


# ---------------------------------------------------------------------------
# 2. Entity-Factored Architecture: Parity, Zero-Init, Topology Invariance, Shield
# ---------------------------------------------------------------------------
def test_entity_factored_pytorch_numpy_exact_parity_and_empty_group():
    import torch

    ActorCritic = _build_entity_actor_critic_cls()
    torch.manual_seed(123)
    model = ActorCritic(macro_steps=8)
    # Give non-zero weights to actor heads to test full non-trivial numerical parity
    with torch.no_grad():
        model.a_head.weight.normal_(0.0, 0.25)
        model.a_head.bias.normal_(0.0, 0.1)
        model.p_head.weight.normal_(0.0, 0.25)
        model.p_head.bias.normal_(0.0, 0.1)
    model.eval()
    np_actor = EntityFactoredNumpyActor(model.export_numpy())

    # Test 2 completely different building topologies, including an empty AHU group!
    rng = np.random.default_rng(7)
    topologies = [
        (5, 2, [[0, 1, 2], [3, 4]]),
        (17, 4, [[0, 1, 2, 3, 4], [], [5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16]]),
    ]
    for n_z, n_k, groups in topologies:
        zx = rng.normal(0.0, 1.0, size=(n_z, ZONE_FEAT_DIM)).astype(np.float32)
        ax = rng.normal(0.0, 1.0, size=(n_k, AHU_RAW_DIM)).astype(np.float32)
        px = rng.normal(0.0, 1.0, size=(PLANT_RAW_DIM,)).astype(np.float32)

        with torch.no_grad():
            dp, da, val = model.forward_trajectory(
                torch.from_numpy(zx).unsqueeze(0),
                torch.from_numpy(ax).unsqueeze(0),
                torch.from_numpy(px).unsqueeze(0),
                groups,
            )
            pt_p = dp.mean.squeeze(0).numpy()
            pt_a = da.mean.squeeze(0).numpy()
        assert np.isfinite(float(val.item()))

        np_p, np_a = np_actor.act({"zone_x": zx, "ahu_x": ax, "plant_x": px, "groups": groups})
        assert np.allclose(pt_p, np_p, atol=1e-5), f"Plant parity mismatch: {pt_p} vs {np_p}"
        assert np.allclose(pt_a, np_a, atol=1e-5), f"AHU parity mismatch: {pt_a} vs {np_a}"


def test_zero_init_hierarchical_rl_bit_for_bit_parity_with_apex_v3(env_and_meta):
    env, meta = env_and_meta
    base_pol = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    zero_w = make_zero_init_entity_weights(macro_steps=6)
    rl_pol = HierarchicalRLInferencePolicy(meta, env.action_space, weights=zero_w)

    obs, _ = env.reset()
    for _ in range(18):
        a_base = base_pol.get_action(obs)
        a_rl = rl_pol.get_action(obs)
        assert np.array_equal(a_base["continuous_action"], a_rl["continuous_action"])
        assert np.array_equal(a_base["discrete_action"], a_rl["discrete_action"])
        obs, _, _, _, _ = env.step(a_base)


def test_hard_comfort_shield_on_rl_band_shift(env_and_meta):
    """RL deadband shift must STRICTLY stay inside [base_low, base_high] (Shadow Price Theorem)."""
    env, meta = env_and_meta
    pol_base = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    pol_rl = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    obs, _ = env.reset()
    obs_arr = np.asarray(obs, dtype=float).reshape(-1)
    # Force occupied mode
    if pol_base.comfort_now_index is not None:
        obs_arr[pol_base.comfort_now_index] = 1.0
    zt = pol_base._zone_temperatures(obs_arr)
    pol_base.slow_temperature = zt.copy()
    pol_rl.slow_temperature = zt.copy()

    lo_b, hi_b, mode_b = pol_base._band(obs_arr, zt)
    assert mode_b is True

    # Test both extreme positive and extreme negative per-AHU RL shifts
    for sign in (1.0, -1.0):
        pol_rl.set_rl_macro_action([0.0, 0.0], np.full(pol_rl.num_ahus, sign))
        lo_r, hi_r, _ = pol_rl._band(obs_arr, zt)
        assert np.all(lo_r >= lo_b - 1e-9), "RL loosened lower comfort bound!"
        assert np.all(hi_r <= hi_b + 1e-9), "RL loosened upper comfort bound!"
        assert np.all(hi_r - lo_r >= 0.15 - 1e-6), "RL collapsed comfort deadband!"


def test_climate_normalized_gae_scale_invariance():
    """Extreme-magnitude Fairbanks rewards (100x scale) must produce identical normalized advantages."""
    rng = np.random.default_rng(0)
    r_atl = rng.normal(-0.02, 0.01, size=48).astype(np.float32)
    r_fbk = (r_atl * 100.0).astype(np.float32)
    trajs = [
        {"climate": "atlanta", "rewards": r_atl},
        {"climate": "fairbanks", "rewards": r_fbk},
    ]
    vals = [np.zeros(48, dtype=np.float32), np.zeros(48, dtype=np.float32)]
    advs, _ = compute_climate_normalized_gae(trajs, vals, gamma=0.985, gae_lambda=0.95)
    assert np.allclose(advs[0], advs[1], atol=1e-5)
    assert abs(float(np.mean(advs[0]))) < 1e-5
    assert abs(float(np.std(advs[0])) - 1.0) < 1e-4


def test_building_disjoint_split_has_zero_building_leakage():
    all_scens = sorted([p.parent for p in (ROOT / "smart_buildings" / "training_scenarios").rglob("config.gin")])
    for fold_id in (0, 1, 2):
        tr, va = _select_train_val_scenarios(all_scens, split_mode="building_fold", fold_id=fold_id)
        tr_b = {s.parts[-2] for s in tr}
        va_b = {s.parts[-2] for s in va}
        assert len(tr_b & va_b) == 0, f"Building leakage in fold {fold_id}: {tr_b & va_b}"
        assert len(va) == 10 and len(tr) == 20


# ---------------------------------------------------------------------------
# 3. Resilience, Single-Thread Speed, & Standalone Notebook Verification
# ---------------------------------------------------------------------------
def test_apex_v3_and_hierarchical_rl_nan_inf_and_speed(env_and_meta):
    env, meta = env_and_meta
    w = make_zero_init_entity_weights(macro_steps=6)
    pol = HierarchicalRLInferencePolicy(meta, env.action_space, weights=w)
    obs, _ = env.reset()

    t_pol = 0.0
    n_steps = 24
    for step in range(n_steps):
        cur_obs = obs
        if step == 12:
            cur_obs = np.array(obs, dtype=float)
            cur_obs[::3] = np.nan
            cur_obs[1::5] = np.inf
        t0 = time.perf_counter()
        act = pol.get_action(cur_obs)
        t_pol += (time.perf_counter() - t0) * 1000.0
        c = act["continuous_action"]
        d = act["discrete_action"]
        assert c.dtype == np.float32 and d.dtype == np.int32
        assert np.all(np.isfinite(c)) and np.all((c >= -1.0) & (c <= 1.0))
        assert np.all((d == 0) | (d == 1))
        obs, r, _, _, _ = env.step(act)
        assert np.isfinite(float(r))

    ms_per_step = t_pol / n_steps
    # Generous threshold for pytest under load; true 1-thread benchmark measured separately
    assert ms_per_step < 50.0, f"Policy unexpectedly slow: {ms_per_step:.2f} ms/step"


def test_generated_notebooks_ast_metadata_zero_torch_and_extraction():
    sub_nb_path = ROOT / "notebooks" / "03_nextgen_and_smdp" / "submit_nextgen_apex_inference_only.ipynb"
    trn_nb_path = ROOT / "notebooks" / "03_nextgen_and_smdp" / "run_hierarchical_ppo_kaggle.ipynb"
    assert sub_nb_path.exists() and trn_nb_path.exists()

    # 1. Verify standalone submission notebook
    sub_nb = json.loads(sub_nb_path.read_text(encoding="utf-8"))
    kmeta = sub_nb["metadata"]["kaggle"]
    assert kmeta["isGpuEnabled"] is False
    assert kmeta["isInternetEnabled"] is False
    code_cells = [c for c in sub_nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 2
    cell1_src = "".join(code_cells[0]["source"])
    cell2_src = "".join(code_cells[1]["source"])
    ast.parse(cell1_src)
    ast.parse(cell2_src)
    assert "ACTIVE_DOWNWARD_STEP_K" not in cell1_src, "Stale ASHP crash bug still present in submit notebook!"
    assert "torch" not in cell2_src, "torch must NOT appear in submission inference cell!"
    assert "inference_server.serve()" in cell2_src
    assert "HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS" in cell2_src
    assert "submission.parquet" in cell2_src

    # Execute Cell 1 and verify extracted modules import cleanly with ZERO torch
    ns = {}
    exec(cell1_src, ns)
    mod_dir = ns["MOD_DIR"]
    for fname in (
        "physics_foundation.py",
        "nextgen_physics_base.py",
        "nextgen_boost_policies.py",
        "nextgen_apex_hybrid.py",
        "hierarchical_residual_ppo.py",
    ):
        assert (mod_dir / fname).exists()
        ast.parse((mod_dir / fname).read_text(encoding="utf-8"))

    # 2. Verify GPU training notebook
    trn_nb = json.loads(trn_nb_path.read_text(encoding="utf-8"))
    trn_kmeta = trn_nb["metadata"]["kaggle"]
    assert trn_kmeta["isGpuEnabled"] is True
    assert trn_kmeta["isInternetEnabled"] is True, "Training notebook needs Internet ON for pip install gin-config!"
    trn_code = [c for c in trn_nb["cells"] if c["cell_type"] == "code"]
    assert len(trn_code) == 2
    for c in trn_code:
        ast.parse("".join(c["source"]))
    assert "train_hierarchical_ppo" in "".join(trn_code[1]["source"])
    assert "split_mode='building_fold'" in "".join(trn_code[1]["source"])
    assert "batch_scenarios=10" in "".join(trn_code[1]["source"])


def test_empty_day_counter_does_not_blind_mpc_or_disable_ahu_net_after_holiday(env_and_meta):
    """Regression test: cumulative empty_day_relaxed_steps > 0 must NOT corrupt subsequent occupied days."""
    env, meta = env_and_meta
    pol = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    pol.set_rl_macro_action([0.0, 0.0], np.ones(pol.num_ahus))
    obs, _ = env.reset()
    obs_occ = np.asarray(obs, dtype=float).reshape(-1)
    obs_occ[pol.comfort_now_index] = 1.0
    obs_occ[pol.occupancy_index] = 50.0  # Normal occupied workday!
    zt = pol._zone_temperatures(obs_occ)
    pol.slow_temperature = zt.copy()

    lo_before, hi_before, _ = pol._band(obs_occ, zt)
    # Simulate an earlier holiday (50 relaxed steps earlier in the month)
    pol.empty_day_relaxed_steps = 50
    lo_after, hi_after, _ = pol._band(obs_occ, zt)
    assert pol._cur_step_empty_relaxed is False
    assert np.allclose(lo_before, lo_after, atol=1e-9), "ahu_net was permanently disabled after holiday!"
    assert np.allclose(hi_before, hi_after, atol=1e-9)

    # Verify 5-step MPC future cost is NOT blinded on an occupied day after a holiday
    pol.step_count = 500
    pol.plan_mode = True
    pol.plan_hour = 10.0
    T_cold = np.array([zt[pol.groups[0]] - 2.0])
    fut = pol._mpc_future_costs_water(
        pol.groups[0], T_cold, np.zeros(pol.groups[0].size), 250.0, np.full(pol.groups[0].size, 2.0), 340.0
    )
    assert float(fut[0]) > 1000.0, f"MPC future cost blinded after holiday: {fut[0]}"


def test_rl_precond_early_weekday_activation_and_weekend_safety(env_and_meta):
    """Positive rl_precond_delta_h must activate preconditioning at 04:30 on weekdays, NEVER on weekends."""
    import math

    env, meta = env_and_meta
    pol = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    pol.set_rl_macro_action([1.0, 0.0], None)  # precondition_hours = 2.0h
    obs, _ = env.reset()
    obs_430 = np.asarray(obs, dtype=float).reshape(-1)
    ang_h = 2.0 * math.pi * 4.5 / 24.0
    obs_430[pol.field_index["hod_sin_000"]] = math.sin(ang_h)
    obs_430[pol.field_index["hod_cos_000"]] = math.cos(ang_h)
    obs_430[pol.comfort_now_index] = 0.0
    obs_430[pol.comfort_soon_index] = 0.0  # Simulator hasn't flipped comfort_soon yet at 04:30
    zt_cold = np.full(pol.n_zones, 285.0)
    pol.slow_temperature = zt_cold.copy()

    # Monday (dow=0) -> MUST start preconditioning (> 280 K, not standby 200 K!)
    obs_mon = obs_430.copy()
    obs_mon[pol.field_index["dow_sin_000"]] = math.sin(0.0)
    obs_mon[pol.field_index["dow_cos_000"]] = math.cos(0.0)
    lo_mon, _, _ = pol._band(obs_mon, zt_cold)
    assert float(lo_mon[0]) > 280.0, f"Weekday early precond failed to activate: {lo_mon[0]}"

    # Saturday (dow=5) -> MUST stay in standby (200 K), never waste weekend heating!
    obs_sat = obs_430.copy()
    ang_sat = 2.0 * math.pi * 5.0 / 7.0
    obs_sat[pol.field_index["dow_sin_000"]] = math.sin(ang_sat)
    obs_sat[pol.field_index["dow_cos_000"]] = math.cos(ang_sat)
    lo_sat, _, _ = pol._band(obs_sat, zt_cold)
    assert float(lo_sat[0]) == pytest.approx(200.0)


def test_rl_tank_bias_negative_cannot_starve_active_coils(env_and_meta):
    """Negative rl_tank_bias_k must not drop water setpoint below required_water_target without tank surplus."""
    env, meta = env_and_meta
    pol = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    pol.set_rl_macro_action([0.0, -1.0], None)  # rl_tank_bias_k = -6.0 K
    pol.water_observation_valid = True
    pol.required_water_target = 338.0
    pol._step_selected_reheat_w = 5000.0
    pol.last_heating_step = pol.step_count

    # Tank without surplus heat (observed == req == 338 K): must NOT drop below 338 K
    pol._is_tank_boiler = True
    pol.water_target_observed = 338.0
    assert pol._water_target() >= 338.0 - 1e-6

    # Tank with surplus heat (observed = 345 K > req + 1 K): allowed to coast down toward 332 K
    pol.water_target_observed = 345.0
    assert pol._water_target() < 338.0

    # Tankless ASHP: must NEVER drop below req (338 K)
    pol._is_tank_boiler = False
    pol.water_target_observed = 345.0
    assert pol._water_target() >= 338.0 - 1e-6


def test_zero_torch_import_and_compact_json_export():
    """Fresh Python process importing inference stack must have ZERO torch in sys.modules."""
    import subprocess

    cmd = [
        sys.executable,
        "-c",
        (
            "import json, sys; "
            "import nextgen_apex_hybrid, hierarchical_residual_ppo; "
            "assert 'torch' not in sys.modules, 'torch was imported during inference!'; "
            "w = hierarchical_residual_ppo.make_zero_init_entity_weights(6); "
            "sz = len(json.dumps(w)); "
            "assert sz < 120000, f'Exported JSON too large: {sz}'; "
            "print('OK', sz)"
        ),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "OK" in res.stdout


def test_real_gin_ashp_closed_loop_simulation():
    """End-to-end closed-loop simulation on a real gin-instantiated AirSourceHeatPump building."""
    import tempfile
    import gin
    from smart_buildings.smart_control.simulator import air_source_heat_pump  # noqa: F401

    cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
    txt = (cfg_dir / "config.gin").read_text(encoding="utf-8")
    old_block = (
        "hvac/Boiler:\n"
        "  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n"
        "  heating_rate = %boiler_heating_rate\n"
        "  cooling_rate = %boiler_cooling_rate\n\n"
        "hvac/HotWaterSystem:\n"
        "  pump = @hvac/WaterPump()\n"
        "  heat_source = @hvac/Boiler()"
    )
    new_block = (
        "hvac/AirSourceHeatPump:\n"
        "  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n"
        "  max_heating_capacity_w = 180000.0\n"
        "  nominal_cop = 3.2\n\n"
        "hvac/HotWaterSystem:\n"
        "  pump = @hvac/WaterPump()\n"
        "  heat_source = @hvac/AirSourceHeatPump()"
    )
    assert old_block in txt
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "config.gin"
        p.write_text(txt.replace(old_block, new_block), encoding="utf-8")
        gin.clear_config()
        env = ev.load_hybrid_environment(p)
        env.metrics_path = None
        meta = ev.create_building_meta_data(env, cfg_dir)
        obs, _ = env.reset()
        pol = HierarchicalRLInferencePolicy(meta, env.action_space, weights=make_zero_init_entity_weights(6))
        tot = 0.0
        for _ in range(300):  # 25 hours spanning Sunday standby -> Monday morning warmup & active ASHP heating
            act = pol.get_action(obs)
            obs, r, _, _, _ = env.step(act)
            assert np.isfinite(float(r))
            tot += float(r)
        assert pol._is_tank_boiler is False, f"Failed to detect ASHP plant: votes={pol._ashp_votes}"
        assert pol._ashp_votes >= 2
        assert np.isfinite(tot)
