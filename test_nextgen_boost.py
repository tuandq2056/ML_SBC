"""Comprehensive unit + 20-step simulator smoke tests for the 4 NextGen Boost submission notebooks."""
from __future__ import annotations

import ast
import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from nextgen_boost_policies import (
    BOOST_POLICY_REGISTRY,
    NextGenOnlineResidualPolicy,
    NextGenSafeUltraHybridPolicy,
    NextGenTankAdaptivePolicy,
    NextGenTankCoolGuardPolicy,
    NextGenUltraHybridPolicy,
    exact_dynamic_gas_cost_ratio,
)
from smart_buildings import evaluate as ev

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks_meoluoi3"
SUBMIT_NOTEBOOKS = [
    ("submit_boost1_ultra_hybrid.ipynb", "boost4_ultra_hybrid"),
    ("submit_boost2_tank_coolguard.ipynb", "slot2_tank_coolguard"),
    ("submit_boost3_online_residual.ipynb", "boost3_online_residual"),
    ("submit_boost4_safe_ultra_hybrid.ipynb", "slot4_safe_ultra_hybrid"),
]


@pytest.fixture(scope="module")
def env_and_meta():
    cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "atlanta_1"
    env = ev.load_hybrid_environment(cfg_dir / "config.gin")
    meta = ev.create_building_meta_data(env, cfg_dir)
    return env, meta


def test_dynamic_gas_cost_ratio_bounds():
    for h in range(24):
        r_wk = exact_dynamic_gas_cost_ratio(h, is_weekday=True)
        r_we = exact_dynamic_gas_cost_ratio(h, is_weekday=False)
        assert 0.40 <= r_wk <= 0.56, f"Unexpected weekday ratio at h={h}: {r_wk}"
        assert 0.45 <= r_we <= 0.56, f"Unexpected weekend ratio at h={h}: {r_we}"
    assert 0.30 <= exact_dynamic_gas_cost_ratio(float("nan"), True) <= 0.65


@pytest.mark.parametrize("nb_name,expected_key", SUBMIT_NOTEBOOKS)
def test_notebook_structure_metadata_and_ast(nb_name, expected_key):
    nb_path = NB_DIR / nb_name
    assert nb_path.exists(), f"Missing notebook {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    kmeta = nb["metadata"]["kaggle"]
    assert kmeta["accelerator"] == "none"
    assert kmeta["isGpuEnabled"] is False
    assert kmeta["isInternetEnabled"] is False

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 2
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src)
        if idx == 1:
            assert f"SELECTED_POLICY = '{expected_key}'" in src
            assert "inference_server.serve()" in src
            assert "HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS" in src
            assert "submission.parquet" in src
            assert "torch" not in src


@pytest.mark.parametrize("nb_name,expected_key", SUBMIT_NOTEBOOKS)
def test_notebook_cell1_extracts_valid_modules(nb_name, expected_key, tmp_path):
    nb_path = NB_DIR / nb_name
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell1 = "".join(nb["cells"][1]["source"])
    # Execute Cell 1 with a clean namespace
    ns = {}
    exec(cell1, ns)
    mod_dir = ns["MOD_DIR"]
    assert (mod_dir / "physics_foundation.py").exists()
    assert (mod_dir / "nextgen_physics_base.py").exists()
    assert (mod_dir / "nextgen_boost_policies.py").exists()
    # Verify AST and standalone importability of extracted files
    for fname in ("physics_foundation.py", "nextgen_physics_base.py", "nextgen_boost_policies.py"):
        ast.parse((mod_dir / fname).read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("_isolated_boost", mod_dir / "nextgen_boost_policies.py")
    mod = importlib.util.module_from_spec(spec)
    old_path = list(sys.path)
    try:
        sys.path.insert(0, str(mod_dir))
        spec.loader.exec_module(mod)
        assert expected_key in mod.BOOST_POLICY_REGISTRY
    finally:
        sys.path[:] = old_path


@pytest.mark.parametrize("policy_key", [k for _, k in SUBMIT_NOTEBOOKS])
def test_20_step_simulator_smoke_and_action_bounds(env_and_meta, policy_key):
    env, meta = env_and_meta
    cls = BOOST_POLICY_REGISTRY[policy_key]
    pol = cls(meta, env.action_space)
    obs, _ = env.reset()
    for step in range(20):
        act = pol.get_action(obs)
        assert isinstance(act, dict)
        c = act["continuous_action"]
        d = act["discrete_action"]
        assert c.dtype == np.float32
        assert d.dtype == np.int32
        assert c.shape == (meta["n_continuous_action"],)
        assert d.shape == (meta["n_discrete_action"],)
        assert np.all(np.isfinite(c))
        assert np.all((c >= -1.0) & (c <= 1.0))
        assert np.all((d == 0) | (d == 1))
        obs, r, term, trunc, _ = env.step(act)
        assert np.isfinite(float(r))


@pytest.mark.parametrize("policy_key", [k for _, k in SUBMIT_NOTEBOOKS])
def test_nan_and_extreme_obs_resilience(env_and_meta, policy_key):
    env, meta = env_and_meta
    cls = BOOST_POLICY_REGISTRY[policy_key]
    pol = cls(meta, env.action_space)
    obs, _ = env.reset()
    # Normal step
    act0 = pol.get_action(obs)
    assert np.all(np.isfinite(act0["continuous_action"]))
    # Corrupt observation with NaN/Inf
    bad_obs = np.array(obs, dtype=float)
    bad_obs[::3] = np.nan
    bad_obs[1::5] = np.inf
    act_bad = pol.get_action(bad_obs)
    assert np.all(np.isfinite(act_bad["continuous_action"]))
    assert np.all((act_bad["continuous_action"] >= -1.0) & (act_bad["continuous_action"] <= 1.0))
    assert np.all((act_bad["discrete_action"] == 0) | (act_bad["discrete_action"] == 1))


def test_tank_vs_ashp_online_detection(env_and_meta):
    _, meta = env_and_meta
    # Tank Boiler: lags behind setpoint step
    pol_tank = NextGenTankAdaptivePolicy(meta)
    pol_tank._prev_water_obs = 340.0
    pol_tank._prev_water_cmd = 310.0
    pol_tank._update_plant_type(339.5, True)
    pol_tank._prev_water_obs = 339.5
    pol_tank._prev_water_cmd = 310.0
    pol_tank._update_plant_type(339.0, True)
    assert pol_tank._is_tank_boiler is True

    # Tankless ASHP: snaps instantaneously to setpoint
    pol_ashp = NextGenTankAdaptivePolicy(meta)
    pol_ashp._prev_water_obs = 340.0
    pol_ashp._prev_water_cmd = 320.0
    pol_ashp._update_plant_type(320.0, True)
    pol_ashp._prev_water_obs = 320.0
    pol_ashp._prev_water_cmd = 335.0
    pol_ashp._update_plant_type(335.0, True)
    assert pol_ashp._is_tank_boiler is False


def test_online_residual_zero_init_and_cold_interlock(env_and_meta):
    env, meta = env_and_meta
    pol = NextGenOnlineResidualPolicy(meta, env.action_space)
    # Layer 1: Zero-init identity
    feat = np.ones((pol.n_zones, pol.ONLINE_FEAT_DIM), dtype=float)
    assert np.allclose(pol._online_predict(feat), 0.0)
    assert np.allclose(pol._online_alpha(), 0.0)
    # Layer 3: Cold interlock disables alpha even after warmup
    pol.step_count = 100
    pol._ol_base_err[:] = 0.20
    pol._ol_aug_err[:] = 0.10
    pol._ol_interlock_active[:] = True
    assert np.allclose(pol._online_alpha(), 0.0)
    pol._ol_interlock_active[:] = False
    assert np.all(pol._online_alpha() > 0.0)


def test_cooling_guard_syncs_hydraulic_reheat_and_water_target(env_and_meta):
    env, meta = env_and_meta
    for cls in (NextGenUltraHybridPolicy, NextGenTankCoolGuardPolicy):
        pol = cls(meta, env.action_space)
        group = pol.groups[0]
        n = pol.n_zones
        g = group.size
        pol.plan_mode = True
        pol.storage_gate[:] = True
        pol.storage_prefit_error[:] = 0.01
        pol.arx_observed = np.full(n, 297.0)
        pol.history.append({
            "conductance": np.full(n, 500.0),
            "supply": np.full(n, 290.0),
            "reheat": np.zeros(n),
            "outside": np.full(n, 305.0),
            "mode": True,
            "slow": np.full(n, 297.0),
        })
        temperature = np.full(n, pol.comfort_band[1] - 0.1)
        free = np.full(n, 0.2)
        low = np.full(n, pol.comfort_band[0])
        high = np.full(n, pol.comfort_band[1])
        max_flow = np.full(n, 2.0)

        choice = {
            "run": 1, "pressure": 500.0, "setpoint": 292.0, "recirc": 0.7,
            "damper": np.full(g, 0.5), "conductance": np.full(g, 600.0),
            "supply": np.full(g, 292.0), "reheat": np.zeros(g),
        }
        cand_reheat = np.full(g, 1500.0)
        candidate = {
            "run": 1, "pressure": 700.0, "setpoint": 288.0, "recirc": 0.7,
            "damper": np.full(g, 0.6), "conductance": np.full(g, 800.0),
            "supply": np.full(g, 288.0), "reheat": cand_reheat,
        }
        pol._step_selected_reheat_w = 0.0
        pol.required_water_target = 310.0

        # Force cooling guard to see overshoot on choice and improvement on candidate
        preds = iter([np.full(g, pol.comfort_band[1] + 0.15), np.full(g, pol.comfort_band[1] - 0.02)])
        pol._storage_choice_prediction = lambda *a, **kw: next(preds)
        pol._plain_choice = lambda *a, **kw: candidate
        pol._required_target = lambda *a, **kw: 332.5

        out = pol._apply_cooling_guard(choice, group, temperature, free, low, high, max_flow, 305.0, 340.0)
        assert out is candidate
        assert pol._step_selected_reheat_w == pytest.approx(float(np.sum(cand_reheat)))
        assert pol.required_water_target == pytest.approx(332.5)


def test_nan_water_sensor_does_not_cast_false_plant_vote(env_and_meta):
    env, meta = env_and_meta
    pol = NextGenTankAdaptivePolicy(meta, env.action_space)
    obs, _ = env.reset()
    pol.get_action(obs)
    assert pol._prev_water_obs is not None
    # Corrupt water sensor with NaN
    bad = np.array(obs, dtype=float)
    if pol.water_sensor is not None:
        bad[pol.water_sensor] = np.nan
        pol.get_action(bad)
        assert pol._prev_water_obs is None
        votes_before = (pol._tank_lag_votes, pol._ashp_votes)
        pol.get_action(obs)
        assert (pol._tank_lag_votes, pol._ashp_votes) == votes_before


def test_post_warmup_nan_inf_recovery(env_and_meta):
    env, meta = env_and_meta
    for _, key in SUBMIT_NOTEBOOKS:
        pol = BOOST_POLICY_REGISTRY[key](meta, env.action_space)
        obs, _ = env.reset()
        for step in range(44):
            if 38 <= step <= 40:
                bad = np.array(obs, dtype=float)
                bad[::2] = np.nan
                bad[1::4] = np.inf
                act = pol.get_action(bad)
            else:
                act = pol.get_action(obs)
            c = act["continuous_action"]
            d = act["discrete_action"]
            assert np.all(np.isfinite(c)) and np.all((c >= -1.0) & (c <= 1.0))
            assert np.all((d == 0) | (d == 1))
            obs, r, term, trunc, _ = env.step(act)
            assert np.isfinite(float(r))
