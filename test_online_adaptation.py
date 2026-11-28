#!/usr/bin/env python3
"""test_online_adaptation.py — Comprehensive benchmark and test suite for OnlineAdaptiveThermalPolicy.

Usage:
    # Run the 288-step simulator comparison benchmark on building_train_8/atlanta_1:
    python test_online_adaptation.py --steps 288

    # Run all unit, edge-case, safety-interlock, OOD-recovery, and simulator tests via pytest:
    pytest test_online_adaptation.py -v
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from online_adaptive_policy import (
    OnlineAdaptiveThermalPolicy,
    OnlineThermalAdapter,
    SmoothClimateGatedActionWrapper,
    compute_climate_sigmoid,
)
from physics_foundation import EmptyDayConsistentPolicy
from smooth_physics_foundation import SmoothEmptyDayConsistentPolicy
from thermal_residual_net import THERMAL_FEAT_V3_DIM, ThermalResidualResNet

DEFAULT_SCENARIO = CUR_DIR / "smart_buildings" / "training_scenarios" / "building_train_8" / "atlanta_1"
COLD_SCENARIO = CUR_DIR / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"


# ---------------------------------------------------------------------------
# Benchmark Rollout Utility
# ---------------------------------------------------------------------------
def run_timed_rollout(env, policy, steps=288, wrap_no_grad=False):
    """Run N simulator steps measuring pure policy get_action latency (ms/step) and rewards."""
    obs, _ = env.reset()
    policy.reset()
    rewards = []
    policy_times_ms = []

    for _ in range(steps):
        t0 = time.perf_counter()
        if wrap_no_grad:
            with torch.no_grad():
                act = policy.get_action(obs)
        else:
            act = policy.get_action(obs)
        t1 = time.perf_counter()
        policy_times_ms.append((t1 - t0) * 1000.0)

        obs, r, term, trunc, info = env.step(act)
        rewards.append(float(r))
        if term or trunc:
            break

    diag = policy.get_diagnostics() if hasattr(policy, "get_diagnostics") else {}
    early_mse_base = early_mse_nn = late_mse_base = late_mse_nn = None
    if hasattr(policy, "_base_mse_history") and len(policy._base_mse_history) >= 8:
        b_arr = np.asarray(policy._base_mse_history, dtype=float)
        n_arr = np.asarray(policy._online_mse_history, dtype=float)
        mid = len(b_arr) // 2
        early_mse_base = float(np.mean(b_arr[:mid]))
        late_mse_base = float(np.mean(b_arr[mid:]))
        early_mse_nn = float(np.mean(n_arr[:mid]))
        late_mse_nn = float(np.mean(n_arr[mid:]))

    return {
        "steps": len(rewards),
        "total_reward": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)),
        "min_reward": float(np.min(rewards)),
        "mean_ms": float(np.mean(policy_times_ms)),
        "median_ms": float(np.median(policy_times_ms)),
        "p95_ms": float(np.percentile(policy_times_ms, 95)),
        "max_ms": float(np.max(policy_times_ms)),
        "diag": diag,
        "early_mse_base": early_mse_base,
        "late_mse_base": late_mse_base,
        "early_mse_nn": early_mse_nn,
        "late_mse_nn": late_mse_nn,
    }


def _make_shifted_thermal_net(bias_k: float = 0.40, max_corr: float = 1.5) -> ThermalResidualResNet:
    """Create a frozen ThermalResidualResNet with a constant OOD shift bias (in Kelvin)."""
    net = ThermalResidualResNet(in_dim=THERMAL_FEAT_V3_DIM, hidden=32, max_corr=max_corr)
    with torch.no_grad():
        net.head.weight.zero_()
        # max_corr * tanh(b) == bias_k => b = atanh(bias_k / max_corr)
        ratio = float(np.clip(bias_k / max_corr, -0.999, 0.999))
        net.head.bias.fill_(float(np.arctanh(ratio)))
    net.eval()
    return net


def _load_real_env_and_meta(scenario_path: Path = DEFAULT_SCENARIO):
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    env = load_hybrid_environment(scenario_path / "config.gin")
    meta = create_building_meta_data(env, scenario_path)
    return env, meta


def _assert_action_in_spec(action_spec, act):
    assert isinstance(act, dict)
    assert "continuous_action" in act and "discrete_action" in act
    assert act["continuous_action"].dtype == np.float32
    assert act["discrete_action"].dtype == np.int32
    for key in ("continuous_action", "discrete_action"):
        space = action_spec[key]
        assert act[key].shape == space.shape, f"{key} shape mismatch: {act[key].shape} vs {space.shape}"
        assert space.contains(act[key]), f"{key} out of spec bounds"


# ---------------------------------------------------------------------------
# Pytest Unit, Safety, Edge-Case & Simulator Tests
# ---------------------------------------------------------------------------
def test_numpy_fast_forward_parity_with_pytorch():
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    net = ThermalResidualResNet(in_dim=THERMAL_FEAT_V3_DIM, hidden=32)
    policy = OnlineAdaptiveThermalPolicy(meta, env.action_spec(), thermal_nets=[net])
    with torch.no_grad():
        for p in policy.adapter.parameters():
            p.normal_(0.0, 0.3)
    policy._sync_adapter_numpy_views()

    x = np.random.default_rng(7).normal(0.0, 1.0, size=(policy.n_zones, THERMAL_FEAT_V3_DIM)).astype(np.float32)
    emb = np.random.default_rng(8).normal(0.0, 1.0, size=(policy.n_zones, 32)).astype(np.float32)
    out_np = policy._forward_adapter_fast(x, emb)
    with torch.no_grad():
        out_pt = policy.adapter(torch.from_numpy(x), torch.from_numpy(emb)).squeeze(-1).numpy()
    assert np.allclose(out_np, out_pt, atol=1e-5), f"Max diff: {np.max(np.abs(out_np - out_pt))}"


def test_layer1_zero_init_identity_and_exact_base_parity():
    adapter = OnlineThermalAdapter(in_dim=THERMAL_FEAT_V3_DIM, hidden_dim=32, emb_dim=16, max_corr=2.0)
    x = torch.randn(10, THERMAL_FEAT_V3_DIM)
    emb = torch.randn(10, 16)
    with torch.no_grad():
        out = adapter(x, emb)
    assert out.shape == (10, 1)
    assert torch.all(out == 0.0), f"Expected exact zero-init identity, got max abs {out.abs().max()}"

    # With online_adaptation=False and no thermal_nets, policy matches EmptyDayConsistentPolicy bit-for-bit
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    base_pol = EmptyDayConsistentPolicy(meta, env.action_spec())
    online_pol = OnlineAdaptiveThermalPolicy(
        meta, env.action_spec(), thermal_nets=None, online_adaptation=False, use_smooth_physics=False
    )
    obs, _ = env.reset()
    base_pol.reset()
    online_pol.reset()
    for _ in range(15):
        a_base = base_pol.get_action(obs)
        a_onl = online_pol.get_action(obs)
        assert np.allclose(a_base["continuous_action"], a_onl["continuous_action"], atol=1e-6)
        assert np.array_equal(a_base["discrete_action"], a_onl["discrete_action"])
        obs, _, term, trunc, _ = env.step(a_base)
        if term or trunc:
            break


def test_layer2_box_clamp_bounds():
    adapter = OnlineThermalAdapter(in_dim=THERMAL_FEAT_V3_DIM, hidden_dim=32, emb_dim=0, max_corr=2.0)
    with torch.no_grad():
        adapter.linear_skip.weight.fill_(100.0)
        adapter.fc2.weight.fill_(100.0)
    x_huge = torch.tensor([[1e5] * THERMAL_FEAT_V3_DIM, [-1e5] * THERMAL_FEAT_V3_DIM], dtype=torch.float32)
    out = adapter(x_huge)
    assert torch.isfinite(out).all()
    assert float(out.max().item()) <= 2.0 + 1e-6
    assert float(out.min().item()) >= -2.0 - 1e-6


def test_layer3_one_way_physics_safety_interlock():
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()
    policy = OnlineAdaptiveThermalPolicy(meta, env.action_spec(), alpha_nn=0.8)

    # Normal warm-up step
    _ = policy.get_action(obs)

    # Force a synthetic cold violation on zone 0: T_zone < T_low - 0.15K
    obs_cold = np.asarray(obs, dtype=float).copy()
    if policy.comfort_now_index is not None:
        obs_cold[policy.comfort_now_index] = 1.0
    if policy.occupancy_index is not None:
        obs_cold[policy.occupancy_index] = 10.0
    z0_idx = int(policy.zone_obs[0])
    assert z0_idx >= 0
    obs_cold[z0_idx] = policy.comfort_band[0] - 2.0

    # Give adapter non-zero weights so we verify interlock suppresses neural drift
    with torch.no_grad():
        policy.adapter.linear_skip.bias.fill_(0.5)

    act = policy.get_action(obs_cold)
    assert policy._safety_interlock_active is True
    assert policy._interlock_count >= 1
    assert abs(policy.parameters["hot_water_target"] - 345.0) < 1e-6

    if policy.water_indices:
        expected_w = float(policy._native_action("supply_water_temperature_setpoint", 345.0, 310.0, 350.0))
        actual_w = float(act["continuous_action"][policy.water_indices[0]])
        assert abs(actual_w - expected_w) < 1e-4

    # Verify _free_drift ignores adapter while interlock is active
    observed = policy._zone_temperatures(obs_cold)
    outside = np.full(policy.n_zones, 290.0)
    drift_interlocked = policy._free_drift(observed, outside, True)
    drift_base = EmptyDayConsistentPolicy._free_drift(policy, observed, outside, True)
    assert np.allclose(drift_interlocked, drift_base, atol=1e-8)


def test_layer4_epistemic_shrinkage_on_poisoned_net():
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    poisoned_net = _make_shifted_thermal_net(bias_k=1.2, max_corr=1.5)
    policy = OnlineAdaptiveThermalPolicy(
        meta,
        env.action_spec(),
        thermal_nets=[poisoned_net],
        alpha_nn=0.8,
        online_adaptation=False,  # keep net poisoned so MSE_nn stays >> 1.2 * MSE_base
        mse_fail_ratio=1.2,
        mse_warmup_steps=6,
    )
    res = run_timed_rollout(env, policy, steps=40)
    diag = res["diag"]
    assert diag["mse_nn"] > 1.2 * diag["mse_base"]
    assert diag["effective_alpha"] == 0.0, f"Expected alpha_eff=0.0 under OOD net, got {diag}"
    assert diag["shrinkage_zero_steps"] > 0


def test_ood_distribution_shift_recovery_on_real_simulator():
    """Verify online adaptation actively shrinks OOD bias of a shifted pretrained net on the real simulator."""
    torch.set_num_threads(1)
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    shifted_net = _make_shifted_thermal_net(bias_k=0.45, max_corr=1.0)
    policy = OnlineAdaptiveThermalPolicy(
        meta,
        env.action_spec(),
        thermal_nets=[shifted_net],
        alpha_nn=0.8,
        online_lr=2e-3,
        optimizer_type="sgd",
        update_freq=4,
        batch_size=32,
        online_adaptation=True,
    )
    res = run_timed_rollout(env, policy, steps=160, wrap_no_grad=True)
    assert res["early_mse_nn"] is not None and res["late_mse_nn"] is not None
    # Online adapter should cut the OOD shift MSE by at least 50% from early half to late half
    assert res["late_mse_nn"] < 0.5 * res["early_mse_nn"], (
        f"Expected OOD MSE to shrink by >50%, got early={res['early_mse_nn']:.4f} -> late={res['late_mse_nn']:.4f}"
    )


def test_online_adaptation_works_inside_torch_no_grad_and_reduces_synthetic_shift():
    """Verify explicit torch.set_grad_enabled(True) works inside outer torch.no_grad() and learns."""
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    policy = OnlineAdaptiveThermalPolicy(
        meta,
        env.action_spec(),
        alpha_nn=0.8,
        online_lr=5e-3,
        optimizer_type="adamw",
        update_freq=4,
        batch_size=16,
        online_adaptation=True,
    )

    x_probe = torch.ones(policy.n_zones, THERMAL_FEAT_V3_DIM)
    assert float(policy.adapter(x_probe).abs().max().item()) == 0.0

    rng = np.random.default_rng(123)
    for _ in range(32):
        x_step = rng.normal(0.0, 0.5, size=(policy.n_zones, THERMAL_FEAT_V3_DIM)).astype(np.float32)
        y_step = (0.4 + 0.25 * x_step[:, 0:1] - 0.15 * x_step[:, 3:4]).astype(np.float32)
        policy._test_buffer.append((x_step, y_step, None))

    x_eval = rng.normal(0.0, 0.5, size=(64, THERMAL_FEAT_V3_DIM)).astype(np.float32)
    y_eval = (0.4 + 0.25 * x_eval[:, 0:1] - 0.15 * x_eval[:, 3:4]).astype(np.float32)
    with torch.no_grad():
        pred_before = policy.adapter(torch.from_numpy(x_eval)).numpy()
        mse_before = float(np.mean((pred_before - y_eval) ** 2))

        for _ in range(40):
            loss = policy._update_online_adapter(batch_size=32)
            assert loss is not None and np.isfinite(loss)

        pred_after = policy.adapter(torch.from_numpy(x_eval)).numpy()
        mse_after = float(np.mean((pred_after - y_eval) ** 2))

    assert policy._online_updates_count == 40
    assert mse_after < 0.25 * mse_before, f"Expected >75% MSE drop, got {mse_before:.4f} -> {mse_after:.4f}"


def test_nan_inf_sensor_dropout_robustness_and_reset_isolation():
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()

    # Kaggle inference server signature: ONLY (building_meta_data, action_spec)
    policy = OnlineAdaptiveThermalPolicy(meta, env.action_spec())
    act0 = policy.get_action(obs)
    _assert_action_in_spec(env.action_spec(), act0)

    # Inject NaN / Inf corruptions
    obs_bad = np.asarray(obs, dtype=float).copy()
    obs_bad[policy.zone_obs[0]] = np.nan
    if policy.outside_obs and policy.outside_obs[0] is not None:
        obs_bad[policy.outside_obs[0]] = np.inf
    if policy.occupancy_index is not None:
        obs_bad[policy.occupancy_index] = -np.inf

    act_bad = policy.get_action(obs_bad)
    assert np.isfinite(act_bad["continuous_action"]).all()
    assert np.isfinite(act_bad["discrete_action"]).all()
    _assert_action_in_spec(env.action_spec(), act_bad)
    assert all(torch.isfinite(p).all() for p in policy.adapter.parameters())

    # Test reset() restores exact deterministic initial state
    policy.reset()
    assert len(policy._test_buffer) == 0
    assert policy._online_updates_count == 0
    assert policy._step_counter == 0
    act0_repeat = policy.get_action(obs)
    assert np.allclose(act0["continuous_action"], act0_repeat["continuous_action"], atol=1e-6)
    assert np.array_equal(act0["discrete_action"], act0_repeat["discrete_action"])


def test_smooth_climate_gated_action_wrapper_dict_safety():
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()
    base_pol = EmptyDayConsistentPolicy(meta, env.action_spec())
    online_pol = OnlineAdaptiveThermalPolicy(meta, env.action_spec(), use_smooth_physics=True)
    wrapper = SmoothClimateGatedActionWrapper(base_pol, online_pol)
    wrapper.reset()

    assert compute_climate_sigmoid(-10.0) > 0.99
    assert compute_climate_sigmoid(30.0) < 0.01
    assert abs(compute_climate_sigmoid(10.0) - 0.5) < 1e-6

    for _ in range(10):
        act = wrapper.get_action(obs)
        _assert_action_in_spec(env.action_spec(), act)
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break


def test_real_simulator_288_steps_and_latency_budget():
    torch.set_num_threads(1)
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)

    base_pol = EmptyDayConsistentPolicy(meta, env.action_spec())
    online_pol = OnlineAdaptiveThermalPolicy(meta, env.action_spec())

    res_base = run_timed_rollout(env, base_pol, steps=288)
    res_onl = run_timed_rollout(env, online_pol, steps=288, wrap_no_grad=True)
    diag = res_onl["diag"]

    assert res_onl["steps"] == 288
    assert np.isfinite(res_onl["total_reward"])
    assert 200 < diag["buffer_len"] <= 288
    assert diag["online_updates"] >= 20
    # Strict Kaggle CPU budget (< 2.0 ms/step incremental overhead over Base; amortized update << 2.0 ms/step)
    overhead_ms = res_onl["median_ms"] - res_base["median_ms"]
    amortized_upd_ms = diag["mean_update_ms"] / float(online_pol.update_freq)
    assert amortized_upd_ms < 1.0, f"Amortized online update too slow: {amortized_upd_ms:.3f} ms/step"
    assert overhead_ms < 2.0, (
        f"Online per-step overhead too high: online={res_onl['median_ms']:.3f}ms vs "
        f"base={res_base['median_ms']:.3f}ms (overhead={overhead_ms:.3f}ms)"
    )


def test_real_simulator_with_frozen_thermal_resnet_ensemble():
    torch.set_num_threads(1)
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)

    nets = [
        ThermalResidualResNet(in_dim=THERMAL_FEAT_V3_DIM, hidden=64),
        ThermalResidualResNet(in_dim=THERMAL_FEAT_V3_DIM, hidden=64),
    ]
    policy = OnlineAdaptiveThermalPolicy(meta, env.action_spec(), thermal_nets=nets)
    assert policy._use_frozen_emb is True
    assert policy.adapter.emb_head is not None
    for n in policy.thermal_nets:
        assert all(not p.requires_grad for p in n.parameters())

    res = run_timed_rollout(env, policy, steps=60, wrap_no_grad=True)
    assert res["steps"] == 60
    assert np.isfinite(res["total_reward"])
    assert res["diag"]["online_updates"] >= 4
    amortized_upd_ms = res["diag"]["mean_update_ms"] / float(policy.update_freq)
    assert amortized_upd_ms < 1.0, f"Amortized ensemble update too slow: {amortized_upd_ms:.3f} ms/step"


def test_epistemic_shrinkage_recovers_after_ood_adaptation():
    """Verify Layer 4 shuts down on an OOD burst AND recovers once recent MSE beats Base."""
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    policy = OnlineAdaptiveThermalPolicy(
        meta,
        env.action_spec(),
        alpha_nn=0.8,
        mse_fail_ratio=1.2,
        mse_warmup_steps=6,
        mse_window=24,
    )
    # 30 bad steps -> must lock alpha to 0.0
    for _ in range(30):
        policy._base_mse_history.append(0.01)
        policy._online_mse_history.append(1.0)
        policy._recent_mse_base.append(0.01)
        policy._recent_mse_nn.append(1.0)
        policy._ema_mse_base = 0.01 if policy._ema_mse_base is None else 0.9 * policy._ema_mse_base + 0.1 * 0.01
        policy._ema_mse_nn = 1.0 if policy._ema_mse_nn is None else 0.9 * policy._ema_mse_nn + 0.1 * 1.0
        policy._update_epistemic_alpha()
    assert policy.effective_alpha == 0.0

    # 80 good steps where adapter beats Base -> must recover back to alpha_nn (not locked for 288 steps!)
    for _ in range(80):
        policy._base_mse_history.append(0.01)
        policy._online_mse_history.append(0.005)
        policy._recent_mse_base.append(0.01)
        policy._recent_mse_nn.append(0.005)
        policy._ema_mse_base = 0.9 * policy._ema_mse_base + 0.1 * 0.01
        policy._ema_mse_nn = 0.9 * policy._ema_mse_nn + 0.1 * 0.005
        policy._update_epistemic_alpha()
    assert abs(policy.effective_alpha - 0.8) < 1e-6, f"Expected recovery to 0.8, got {policy.effective_alpha}"


def test_reset_and_seed_determinism_and_parameter_restoration():
    """Verify deterministic adapter init across reset()/instances and parameter restoration."""
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()
    spec = env.action_spec()

    p1 = OnlineAdaptiveThermalPolicy(meta, spec, use_smooth_physics=True, online_lr=1e-2, update_freq=4, seed=77)
    p2 = OnlineAdaptiveThermalPolicy(meta, spec, use_smooth_physics=True, online_lr=1e-2, update_freq=4, seed=77)
    assert torch.equal(p1.adapter.fc1.weight, p2.adapter.fc1.weight)

    init_pre = p1.parameters["precondition_hours"]
    init_hw = p1.parameters["hot_water_target"]
    w_before = p1.adapter.fc1.weight.detach().clone()

    # Run a rollout with online updates & smooth parameter mutations, then reset
    obs_cur = obs
    acts_run1 = []
    for _ in range(16):
        a = p1.get_action(obs_cur)
        acts_run1.append(a["continuous_action"].copy())
        obs_cur, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break

    p1.reset()
    assert torch.equal(p1.adapter.fc1.weight, w_before)
    assert p1.parameters["precondition_hours"] == init_pre
    assert p1.parameters["hot_water_target"] == init_hw

    # Re-run on fresh env and verify exact multi-step trajectory parity after reset()
    env2, _ = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs_cur2, _ = env2.reset()
    for step_idx in range(len(acts_run1)):
        a2 = p1.get_action(obs_cur2)
        assert np.allclose(a2["continuous_action"], acts_run1[step_idx], atol=1e-6)
        obs_cur2, _, term, trunc, _ = env2.step(a2)
        if term or trunc:
            break


def test_nan_hod_sensors_and_empty_day_single_counting():
    """Verify NaN hod_sin/hod_cos never poison _hour/_cur_ctx/_band, and empty_day_relaxed_steps is not double-counted."""
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()
    spec = env.action_spec()

    p = OnlineAdaptiveThermalPolicy(meta, spec, online_adaptation=False)
    obs_nan_hod = np.asarray(obs, dtype=float).copy()
    obs_nan_hod[p.field_index["hod_sin_000"]] = np.nan
    if p.comfort_now_index is not None:
        obs_nan_hod[p.comfort_now_index] = 0.0
    if p.comfort_soon_index is not None:
        obs_nan_hod[p.comfort_soon_index] = 1.0

    assert np.isfinite(p._hour(obs_nan_hod))
    act = p.get_action(obs_nan_hod)
    assert np.isfinite(p._cur_ctx[0]) and np.isfinite(p._cur_ctx[1])
    _assert_action_in_spec(spec, act)

    # Verify empty_day_relaxed_steps matches EmptyDayConsistentPolicy (no double-counting)
    base = EmptyDayConsistentPolicy(meta, spec)
    p_ed = OnlineAdaptiveThermalPolicy(meta, spec, online_adaptation=False)
    obs_empty = np.asarray(obs, dtype=float).copy()
    if p_ed.comfort_now_index is not None:
        obs_empty[p_ed.comfort_now_index] = 1.0
    if p_ed.occupancy_index is not None:
        obs_empty[p_ed.occupancy_index] = 0.0
    ang = 10.0 * np.pi / 12.0
    obs_empty[p_ed.field_index["hod_sin_000"]] = np.sin(ang)
    obs_empty[p_ed.field_index["hod_cos_000"]] = np.cos(ang)
    base.get_action(obs_empty)
    p_ed.get_action(obs_empty)
    assert base.empty_day_relaxed_steps == 1
    assert p_ed.empty_day_relaxed_steps == 1


def test_layer3_interlock_undampened_by_recovery_steps_and_wrapper_water_boost():
    """Verify Layer 3 fires accurately when recovery_steps=3.5 and wrapper water boost isn't overridden."""
    from physics_foundation import TransferPolicy

    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()
    spec = env.action_spec()

    obs_cold = np.asarray(obs, dtype=float).copy()
    p = OnlineAdaptiveThermalPolicy(meta, spec, parameters={"recovery_steps": 3.5})
    if p.comfort_now_index is not None:
        obs_cold[p.comfort_now_index] = 1.0
    if p.occupancy_index is not None:
        obs_cold[p.occupancy_index] = 10.0
    obs_cold[p.zone_obs[0]] = p.comfort_band[0] - 0.25

    act = p.get_action(obs_cold)
    assert p._safety_interlock_active is True
    _assert_action_in_spec(spec, act)

    # Wrapper paired with SmoothEmptyDayConsistentPolicy whose hot_water_target was lowered & HOLD_STEPS active
    sb = SmoothEmptyDayConsistentPolicy(meta, spec)
    on = OnlineAdaptiveThermalPolicy(meta, spec, use_smooth_physics=True)
    wrapper = SmoothClimateGatedActionWrapper(sb, on)
    sb.last_heating_step = 0
    sb.parameters["hot_water_target"] = 315.0

    obs_very_cold = obs_cold.copy()
    obs_very_cold[sb.zone_obs[0]] = sb.comfort_band[0] - 2.0
    act_w = wrapper.get_action(obs_very_cold)
    _assert_action_in_spec(spec, act_w)
    true_345_norm = float(
        TransferPolicy._native_action(sb, "supply_water_temperature_setpoint", 345.0, 310.0, 350.0)
    )
    for w_idx in sb.water_indices:
        assert abs(float(act_w["continuous_action"][w_idx]) - true_345_norm) < 1e-4


def test_free_drift_mode_flip_not_stale():
    """Verify _free_drift Call #2 uses current mode=True when mode flips False -> True."""
    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()
    spec = env.action_spec()

    p = OnlineAdaptiveThermalPolicy(meta, spec, alpha_nn=1.0, online_adaptation=False)
    with torch.no_grad():
        p.adapter.linear_skip.weight[0, 6] = 0.5  # strong dependence on mode (feature col 6)
    p._sync_adapter_numpy_views()

    obs_night = np.asarray(obs, dtype=float).copy()
    obs_night[p.comfort_now_index] = 0.0
    p.get_action(obs_night)

    obs_morn = obs_night.copy()
    obs_morn[p.comfort_now_index] = 1.0
    p.get_action(obs_morn)
    # mode=1.0 -> raw=0.5 -> 2.0 * tanh(0.5/2.0) ~= 0.4898 (must NOT be 0.0 from Call #1's mode=False!)
    assert float(p._cached_step_nn_corr[0]) > 0.4


def test_caller_net_isolation_and_custom_net_validation():
    """Verify caller thermal_net is never mutated in-place, duck-typed nets don't crash, and bad in_dim raises."""
    import torch.nn as nn

    env, meta = _load_real_env_and_meta(DEFAULT_SCENARIO)
    obs, _ = env.reset()
    spec = env.action_spec()

    caller_net = _make_shifted_thermal_net(0.2)
    caller_net.train()
    for param in caller_net.parameters():
        param.requires_grad_(True)

    p = OnlineAdaptiveThermalPolicy(meta, spec, thermal_nets=[caller_net])
    assert caller_net.training is True
    assert all(param.requires_grad for param in caller_net.parameters())
    assert p.thermal_nets[0] is not caller_net
    assert p.thermal_nets[0].training is False
    assert all(not param.requires_grad for param in p.thermal_nets[0].parameters())

    class CustomNetNoMaxCorr(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(THERMAL_FEAT_V3_DIM, 16))
            self.block1 = nn.Linear(16, 16)
            self.block2 = nn.Linear(16, 16)
            self.head = nn.Linear(16, 1)

        def forward(self, x):
            return self.head(self.in_proj(x))

    p_custom = OnlineAdaptiveThermalPolicy(meta, spec, thermal_nets=[CustomNetNoMaxCorr()])
    assert p_custom._use_frozen_emb is False
    _assert_action_in_spec(spec, p_custom.get_action(obs))

    class BadDimNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(24, 1)

        def forward(self, x):
            return self.lin(x)

    try:
        OnlineAdaptiveThermalPolicy(meta, spec, thermal_nets=[BadDimNet()])
        assert False, "Expected ValueError for in_dim=24 > 18"
    except ValueError:
        pass


def test_minimal_building_single_zone_no_zonemap_delay0():
    """Verify standalone operation on a minimal 1-zone building (zone_map=None, no hod/dow, delay=0, 1D net)."""
    from gymnasium import spaces
    import torch.nn as nn

    meta_min = {
        "n_continuous_action": 6,
        "n_discrete_action": 2,
        "observation_field_names": [
            "VAV_1_zone_air_temperature_sensor",
            "ahs_AHU_1_outside_air_temperature_sensor",
            "supply_water_temperature_sensor",
        ],
        "observation_normalization_metadata": {},
        "action_normalization_metadata": {},
        "temp_indices": [0],
        "pressure_indices": [1, 5],
        "recirculation_indices": [2],
        "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {"supply_air_damper_percentage_command": 4, "reheat_valve_percentage_command": 4}
        },
        "ahu_zone_assignments": {"AHU_1": ["room_1"]},
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (288.0, 302.0),
        "zone_map": None,
    }
    spec_min = spaces.Dict({
        "continuous_action": spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32),
        "discrete_action": spaces.Box(0, 1, shape=(2,), dtype=np.int32),
    })

    class Net1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(THERMAL_FEAT_V3_DIM, 1)

        def forward(self, x):
            return self.lin(x).squeeze(-1)

    p = OnlineAdaptiveThermalPolicy(
        meta_min,
        spec_min,
        parameters={"observation_delay": 0},
        thermal_nets=[Net1D()],
        update_freq=2,
        batch_size=2,
    )
    for t in range(12):
        obs_t = np.array([295.0 + 0.04 * t, 285.0, 335.0], dtype=np.float32)
        act_t = p.get_action(obs_t)
        _assert_action_in_spec(spec_min, act_t)
    diag = p.get_diagnostics()
    assert diag["buffer_len"] == 11
    assert diag["online_updates"] >= 4


# ---------------------------------------------------------------------------
# CLI Benchmark Runner (288-step comparison table)
# ---------------------------------------------------------------------------
def run_benchmark_cli(scenario_path: Path, steps: int = 288, online_lr: float = 1e-5, update_freq: int = 12):
    torch.set_num_threads(1)
    assert scenario_path.exists(), f"Scenario not found: {scenario_path}"

    print("=" * 104)
    print("ONLINE TEST-TIME THERMAL ADAPTATION BENCHMARK")
    print(f"Scenario : {scenario_path}")
    print(f"Steps    : {steps} ({steps / 288.0:.2f} days) | CPU threads=1 | update_freq={update_freq} | lr={online_lr}")
    print("=" * 104)

    # Construct each policy on a freshly loaded env so stochastic occupancy is 100% paired across runs.
    config_builders = [
        ("Base (EmptyDayConsistent)", lambda m, s: EmptyDayConsistentPolicy(m, s), False),
        ("Smooth Base (SmoothEmptyDay)", lambda m, s: SmoothEmptyDayConsistentPolicy(m, s), False),
        (
            "OnlineAdaptive (Default SGD)",
            lambda m, s: OnlineAdaptiveThermalPolicy(
                m, s, thermal_nets=None, online_lr=online_lr, update_freq=update_freq
            ),
            True,
        ),
        (
            "OnlineAdaptive (+SmoothWater)",
            lambda m, s: OnlineAdaptiveThermalPolicy(
                m,
                s,
                thermal_nets=None,
                online_lr=online_lr,
                update_freq=update_freq,
                use_smooth_physics=True,
            ),
            True,
        ),
        (
            "OnlineAdaptive (+FrozenResNet)",
            lambda m, s: OnlineAdaptiveThermalPolicy(
                m,
                s,
                thermal_nets=[ThermalResidualResNet(in_dim=THERMAL_FEAT_V3_DIM, hidden=192)],
                online_lr=online_lr,
                update_freq=update_freq,
            ),
            True,
        ),
        (
            "OnlineAdaptive (OOD Recovery)",
            lambda m, s: OnlineAdaptiveThermalPolicy(
                m,
                s,
                thermal_nets=[_make_shifted_thermal_net(bias_k=0.45, max_corr=1.0)],
                online_lr=2e-3,
                update_freq=4,
                batch_size=32,
            ),
            True,
        ),
    ]

    results = []
    for label, builder, no_grad_flag in config_builders:
        env, meta = _load_real_env_and_meta(scenario_path)
        pol = builder(meta, env.action_spec())
        res = run_timed_rollout(env, pol, steps=steps, wrap_no_grad=no_grad_flag)
        results.append((label, res))

    base_reward = results[0][1]["total_reward"]
    base_med_ms = results[0][1]["median_ms"]
    print(
        f"\n{'Policy':<32} | {'Total Rew':>10} | {'Gain/Base':>10} | {'Med ms':>7} | "
        f"{'Overhead':>8} | {'Upd ms':>7} | {'Updates':>7}"
    )
    print("-" * 104)
    for label, res in results:
        gain = res["total_reward"] - base_reward
        overhead = res["median_ms"] - base_med_ms
        upd = res["diag"].get("online_updates", 0)
        upd_ms = res["diag"].get("mean_update_ms", 0.0)
        print(
            f"{label:<32} | {res['total_reward']:>10.4f} | {gain:>+10.4f} | "
            f"{res['median_ms']:>6.2f}ms | {overhead:>+7.2f}ms | {upd_ms:>6.2f}ms | {upd:>7d}"
        )

    print("\n" + "=" * 104)
    print("ONLINE THERMAL ERROR TRACKING (EARLY HALF vs LATE HALF OF ROLLOUT)")
    print("=" * 104)
    for label, res in results[2:]:
        d = res["diag"]
        print(f"[{label}]")
        print(
            f"  Buffer={d['buffer_len']} | Updates={d['online_updates']} ({d['mean_update_ms']:.3f}ms/upd) | "
            f"EffAlpha={d['effective_alpha']:.3f} | Mean|nn_corr|={d['mean_nn_corr_K']:.5f}K | "
            f"Interlocks={d['interlock_triggers']} | ShrinkZero={d['shrinkage_zero_steps']}"
        )
        print(
            f"  Overall RMSE: Base={d['rmse_base_K']:.5f}K | OnlineNN={d['rmse_nn_K']:.5f}K "
            f"(Delta={d['rmse_nn_K'] - d['rmse_base_K']:+.5f}K)"
        )
        if res["early_mse_base"] is not None:
            e_base = np.sqrt(res["early_mse_base"])
            l_base = np.sqrt(res["late_mse_base"])
            e_nn = np.sqrt(res["early_mse_nn"])
            l_nn = np.sqrt(res["late_mse_nn"])
            print(
                f"  Early Half RMSE: Base={e_base:.5f}K vs OnlineNN={e_nn:.5f}K | "
                f"Late Half RMSE: Base={l_base:.5f}K vs OnlineNN={l_nn:.5f}K"
            )
    print("=" * 104)


def main():
    parser = argparse.ArgumentParser(description="Benchmark OnlineAdaptiveThermalPolicy on Smart Buildings simulator")
    parser.add_argument("--scenario", type=str, default=str(DEFAULT_SCENARIO))
    parser.add_argument("--steps", type=int, default=288)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--update-freq", type=int, default=12)
    args = parser.parse_args()
    run_benchmark_cli(Path(args.scenario), steps=args.steps, online_lr=args.lr, update_freq=args.update_freq)


if __name__ == "__main__":
    main()
