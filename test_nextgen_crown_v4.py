"""Comprehensive Unit, Integration, Safety, Latency & Notebook Tests for NextGen Crown v4.

Covers all mandatory verification criteria:
1. Cold-start Day 1-2 of `CtrlY` (`_n_heat < y_min_heat` heavy-building fallback, Warm-Group Late Start,
   weekend `dow >= 5` lock, and learned RLS lead integration).
2. Post-holiday 30-day `_cur_step_empty_relaxed` regression test (cumulative `empty_day_relaxed_steps`
   must NOT blind 5-step MPC or disable `ahu_net` on subsequent occupied workdays).
3. NaN/Inf resilience across sensors (`zone_air_temp`, `dow_sin/cos`, `hod_sin/cos`, `water_sensor`)
   and RLS state finiteness.
4. Real gin-instantiated `AirSourceHeatPump` closed-loop simulation (`_is_tank_boiler is False`,
   dynamic ASHP COP, zero tank-only precharge leak).
5. Fresh-subprocess `'torch' not in sys.modules` + pure-NumPy exported JSON `< 100 KB`.
6. `OMP_NUM_THREADS=1` single-thread latency `< 10 ms/step`.
7. Zero-Init Identity bit-for-bit parity (`CrownV4HierarchicalRLPolicy` vs `NextGenCrownV4Policy`),
   Hard Comfort Shield on RL deadband shifts, and independent ablation switch checks (`[C2]`, `[C4a]`,
   `[C4c]`, `AnchorApexV3` parity).
8. Standalone `submit_nextgen_crown_v4_inference_only.ipynb` and updated `run_hierarchical_ppo_kaggle.ipynb`
   AST, metadata (`gpu`/`internet`), zero-torch, extraction, and Kaggle `SmartBuildingsInferenceServer` checks.
"""
from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import gin
import numpy as np
import pytest

from hierarchical_residual_ppo import (
    CrownV4HierarchicalRLPolicy,
    make_zero_init_entity_weights,
)
from nextgen_apex_hybrid import NextGenApexV3CleanBasePolicy
from nextgen_crown_v4 import (
    CROWN_V4_REGISTRY,
    CrownV4_AnchorApexV3,
    CrownV4_PlusC5_Gain,
    NextGenCrownV4Policy,
)
from smart_buildings import evaluate as ev

ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def env_and_meta():
    cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
    gin.clear_config()
    env = ev.load_hybrid_environment(cfg_dir / "config.gin")
    env.metrics_path = None
    meta = ev.create_building_meta_data(env, cfg_dir)
    return env, meta


# ---------------------------------------------------------------------------
# 1. Ablation Anchor & Switch Fidelity ([C2], [C4a], [C4c])
# ---------------------------------------------------------------------------
def test_anchor_bit_for_bit_parity_with_apex_v3(env_and_meta):
    env, meta = env_and_meta
    p_v3 = NextGenApexV3CleanBasePolicy(meta, env.action_space)
    p_anc = CrownV4_AnchorApexV3(meta, env.action_space)
    obs, _ = env.reset()
    for _ in range(15):
        a3 = p_v3.get_action(obs)
        aa = p_anc.get_action(obs)
        assert np.array_equal(a3["continuous_action"], aa["continuous_action"])
        assert np.array_equal(a3["discrete_action"], aa["discrete_action"])
        obs, _, _, _, _ = env.step(a3)


def test_c2_cold_drift_clip_widened_to_minus8_and_upper_kept_plus5(env_and_meta):
    env, meta = env_and_meta
    p_on = NextGenCrownV4Policy(meta, env.action_space, parameters={"enable_c2_drift_clip": True, "drift_clip_K": 8.0})
    p_off = NextGenCrownV4Policy(meta, env.action_space, parameters={"enable_c2_drift_clip": False})
    zt = np.full(p_on.n_zones, 294.0)
    out_cold = np.full(p_on.n_zones, 238.0)  # -35 C
    for p in (p_on, p_off):
        p.slow_temperature = zt.copy()
        p.arx_observer_mode = False
        p.reference_observer.residual = np.full(p.n_zones, -4.5)
        p.reference_observer.theta[:, 1] = 1.5  # strong cold drift -> raw < -6.5 K

    d_on = p_on._free_drift(zt, out_cold, True)
    d_off = p_off._free_drift(zt, out_cold, True)
    assert np.min(d_off) == pytest.approx(-5.0, abs=1e-6)
    assert np.min(d_on) < -6.0 and np.min(d_on) >= -8.0 - 1e-6

    # Upper clip must stay strictly <= +5.0 K
    p_on.reference_observer.residual = np.full(p_on.n_zones, 9.0)
    d_hot = p_on._free_drift(zt, np.full(p_on.n_zones, 315.0), True)
    assert np.max(d_hot) <= 5.0 + 1e-6


def test_c4a_econ5_grid_and_c4c_desert_precool_gate(env_and_meta):
    env, meta = env_and_meta
    p_on = NextGenCrownV4Policy(meta, env.action_space, parameters={"enable_c4_econ5": True})
    p_off = NextGenCrownV4Policy(meta, env.action_space, parameters={"enable_c4_econ5": False})
    grp = p_on.groups[0]
    zt = np.full(p_on.n_zones, 296.0)
    hi = np.full(p_on.n_zones, 297.0)
    sp_on, rec_on = p_on._operating_points(grp, zt, hi, outside=288.0)
    sp_off, rec_off = p_off._operating_points(grp, zt, hi, outside=288.0)
    assert sp_on.size > sp_off.size  # 5% grid adds finer economizer points
    assert np.all((rec_on >= 0.0) & (rec_on <= p_on.MAX_RECIRCULATION + 1e-9))

    # [C4c] Desert cliff gate: active at 05:15 when OAT > comfort_high - 2 K and T > comfort_high + 2.5 K,
    # inert on mild tropical T = comfort_high + 1.5 K.
    obs, _ = env.reset()
    obs_515 = np.asarray(obs, dtype=float).reshape(-1)
    ang = 2.0 * math.pi * 5.25 / 24.0
    obs_515[p_on.field_index["hod_sin_000"]] = math.sin(ang)
    obs_515[p_on.field_index["hod_cos_000"]] = math.cos(ang)
    obs_515[p_on.comfort_now_index] = 0.0
    obs_515[p_on.comfort_soon_index] = 1.0
    p_on._cur_oat_c = 28.0  # > comfort_high - 2 K (295 K = 21.85 C)
    p_noc4c = NextGenCrownV4Policy(meta, env.action_space, parameters={"enable_hot_night_precool_delay": False})
    p_noc4c._cur_oat_c = 28.0

    # Desert cliff (304 K > 297 + 2.5): damped higher than raw 1-step cliff
    zt_desert = np.full(p_on.n_zones, 304.0)
    p_on.slow_temperature = zt_desert.copy()
    p_noc4c.slow_temperature = zt_desert.copy()
    _, hi_d_on, _ = p_on._band(obs_515, zt_desert)
    _, hi_d_off, _ = p_noc4c._band(obs_515, zt_desert)
    assert np.all(hi_d_on > hi_d_off + 1.0), "Desert pre-cool gentle ramp did not damp 05:15 cliff!"

    # Mild tropical gap (298.5 K <= 297 + 2.5): completely untouched!
    zt_trop = np.full(p_on.n_zones, 298.5)
    p_on.slow_temperature = zt_trop.copy()
    p_noc4c.slow_temperature = zt_trop.copy()
    _, hi_t_on, _ = p_on._band(obs_515, zt_trop)
    _, hi_t_off, _ = p_noc4c._band(obs_515, zt_trop)
    assert np.allclose(hi_t_on, hi_t_off, atol=1e-9), "Tropical mild gap should stay untouched!"


# ---------------------------------------------------------------------------
# 2. Cold-Start Day 1-2 of CtrlY + Weekend Lock + Learned RLS Trigger
# ---------------------------------------------------------------------------
def test_ctrly_coldstart_day1_2_warm_late_start_and_weekend_lock(env_and_meta):
    env, meta = env_and_meta
    pol = NextGenCrownV4Policy(meta, env.action_space)
    # Simulate a heavy multi-zone building (C_tot ~ 55 MJ/K like B2/fairbanks_2) with _n_heat == 0 (Day 1)
    pol.zone_area = np.full(pol.n_zones, 320.0, dtype=float)
    pol.zone_ua = np.full(pol.n_zones, 75.0, dtype=float)
    assert np.all(pol._n_heat == 0)

    obs, _ = env.reset()
    obs_330 = np.asarray(obs, dtype=float).reshape(-1)
    ang_h = 2.0 * math.pi * 3.5 / 24.0  # 03:30 AM (remaining = 2.5 h)
    obs_330[pol.field_index["hod_sin_000"]] = math.sin(ang_h)
    obs_330[pol.field_index["hod_cos_000"]] = math.cos(ang_h)
    obs_330[pol.comfort_now_index] = 0.0
    obs_330[pol.comfort_soon_index] = 0.0
    for idx in pol.outside_obs:
        if idx is not None:
            obs_330[idx] = 248.15  # -25 C

    # Monday (dow=0) + cold building (278 K, gap = 16 K): MUST trigger Day 1-2 Cold-Start Fallback!
    obs_mon = obs_330.copy()
    obs_mon[pol.field_index["dow_sin_000"]] = math.sin(0.0)
    obs_mon[pol.field_index["dow_cos_000"]] = math.cos(0.0)
    zt_cold = np.full(pol.n_zones, 278.0)
    pol.slow_temperature = zt_cold.copy()
    lo_mon, _, mode_mon = pol._band(obs_mon, zt_cold)
    assert mode_mon is False
    assert pol._ctrly_any_started is True, "Day 1-2 Cold-Start Fallback failed to trigger on heavy cold Monday!"
    assert np.all(lo_mon > pol.parameters["standby_minimum"] + 10.0)

    # Warm group (291 K, gap = 3 K <= 6 K) on Monday 03:30 AM: MUST stay in Warm-Group Late Start!
    pol.reset()
    pol.zone_area = np.full(pol.n_zones, 320.0, dtype=float)
    zt_warm = np.full(pol.n_zones, 291.0)
    pol.slow_temperature = zt_warm.copy()
    lo_warm, _, _ = pol._band(obs_mon, zt_warm)
    assert pol._ctrly_any_started is False, "Warm group falsely triggered early start before 05:00!"
    assert np.allclose(lo_warm, pol.parameters["standby_minimum"], atol=1e-6)

    # Saturday (dow=5) + cold building (278 K) at 03:30 AM: MUST NEVER trigger on weekend!
    pol.reset()
    pol.zone_area = np.full(pol.n_zones, 320.0, dtype=float)
    obs_sat = obs_330.copy()
    ang_sat = 2.0 * math.pi * 5.0 / 7.0
    obs_sat[pol.field_index["dow_sin_000"]] = math.sin(ang_sat)
    obs_sat[pol.field_index["dow_cos_000"]] = math.cos(ang_sat)
    pol.slow_temperature = zt_cold.copy()
    lo_sat, _, _ = pol._band(obs_sat, zt_cold)
    assert pol._ctrly_any_started is False, "CtrlY triggered on Saturday!"
    assert np.allclose(lo_sat, pol.parameters["standby_minimum"], atol=1e-6)

    # Learned CtrlY (_n_heat >= y_min_heat) with slow learned heating rate (0.15 K/step) on Monday 03:30 AM:
    pol.reset()
    pol._n_heat[:] = 20
    pol._heat_w[:, 0] = 0.25
    pol._heat_w[:, 1] = 0.08
    pol.slow_temperature = zt_cold.copy()
    lo_learned, _, _ = pol._band(obs_mon, zt_cold)
    assert pol._ctrly_any_started is True, "Learned CtrlY RLS failed to call cold group early!"
    assert np.all(lo_learned > pol.parameters["standby_minimum"] + 10.0)


def test_ctrly_weekday_holiday_abort_at_0500_when_comfort_soon_false(env_and_meta):
    """On a scheduled weekday holiday (dow < 5, comfort_mode_soon == False at 05:00-06:00),
    CtrlY MUST immediately abort preheating instead of blasting full comfort setpoint."""
    env, meta = env_and_meta
    pol = NextGenCrownV4Policy(meta, env.action_space)
    pol.zone_area = np.full(pol.n_zones, 320.0, dtype=float)
    pol.zone_ua = np.full(pol.n_zones, 75.0, dtype=float)
    obs, _ = env.reset()
    zt_cold = np.full(pol.n_zones, 278.0)

    # First trigger CtrlY at 03:30 AM on Monday (before comfort_mode_soon can signal holiday)
    o330 = np.asarray(obs, dtype=float).reshape(-1).copy()
    ang330 = 2.0 * math.pi * 3.5 / 24.0
    o330[pol.field_index["hod_sin_000"]] = math.sin(ang330)
    o330[pol.field_index["hod_cos_000"]] = math.cos(ang330)
    o330[pol.field_index["dow_sin_000"]] = math.sin(0.0)
    o330[pol.field_index["dow_cos_000"]] = math.cos(0.0)
    o330[pol.comfort_now_index] = 0.0
    o330[pol.comfort_soon_index] = 0.0
    for idx in pol.outside_obs:
        if idx is not None:
            o330[idx] = 248.15
    pol.slow_temperature = zt_cold.copy()
    pol._band(o330, zt_cold)
    assert pol._ctrly_any_started is True

    # At 05:00, 05:05, 05:30, 05:50 AM on a weekday holiday (soon == False): MUST abort!
    for hr in (5.0, 5.0 + 5.0 / 60.0, 5.5, 5.0 + 50.0 / 60.0):
        o = o330.copy()
        ang = 2.0 * math.pi * hr / 24.0
        o[pol.field_index["hod_sin_000"]] = math.sin(ang)
        o[pol.field_index["hod_cos_000"]] = math.cos(ang)
        o[pol.comfort_soon_index] = 0.0
        lo, _, mode = pol._band(o, zt_cold)
        assert mode is False
        assert pol._ctrly_any_started is False, f"CtrlY failed to abort weekday holiday at hr={hr:.2f}!"
        assert np.allclose(lo, pol.parameters["standby_minimum"], atol=1e-6)

    # Real gin-injected holiday closed-loop test on B8/fairbanks_8 (Monday Oct 23 = dayofyear 296)
    cfg_dir = ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
    txt = (cfg_dir / "config.gin").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "config.gin"
        p.write_text(txt + "\nhvac/SetpointSchedule.holidays = [296]\n", encoding="utf-8")
        gin.clear_config()
        h_env = ev.load_hybrid_environment(p)
        h_env.metrics_path = None
        h_meta = ev.create_building_meta_data(h_env, cfg_dir)
        h_pol = NextGenCrownV4Policy(h_meta, h_env.action_space)
        h_obs, _ = h_env.reset()
        for step in range(290):
            act = h_pol.get_action(h_obs)
            if 276 <= step < 288:  # Mon 05:00 - 05:55 AM on scheduled holiday
                assert h_pol._ctrly_any_started is False, f"CtrlY stayed active on real holiday at step={step}"
            h_obs, r, _, _, _ = h_env.step(act)
            assert np.isfinite(float(r))


def test_c5_ablation_and_full_response_scale_no_double_slash(env_and_meta):
    """Verify CrownV4_PlusC5_Gain actually configures 0.80 <-> 0.75 and c5_theta5_only=False
    does not double-slash theta[:, 5] below 0.75."""
    env, meta = env_and_meta
    p_c5 = CrownV4_PlusC5_Gain(meta, env.action_space)
    assert p_c5.parameters["adaptive_response_scale"] == pytest.approx(0.80)
    assert p_c5.parameters["heating_response_scale"] == pytest.approx(0.75)

    p_base = NextGenCrownV4Policy(meta, env.action_space, parameters={"enable_c5_adaptive_gain": False})
    p_full = NextGenCrownV4Policy(
        meta,
        env.action_space,
        parameters={
            "enable_c5_adaptive_gain": True,
            "c5_theta5_only": False,
            "adaptive_response_scale": 0.80,
            "heating_response_scale": 0.75,
        },
    )
    assert p_full.parameters["response_scale"] == pytest.approx(0.80)
    assert np.all(p_full.theta[:, 5] > p_base.theta[:, 5] * 1.04)
    p_full._last_pump_dp = 18.0
    p_full._last_low = np.full(p_full.n_zones, 295.0)
    p_full._apply_adaptive_gain(np.full(p_full.n_zones, 290.0))
    ratio = p_full.theta[:, 5] / p_base.theta[:, 5]
    assert np.all((ratio >= 0.98) & (ratio <= 1.02)), f"Double-slash regression: ratio={ratio[:3]}"


# ---------------------------------------------------------------------------
# 3. Post-Holiday 30-Day `_cur_step_empty_relaxed` Regression Test
# ---------------------------------------------------------------------------
def test_post_holiday_empty_day_counter_does_not_blind_mpc_or_ahu_net(env_and_meta):
    env, meta = env_and_meta
    pol = NextGenCrownV4Policy(meta, env.action_space)
    pol.set_rl_macro_action([0.0, 0.0], np.ones(pol.num_ahus))
    obs, _ = env.reset()
    obs_occ = np.asarray(obs, dtype=float).reshape(-1)
    obs_occ[pol.comfort_now_index] = 1.0
    obs_occ[pol.occupancy_index] = 55.0
    zt = pol._zone_temperatures(obs_occ)
    pol.slow_temperature = zt.copy()

    lo_before, hi_before, _ = pol._band(obs_occ, zt)
    # Simulate an earlier holiday in a 30-day episode (80 relaxed steps)
    pol.empty_day_relaxed_steps = 80
    lo_after, hi_after, _ = pol._band(obs_occ, zt)
    assert pol._cur_step_empty_relaxed is False
    assert np.allclose(lo_before, lo_after, atol=1e-9), "ahu_net disabled on occupied day after holiday!"
    assert np.allclose(hi_before, hi_after, atol=1e-9)

    # Verify 5-step MPC future cost is NOT blinded on an occupied day after a holiday
    pol.step_count = 1500
    pol.plan_mode = True
    pol.plan_hour = 10.0
    T_cold = np.array([zt[pol.groups[0]] - 2.0])
    fut = pol._mpc_future_costs_water(
        pol.groups[0], T_cold, np.zeros(pol.groups[0].size), 250.0, np.full(pol.groups[0].size, 2.0), 340.0
    )
    assert float(fut[0]) > 1000.0, f"5-step MPC future cost blinded after holiday: {fut[0]}"


# ---------------------------------------------------------------------------
# 4. Zero-Init Parity, Hard Comfort Shield & NaN/Inf Resilience
# ---------------------------------------------------------------------------
def test_crown_v4_zero_init_parity_and_hard_comfort_shield(env_and_meta):
    env, meta = env_and_meta
    base_pol = NextGenCrownV4Policy(meta, env.action_space)
    zero_w = make_zero_init_entity_weights(macro_steps=6)
    rl_pol = CrownV4HierarchicalRLPolicy(meta, env.action_space, weights=zero_w)

    obs, _ = env.reset()
    for _ in range(18):
        a_base = base_pol.get_action(obs)
        a_rl = rl_pol.get_action(obs)
        assert np.array_equal(a_base["continuous_action"], a_rl["continuous_action"])
        assert np.array_equal(a_base["discrete_action"], a_rl["discrete_action"])
        obs, _, _, _, _ = env.step(a_base)

    # Hard Comfort Shield: RL deadband shift strictly INSIDE [base_low, base_high]
    obs_occ = np.asarray(obs, dtype=float).reshape(-1)
    obs_occ[base_pol.comfort_now_index] = 1.0
    obs_occ[base_pol.occupancy_index] = 40.0
    zt = base_pol._zone_temperatures(obs_occ)
    p_b = NextGenCrownV4Policy(meta, env.action_space)
    p_r = NextGenCrownV4Policy(meta, env.action_space)
    p_b.slow_temperature = zt.copy()
    p_r.slow_temperature = zt.copy()
    lo_b, hi_b, _ = p_b._band(obs_occ, zt)
    for sign in (1.0, -1.0):
        p_r.set_rl_macro_action([0.0, 0.0], np.full(p_r.num_ahus, sign))
        lo_r, hi_r, _ = p_r._band(obs_occ, zt)
        assert np.all(lo_r >= lo_b - 1e-9), "RL loosened lower comfort bound!"
        assert np.all(hi_r <= hi_b + 1e-9), "RL loosened upper comfort bound!"
        assert np.all(hi_r - lo_r >= 0.15 - 1e-6), "RL collapsed deadband!"


def test_nan_inf_resilience_and_rls_finiteness(env_and_meta):
    env, meta = env_and_meta
    pol = CrownV4HierarchicalRLPolicy(meta, env.action_space, weights=make_zero_init_entity_weights(6))
    obs, _ = env.reset()
    for step in range(24):
        cur_obs = np.array(obs, dtype=float)
        if step in (6, 12, 18):
            cur_obs[::3] = np.nan
            cur_obs[1::5] = np.inf
            cur_obs[2::7] = -np.inf
        act = pol.get_action(cur_obs)
        c = act["continuous_action"]
        d = act["discrete_action"]
        assert c.dtype == np.float32 and d.dtype == np.int32
        assert np.all(np.isfinite(c)) and np.all((c >= -1.0) & (c <= 1.0))
        assert np.all((d == 0) | (d == 1))
        assert np.all(np.isfinite(pol._heat_w)) and np.all(np.isfinite(pol._cool_w))
        obs, r, _, _, _ = env.step(act)
        assert np.isfinite(float(r))


# ---------------------------------------------------------------------------
# 5. Real Gin-Instantiated AirSourceHeatPump (ASHP) Closed-Loop Test
# ---------------------------------------------------------------------------
def test_real_gin_ashp_closed_loop_crown_v4():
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
        pol = CrownV4HierarchicalRLPolicy(meta, env.action_space, weights=make_zero_init_entity_weights(6))
        tot = 0.0
        for _ in range(300):
            act = pol.get_action(obs)
            obs, r, _, _, _ = env.step(act)
            assert np.isfinite(float(r))
            tot += float(r)
        assert pol._is_tank_boiler is False, f"Failed to detect ASHP: votes={pol._ashp_votes}"
        assert pol._ashp_votes >= 2
        assert np.isfinite(tot)
        # Verify dynamic ASHP COP ratio
        pol._cur_oat_c = -25.0
        assert pol._tou_gas_ratio(12.0) == pytest.approx(1.0 / 1.6, rel=1e-5)


# ---------------------------------------------------------------------------
# 6. Fresh Subprocess Zero-Torch, < 100 KB JSON & OMP_NUM_THREADS=1 < 10 ms/step
# ---------------------------------------------------------------------------
def test_fresh_subprocess_zero_torch_and_compact_json_under_100kb():
    cmd = [
        sys.executable,
        "-c",
        (
            "import json, sys; "
            "import nextgen_crown_v4, hierarchical_residual_ppo; "
            "assert 'torch' not in sys.modules, 'torch leaked into inference imports!'; "
            "w = hierarchical_residual_ppo.make_zero_init_entity_weights(6); "
            "sz = len(json.dumps(w, separators=(',', ':'))); "
            "assert sz < 100000, f'Exported pure-NumPy JSON >= 100 KB: {sz}'; "
            "print('OK_ZERO_TORCH', sz)"
        ),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "OK_ZERO_TORCH" in res.stdout


def test_single_thread_omp1_latency_under_10ms_per_step():
    """Verify strict < 10 ms/step single-thread latency on BOTH 30-zone B8 AND heaviest 85-zone B2."""
    env_vars = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env_vars[k] = "1"
    env_vars["WRAPT_DISABLE_EXTENSIONS"] = "true"
    script = (
        "import time, sys, gin\n"
        "from pathlib import Path\n"
        "from smart_buildings import evaluate as ev\n"
        "from hierarchical_residual_ppo import CrownV4HierarchicalRLPolicy, make_zero_init_entity_weights\n"
        "assert 'torch' not in sys.modules\n"
        "for sc in ('building_train_8/fairbanks_8', 'building_train_2/fairbanks_2'):\n"
        "    cfg = Path('smart_buildings/training_scenarios') / sc\n"
        "    gin.clear_config()\n"
        "    env = ev.load_hybrid_environment(cfg / 'config.gin')\n"
        "    env.metrics_path = None\n"
        "    meta = ev.create_building_meta_data(env, cfg)\n"
        "    pol = CrownV4HierarchicalRLPolicy(meta, env.action_space, weights=make_zero_init_entity_weights(6))\n"
        "    obs, _ = env.reset()\n"
        "    t_pol = 0.0\n"
        "    n = 120\n"
        "    for _ in range(n):\n"
        "        t0 = time.perf_counter()\n"
        "        act = pol.get_action(obs)\n"
        "        t_pol += (time.perf_counter() - t0) * 1000.0\n"
        "        obs, _, _, _, _ = env.step(act)\n"
        "    ms = t_pol / n\n"
        "    print(f'MS_PER_STEP[{sc}]={ms:.3f} (zones={pol.n_zones})')\n"
        "    assert ms < 10.0, f'Single-thread latency too slow on {sc}: {ms:.3f} ms/step'\n"
    )
    cmd = [sys.executable, "-c", script]
    res = subprocess.run(cmd, cwd=str(ROOT), env=env_vars, capture_output=True, text=True)
    assert res.returncode == 0, f"Latency test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "MS_PER_STEP[building_train_8/fairbanks_8]=" in res.stdout
    assert "MS_PER_STEP[building_train_2/fairbanks_2]=" in res.stdout


# ---------------------------------------------------------------------------
# 7. Standalone Submission & GPU PPO Notebook Verification
# ---------------------------------------------------------------------------
def test_crown_v4_notebooks_ast_metadata_zero_torch_and_extraction():
    sub_nb_path = ROOT / "submit_nextgen_crown_v4_inference_only.ipynb"
    trn_nb_path = ROOT / "run_hierarchical_ppo_kaggle.ipynb"
    assert sub_nb_path.exists() and trn_nb_path.exists()

    # 1. Standalone submission notebook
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
    assert "torch" not in cell2_src, "torch must NOT appear in submission inference cell!"
    assert "wu_weights" not in cell2_src
    assert "SmartBuildingsInferenceServer" in cell2_src
    assert "inference_server.serve()" in cell2_src
    assert "inference_server.run(competition_data_folder=str(COMP_DIR))" in cell2_src
    assert "HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS" in cell2_src
    assert "submission.parquet" in cell2_src

    # Execute Cell 1 and verify all 6 modules extract, parse cleanly, and contain ZERO forbidden imports
    ns = {}
    exec(cell1_src, ns)
    mod_dir = ns["MOD_DIR"]
    assert not (mod_dir / "wu_weights.py").exists()
    for fname in (
        "physics_foundation.py",
        "nextgen_physics_base.py",
        "nextgen_boost_policies.py",
        "nextgen_apex_hybrid.py",
        "nextgen_crown_v4.py",
        "hierarchical_residual_ppo.py",
    ):
        fpath = mod_dir / fname
        assert fpath.exists(), f"Missing extracted module: {fname}"
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("wu_weights", "wu_core", "ctrl_x", "ctrl_y")
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "") not in ("wu_weights", "wu_core", "ctrl_x", "ctrl_y")

    # Verify standalone importability from MOD_DIR alone (repo root stripped from sys.path) with 0 torch
    repo_root_lower = str(ROOT.resolve()).lower()
    mod_dir_str = str(mod_dir.resolve())
    iso_script = (
        f"import sys, pathlib; "
        f"sys.path = [r'{mod_dir_str}'] + [p for p in sys.path if p and str(pathlib.Path(p).resolve()).lower() != r'{repo_root_lower}']; "
        "import nextgen_crown_v4, hierarchical_residual_ppo; "
        "assert 'torch' not in sys.modules; "
        f"assert str(pathlib.Path(nextgen_crown_v4.__file__).parent.resolve()).lower() == r'{mod_dir_str.lower()}'; "
        "print('ISOLATED_OK', nextgen_crown_v4.NextGenCrownV4Policy.name)"
    )
    with tempfile.TemporaryDirectory() as iso_cwd:
        iso_res = subprocess.run([sys.executable, "-c", iso_script], cwd=iso_cwd, capture_output=True, text=True)
        assert iso_res.returncode == 0, f"Isolated notebook import failed:\n{iso_res.stderr}"
        assert "ISOLATED_OK nextgen_crown_v4" in iso_res.stdout

    # 2. Updated GPU PPO training notebook
    trn_nb = json.loads(trn_nb_path.read_text(encoding="utf-8"))
    trn_kmeta = trn_nb["metadata"]["kaggle"]
    assert trn_kmeta["isGpuEnabled"] is True
    assert trn_kmeta["isInternetEnabled"] is True
    trn_code = [c for c in trn_nb["cells"] if c["cell_type"] == "code"]
    assert len(trn_code) == 2
    for c in trn_code:
        ast.parse("".join(c["source"]))
    trn_cell2 = "".join(trn_code[1]["source"])
    assert "train_hierarchical_ppo" in trn_cell2
    assert "batch_scenarios=10" in trn_cell2
    assert "base_policy='crown_v4'" in trn_cell2
    assert "split_mode='building_fold'" in trn_cell2
