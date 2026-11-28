"""SOTA Data Collection v3 (Anti-Overfit, Decision-Space Rich, Sharded Parallel CPU).

Upgrades over Data v2 grounded directly in Gate 2 & Gate 4 empirical findings:
1. Architecture Diversity (18 buildings = 6 shipped + 12 synthetic seeds 600+ x 12 spare strips):
   Breaks 6-building geometry memorization while keeping Blind Holdout (seeds 500+, minneapolis_1..4,
   singapore_2,5) 100% untouched.
2. Universal Physical Features (anti-overfit):
   - neighbor_temp_diff: exact wall-sharing room delta extracted from zone_map (13ms, scale-invariant).
   - dT_15m & dT_30m: multi-scale causal temperature momentum.
   - Keeps natural 7-day (2016-step) distribution intact and labels `regime_tag` instead of distorting data.
3. Orthogonal 6-Axis Decision-Space Excitation (VIF ~ 1.00, 1h blocks = 12 steps):
   - Axis 0..2: SAT, Pressure, Recirculation (AHU active)
   - Axis 3: Water Target (overrides 72h 345K lock cleanly -> [310K, 350K])
   - Axis 4: Schedule Boundaries (precondition_hours [1.0..2.5h] at morning / empty_confirm [0.3..1.5h] when empty)
   - Axis 5: Comfort Margin (border-hugging [0.04K..0.18K] during active mode)
   - Drops slow/off-policy pid_water (-33% runtime, clean counterfactual SNR > 12x).
4. Parallel Sharding (`--shard-id`, `--num-shards`) + multi-core worker pool + merge helper.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label as nd_label
from tqdm.auto import tqdm

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from physics_foundation import EmptyDayConsistentPolicy, TransferPolicy
from warp_resip import AHU_ACT_DIM, ZONE_FEAT_DIM, WarpResiPMixin

# Spare training weather strips (STRICTLY excludes minneapolis_1..4 and singapore_2,5 reserved for Blind Holdout!)
SYNTH_TRAIN_WEATHERS = [
    'atlanta_4', 'atlanta_7', 'denver_1', 'denver_4',
    'fairbanks_3', 'fairbanks_6', 'phoenix_2', 'phoenix_7',
    'minneapolis_5', 'minneapolis_6', 'minneapolis_7', 'minneapolis_8',
]
SYNTH_SEED_POOL = list(range(600, 640))


def extract_wall_neighbors(zone_map, zone_ids):
    """Extract adjacency list of wall-sharing neighbor zone indices from zone_map."""
    n_zones = len(zone_ids)
    adj = [[] for _ in range(n_zones)]
    if zone_map is None:
        return adj
    grid = np.asarray(zone_map)
    if grid.ndim != 2 or grid.size > 5_000_000:
        return adj

    comp, n_comp = nd_label(grid == 0)
    if n_comp != n_zones:
        return adj

    # Map row-major component ID (1..n_comp) -> zone_ids index (same ordering as _geometry_priors)
    comp_to_zone = {}
    for j, name in enumerate(zone_ids):
        m = re.search(r'(\d+)$', name)
        c_idx = int(m.group(1)) if m else (j + 1)
        if 1 <= c_idx <= n_comp:
            comp_to_zone[c_idx] = j
    if len(comp_to_zone) != n_zones:
        return adj

    raw_adj = [set() for _ in range(n_zones)]
    for step in (1, 2, 3):
        c1, c2 = comp[:, :-step], comp[:, step:]
        mask = (c1 > 0) & (c2 > 0) & (c1 != c2)
        for a, b in np.column_stack([c1[mask], c2[mask]]):
            za, zb = comp_to_zone[int(a)], comp_to_zone[int(b)]
            raw_adj[za].add(zb)
            raw_adj[zb].add(za)
        c1, c2 = comp[:-step, :], comp[step:, :]
        mask = (c1 > 0) & (c2 > 0) & (c1 != c2)
        for a, b in np.column_stack([c1[mask], c2[mask]]):
            za, zb = comp_to_zone[int(a)], comp_to_zone[int(b)]
            raw_adj[za].add(zb)
            raw_adj[zb].add(za)

    return [sorted(s) for s in raw_adj]


class ConfigurableEmptyDayPolicy(WarpResiPMixin, EmptyDayConsistentPolicy):
    """EmptyDayConsistentPolicy + WarpResiPMixin with optional per-step schedule/margin/water hooks.

    When _sched_modifier is None, behaves identically to WarpResiPPolicy (Zero-Diff with EmptyDayConsistentPolicy).
    """
    name = 'configurable_empty_day_v3'

    def __init__(self, building_meta_data, action_spec=None, parameters=None,
                 action_modifier=None, sched_modifier=None):
        self._sched_modifier = sched_modifier
        super().__init__(building_meta_data, action_spec, parameters,
                         actors=[], action_modifier=action_modifier,
                         dev=None, comfort_shield=True, target_water_only=False)
        self.wall_neighbors = extract_wall_neighbors(building_meta_data.get('zone_map'), self.zone_ids)

    def reset(self):
        super().reset()
        self._cur_sched = {
            'precondition_hours': float(self.parameters['precondition_hours']),
            'empty_confirm_hours': float(self.EMPTY_CONFIRMATION_HOURS),
            'comfort_margin': float(self.parameters['comfort_margin']),
            'override_72h_hold': False,
        }

    def _band(self, obs, temperature):
        if self._sched_modifier is None:
            return super()._band(obs, temperature)

        # Evaluate dynamic schedule & margin hooks cleanly without altering base physics equations
        old_pre = self.parameters['precondition_hours']
        old_mar = self.parameters['comfort_margin']
        old_emp = self.EMPTY_CONFIRMATION_HOURS
        try:
            self.parameters['precondition_hours'] = self._cur_sched['precondition_hours']
            self.parameters['comfort_margin'] = self._cur_sched['comfort_margin']
            self.EMPTY_CONFIRMATION_HOURS = self._cur_sched['empty_confirm_hours']
            return super()._band(obs, temperature)
        finally:
            self.parameters['precondition_hours'] = old_pre
            self.parameters['comfort_margin'] = old_mar
            self.EMPTY_CONFIRMATION_HOURS = old_emp

    def get_action(self, obs):
        if self._sched_modifier is not None:
            self._cur_sched = self._sched_modifier(self.step_count, self, np.asarray(obs, dtype=float).reshape(-1))
        old_hold = self.HOLD_STEPS
        try:
            if self._cur_sched.get('override_72h_hold', False):
                self.HOLD_STEPS = 12  # Allow water reset after 1h instead of 72h lock during exploration
            return super().get_action(obs)
        finally:
            self.HOLD_STEPS = old_hold


def _step_kpis(env):
    try:
        rr = env.reward_function.compute_reward(env.building.reward_info)
        return (
            float(rr.normalized_productivity_regret),
            float(rr.normalized_energy_cost),
            float(rr.normalized_carbon_emission),
        )
    except Exception:
        return 0.0, 0.0, 0.0


def _extract_dow(policy, obs_arr):
    s_idx = policy.field_index.get('dow_sin_000')
    c_idx = policy.field_index.get('dow_cos_000')
    if s_idx is not None and c_idx is not None:
        return float(obs_arr[s_idx]), float(obs_arr[c_idx])
    ang = 2.0 * math.pi * ((policy.step_count / 12.0) % 168.0) / 168.0
    return math.sin(ang), math.cos(ang)


def _classify_regime(hour, occ_norm, is_active):
    if not is_active and not (4 <= hour <= 7):
        return 'night_idle'
    if 4 <= hour <= 7:
        return 'morning_ramp'
    if 18 <= hour <= 20:
        return 'evening_setback'
    if occ_norm > 0.01:
        return 'active_occ'
    return 'active_empty'


def _ortho_v3_controllers(block_steps=12, rng=None):
    """6-axis orthogonal excitation (SAT, Press, Recirc, Water-unclamped, Precond/Empty, Margin)."""
    rng = rng or np.random.default_rng(42)
    axes = ['ortho_sat', 'ortho_press', 'ortho_recirc', 'ortho_water', 'ortho_sched', 'ortho_margin']
    state = {
        'axis': 0, 'tag': 'ortho_sat',
        'act_delta': 0.0,
        'precondition_hours': 1.0, 'empty_confirm_hours': 2.0,
        'comfort_margin': 0.12, 'override_72h_hold': False,
    }

    def _sched_mod(step_cnt, pol, obs_arr):
        if step_cnt % block_steps == 0:
            # Sample relevant axes cleanly (weighted slightly toward weak-spot axes: water, sched, margin)
            p_weights = np.array([0.12, 0.14, 0.12, 0.28, 0.20, 0.14])
            ax = int(rng.choice(6, p=p_weights))
            state['axis'] = ax
            state['tag'] = axes[ax]
            state['act_delta'] = 0.0
            state['precondition_hours'] = 1.0
            state['empty_confirm_hours'] = 2.0
            state['comfort_margin'] = 0.12
            state['override_72h_hold'] = False

            if ax == 0:
                state['act_delta'] = float(rng.uniform(-0.25, 0.25))
            elif ax == 1:
                state['act_delta'] = float(rng.uniform(-0.35, 0.20))
            elif ax == 2:
                state['act_delta'] = float(rng.uniform(-0.40, 0.25))
            elif ax == 3:
                state['override_72h_hold'] = True
                state['act_delta'] = float(rng.uniform(-0.85, 0.05))
            elif ax == 4:
                state['precondition_hours'] = float(rng.uniform(1.0, 2.5))
                state['empty_confirm_hours'] = float(rng.choice([0.33, 0.75, 1.25, 2.0]))
            elif ax == 5:
                state['comfort_margin'] = float(rng.uniform(0.03, 0.18))
        return dict(state)

    def _act_mod(step_cnt, z_f, g_f, xb):
        x = xb.copy()
        ax = state['axis']
        if ax < 3:
            if xb[1] > -0.99:
                x[ax] = float(np.clip(x[ax] + state['act_delta'], -1.0, 1.0))
        elif ax == 3:
            x[3] = float(np.clip(x[3] + state['act_delta'], -1.0, 1.0))
        return x

    return _act_mod, _sched_mod, state


def rollout_v3_episode(sc_path, bldg, sc_key, is_synth, steps, mode, load_env_fn, create_meta_fn,
                       block_steps=12, seed=42):
    env = load_env_fn(sc_path / 'config.gin')
    obs, _ = env.reset()
    meta = create_meta_fn(env, sc_path)
    rng = np.random.default_rng(seed)

    if mode == 'anchor':
        pol = ConfigurableEmptyDayPolicy(meta, env.action_spec())
        state_ref = {'tag': 'anchor_empty_day', 'precondition_hours': 1.0, 'empty_confirm_hours': 2.0, 'comfort_margin': 0.12}
    elif mode == 'ortho_v3':
        act_m, sched_m, state_ref = _ortho_v3_controllers(block_steps=block_steps, rng=rng)
        pol = ConfigurableEmptyDayPolicy(meta, env.action_spec(), action_modifier=act_m, sched_modifier=sched_m)
    else:
        raise ValueError(f'Unknown mode: {mode}')

    zone_ua_norm = (np.log1p(np.clip(pol.zone_ua, 0.0, 1e5)) / 4.0).astype(np.float32)
    nbr_lists = pol.wall_neighbors

    z_l, g_l, xb_l, xe_l, sched_l = [], [], [], [], []
    z_ex_l, g_ex_l = [], []
    r_l, reg_l, en_l, cb_l, tags_l, regm_l = [], [], [], [], [], []
    th_rows = []

    temp_hist, oat_hist = [], []
    prev_gf, prev_gex, prev_zex = None, None, None

    for st in range(steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        act = pol.get_action(obs_arr)
        zf, gf, xb, xe = pol._last_transition

        temps = pol._zone_temperatures(obs_arr)
        oat_c = float(gf[2]) * 15.0 + 290.0 - 273.15
        temp_hist.append(temps.copy())
        oat_hist.append(oat_c)

        dT_15m = ((temps - temp_hist[max(0, st - 3)]) / 2.0).astype(np.float32)
        dT_30m = ((temps - temp_hist[max(0, st - 6)]) / 2.0).astype(np.float32)
        d_oat_30m = float((oat_c - oat_hist[max(0, st - 6)]) / 5.0)
        dow_sin, dow_cos = _extract_dow(pol, obs_arr)

        # Wall-sharing neighbor temperature delta (from zone_map adjacency)
        nbr_diff = np.zeros(pol.n_zones, dtype=np.float32)
        for j in range(pol.n_zones):
            nl = nbr_lists[j]
            if nl:
                nbr_diff[j] = (float(np.mean(temps[nl])) - float(temps[j])) / 5.0
        spread = np.zeros(pol.n_zones, dtype=np.float32)
        for grp in pol.groups:
            if grp.size > 1:
                spread[grp] = float(np.max(temps[grp]) - np.min(temps[grp])) / 2.0

        z_ex = np.column_stack([
            zone_ua_norm,
            np.clip(nbr_diff, -5.0, 5.0),
            np.clip(dT_15m, -5.0, 5.0),
            np.clip(dT_30m, -5.0, 5.0),
            np.clip(spread, 0.0, 5.0),
        ]).astype(np.float32)

        if pol._last_thermal_sample is not None and prev_gf is not None:
            ts = pol._last_thermal_sample
            err = ts['observed'] - ts['pred_next']
            nz = len(err)
            for j in range(nz):
                th_rows.append([
                    bldg, sc_key, int(is_synth), state_ref['tag'], st - 1, j,
                    float(prev_gf[0]), float(prev_gf[1]), float(prev_gf[7]),
                    float(ts['features'][j, 1]), float(ts['features'][j, 2]),
                    float(ts['features'][j, 3]), float(ts['features'][j, 4]),
                    float(ts['power'][j]), float(ts['model_error'][j]), float(ts['residual'][j]),
                    float(ts['theta_gain'][j]), float(ts['zone_area'][j]),
                    float(prev_zex[j, 0]), float(prev_zex[j, 1]), float(prev_zex[j, 2]),
                    float(prev_zex[j, 3]), float(prev_zex[j, 4]),
                    float(prev_gex[0]), float(prev_gex[1]), float(prev_gex[2]),
                    float(ts['old'][j]), float(ts['pred_next'][j]), float(ts['observed'][j]), float(err[j]),
                ])

        obs_next, rew, _, _, _ = env.step(act)
        reg, en, cb = _step_kpis(env)
        viol_flag = float(reg < -1e-5)  # Fixed sign: regret <= 0
        g_ex = np.array([dow_sin, dow_cos, np.clip(d_oat_30m, -3.0, 3.0), viol_flag], dtype=np.float32)

        hr_bin = int(((math.atan2(float(gf[0]), float(gf[1])) % (2.0 * math.pi)) * 12.0 / math.pi)) % 24
        is_act_step = xb[1] > -0.99 or xe[1] > -0.99 or abs(float(rew)) > 1e-5
        regm_l.append(_classify_regime(hr_bin, float(gf[7]), is_act_step))

        z_l.append(zf); g_l.append(gf); xb_l.append(xb); xe_l.append(xe)
        sched_l.append(np.array([
            float(state_ref['precondition_hours']),
            float(state_ref['empty_confirm_hours']),
            float(state_ref['comfort_margin']),
        ], dtype=np.float32))
        z_ex_l.append(z_ex); g_ex_l.append(g_ex)
        r_l.append(float(rew)); reg_l.append(reg); en_l.append(en); cb_l.append(cb)
        tags_l.append(state_ref['tag'])

        prev_gf, prev_gex, prev_zex = gf, g_ex, z_ex
        obs = obs_next

    return {
        'bldg': bldg, 'sc_key': sc_key, 'is_synth': is_synth, 'mode': mode,
        'z_l': z_l, 'g_l': g_l, 'xb_l': xb_l, 'xe_l': xe_l, 'sched_l': sched_l,
        'z_ex_l': z_ex_l, 'g_ex_l': g_ex_l,
        'r_l': r_l, 'reg_l': reg_l, 'en_l': en_l, 'cb_l': cb_l,
        'tags_l': tags_l, 'regm_l': regm_l, 'th_rows': th_rows,
    }


def _shard_worker(args):
    work_dir, data_root, sc_str, is_synth, steps, block_steps, seed = args
    torch_path = None
    for p in [data_root, work_dir]:
        if p:
            while p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
    os.chdir(data_root)

    spec = importlib.util.spec_from_file_location('collect_data_v3', str(Path(work_dir) / 'collect_data_v3.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules['collect_data_v3'] = mod
    spec.loader.exec_module(mod)

    from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data
    sc_path = Path(sc_str)
    bldg, sc_key = sc_path.parts[-2], f'{sc_path.parts[-2]}/{sc_path.parts[-1]}'
    ep_anc = mod.rollout_v3_episode(sc_path, bldg, sc_key, is_synth, steps, 'anchor',
                                    load_hybrid_environment, create_meta_fn=create_building_meta_data,
                                    block_steps=block_steps, seed=seed)
    ep_ort = mod.rollout_v3_episode(sc_path, bldg, sc_key, is_synth, steps, 'ortho_v3',
                                    load_hybrid_environment, create_meta_fn=create_building_meta_data,
                                    block_steps=block_steps, seed=seed + 101)
    return ep_anc, ep_ort


def prepare_v3_scenario_list(data_root, synth_work_dir, n_synth=12, include_shipped=True):
    """Build deterministic 42-scenario list (30 shipped + 12 synthetic x 12 spare strips)."""
    data_root = Path(data_root)
    scenarios = []
    if include_shipped:
        train_dir = data_root / 'smart_buildings' / 'training_scenarios'
        for p in sorted(train_dir.glob('*/*/config.gin')):
            scenarios.append((p.parent, False))

    if n_synth > 0:
        import yaml
        from smart_buildings.smart_control.utils.config_generator import generate_config
        from smart_buildings.smart_control.utils.materials import draw_materials
        from smart_buildings.smart_control.utils.scenario_generator import (
            check_zone_floor_areas, scenario_config_from_dict,
            load_scenario_from_parts, generate_scenario_from_config
        )
        synth_root = Path(synth_work_dir) / '_synth_train_v3'
        b_dir, s_dir = synth_root / 'buildings', synth_root / 'scenarios'
        b_dir.mkdir(parents=True, exist_ok=True)
        s_dir.mkdir(parents=True, exist_ok=True)

        digest = hashlib.sha256(repr(SYNTH_SEED_POOL).encode()).digest()
        mats_pool = draw_materials(random.Random(int.from_bytes(digest[:8], 'big')), len(SYNTH_SEED_POOL))
        kept = []
        for sd, mats in zip(SYNTH_SEED_POOL, mats_pool):
            if len(kept) >= n_synth:
                break
            cfg = generate_config(
                name=f'building_{sd:04d}', seed=sd, building_shape='composite',
                width=(320, 430), height=(190, 300), num_floors=(2, 3),
                min_room_size=(30, 50), room_size_span=(11, 16),
                shape_ratio=(0.28, 0.40), composite_coverage=(0.65, 0.85),
                composite_style='architectural', num_ahus=(2, 4), occupants_per_zone=(1, 2),
            )
            cfg['materials'] = mats
            try:
                check_zone_floor_areas(scenario_config_from_dict(cfg))
            except ValueError:
                continue
            yp = b_dir / f'building_{sd:04d}.yaml'
            yp.write_text(yaml.safe_dump(cfg, sort_keys=False))
            kept.append(yp)

        for idx, yp in enumerate(kept):
            wn = SYNTH_TRAIN_WEATHERS[idx % len(SYNTH_TRAIN_WEATHERS)]
            wp = data_root / 'smart_buildings' / 'weather' / f'{wn}.yaml'
            sc_gin = s_dir / yp.stem / wn / 'config.gin'
            if not sc_gin.exists():
                sc_cfg = load_scenario_from_parts(str(yp), str(wp), output_base_dir=str(s_dir))
                generate_scenario_from_config(sc_cfg)
            scenarios.append((sc_gin.parent, True))

    return scenarios


def collect_v3_shard(data_root, out_dir, steps=2016, n_step=6, gamma=0.985, block_steps=12,
                     shard_id=0, num_shards=1, n_synth=12, max_workers=4, seed=42, max_scenarios=0):
    work_dir = Path(_HERE)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    all_scs = prepare_v3_scenario_list(data_root, out_p, n_synth=n_synth, include_shipped=True)
    if max_scenarios > 0:
        all_scs = all_scs[:max_scenarios]
    shard_scs = [(i, sc, syn) for i, (sc, syn) in enumerate(all_scs) if (i % num_shards) == shard_id]
    print(f'Data v3 Shard {shard_id}/{num_shards}: {len(shard_scs)}/{len(all_scs)} scenarios | steps={steps} | workers={max_workers}')

    jobs = [
        (str(work_dir), str(data_root), str(sc), syn, steps, block_steps, seed + orig_i * 19)
        for orig_i, sc, syn in shard_scs
    ]
    if max_workers > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs)), mp_context=ctx) as ex:
            pairs = list(tqdm(ex.map(_shard_worker, jobs), total=len(jobs), desc=f'Shard {shard_id}/{num_shards}'))
    else:
        pairs = [_shard_worker(j) for j in tqdm(jobs, desc=f'Shard {shard_id}/{num_shards}')]

    raw_eps, anchor_scores, thermal_all = [], {}, []
    anchor_rn_map = {}
    max_zones = 0
    for ep_anc, ep_ort in pairs:
        sc_key = ep_anc['sc_key']
        anchor_scores[sc_key] = float(sum(ep_anc['r_l']))
        rl = ep_anc['r_l']
        anchor_rn_map[sc_key] = [
            sum((gamma ** k) * rl[t + k] for k in range(n_step))
            for t in range(len(rl) - n_step)
        ]
        for ep in (ep_anc, ep_ort):
            ep['ep_id'] = len(raw_eps) + shard_id * 10000
            raw_eps.append(ep)
            thermal_all.extend(ep['th_rows'])
            max_zones = max(max_zones, ep['z_l'][0].shape[0])

    Z_c, M_c, G_c, XB_c, XE_c, SCH_c = [], [], [], [], [], []
    Z_ex, G_ex = [], []
    R_n, R_anc, R_cmf, R_en, R_cb = [], [], [], [], []
    Z_n, M_n, G_n, XB_n = [], [], [], []
    B_id, SYN_id, EP_id, ST_idx, ANC, ACT, TAGS, REGM = [], [], [], [], [], [], [], []
    pq_rows = []

    for ep in raw_eps:
        bldg, sc_key, is_syn, mode = ep['bldg'], ep['sc_key'], int(ep['is_synth']), ep['mode']
        T = len(ep['r_l'])
        nz = ep['z_l'][0].shape[0]
        mask = np.zeros((max_zones, 1), dtype=np.float32); mask[:nz, 0] = 1.0
        is_anc = int(mode == 'anchor')

        zl, gl, xbl, xel, schl = ep['z_l'], ep['g_l'], ep['xb_l'], ep['xe_l'], ep['sched_l']
        zexl, gexl = ep['z_ex_l'], ep['g_ex_l']
        rl, regl, enl, cbl, tagsl, regml = ep['r_l'], ep['reg_l'], ep['en_l'], ep['cb_l'], ep['tags_l'], ep['regm_l']

        for t in range(T - n_step):
            rn = sum((gamma ** k) * rl[t + k] for k in range(n_step))
            rcmf = sum((gamma ** k) * regl[t + k] for k in range(n_step))
            ren = sum((gamma ** k) * enl[t + k] for k in range(n_step))
            rcb = sum((gamma ** k) * cbl[t + k] for k in range(n_step))
            ra = anchor_rn_map[sc_key][t]
            is_act = int(xbl[t][1] > -0.99 or xel[t][1] > -0.99 or abs(rl[t]) > 1e-5 or abs(rn) > 1e-5)

            zc = np.zeros((max_zones, ZONE_FEAT_DIM), dtype=np.float32); zc[:nz] = zl[t]
            zn = np.zeros((max_zones, ZONE_FEAT_DIM), dtype=np.float32); zn[:nz] = zl[t + n_step]
            ze = np.zeros((max_zones, 5), dtype=np.float32); ze[:nz] = zexl[t]

            Z_c.append(zc); M_c.append(mask); G_c.append(gl[t]); XB_c.append(xbl[t]); XE_c.append(xel[t]); SCH_c.append(schl[t])
            Z_ex.append(ze); G_ex.append(gexl[t])
            R_n.append(rn); R_anc.append(ra); R_cmf.append(rcmf); R_en.append(ren); R_cb.append(rcb)
            Z_n.append(zn); M_n.append(mask); G_n.append(gl[t + n_step]); XB_n.append(xbl[t + n_step])
            B_id.append(bldg); SYN_id.append(is_syn); EP_id.append(ep['ep_id']); ST_idx.append(t)
            ANC.append(is_anc); ACT.append(is_act); TAGS.append(tagsl[t]); REGM.append(regml[t])

            pq_rows.append([
                bldg, sc_key, is_syn, ep['ep_id'], tagsl[t], regml[t], is_anc, is_act, t,
                float(rl[t]), float(rn), float(ra), float(rn - ra),
                float(regl[t]), float(enl[t]), float(cbl[t]), float(gexl[t][3]),
                float(xbl[t][0]), float(xel[t][0]), float(xbl[t][1]), float(xel[t][1]),
                float(xbl[t][2]), float(xel[t][2]), float(xbl[t][3]), float(xel[t][3]),
                float(schl[t][0]), float(schl[t][1]), float(schl[t][2]),
                float(np.mean(zexl[t][:, 1])), float(np.mean(zexl[t][:, 3])),
            ])

    tag = f'v3_s{steps}_shard{shard_id}of{num_shards}'
    BUF = {
        'z_cur': np.array(Z_c, dtype=np.float32), 'm_cur': np.array(M_c, dtype=np.float32),
        'g_cur': np.array(G_c, dtype=np.float32), 'xb_cur': np.array(XB_c, dtype=np.float32),
        'xe_cur': np.array(XE_c, dtype=np.float32), 'sched_cur': np.array(SCH_c, dtype=np.float32),
        'r_n': np.array(R_n, dtype=np.float32)[:, None], 'r_anc': np.array(R_anc, dtype=np.float32)[:, None],
        'z_nxt': np.array(Z_n, dtype=np.float32), 'm_nxt': np.array(M_n, dtype=np.float32),
        'g_nxt': np.array(G_n, dtype=np.float32), 'xb_nxt': np.array(XB_n, dtype=np.float32),
        'bldg': np.array(B_id), 'is_synth': np.array(SYN_id, dtype=np.int32),
        'is_anchor': np.array(ANC, dtype=np.int32), 'is_active': np.array(ACT, dtype=np.int32),
        'ep_id': np.array(EP_id, dtype=np.int32), 'step_idx': np.array(ST_idx, dtype=np.int32),
        'policy_tag': np.array(TAGS), 'regime_tag': np.array(REGM),
        'z_extra_cur': np.array(Z_ex, dtype=np.float32), 'g_extra_cur': np.array(G_ex, dtype=np.float32),
        'r_comfort_n': np.array(R_cmf, dtype=np.float32)[:, None],
        'r_energy_n': np.array(R_en, dtype=np.float32)[:, None],
        'r_carbon_n': np.array(R_cb, dtype=np.float32)[:, None],
    }
    np.savez_compressed(out_p / f'warp_replay_{tag}.npz', **BUF)
    (out_p / f'base_scores_{tag}.json').write_text(json.dumps(anchor_scores, indent=2))

    df_tr = pd.DataFrame(pq_rows, columns=[
        'building', 'scenario', 'is_synth', 'ep_id', 'policy_tag', 'regime_tag', 'is_anchor', 'is_active', 'step',
        'reward_1step', 'reward_nstep', 'reward_anchor', 'regret_vs_anchor',
        'comfort_regret', 'energy_cost', 'carbon_emission', 'comfort_viol_flag',
        'base_sat', 'eff_sat', 'base_press', 'eff_press', 'base_recirc', 'eff_recirc', 'base_water', 'eff_water',
        'precond_hours', 'empty_confirm_hours', 'comfort_margin',
        'mean_nbr_diff', 'mean_dT_30m',
    ])
    df_tr.to_parquet(out_p / f'warp_transitions_{tag}.parquet', engine='pyarrow', index=False)

    df_th = pd.DataFrame(thermal_all, columns=[
        'building', 'scenario', 'is_synth', 'policy_tag', 'step', 'zone_idx',
        'hod_sin', 'hod_cos', 'occ_norm', 'oat_diff', 'slow_diff', 'group_diff', 'mode',
        'power', 'model_error', 'residual', 'theta_gain', 'zone_area',
        'zone_ua_norm', 'neighbor_temp_diff', 'dT_15m', 'dT_30m', 'temp_spread_ahu',
        'dow_sin', 'dow_cos', 'd_oat_30m',
        'old_temp', 'rls_pred', 'true_temp', 'rls_err_K',
    ])
    df_th.to_parquet(out_p / f'thermal_residuals_{tag}.parquet', engine='pyarrow', index=False)
    print(f'Saved shard {tag}: {len(df_tr):,} RL rows | {len(df_th):,} thermal rows')
    return out_p / f'warp_replay_{tag}.npz'


def merge_v3_shards(shard_dir, out_dir=None, tag='v3_s2016_full'):
    """Merge shard outputs from multiple Kaggle CPU sessions into unified Data v3 files."""
    s_dir = Path(shard_dir)
    out_p = Path(out_dir) if out_dir is not None else s_dir
    out_p.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(s_dir.rglob('warp_replay_v3_*shard*.npz'))
    tr_files = sorted(s_dir.rglob('warp_transitions_v3_*shard*.parquet'))
    th_files = sorted(s_dir.rglob('thermal_residuals_v3_*shard*.parquet'))
    bs_files = sorted(s_dir.rglob('base_scores_v3_*shard*.json'))
    assert npz_files and tr_files and th_files, 'Khong tim thay du cac shard Data v3!'

    # Pad zone axis cleanly to global max_zones across shards
    npz_list = [dict(np.load(p, allow_pickle=False)) for p in npz_files]
    max_z = max(d['z_cur'].shape[1] for d in npz_list)
    merged = {}
    for k in npz_list[0]:
        parts = []
        for d in npz_list:
            arr = d[k]
            if arr.ndim == 3 and arr.shape[1] < max_z:
                pad_w = max_z - arr.shape[1]
                arr = np.pad(arr, ((0, 0), (0, pad_w), (0, 0)), mode='constant')
            parts.append(arr)
        merged[k] = np.concatenate(parts, axis=0)
    np.savez_compressed(out_p / f'warp_replay_{tag}.npz', **merged)

    df_tr = pd.concat([pd.read_parquet(p) for p in tr_files], ignore_index=True)
    df_th = pd.concat([pd.read_parquet(p) for p in th_files], ignore_index=True)
    df_tr.to_parquet(out_p / f'warp_transitions_{tag}.parquet', engine='pyarrow', index=False)
    df_th.to_parquet(out_p / f'thermal_residuals_{tag}.parquet', engine='pyarrow', index=False)

    bs = {}
    for p in bs_files:
        bs.update(json.loads(p.read_text()))
    (out_p / f'base_scores_{tag}.json').write_text(json.dumps(bs, indent=2))
    print(f'MERGED {len(npz_files)} shards -> {len(df_tr):,} RL rows | {len(df_th):,} thermal rows | {len(bs)} scenarios')
    return out_p


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Collect sharded anti-overfit Data v3')
    parser.add_argument('--steps', type=int, default=2016)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=4)
    parser.add_argument('--n-synth', type=int, default=12)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out-dir', type=str, default='data_v3_out')
    parser.add_argument('--max-scenarios', type=int, default=0)
    parser.add_argument('--merge-only', action='store_true')
    args = parser.parse_args()

    if args.merge_only:
        merge_v3_shards(args.out_dir)
    else:
        collect_v3_shard(
            data_root=Path('.').resolve(), out_dir=args.out_dir, steps=args.steps,
            shard_id=args.shard_id, num_shards=args.num_shards, n_synth=args.n_synth,
            max_workers=args.workers, max_scenarios=args.max_scenarios,
        )
