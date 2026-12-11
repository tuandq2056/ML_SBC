"""Step 1 (v2): Collect contiguous Crown-anchored + noisy rollouts for Multi-step World Model & Gnu-RL Imitation.

Stores episode boundaries (`ep_n_steps`, `ep_n_zones`, `ep_n_ahu`, `ep_zone_ahu`, `ep_is_crown`)
so both multi-step (H=12) World Model training AND Crown Imitation Pre-training run directly
from the saved NPZ cache without re-running the simulator.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gin
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nextgen_crown_v6 import NextGenCrownV6Policy
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
from wm_lab.schema import BuildingSchema

FOLDS = {
    0: {"building_train_1", "building_train_7"},
    1: {"building_train_2", "building_train_5"},
    2: {"building_train_4", "building_train_8"},
}


class NoisyCrownPolicy:
    """Crown v6 Base + controlled continuous & discrete perturbations for dynamics coverage."""

    def __init__(self, meta, action_spec, noise_std: float = 0.22, flip_prob: float = 0.06, seed: int = 0):
        self.base = NextGenCrownV6Policy(meta, action_spec)
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.flip_prob = flip_prob

    def get_action(self, obs):
        act = self.base.get_action(obs)
        cont = act["continuous_action"].copy()
        cont += self.rng.normal(0.0, self.noise_std, size=cont.shape).astype(np.float32)
        act["continuous_action"] = np.clip(cont, -1.0, 1.0)
        disc = act["discrete_action"].copy()
        flip = self.rng.random(size=disc.shape) < self.flip_prob
        disc[flip] = 1 - disc[flip]
        act["discrete_action"] = disc.astype(np.int32)
        return act


def _make_policy(kind: str, meta, action_spec, seed: int):
    if kind == "crown_v6":
        return NextGenCrownV6Policy(meta, action_spec)
    if kind == "noisy_crown":
        return NoisyCrownPolicy(meta, action_spec, seed=seed)
    if kind == "pid_water":
        return PIDWaterResetPolicy(meta, action_spec)
    raise ValueError(f"Unknown policy kind: {kind}")


def _rollout_one(task: tuple[str, str, int, int]) -> dict[str, np.ndarray]:
    scen_str, pol_kind, n_steps, seed = task
    scen_dir = Path(scen_str)

    gin.clear_config()
    env = load_hybrid_environment(scen_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    np.random.seed(seed)
    _seed_kernel_rng(seed)
    obs, _ = env.reset()

    meta = create_building_meta_data(env, scen_dir)
    spec = env.action_spec()
    schema = BuildingSchema(meta, spec)
    policy = _make_policy(pol_kind, meta, spec, seed=seed)

    v = schema.n_zones
    z_states = np.empty((n_steps, v, 19), dtype=np.float32)
    z_acts = np.empty((n_steps, v, 8), dtype=np.float32)
    z_next_temps = np.empty((n_steps, v), dtype=np.float32)
    step_eng = np.empty((n_steps,), dtype=np.float32)
    step_cmf = np.empty((n_steps,), dtype=np.float32)
    step_rew = np.empty((n_steps,), dtype=np.float32)

    cur_z = schema.extract_zone_state(obs)
    for st in range(n_steps):
        act = policy.get_action(obs)
        z_act = schema.action_to_zone_matrix(act)

        np.random.seed(1000 + st + seed)
        _seed_kernel_rng(1000 + st + seed)
        next_obs, rew, _, _, _ = env.step(act)

        next_z = schema.extract_zone_state(next_obs)
        rr = env.reward_function.compute_reward(env.building.reward_info)

        z_states[st] = cur_z
        z_acts[st] = z_act
        z_next_temps[st] = next_z[:, 0]
        step_eng[st] = float(rr.normalized_energy_cost) + float(rr.normalized_carbon_emission)
        step_cmf[st] = float(rr.normalized_productivity_regret)
        step_rew[st] = float(rew)

        obs = next_obs
        cur_z = next_z

    return {
        "z_state": z_states.reshape(-1, 19),
        "z_act": z_acts.reshape(-1, 8),
        "z_next_temp": z_next_temps.reshape(-1),
        "step_eng": step_eng,
        "step_cmf": step_cmf,
        "step_rew": step_rew,
        "ep_n_steps": np.array([n_steps], dtype=np.int32),
        "ep_n_zones": np.array([v], dtype=np.int32),
        "ep_n_ahu": np.array([schema.n_ahu], dtype=np.int32),
        "ep_is_crown": np.array([1 if pol_kind == "crown_v6" else 0], dtype=np.int32),
        "ep_zone_ahu": schema.zone_ahu.astype(np.int32),
    }


def _merge(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out = {}
    for k in chunks[0]:
        out[k] = np.concatenate([c[k] for c in chunks], axis=0)
    return out


def main():
    parser = argparse.ArgumentParser(description="Collect lean v2 Crown-anchored episodes for World Model + DPC.")
    parser.add_argument("--fold", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=864)
    parser.add_argument("--policies", nargs="+", default=["crown_v6", "noisy_crown"])
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--max-scens", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="wm_lab/data")
    args = parser.parse_args()

    all_scens = sorted((PROJECT_ROOT / "smart_buildings" / "training_scenarios").glob("building_train_*/*"))
    val_bldgs = FOLDS[args.fold]
    val_scens = [s for s in all_scens if s.parts[-2] in val_bldgs]
    trn_scens = [s for s in all_scens if s.parts[-2] not in val_bldgs]

    if args.max_scens > 0:
        trn_scens = trn_scens[: args.max_scens]
        val_scens = val_scens[: args.max_scens]

    trn_tasks = [
        (str(s), p, args.steps, 100 * idx + pidx)
        for idx, s in enumerate(trn_scens)
        for pidx, p in enumerate(args.policies)
    ]
    # Validate on BOTH clean crown_v6 and noisy_crown on unseen buildings
    val_tasks = [
        (str(s), p, args.steps, 9000 + 100 * idx + pidx)
        for idx, s in enumerate(val_scens)
        for pidx, p in enumerate(args.policies)
    ]

    t0 = time.time()
    print(f"v2 Fold {args.fold} | Train={len(trn_tasks)} rollouts | Val={len(val_tasks)} rollouts | steps={args.steps}")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        trn_data = _merge(list(ex.map(_rollout_one, trn_tasks)))
        val_data = _merge(list(ex.map(_rollout_one, val_tasks)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trn_path = out_dir / f"fold{args.fold}_v2_train.npz"
    val_path = out_dir / f"fold{args.fold}_v2_val.npz"
    np.savez(trn_path, **trn_data)
    np.savez(val_path, **val_data)

    print(
        f"Saved in {time.time() - t0:.1f}s (uncompressed fast save):\n"
        f"  Train: {trn_path} | episodes={len(trn_data['ep_n_steps'])} | zone_samples={len(trn_data['z_next_temp']):,}\n"
        f"  Val  : {val_path} | episodes={len(val_data['ep_n_steps'])} | zone_samples={len(val_data['z_next_temp']):,}"
    )


if __name__ == "__main__":
    main()
