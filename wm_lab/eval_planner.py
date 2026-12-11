"""Step 4: Side-by-side CRN simulator comparison on Unseen Validation scenarios.

Compares PIDWaterResetPolicy vs WorldModelPlannerPolicy vs NextGenCrownV6Policy
breaking down Total Reward, Comfort Regret, Energy+Carbon, and runtime.
"""

from __future__ import annotations

import argparse
import sys
import time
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
from wm_lab.planner_policy import WorldModelPlannerPolicy


def eval_one(scen_dir: Path, policy_fn, n_steps: int = 600, seed: int = 42) -> dict[str, float]:
    gin.clear_config()
    env = load_hybrid_environment(scen_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    np.random.seed(seed)
    _seed_kernel_rng(seed)
    obs, _ = env.reset()
    meta = create_building_meta_data(env, scen_dir)
    pol = policy_fn(meta, env.action_spec())

    tot_r = 0.0
    tot_cmf = 0.0
    tot_eng = 0.0
    t0 = time.time()
    for st in range(n_steps):
        act = pol.get_action(obs)
        np.random.seed(1000 + st)
        _seed_kernel_rng(1000 + st)
        obs, r, _, _, _ = env.step(act)
        rr = env.reward_function.compute_reward(env.building.reward_info)
        tot_r += float(r)
        tot_cmf += 0.6 * float(rr.normalized_productivity_regret)
        tot_eng -= 0.2 * (float(rr.normalized_energy_cost) + float(rr.normalized_carbon_emission))
    return {"total_r": tot_r, "cmf_06": tot_cmf, "eng_04": tot_eng, "sec": time.time() - t0}


def main():
    parser = argparse.ArgumentParser(description="Benchmark WorldModelPlannerPolicy vs Baselines.")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--ckpt", type=str, default="wm_lab/checkpoints/fold1_wm.pt")
    args = parser.parse_args()

    scens = [
        Path("smart_buildings/training_scenarios/building_train_2/phoenix_6"),
        Path("smart_buildings/training_scenarios/building_train_2/fairbanks_2"),
        Path("smart_buildings/training_scenarios/building_train_5/denver_3"),
    ]
    policies = [
        ("PIDWaterReset", lambda m, s: PIDWaterResetPolicy(m, s)),
        ("WorldModel_MPC", lambda m, s: WorldModelPlannerPolicy(m, s, ckpt_path=args.ckpt, horizon=args.horizon, device="cpu")),
        ("Crown_v6_Base", lambda m, s: NextGenCrownV6Policy(m, s)),
    ]

    print(f"Benchmarking {args.steps} steps on Unseen Val scenarios (Fold 1: B2, B5):")
    for sc in scens:
        print(f"\n=== {sc.parent.name} / {sc.name} ===")
        for pname, pfn in policies:
            res = eval_one(sc, pfn, n_steps=args.steps)
            print(
                f"  {pname:15s} | Total={res['total_r']:8.3f} | "
                f"Cmf(0.6)={res['cmf_06']:7.3f} | Eng+CO2(0.4)={res['eng_04']:8.3f} | {res['sec']:.1f}s"
            )


if __name__ == "__main__":
    main()
