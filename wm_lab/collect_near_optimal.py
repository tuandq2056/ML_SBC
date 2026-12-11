"""Calibrated Near-Optimal Offline Data Collector (arXiv:2408.07986v1 adapted for ML_SBC).

Fixes 4 critical gaps in naive Gaussian perturbation:
1. Uses NextGenCrownV6Policy (0.00958 Kaggle anchor) as reference expert r_opt.
2. Uses Bernoulli(epsilon) + Gaussian continuous + sparse sticky discrete flips (hold=3)
   so actions stay on the near-optimal manifold instead of 100% collapse (+1.36 in v2).
3. Computes episode-level regret ratio delta_tau = (r_opt - r_tau) / (|r_opt| + 1e-6)
   (never dividing by 0 during night_idle) and records active-step metrics + zone_avg_occ.
4. Provides `--mode calibrate` (~45s on 2 extreme scenarios) to verify near-linear
   epsilon -> delta_tau inside [0.03, 0.35] before full collection (`--mode collect`).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import gin
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nextgen_crown_v6 import NextGenCrownV6Policy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
from wm_lab.schema import BuildingSchema


@dataclass
class NoiseConfig:
    epsilon: float = 0.20
    sigma_cont: float = 0.08
    disc_scale: float = 0.05
    disc_hold_steps: int = 3


class HybridEpsilonCrownPolicy:
    """Wraps NextGenCrownV6Policy with Bernoulli(eps) Gaussian + sticky discrete flips."""

    def __init__(self, meta, action_spec, cfg: NoiseConfig, seed: int = 42) -> None:
        self.base = NextGenCrownV6Policy(meta, action_spec)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        n_d = int(meta["n_discrete_action"])
        self._hold_cnt = np.zeros(n_d, dtype=np.int64)
        self._hold_val = np.zeros(n_d, dtype=np.int32)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        act = self.base.get_action(obs)
        eps = float(self.cfg.epsilon)
        if eps <= 0.0:
            return act

        cont = np.asarray(act["continuous_action"], dtype=np.float32).copy()
        disc = np.asarray(act["discrete_action"], dtype=np.int32).copy()

        # Bernoulli(eps) per step -> Gaussian perturbation on normalized [-1, 1] controls
        if self.rng.random() < eps:
            noise = self.rng.normal(0.0, self.cfg.sigma_cont, size=cont.shape).astype(np.float32)
            cont = np.clip(cont + noise, -1.0, 1.0)

        # Sparse sticky discrete flip, normalized by number of discrete slots so
        # expected flips/step = eps * disc_scale regardless of building AHU count K.
        eps_disc = (eps * self.cfg.disc_scale) / max(1, len(disc))
        if eps_disc > 0.0:
            for k in range(len(disc)):
                if self._hold_cnt[k] > 0:
                    disc[k] = self._hold_val[k]
                    self._hold_cnt[k] -= 1
                elif self.rng.random() < eps_disc:
                    flipped = 1 - int(disc[k])
                    self._hold_val[k] = flipped
                    self._hold_cnt[k] = max(self.cfg.disc_hold_steps - 1, 0)
                    disc[k] = flipped

        return {"continuous_action": cont, "discrete_action": disc}


def _rollout_episode(task: tuple[str, float, float, float, int, int, int, bool]) -> dict:
    scen_str, eps, sigma, disc_scale, hold_steps, n_steps, seed, save_arrays = task
    scen_dir = Path(scen_str)

    gin.clear_config()
    env = load_hybrid_environment(scen_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    # CRN seed=42 for simulator weather/occupancy so all eps share exact scenario conditions!
    np.random.seed(42)
    _seed_kernel_rng(42)
    obs, _ = env.reset()

    meta = create_building_meta_data(env, scen_dir)
    spec = env.action_spec()
    schema = BuildingSchema(meta, spec)
    cfg = NoiseConfig(epsilon=eps, sigma_cont=sigma, disc_scale=disc_scale, disc_hold_steps=hold_steps)
    pol = HybridEpsilonCrownPolicy(meta, spec, cfg, seed=seed)

    v = schema.n_zones
    tot_r = 0.0
    tot_cmf = 0.0
    tot_eng = 0.0

    if save_arrays:
        z_states = np.empty((n_steps, v, 19), dtype=np.float32)
        z_acts = np.empty((n_steps, v, 8), dtype=np.float32)
        z_next_temps = np.empty((n_steps, v), dtype=np.float32)
        z_occ = np.empty((n_steps, v), dtype=np.float32)
        step_rew = np.empty((n_steps,), dtype=np.float32)
        step_cmf = np.empty((n_steps,), dtype=np.float32)
        step_eng = np.empty((n_steps,), dtype=np.float32)

    cur_z = schema.extract_zone_state(obs) if save_arrays else None
    for st in range(n_steps):
        act = pol.get_action(obs)
        if save_arrays:
            z_act = schema.action_to_zone_matrix(act)

        np.random.seed(1000 + st)
        _seed_kernel_rng(1000 + st)
        next_obs, rew, _, _, _ = env.step(act)

        info = env.building.reward_info
        rr = env.reward_function.compute_reward(info)
        cmf_step = float(rr.normalized_productivity_regret)
        eng_step = float(rr.normalized_energy_cost) + float(rr.normalized_carbon_emission)
        tot_r += float(rew)
        tot_cmf += cmf_step
        tot_eng += eng_step

        if save_arrays:
            next_z = schema.extract_zone_state(next_obs)
            z_states[st] = cur_z
            z_acts[st] = z_act
            z_next_temps[st] = next_z[:, 0]
            # Ground-truth per-zone occupancy (strictly for offline analysis / OOF evaluation)
            occ_vec = [float(info.zone_reward_infos[zid].average_occupancy) for zid in schema.zone_ids]
            z_occ[st] = np.asarray(occ_vec, dtype=np.float32)
            step_rew[st] = float(rew)
            step_cmf[st] = cmf_step
            step_eng[st] = eng_step
            cur_z = next_z
        obs = next_obs

    out = {
        "scenario": f"{scen_dir.parent.name}/{scen_dir.name}",
        "epsilon": eps,
        "sigma": sigma,
        "total_r": tot_r,
        "total_cmf": tot_cmf,
        "total_eng": tot_eng,
    }
    if save_arrays:
        out.update({
            "z_state": z_states.reshape(-1, 19),
            "z_act": z_acts.reshape(-1, 8),
            "z_next_temp": z_next_temps.reshape(-1),
            "z_occ": z_occ.reshape(-1),
            "step_rew": step_rew,
            "step_cmf": step_cmf,
            "step_eng": step_eng,
            "ep_n_steps": np.array([n_steps], dtype=np.int32),
            "ep_n_zones": np.array([v], dtype=np.int32),
            "ep_n_ahu": np.array([schema.n_ahu], dtype=np.int32),
            "ep_zone_ahu": schema.zone_ahu.astype(np.int32),
            "ep_epsilon": np.array([eps], dtype=np.float32),
            "ep_total_r": np.array([tot_r], dtype=np.float32),
        })
    return out


def run_calibrate(args) -> None:
    scens = [
        str(PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1"),
        str(PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_2/phoenix_6"),
    ]
    eps_grid = [0.0, 0.12, 0.28, 0.50]
    sigmas = [0.04]

    tasks = []
    for sc in scens:
        # Anchor (eps=0.0)
        tasks.append((sc, 0.0, 0.0, args.disc_scale, args.hold_steps, args.steps, 42, False))
        for sg in sigmas:
            for ei, ep in enumerate(eps_grid[1:]):
                tasks.append((sc, ep, sg, args.disc_scale, args.hold_steps, args.steps, 100 + int(sg * 1000) + ei, False))

    t0 = time.time()
    print(f"Calibrating {len(tasks)} rollouts (steps={args.steps}, disc_scale={args.disc_scale}, hold={args.hold_steps})...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_rollout_episode, tasks))

    anchors = {r["scenario"]: r["total_r"] for r in res if r["epsilon"] == 0.0}
    print(f"Done in {time.time() - t0:.1f}s | Anchors (Crown v6 Base): " + ", ".join(f"{k}={v:.3f}" for k, v in anchors.items()))
    for sg in sigmas:
        print(f"\n--- sigma_cont = {sg:.2f} ---")
        rows = [r for r in res if r["sigma"] == sg]
        for r in rows:
            r_opt = anchors[r["scenario"]]
            d_tau = (r_opt - r["total_r"]) / (abs(r_opt) + 1e-6)
            print(f"  {r['scenario']:28s} | eps={r['epsilon']:.2f} | R={r['total_r']:8.3f} | delta_tau={d_tau:+.4f} | cmf={r['total_cmf']:+.3f}")
        eps_a = np.array([r["epsilon"] for r in rows])
        del_a = np.array([(anchors[r["scenario"]] - r["total_r"]) / (abs(anchors[r["scenario"]]) + 1e-6) for r in rows])
        corr = float(np.corrcoef(eps_a, del_a)[0, 1])
        print(f"  Mean delta_tau={del_a.mean():+.4f} | Sweet[0.03..0.35]={100*((del_a>=0.03)&(del_a<=0.35)).mean():.1f}% | Pearson(eps, delta)={corr:.3f}")


def run_collect(args) -> None:
    import json

    folds = {
        0: {"building_train_1", "building_train_7"},
        1: {"building_train_2", "building_train_5"},
        2: {"building_train_4", "building_train_8"},
    }
    bldg_to_fold = {b: f for f, bset in folds.items() for b in bset}

    all_scens = sorted((PROJECT_ROOT / "smart_buildings" / "training_scenarios").glob("building_train_*/*"))
    if args.all_scenarios:
        trn_scens = all_scens
    else:
        val_bldgs = folds[args.fold]
        trn_scens = [s for s in all_scens if s.parts[-2] not in val_bldgs]
    if args.max_scens > 0:
        trn_scens = trn_scens[: args.max_scens]

    eps_tiers = [float(x) for x in args.eps_tiers]
    tasks = [
        (str(sc), ep, args.sigma, args.disc_scale, args.hold_steps, args.steps, 1000 * si + ei, True)
        for si, sc in enumerate(trn_scens)
        for ei, ep in enumerate(eps_tiers)
    ]

    t0 = time.time()
    scope = "ALL 3-Fold" if args.all_scenarios else f"Fold {args.fold} Train"
    print(f"Collecting Near-Optimal {scope}: {len(trn_scens)} scens x {len(eps_tiers)} tiers = {len(tasks)} rollouts (steps={args.steps}, sigma={args.sigma})")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_rollout_episode, tasks))

    anchors = {r["scenario"]: r["total_r"] for r in res if r["epsilon"] == 0.0}
    ep_deltas = np.array([(anchors[r["scenario"]] - r["total_r"]) / (abs(anchors[r["scenario"]]) + 1e-6) for r in res], dtype=np.float32)

    merged = {
        k: np.concatenate([r[k] for r in res], axis=0)
        for k in ("z_state", "z_act", "z_next_temp", "z_occ", "step_rew", "step_cmf", "step_eng",
                  "ep_n_steps", "ep_n_zones", "ep_n_ahu", "ep_zone_ahu", "ep_epsilon", "ep_total_r")
    }
    merged["ep_delta_tau"] = ep_deltas
    merged["ep_scenario"] = np.asarray([r["scenario"] for r in res])
    merged["ep_building"] = np.asarray([r["scenario"].split("/")[0] for r in res])
    merged["ep_fold"] = np.asarray([bldg_to_fold.get(r["scenario"].split("/")[0], -1) for r in res], dtype=np.int32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"near_opt_all30_s{args.steps}" if args.all_scenarios else f"fold{args.fold}_near_opt_train"
    out_path = out_dir / f"{stem}.npz"
    np.savez(out_path, **merged)

    non_anc = ep_deltas[merged["ep_epsilon"] > 0]
    eps_non = merged["ep_epsilon"][merged["ep_epsilon"] > 0]
    corr = float(np.corrcoef(eps_non, non_anc)[0, 1]) if len(non_anc) > 1 else 0.0
    audit = {
        "scope": scope,
        "steps": int(args.steps),
        "sigma": float(args.sigma),
        "disc_scale": float(args.disc_scale),
        "hold_steps": int(args.hold_steps),
        "eps_tiers": eps_tiers,
        "episodes": int(len(res)),
        "zone_samples": int(len(merged["z_next_temp"])),
        "explore_episodes": int(len(non_anc)),
        "mean_delta_tau": float(non_anc.mean()),
        "p50_delta_tau": float(np.median(non_anc)),
        "p90_delta_tau": float(np.percentile(non_anc, 90)),
        "pct_better_than_crown": float(100.0 * (non_anc < 0).mean()),
        "pct_tier1_003_015": float(100.0 * ((non_anc >= 0.03) & (non_anc <= 0.15)).mean()),
        "pct_tier2_015_035": float(100.0 * ((non_anc > 0.15) & (non_anc <= 0.35)).mean()),
        "pct_collapsed_gt_050": float(100.0 * (non_anc > 0.50).mean()),
        "pearson_eps_vs_delta": corr,
        "wall_sec": float(time.time() - t0),
    }
    audit_path = out_dir / f"{stem}_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(
        f"Saved {out_path} + {audit_path} in {audit['wall_sec']:.1f}s | episodes={len(res)} | zone_samples={audit['zone_samples']:,}\n"
        f"Explore Audit (n={len(non_anc)}): mean_delta={audit['mean_delta_tau']:+.4f} p50={audit['p50_delta_tau']:+.4f} p90={audit['p90_delta_tau']:+.4f}\n"
        f"  Better(<0)={audit['pct_better_than_crown']:.1f}% | Tier1[0.03..0.15]={audit['pct_tier1_003_015']:.1f}% "
        f"| Tier2[0.15..0.35]={audit['pct_tier2_015_035']:.1f}% | Collapsed(>0.50)={audit['pct_collapsed_gt_050']:.1f}% | Pearson={corr:.3f}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrated Near-Optimal Data Collector (Wang et al. 2024).")
    p.add_argument("--mode", choices=["calibrate", "collect"], default="calibrate")
    p.add_argument("--fold", type=int, default=1, choices=[0, 1, 2])
    p.add_argument("--all-scenarios", action="store_true", help="Collect all 30 scenarios with ep_fold tags for 3-Fold CV")
    p.add_argument("--eps-tiers", nargs="+", type=float, default=[0.0, 0.15, 0.30, 0.50])
    p.add_argument("--steps", type=int, default=864)
    p.add_argument("--sigma", type=float, default=0.04)
    p.add_argument("--disc-scale", type=float, default=0.08)
    p.add_argument("--hold-steps", type=int, default=3)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    p.add_argument("--max-scens", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="wm_lab/data")
    args = p.parse_args()

    if args.mode == "calibrate":
        run_calibrate(args)
    else:
        run_collect(args)


if __name__ == "__main__":
    main()
