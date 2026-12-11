"""Calibrated Near-Optimal Offline Data Collector (v3: Theory-Complete for ML_SBC).

Grounded in Wang et al. (arXiv:2408.07986v1), Xue et al. (2025), and Lecture 13 (2026):
1. Anchored on NextGenCrownV6Policy (0.00958 Kaggle team anchor) as r_opt.
2. Coherent temporal persistence: Bernoulli(eps) activates OU-correlated continuous noise
   (rho=0.80 -> ~25 min physical persistence at dt=5m) + normalized sticky discrete flips (hold=3)
   so delta_tau scales smoothly across all 5 climates with 0% collapse.
3. Optional structural-diversity tier (`crown_v6_relax`, comfort_cost*0.72 + eps=0.10) to include
   positive-advantage trajectories (delta_tau < 0) without train-set tuning leakage.
4. Saves full POMDP + RL-ready arrays: 27D `z_state` (with `dow_sin/cos`, AHU flow/OA/press,
   HWS status), 9D lossless `z_act` (`water_press_cmd`), `ep_last_state` (exact s_{t+1} at
   episode boundaries), and strictly-offline Asymmetric Critic labels (`z_occ`, `z_cmf_regret`).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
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
    sigma_cont: float = 0.05
    disc_scale: float = 0.025
    disc_hold_steps: int = 2
    ou_rho: float = 0.80
    behavior: str = "crown_v6_ou"


class HybridEpsilonCrownPolicy:
    """Wraps NextGenCrownV6Policy with Bernoulli(eps) OU-Gaussian + sticky discrete flips."""

    def __init__(self, meta, action_spec, cfg: NoiseConfig, seed: int = 42) -> None:
        self.base = NextGenCrownV6Policy(meta, action_spec)
        if cfg.behavior == "crown_v6_relax":
            # Pure OccRelax6 standby margin (6 K) — empirically improves cold buildings without lowering comfort_cost
            self.base.parameters["occ_release_cold_k"] = 6.0
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        n_c = int(meta["n_continuous_action"])
        n_d = int(meta["n_discrete_action"])
        self._ou = np.zeros(n_c, dtype=np.float32)
        self._hold_cnt = np.zeros(n_d, dtype=np.int64)
        self._hold_val = np.zeros(n_d, dtype=np.int32)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        act = self.base.get_action(obs)
        eps = float(self.cfg.epsilon)
        if eps <= 0.0:
            return act

        cont = np.asarray(act["continuous_action"], dtype=np.float32).copy()
        disc = np.asarray(act["discrete_action"], dtype=np.int32).copy()

        # Coherent OU-smoothed noise scaled to preserve stationary std = sigma_cont
        rho = float(self.cfg.ou_rho)
        if rho > 0.0:
            innov_scale = float(np.sqrt(max(1e-8, 1.0 - rho * rho))) * self.cfg.sigma_cont
            self._ou = rho * self._ou + innov_scale * self.rng.normal(0.0, 1.0, size=cont.shape).astype(np.float32)
            noise = self._ou
        else:
            noise = self.rng.normal(0.0, self.cfg.sigma_cont, size=cont.shape).astype(np.float32)

        if self.rng.random() < eps:
            cont = np.clip(cont + noise, -1.0, 1.0)

        # Normalized sticky discrete flips (skipped for clean structural relax tier)
        eps_disc = 0.0 if self.cfg.behavior == "crown_v6_relax" else (eps * self.cfg.disc_scale) / max(1, len(disc))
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


def _rollout_episode(task: tuple[str, str, float, float, float, int, float, int, int, bool]) -> dict:
    scen_str, behavior, eps, sigma, disc_scale, hold_steps, ou_rho, n_steps, seed, save_arrays = task
    scen_dir = Path(scen_str)

    gin.clear_config()
    env = load_hybrid_environment(scen_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    # CRN seed=42 for simulator weather/occupancy so all behavior tiers share exact scenario conditions
    np.random.seed(42)
    _seed_kernel_rng(42)
    obs, _ = env.reset()

    meta = create_building_meta_data(env, scen_dir)
    spec = env.action_spec()
    schema = BuildingSchema(meta, spec)
    cfg = NoiseConfig(
        epsilon=eps,
        sigma_cont=sigma,
        disc_scale=disc_scale,
        disc_hold_steps=hold_steps,
        ou_rho=ou_rho,
        behavior=behavior,
    )
    pol = HybridEpsilonCrownPolicy(meta, spec, cfg, seed=seed)

    v = schema.n_zones
    tot_r = 0.0
    tot_cmf = 0.0
    tot_eng = 0.0

    if save_arrays:
        z_states = np.empty((n_steps, v, 27), dtype=np.float32)
        z_acts = np.empty((n_steps, v, 9), dtype=np.float32)
        z_next_temps = np.empty((n_steps, v), dtype=np.float32)
        z_occ = np.empty((n_steps, v), dtype=np.float32)
        z_cmf_reg = np.empty((n_steps, v), dtype=np.float32)
        step_rew = np.empty((n_steps,), dtype=np.float32)
        step_cmf = np.empty((n_steps,), dtype=np.float32)
        step_eng = np.empty((n_steps,), dtype=np.float32)

    cur_z = schema.extract_zone_state_v3(obs) if save_arrays else None
    for st in range(n_steps):
        act = pol.get_action(obs)
        if save_arrays:
            z_act = schema.action_to_zone_matrix_v3(act)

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
            next_z = schema.extract_zone_state_v3(next_obs)
            occ_vec, reg_vec = schema.extract_zone_comfort_regret(info)
            z_states[st] = cur_z
            z_acts[st] = z_act
            z_next_temps[st] = next_z[:, 0]
            z_occ[st] = occ_vec
            z_cmf_reg[st] = reg_vec
            step_rew[st] = float(rew)
            step_cmf[st] = cmf_step
            step_eng[st] = eng_step
            cur_z = next_z
        obs = next_obs

    out = {
        "scenario": f"{scen_dir.parent.name}/{scen_dir.name}",
        "behavior": behavior,
        "epsilon": eps,
        "sigma": sigma,
        "total_r": tot_r,
        "total_cmf": tot_cmf,
        "total_eng": tot_eng,
    }
    if save_arrays:
        out.update({
            "z_state": z_states.reshape(-1, 27),
            "z_act": z_acts.reshape(-1, 9),
            "z_next_temp": z_next_temps.reshape(-1),
            "z_occ": z_occ.reshape(-1),
            "z_cmf_regret": z_cmf_reg.reshape(-1),
            "ep_last_state": cur_z.astype(np.float32),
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


def _mp_ctx():
    return mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None


def run_calibrate(args) -> None:
    scens = [
        str(PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_2/atlanta_3"),
        str(PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_2/fairbanks_2"),
        str(PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_2/phoenix_6"),
    ]
    tiers = [("crown_v6_anchor", 0.0)]
    for ep in args.eps_tiers:
        if ep > 0.0:
            tiers.append((f"crown_v6_ou_eps{ep:.2f}", float(ep)))
    if args.include_relax:
        tiers.append(("crown_v6_relax", 0.0))

    tasks = []
    for si, sc in enumerate(scens):
        for ei, (beh, ep) in enumerate(tiers):
            sig = 0.0 if beh == "crown_v6_anchor" else args.sigma
            tasks.append((sc, beh, ep, sig, args.disc_scale, args.hold_steps, args.ou_rho, args.steps, 100 + 20 * si + ei, False))

    t0 = time.time()
    print(f"Calibrating {len(tasks)} rollouts (steps={args.steps}, sigma={args.sigma}, ou_rho={args.ou_rho}, disc_scale={args.disc_scale}, hold={args.hold_steps})...")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=_mp_ctx()) as ex:
        res = list(ex.map(_rollout_episode, tasks))

    anchors = {r["scenario"]: r["total_r"] for r in res if r["behavior"] == "crown_v6_anchor"}
    print(f"Done in {time.time() - t0:.1f}s | Anchors: " + ", ".join(f"{k}={v:.3f}" for k, v in anchors.items()))

    rows = [r for r in res if r["behavior"] != "crown_v6_anchor"]
    deltas = []
    for r in rows:
        r_opt = anchors[r["scenario"]]
        d_tau = (r_opt - r["total_r"]) / (abs(r_opt) + 1e-6)
        deltas.append(d_tau)
        print(f"  {r['scenario']:28s} | {r['behavior']:18s} | R={r['total_r']:8.3f} | delta_tau={d_tau:+.4f} | cmf={r['total_cmf']:+.3f}")

    del_a = np.asarray(deltas, dtype=np.float64)
    ou_rows = [r for r in rows if r["behavior"].startswith("crown_v6_ou")]
    ou_eps = np.array([r["epsilon"] for r in ou_rows])
    ou_del = np.array([(anchors[r["scenario"]] - r["total_r"]) / (abs(anchors[r["scenario"]]) + 1e-6) for r in ou_rows])
    corr = float(np.corrcoef(ou_eps, ou_del)[0, 1]) if len(ou_del) > 1 else 0.0
    print(
        f"Summary (n={len(del_a)}): mean={del_a.mean():+.4f} | Better(<0)={100*(del_a<0).mean():.1f}% "
        f"| NearOpt[-0.05..0.35]={100*((del_a>=-0.05)&(del_a<=0.35)).mean():.1f}% "
        f"| Collapsed(>0.50)={100*(del_a>0.50).mean():.1f}% | OU Pearson={corr:.3f}"
    )


def run_collect(args) -> None:
    folds = {
        0: {"building_train_1", "building_train_7"},
        1: {"building_train_2", "building_train_5"},
        2: {"building_train_4", "building_train_8"},
    }
    bldg_to_fold = {b: f for f, bset in folds.items() for b in bset}

    all_scens = sorted((PROJECT_ROOT / "smart_buildings" / "training_scenarios").glob("building_train_*/*"))
    if args.pilot_6:
        pilot_names = {
            "building_train_1/fairbanks_1",
            "building_train_2/phoenix_6",
            "building_train_4/denver_2",
            "building_train_5/singapore_4",
            "building_train_7/atlanta_8",
            "building_train_8/fairbanks_8",
        }
        trn_scens = [s for s in all_scens if f"{s.parts[-2]}/{s.parts[-1]}" in pilot_names]
    elif args.all_scenarios:
        trn_scens = all_scens
    else:
        val_bldgs = folds[args.fold]
        trn_scens = [s for s in all_scens if s.parts[-2] not in val_bldgs]
    if args.max_scens > 0:
        trn_scens = trn_scens[: args.max_scens]

    tiers = [("crown_v6_anchor", 0.0)]
    for ep in args.eps_tiers:
        if float(ep) > 0.0:
            tiers.append((f"crown_v6_ou_eps{float(ep):.2f}", float(ep)))
    if args.include_relax:
        tiers.append(("crown_v6_relax", 0.0))

    tasks = []
    for si, sc in enumerate(trn_scens):
        for ei, (beh, ep) in enumerate(tiers):
            sig = 0.0 if beh == "crown_v6_anchor" else args.sigma
            tasks.append((str(sc), beh, ep, sig, args.disc_scale, args.hold_steps, args.ou_rho, args.steps, 1000 * si + ei, True))

    t0 = time.time()
    scope = "Pilot-6 (6 bldgs x 3 Folds)" if args.pilot_6 else ("ALL 3-Fold" if args.all_scenarios else f"Fold {args.fold} Train")
    print(f"Collecting Near-Optimal v3 {scope}: {len(trn_scens)} scens x {len(tiers)} tiers = {len(tasks)} rollouts (steps={args.steps}, sigma={args.sigma}, ou_rho={args.ou_rho})")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=_mp_ctx()) as ex:
        res = list(ex.map(_rollout_episode, tasks))

    anchors = {r["scenario"]: r["total_r"] for r in res if r["behavior"] == "crown_v6_anchor"}
    ep_deltas = np.array([(anchors[r["scenario"]] - r["total_r"]) / (abs(anchors[r["scenario"]]) + 1e-6) for r in res], dtype=np.float32)

    merged = {
        k: np.concatenate([r[k] for r in res], axis=0)
        for k in (
            "z_state", "z_act", "z_next_temp", "z_occ", "z_cmf_regret", "ep_last_state",
            "step_rew", "step_cmf", "step_eng",
            "ep_n_steps", "ep_n_zones", "ep_n_ahu", "ep_zone_ahu", "ep_epsilon", "ep_total_r",
        )
    }
    merged["state_version"] = np.array([3], dtype=np.int32)
    merged["ep_delta_tau"] = ep_deltas
    merged["ep_behavior"] = np.asarray([r["behavior"] for r in res])
    merged["ep_scenario"] = np.asarray([r["scenario"] for r in res])
    merged["ep_building"] = np.asarray([r["scenario"].split("/")[0] for r in res])
    merged["ep_fold"] = np.asarray([bldg_to_fold.get(r["scenario"].split("/")[0], -1) for r in res], dtype=np.int32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"near_opt_v3_pilot6_s{args.steps}"
        if args.pilot_6
        else (f"near_opt_v3_all30_s{args.steps}" if args.all_scenarios else f"fold{args.fold}_near_opt_v3_train")
    )
    out_path = out_dir / f"{stem}.npz"
    np.savez(out_path, **merged)

    non_anc_mask = merged["ep_behavior"] != "crown_v6_anchor"
    non_anc = ep_deltas[non_anc_mask]
    ou_mask = np.char.startswith(merged["ep_behavior"].astype(str), "crown_v6_ou")
    corr = float(np.corrcoef(merged["ep_epsilon"][ou_mask], ep_deltas[ou_mask])[0, 1]) if ou_mask.sum() > 1 else 0.0
    audit = {
        "schema_version": 3,
        "state_dim": 27,
        "act_dim": 9,
        "scope": scope,
        "steps": int(args.steps),
        "sigma": float(args.sigma),
        "ou_rho": float(args.ou_rho),
        "disc_scale": float(args.disc_scale),
        "hold_steps": int(args.hold_steps),
        "behaviors": [b for b, _ in tiers],
        "episodes": int(len(res)),
        "zone_samples": int(len(merged["z_next_temp"])),
        "explore_episodes": int(len(non_anc)),
        "mean_delta_tau": float(non_anc.mean()),
        "p50_delta_tau": float(np.median(non_anc)),
        "p90_delta_tau": float(np.percentile(non_anc, 90)),
        "pct_better_than_crown": float(100.0 * (non_anc < 0).mean()),
        "pct_tier1_003_015": float(100.0 * ((non_anc >= 0.03) & (non_anc <= 0.15)).mean()),
        "pct_tier2_015_035": float(100.0 * ((non_anc > 0.15) & (non_anc <= 0.35)).mean()),
        "pct_near_opt_band": float(100.0 * ((non_anc >= -0.05) & (non_anc <= 0.35)).mean()),
        "pct_collapsed_gt_050": float(100.0 * (non_anc > 0.50).mean()),
        "pearson_eps_vs_delta_ou": corr,
        "wall_sec": float(time.time() - t0),
    }
    audit_path = out_dir / f"{stem}_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(
        f"Saved {out_path} + {audit_path} in {audit['wall_sec']:.1f}s | eps={len(res)} | zone_samples={audit['zone_samples']:,}\n"
        f"Explore Audit (n={len(non_anc)}): mean_delta={audit['mean_delta_tau']:+.4f} p50={audit['p50_delta_tau']:+.4f} p90={audit['p90_delta_tau']:+.4f}\n"
        f"  Better(<0)={audit['pct_better_than_crown']:.1f}% | NearOpt[-0.05..0.35]={audit['pct_near_opt_band']:.1f}% "
        f"| Collapsed(>0.50)={audit['pct_collapsed_gt_050']:.1f}% | OU Pearson={corr:.3f}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Theory-Complete Near-Optimal Data Collector (v3).")
    p.add_argument("--mode", choices=["calibrate", "collect"], default="calibrate")
    p.add_argument("--fold", type=int, default=1, choices=[0, 1, 2])
    p.add_argument("--all-scenarios", action="store_true", help="Collect all 30 scenarios with ep_fold tags for 3-Fold CV")
    p.add_argument("--pilot-6", action="store_true", help="Collect balanced 6-building x 3-Fold pilot")
    p.add_argument("--eps-tiers", nargs="+", type=float, default=[0.0, 0.15, 0.30, 0.45])
    p.add_argument("--include-relax", action=argparse.BooleanOptionalAction, default=True, help="Add structural crown_v6_relax explore tier")
    p.add_argument("--steps", type=int, default=2016)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--ou-rho", type=float, default=0.80)
    p.add_argument("--disc-scale", type=float, default=0.025)
    p.add_argument("--hold-steps", type=int, default=2)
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

