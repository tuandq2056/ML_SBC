"""Hierarchical Residual PPO for NeurIPS 2026 Smart Buildings.

Architecture:
- Low-level controller (5-min): `NextGenCleanBasePolicy` (Arm 10: Fixed Shielded MPC + Zero Night Standby).
- High-level RL agent (30-min macro-steps = 6 env steps): 24-dim building-agnostic state -> 3-dim
  bounded residual action `(precond_delta_h, band_shift_k, tank_bias_k)` with zero-init actor head.
- On-policy PPO trained directly on the simulator across diverse scenarios with per-trajectory
  advantage normalization (so extreme-magnitude Fairbanks does not drown out mild climates).
- Exports compact (~5 KB) pure-NumPy weights for zero-PyTorch Kaggle 9h submission inference.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

from nextgen_physics_base import NextGenCleanBasePolicy

STATE_DIM = 24
ACT_DIM = 3
HIDDEN_DIM = 64
MACRO_STEPS = 6  # 30 minutes per high-level RL decision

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


def extract_macro_state(pol: NextGenCleanBasePolicy, obs_arr: np.ndarray, prev_oat_c: float | None) -> tuple[np.ndarray, float]:
    """Extract 24-dim building-agnostic physical + online-ARX + schedule/TOU state vector."""
    zt = pol._zone_temperatures(obs_arr)
    cb_lo, cb_hi = float(pol.comfort_band[0]), float(pol.comfort_band[1])
    if zt.size:
        d_lo = zt - cb_lo
        d_hi = cb_hi - zt
        z_min_lo = float(np.min(d_lo)) / 5.0
        z_mean_lo = float(np.mean(d_lo)) / 5.0
        z_min_hi = float(np.min(d_hi)) / 5.0
        z_mean_hi = float(np.mean(d_hi)) / 5.0
        z_std = float(np.std(zt)) / 3.0
        z_out = float(np.mean((zt < cb_lo) | (zt > cb_hi)))
        mean_t = float(np.mean(zt))
    else:
        z_min_lo = z_mean_lo = z_min_hi = z_mean_hi = z_std = z_out = 0.0
        mean_t = 295.0

    # Online-learned thermal response theta[:, 5] (building lightness) and drift
    resp = np.asarray(pol.theta[:, 5], dtype=np.float64)
    resp_mean = float(np.mean(resp))
    resp_min = float(np.min(resp))
    resp_max = float(np.max(resp))
    err_mean = float(np.nanmean(pol.model_error)) if hasattr(pol, "model_error") and np.any(np.isfinite(pol.model_error)) else 0.05

    # Tank & outdoor weather
    outside_ahu = np.array([
        pol._temperature(obs_arr, i, "outside_air_temperature_sensor", 290.0) for i in pol.outside_obs
    ], dtype=np.float64)
    oat_k = float(np.mean(outside_ahu)) if outside_ahu.size else 290.0
    oat_c = oat_k - 273.15
    d_oat = 0.0 if prev_oat_c is None else (oat_c - prev_oat_c) * 2.0  # degC per hour (30m delta * 2)
    tank_k, water_valid = pol._tank_observation(obs_arr)

    # Time, schedule, occupancy, TOU, carbon
    hr = float(pol._hour(obs_arr))
    hr_idx = int(hr) % 24
    sin_h = math.sin(2.0 * math.pi * hr / 24.0)
    cos_h = math.cos(2.0 * math.pi * hr / 24.0)
    mode = 1.0 if (pol.comfort_now_index is not None and obs_arr[pol.comfort_now_index] > 0.5) else 0.0
    soon = 1.0 if (pol.comfort_soon_index is not None and obs_arr[pol.comfort_soon_index] > 0.5) else 0.0
    occ = float(obs_arr[pol.occupancy_index]) if pol.occupancy_index is not None else 0.0
    occ_norm = float(np.clip(occ / 1.0, 0.0, 2.0))
    rem_open = float(((pol.start_hour - hr) % 24.0) / 12.0 - 1.0)
    rem_close = float(((pol.end_hour - hr) % 24.0) / 12.0 - 1.0)
    tou_norm = float((_TOU_ELEC[hr_idx] - 16.0) / 4.0)
    carb_norm = float((_CARBON_HR[hr_idx] - 87.8) / 17.0)

    vec = np.array([
        z_min_lo, z_mean_lo, z_min_hi, z_mean_hi, z_std, z_out,
        resp_mean, resp_min, resp_max, err_mean * 10.0,
        (tank_k - 325.0) / 15.0, (oat_c - 15.0) / 20.0, d_oat / 3.0, (oat_k - mean_t) / 20.0, 1.0 if water_valid else 0.0,
        sin_h, cos_h, mode, soon, occ_norm, rem_open, rem_close, tou_norm, carb_norm,
    ], dtype=np.float32)
    vec = np.clip(np.nan_to_num(vec, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
    return vec, oat_c


class PureNumpyActor:
    """Zero-PyTorch pure NumPy MLP actor (24 -> 64 -> 64 -> 3) for <9h Kaggle submission."""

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


class HierarchicalRLInferencePolicy(NextGenCleanBasePolicy):
    """Deployable Pure-NumPy Hierarchical Residual RL Policy (0 PyTorch, macro-step 30 min)."""

    name = "arm10_hierarchical_ppo"
    WEIGHTS_DICT: dict | None = None

    def __init__(self, building_meta_data, action_spec, parameters=None, weights: dict | None = None):
        super().__init__(building_meta_data, action_spec, parameters=parameters)
        w = weights if weights is not None else self.WEIGHTS_DICT
        self._actor = PureNumpyActor(w) if w is not None else None

    def reset(self):
        super().reset()
        self._macro_step_idx = 0
        self._prev_oat_c = None

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        if self._actor is not None and (self._macro_step_idx % MACRO_STEPS == 0):
            st, self._prev_oat_c = extract_macro_state(self, flat_obs, self._prev_oat_c)
            a = self._actor.act(st)
            self.set_rl_macro_action(a)
        self._macro_step_idx += 1
        return super().get_action(flat_obs)


def _rollout_worker(args):
    """Collect one 7-day (2016-step = 336 macro-step) trajectory in a worker process."""
    scen_dir_str, repo_str, data_root_str, weights_np, log_std_np, n_steps, deterministic, seed = args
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

    pol = NextGenCleanBasePolicy(bldg_meta, aspec)
    actor = PureNumpyActor(weights_np) if weights_np is not None else None
    std = np.exp(np.asarray(log_std_np, dtype=np.float32)) if log_std_np is not None else np.zeros(ACT_DIM, dtype=np.float32)

    n_macro = n_steps // MACRO_STEPS
    states = np.zeros((n_macro, STATE_DIM), dtype=np.float32)
    actions = np.zeros((n_macro, ACT_DIM), dtype=np.float32)
    rewards = np.zeros(n_macro, dtype=np.float32)
    prev_oat = None

    total_r = 0.0
    for m in range(n_macro):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        st, prev_oat = extract_macro_state(pol, obs_arr, prev_oat)
        states[m] = st
        if actor is None:
            a = np.zeros(ACT_DIM, dtype=np.float32)
        else:
            mean = actor.act(st)
            a = mean if deterministic else np.clip(mean + rng.normal(0.0, std).astype(np.float32), -1.0, 1.0)
        actions[m] = a
        pol.set_rl_macro_action(a)

        r_macro = 0.0
        for _ in range(MACRO_STEPS):
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            act = pol.get_action(obs_arr)
            obs, r, _, _, _ = env.step(act)
            r_macro += float(r)
        rewards[m] = r_macro
        total_r += r_macro

    return {
        "scenario": f"{sc_path.parts[-2]}/{sc_path.parts[-1]}",
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "total_r": total_r,
    }


def train_hierarchical_ppo(
    repo_dir: Path,
    data_root: Path | None = None,
    n_iters: int = 12,
    n_workers: int = 8,
    n_steps: int = 2016,
    lr: float = 3e-4,
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
    out_weights: Path | None = None,
):
    import torch
    import torch.nn as nn

    if data_root is None:
        data_root = repo_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor_net = nn.Sequential(
                nn.Linear(STATE_DIM, HIDDEN_DIM), nn.Tanh(),
                nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.Tanh(),
                nn.Linear(HIDDEN_DIM, ACT_DIM), nn.Tanh(),
            )
            self.critic_net = nn.Sequential(
                nn.Linear(STATE_DIM, HIDDEN_DIM), nn.Tanh(),
                nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.Tanh(),
                nn.Linear(HIDDEN_DIM, 1),
            )
            for layer in [self.actor_net[0], self.actor_net[2], self.critic_net[0], self.critic_net[2]]:
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(layer.bias)
            # Zero-init actor output -> exact arm10_clean_base at iteration 0
            nn.init.zeros_(self.actor_net[4].weight)
            nn.init.zeros_(self.actor_net[4].bias)
            nn.init.orthogonal_(self.critic_net[4].weight, gain=1.0)
            nn.init.zeros_(self.critic_net[4].bias)
            self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.5))

        def export_numpy(self) -> dict:
            return {
                "w1": self.actor_net[0].weight.detach().cpu().numpy().T.tolist(),
                "b1": self.actor_net[0].bias.detach().cpu().numpy().tolist(),
                "w2": self.actor_net[2].weight.detach().cpu().numpy().T.tolist(),
                "b2": self.actor_net[2].bias.detach().cpu().numpy().tolist(),
                "w3": self.actor_net[4].weight.detach().cpu().numpy().T.tolist(),
                "b3": self.actor_net[4].bias.detach().cpu().numpy().tolist(),
            }

        def get_dist_and_value(self, s):
            mean = self.actor_net(s)
            std = torch.exp(torch.clamp(self.log_std, -3.0, -0.3))
            dist = torch.distributions.Normal(mean, std)
            val = self.critic_net(s).squeeze(-1)
            return dist, val

    all_scens = sorted([p.parent for p in (data_root / "smart_buildings" / "training_scenarios").rglob("config.gin")])
    # Hold out 10 representative scenarios (same 10 as ablation!) for clean OOF evaluation; train on the other 20!
    by_clim = {}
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

    print(f"Hierarchical Residual PPO | device={device} | train={len(train_scens)} scens | val={len(val_scens)} scens | macro={MACRO_STEPS} steps (30m)", flush=True)

    model = ActorCritic().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    ctx = multiprocessing.get_context("fork")
    best_val = -1e9
    best_weights = model.export_numpy()
    if out_weights is None:
        out_weights = repo_dir / "hierarchical_ppo_weights.json"

    # Baseline deterministic eval of iteration 0 (arm10_clean_base) on val_scens
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        base_tasks = [(str(s), str(repo_dir), str(data_root), None, None, n_steps, True, 0) for s in val_scens]
        base_res = list(ex.map(_rollout_worker, base_tasks))
    base_val = float(np.mean([r["total_r"] for r in base_res]))
    best_val = base_val
    print(f"[Iter 00 | BASE arm10_clean_base] val_mean_2016 = {base_val:.4f} ({time.time()-t0:.1f}s)", flush=True)
    for r in base_res:
        print(f"    {r['scenario']:30s}: {r['total_r']:8.4f}", flush=True)

    rng = random.Random(42)
    for it in range(1, n_iters + 1):
        t_it = time.time()
        batch_scens = rng.sample(train_scens, k=min(n_workers, len(train_scens)))
        w_np = model.export_numpy()
        ls_np = model.log_std.detach().cpu().numpy()
        tasks = [(str(s), str(repo_dir), str(data_root), w_np, ls_np, n_steps, False, it * 100 + i) for i, s in enumerate(batch_scens)]

        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            trajs = list(ex.map(_rollout_worker, tasks))

        # Per-trajectory normalized reward & GAE (prevents Fairbanks magnitude dominance)
        all_s, all_a, all_adv, all_ret, all_old_lp = [], [], [], [], []
        model.eval()
        with torch.no_grad():
            for tr in trajs:
                s_t = torch.tensor(tr["states"], dtype=torch.float32, device=device)
                a_t = torch.tensor(tr["actions"], dtype=torch.float32, device=device)
                dist, vals = model.get_dist_and_value(s_t)
                old_lp = dist.log_prob(a_t).sum(dim=-1)
                vals_np = vals.cpu().numpy()

                rew = tr["rewards"].astype(np.float64)
                # Normalize per-trajectory reward scale by std (preserve sign/zero)
                r_scale = max(float(np.std(rew)), 1e-3)
                rew_norm = rew / r_scale

                adv = np.zeros_like(rew_norm)
                last_gae = 0.0
                for t in reversed(range(len(rew_norm))):
                    next_v = vals_np[t + 1] if t + 1 < len(rew_norm) else vals_np[t]
                    delta = rew_norm[t] + gamma * next_v - vals_np[t]
                    last_gae = delta + gamma * gae_lambda * last_gae
                    adv[t] = last_gae
                ret = adv + vals_np
                # Per-trajectory advantage standardization
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                all_s.append(s_t)
                all_a.append(a_t)
                all_old_lp.append(old_lp)
                all_adv.append(torch.tensor(adv, dtype=torch.float32, device=device))
                all_ret.append(torch.tensor(ret, dtype=torch.float32, device=device))

        S = torch.cat(all_s, dim=0)
        A = torch.cat(all_a, dim=0)
        OLD_LP = torch.cat(all_old_lp, dim=0)
        ADV = torch.cat(all_adv, dim=0)
        RET = torch.cat(all_ret, dim=0)

        model.train()
        n_samples = S.shape[0]
        mb_size = 128
        approx_kl = 0.0
        for _ in range(ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, mb_size):
                idx = perm[start:start + mb_size]
                dist, val = model.get_dist_and_value(S[idx])
                lp = dist.log_prob(A[idx]).sum(dim=-1)
                ratio = torch.exp(lp - OLD_LP[idx])
                surr1 = ratio * ADV[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ADV[idx]
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * ((val - RET[idx]) ** 2).mean()
                ent = dist.entropy().sum(dim=-1).mean()
                loss = p_loss + 0.5 * v_loss - 0.005 * ent

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            with torch.no_grad():
                dist_chk, _ = model.get_dist_and_value(S)
                approx_kl = float((OLD_LP - dist_chk.log_prob(A).sum(dim=-1)).mean().item())
            if approx_kl > 0.03:
                break

        mean_act_abs = float(torch.abs(A).mean().item())
        print(
            f"[Iter {it:02d}/{n_iters}] train_mean={np.mean([t['total_r'] for t in trajs]):.4f} "
            f"| kl={approx_kl:.4f} | |a|={mean_act_abs:.3f} | std={np.exp(model.log_std.detach().cpu().numpy()).round(3)} "
            f"| {time.time()-t_it:.1f}s",
            flush=True,
        )

        # Evaluate deterministically on all 10 holdout scenarios every 3 iterations (and final iter)
        if (it % 3 == 0) or (it == n_iters):
            w_eval = model.export_numpy()
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                val_tasks = [(str(s), str(repo_dir), str(data_root), w_eval, None, n_steps, True, 0) for s in val_scens]
                val_res = list(ex.map(_rollout_worker, val_tasks))
            val_mean = float(np.mean([r["total_r"] for r in val_res]))
            gain_vs_base = val_mean - base_val
            wins = sum(1 for r, b in zip(val_res, base_res) if r["total_r"] > b["total_r"] + 1e-5)
            print(
                f"  >>> VAL OOF (10 scens): {val_mean:.4f} | gain_vs_arm10={gain_vs_base:+.4f} | wins={wins}/10",
                flush=True,
            )
            if val_mean > best_val:
                best_val = val_mean
                best_weights = w_eval
                out_weights.write_text(json.dumps(best_weights), encoding="utf-8")
                print(f"  >>> NEW BEST saved to {out_weights} ({out_weights.stat().st_size:,} bytes)", flush=True)

    return best_val, base_val


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    train_hierarchical_ppo(
        repo_dir=Path(__file__).resolve().parent,
        n_iters=args.iters,
        n_workers=args.workers,
        n_steps=args.steps,
        lr=args.lr,
    )
