"""Step 2 (v2): Train Physics-Informed Multi-Step World Model on GPU.

Key upgrades grounded in HVAC MBRL / DPC literature:
1. Differentiable physics interaction features (cooling_drive, heating_drive, env_drive).
2. Closed-loop multi-step rollout training (H=12 steps = 60 min) updating zone temperatures,
   inter-zone AHU/building temperature differences, and 1st-order plant lags differentiably.
3. Validates both 1-step (5-min) accuracy and 12-step (60-min) rollout accuracy on unseen buildings.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class ZoneWorldModel(nn.Module):
    """Differentiable Per-Zone World Model supporting closed-loop H-step rollouts."""

    # State dims = 19, Act dims = 8, Derived physics interaction dims = 5 -> 32
    IN_DIM = 19 + 8 + 5

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(self.IN_DIM))
        self.register_buffer("x_std", torch.ones(self.IN_DIM))

        # Learnable 1st-order equipment lag constants for closed-loop multi-step rollouts
        self.logit_alpha_ahu = nn.Parameter(torch.tensor(0.5))
        self.logit_alpha_water = nn.Parameter(torch.tensor(-0.5))

        # 1. Per-zone thermal dynamics: predicts dT = T_{t+1} - T_t (Celsius)
        self.dyn_in = nn.Sequential(nn.Linear(self.IN_DIM, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.dyn_res = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.dyn_head = nn.Linear(hidden, 1)

        # 2. DeepSets plant-energy branch: encodes each zone+action -> mean-pool -> step Energy+CO2
        self.eng_enc = nn.Sequential(nn.Linear(self.IN_DIM, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.eng_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1), nn.Softplus())

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.x_mean.copy_(torch.from_numpy(mean))
        self.x_std.copy_(torch.from_numpy(np.maximum(std, 1e-4)))

    @staticmethod
    def build_features(st: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Compute explicit differentiable HVAC heat-transfer terms from (state, action)."""
        damper_eff = torch.clamp((act[:, 0] + 1.0) * 0.5, min=0.10, max=1.0) * act[:, 5]
        reheat_eff = torch.clamp((act[:, 1] + 1.0) * 0.5, min=0.0, max=1.0) * act[:, 7]
        ahu_cmd_c = 11.85 + ((act[:, 2] + 1.0) * 0.5) * 20.0
        water_cmd_c = 36.85 + ((act[:, 6] + 1.0) * 0.5) * 40.0

        # Mixing & chiller cooling limit: supply_air <= mixed(0.7*T + 0.3*OAT)
        mixed_approx = 0.7 * st[:, 0] + 0.3 * st[:, 11]
        ahu_eff_c = torch.where(act[:, 5] > 0.5, torch.minimum(mixed_approx, ahu_cmd_c), st[:, 0])
        cool_drive = damper_eff * (ahu_eff_c - st[:, 0])
        heat_drive = reheat_eff * (water_cmd_c - st[:, 0])
        env_drive = st[:, 11] - st[:, 0]

        phys = torch.stack([damper_eff, reheat_eff, cool_drive, heat_drive, env_drive], dim=-1)
        return torch.cat([st, act, phys], dim=-1)

    def _norm(self, feat: torch.Tensor) -> torch.Tensor:
        return (feat - self.x_mean) / self.x_std

    def forward_dt(self, st: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = self._norm(self.build_features(st, act))
        h = self.dyn_in(x)
        h = h + self.dyn_res(h)
        return self.dyn_head(h).squeeze(-1)

    def forward_energy(self, st: torch.Tensor, act: torch.Tensor, step_ids: torch.Tensor, n_steps: int) -> torch.Tensor:
        x = self._norm(self.build_features(st, act))
        emb = self.eng_enc(x)
        pooled = torch.zeros((n_steps, emb.shape[-1]), device=st.device, dtype=emb.dtype)
        counts = torch.zeros((n_steps, 1), device=st.device, dtype=emb.dtype)
        pooled.index_add_(0, step_ids, emb)
        counts.index_add_(0, step_ids, torch.ones((st.shape[0], 1), device=st.device, dtype=emb.dtype))
        pooled = pooled / counts.clamp_min(1.0)
        return self.eng_head(pooled).squeeze(-1)

    def rollout_step(
        self,
        st: torch.Tensor,
        act: torch.Tensor,
        next_exog: torch.Tensor,
        zone_ahu: torch.Tensor,
        n_ahu: int,
        dt_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance state differentiably by 1 step (5 min) for closed-loop H-step rollouts."""
        dt = self.forward_dt(st, act)
        if dt_bias is not None:
            dt = dt + dt_bias
        t_next = st[:, 0] + dt

        # Recompute inter-zone coupling cleanly inside PyTorch
        bldg_mean = t_next.mean()
        ahu_sum = torch.zeros(n_ahu, device=st.device, dtype=st.dtype)
        ahu_cnt = torch.zeros(n_ahu, device=st.device, dtype=st.dtype)
        ahu_sum.index_add_(0, zone_ahu, t_next)
        ahu_cnt.index_add_(0, zone_ahu, torch.ones_like(t_next))
        ahu_mean = (ahu_sum / ahu_cnt.clamp_min(1.0))[zone_ahu]

        # Track active comfort/eco band offset cleanly from real_next_state's band
        band_low = next_exog[:, 0] - next_exog[:, 1]
        band_high = next_exog[:, 0] + next_exog[:, 2]

        # 1st-order plant & valve tracking for next step
        a_ahu = torch.sigmoid(self.logit_alpha_ahu)
        a_w = torch.sigmoid(self.logit_alpha_water)
        ahu_cmd_c = 11.85 + ((act[:, 2] + 1.0) * 0.5) * 20.0
        water_cmd_c = 36.85 + ((act[:, 6] + 1.0) * 0.5) * 40.0
        mixed_approx = 0.7 * bldg_mean + 0.3 * next_exog[:, 11]
        ahu_target = torch.where(act[:, 5] > 0.5, torch.minimum(mixed_approx, ahu_cmd_c), bldg_mean)
        water_target = torch.where(act[:, 7] > 0.5, water_cmd_c, bldg_mean)

        next_st = next_exog.clone()
        next_st[:, 0] = t_next
        next_st[:, 1] = t_next - band_low
        next_st[:, 2] = band_high - t_next
        next_st[:, 3] = t_next - ahu_mean
        next_st[:, 4] = t_next - bldg_mean
        next_st[:, 5] = torch.where(act[:, 5] > 0.5, torch.clamp(act[:, 0], min=-0.8), torch.full_like(act[:, 0], -0.8))
        next_st[:, 6] = torch.where(act[:, 7] > 0.5, act[:, 1], torch.full_like(act[:, 1], -1.0))
        next_st[:, 10] = st[:, 10] + a_ahu * (ahu_target - st[:, 10])
        next_st[:, 12] = st[:, 12] + a_w * (water_target - st[:, 12])
        return next_st, t_next


def _load_episodes(path: Path) -> list[dict[str, np.ndarray]]:
    d = np.load(path)
    z_st = d["z_state"]
    z_act = d["z_act"]
    z_nt = d["z_next_temp"]
    s_eng = d["step_eng"]
    ep_steps = d["ep_n_steps"]
    ep_zones = d["ep_n_zones"]
    ep_ahus = d["ep_n_ahu"]
    ep_zahu = d["ep_zone_ahu"]

    episodes = []
    z_off = 0
    s_off = 0
    za_off = 0
    for ei in range(len(ep_steps)):
        T = int(ep_steps[ei])
        V = int(ep_zones[ei])
        K = int(ep_ahus[ei])
        n_rows = T * V
        episodes.append({
            "st": z_st[z_off : z_off + n_rows].reshape(T, V, 19),
            "act": z_act[z_off : z_off + n_rows].reshape(T, V, 8),
            "nt": z_nt[z_off : z_off + n_rows].reshape(T, V),
            "eng": s_eng[s_off : s_off + T],
            "zone_ahu": ep_zahu[za_off : za_off + V].astype(np.int64),
            "n_ahu": K,
        })
        z_off += n_rows
        s_off += T
        za_off += V
    return episodes


def _eval_unseen(model: ZoneWorldModel, val_eps: list[dict], horizon: int, device: torch.device) -> dict[str, float]:
    model.eval()
    all_dt_p, all_dt_y = [], []
    all_eng_p, all_eng_y = [], []
    roll_errs = []

    with torch.no_grad():
        for ep in val_eps:
            T, V = ep["st"].shape[:2]
            st = torch.from_numpy(ep["st"]).to(device)
            act = torch.from_numpy(ep["act"]).to(device)
            nt = torch.from_numpy(ep["nt"]).to(device)
            za = torch.from_numpy(ep["zone_ahu"]).to(device)

            # 1-step & energy over full episode
            st_flat = st.reshape(T * V, 19)
            act_flat = act.reshape(T * V, 8)
            dt_pred = model.forward_dt(st_flat, act_flat).cpu().numpy()
            dt_real = (nt - st[:, :, 0]).reshape(-1).cpu().numpy()
            all_dt_p.append(dt_pred)
            all_dt_y.append(dt_real)

            sids = torch.arange(T, device=device).repeat_interleave(V)
            eng_pred = model.forward_energy(st_flat, act_flat, sids, T).cpu().numpy()
            all_eng_p.append(eng_pred)
            all_eng_y.append(ep["eng"])

            # Closed-loop H-step rollout check every 24 steps
            for t0 in range(0, T - horizon, 24):
                cur = st[t0]
                for h in range(horizon):
                    exog = st[t0 + h + 1] if (t0 + h + 1) < T else st[t0 + h]
                    cur, t_pred = model.rollout_step(cur, act[t0 + h], exog, za, ep["n_ahu"])
                roll_errs.append((t_pred - nt[t0 + horizon - 1]).cpu().numpy())

    dt_p = np.concatenate(all_dt_p)
    dt_y = np.concatenate(all_dt_y)
    e_p = np.concatenate(all_eng_p)
    e_y = np.concatenate(all_eng_y)
    r_err = np.concatenate(roll_errs)

    mae_1 = float(np.mean(np.abs(dt_p - dt_y)))
    rmse_1 = float(np.sqrt(np.mean((dt_p - dt_y) ** 2)))
    ss_tot = float(np.sum((dt_y - dt_y.mean()) ** 2))
    r2_1 = (1.0 - float(np.sum((dt_p - dt_y) ** 2)) / ss_tot) if ss_tot > 1e-8 else float("nan")

    mae_h = float(np.mean(np.abs(r_err)))
    rmse_h = float(np.sqrt(np.mean(r_err ** 2)))

    mae_e = float(np.mean(np.abs(e_p - e_y)))
    ss_e = float(np.sum((e_y - e_y.mean()) ** 2))
    r2_e = (1.0 - float(np.sum((e_p - e_y) ** 2)) / ss_e) if ss_e > 1e-8 else float("nan")

    return {"mae_1": mae_1, "rmse_1": rmse_1, "r2_1": r2_1, "mae_h": mae_h, "rmse_h": rmse_h, "mae_e": mae_e, "r2_e": r2_e}


def main():
    parser = argparse.ArgumentParser(description="Train Physics-Informed Multi-Step World Model.")
    parser.add_argument("--fold", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--horizon", type=int, default=12, help="Rollout training horizon (12 = 60 min)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--windows-per-ep", type=int, default=24)
    parser.add_argument("--data-dir", type=str, default="wm_lab/data")
    parser.add_argument("--out-dir", type=str, default="wm_lab/checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    trn_eps = _load_episodes(data_dir / f"fold{args.fold}_v2_train.npz")
    val_eps = _load_episodes(data_dir / f"fold{args.fold}_v2_val.npz")

    model = ZoneWorldModel(hidden=128).to(device)
    # Compute scaler strictly on Train
    feats = []
    with torch.no_grad():
        for ep in trn_eps:
            st_t = torch.from_numpy(ep["st"].reshape(-1, 19)).to(device)
            act_t = torch.from_numpy(ep["act"].reshape(-1, 8)).to(device)
            feats.append(ZoneWorldModel.build_features(st_t, act_t).cpu().numpy())
    all_f = np.concatenate(feats, axis=0)
    model.set_norm(all_f.mean(axis=0), all_f.std(axis=0))

    # Move episodes to GPU memory cleanly (~150MB total -> ultra-fast multi-step rollout!)
    trn_gpu = [{
        "st": torch.from_numpy(ep["st"]).to(device),
        "act": torch.from_numpy(ep["act"]).to(device),
        "nt": torch.from_numpy(ep["nt"]).to(device),
        "eng": torch.from_numpy(ep["eng"]).to(device),
        "zone_ahu": torch.from_numpy(ep["zone_ahu"]).to(device),
        "n_ahu": ep["n_ahu"],
    } for ep in trn_eps]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.05)
    rng = np.random.default_rng(42)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"fold{args.fold}_v2_wm.pt"

    print(f"Device={device} | Train eps={len(trn_gpu)} | Val eps={len(val_eps)} | H={args.horizon}")
    best_h = 1e9
    t0 = time.time()
    for ep_idx in range(1, args.epochs + 1):
        model.train()
        # Curriculum: H=4 for epochs 1..4, H=8 for epochs 5..10, full H for remaining
        cur_h = min(args.horizon, 4 if ep_idx <= 4 else (8 if ep_idx <= 10 else args.horizon))
        order = rng.permutation(len(trn_gpu))
        tot_loss = 0.0
        n_upd = 0
        for ei in order:
            ep = trn_gpu[ei]
            T, V = ep["st"].shape[:2]
            if T <= cur_h + 1:
                continue
            starts = rng.integers(0, T - cur_h - 1, size=args.windows_per_ep)
            for t0_w in starts:
                cur = ep["st"][t0_w]
                loss_roll = torch.tensor(0.0, device=device)
                for h in range(cur_h):
                    exog = ep["st"][t0_w + h + 1]
                    cur, t_pred = model.rollout_step(cur, ep["act"][t0_w + h], exog, ep["zone_ahu"], ep["n_ahu"])
                    loss_roll = loss_roll + loss_fn(t_pred, ep["nt"][t0_w + h])
                loss_roll = loss_roll / cur_h

                # Energy loss across the same H steps (using true state+act)
                st_e = ep["st"][t0_w : t0_w + cur_h].reshape(cur_h * V, 19)
                act_e = ep["act"][t0_w : t0_w + cur_h].reshape(cur_h * V, 8)
                sids = torch.arange(cur_h, device=device).repeat_interleave(V)
                e_pred = model.forward_energy(st_e, act_e, sids, cur_h)
                loss_eng = loss_fn(e_pred, ep["eng"][t0_w : t0_w + cur_h])

                loss = loss_roll + 0.3 * loss_eng
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += float(loss.item())
                n_upd += 1
        sched.step()

        if ep_idx == 1 or ep_idx % 4 == 0 or ep_idx == args.epochs:
            m = _eval_unseen(model, val_eps, args.horizon, device)
            if m["rmse_h"] < best_h:
                best_h = m["rmse_h"]
                torch.save({"state_dict": model.state_dict(), "in_dim": ZoneWorldModel.IN_DIM, "hidden": 128}, ckpt_path)
            print(
                f"Ep {ep_idx:02d}/{args.epochs} (H={cur_h:2d}) | loss={tot_loss/max(1,n_upd):.4f} "
                f"| Val 1-step: MAE={m['mae_1']:.4f}C R2={m['r2_1']:.3f} "
                f"| Val {args.horizon}-step(60m): MAE={m['mae_h']:.4f}C RMSE={m['rmse_h']:.4f}C "
                f"| Eng R2={m['r2_e']:.3f}"
            )

    print(f"Done in {time.time() - t0:.1f}s | Best Val {args.horizon}-step RMSE={best_h:.4f}C | Saved: {ckpt_path}")


if __name__ == "__main__":
    main()
