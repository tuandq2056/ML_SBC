"""Step 3 (Tầng 2): Gnu-RL Imitation + Differentiable Predictive Control (DPC).

Builds a building-agnostic Per-Zone + Per-AHU neural policy (`PerZoneAHUPolicyNet`)
that handles arbitrary (K AHUs, V zones):
  Phase A (Gnu-RL Imitation): Pre-train directly on Crown v6 Base actions from the
      collected NPZ cache so it starts safe and competitive with Crown v6 Base.
  Phase B (DPC Fine-tuning): Freeze the multi-step differentiable `ZoneWorldModel`
      and backpropagate the true H-step Comfort + Energy/CO2 objective through the
      closed-loop World Model rollout, anchored lightly to Crown actions to avoid OOD.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wm_lab.schema import BuildingSchema
from wm_lab.train_world_model import ZoneWorldModel, _load_episodes


def _comfort_shortfall_torch(temp_c: torch.Tensor, low_c: torch.Tensor, high_c: torch.Tensor, ref_k: float = 5.0) -> torch.Tensor:
    dev = torch.clamp(torch.maximum(low_c - temp_c, temp_c - high_c), min=0.0)
    return torch.where(dev <= ref_k, dev / ref_k, 1.0 + ((dev - ref_k) / ref_k) ** 2)


class PerZoneAHUPolicyNet(nn.Module):
    """DeepSets hierarchical policy outputting (V, 8) actions for any (K, V) building."""

    def __init__(self, state_dim: int = 19, hid: int = 64):
        super().__init__()
        self.register_buffer("st_mean", torch.zeros(state_dim))
        self.register_buffer("st_std", torch.ones(state_dim))

        self.zone_enc = nn.Sequential(nn.Linear(state_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        self.ahu_mlp = nn.Sequential(nn.Linear(hid, hid), nn.GELU())
        self.ahu_cont = nn.Linear(hid, 3)   # ahu_temp, ahu_press, ahu_recirc in [-1, 1]
        self.ahu_on = nn.Linear(hid, 1)     # ahu_on logit

        self.water_mlp = nn.Sequential(nn.Linear(hid, hid), nn.GELU())
        self.water_temp = nn.Linear(hid, 1) # water_temp in [-1, 1]
        self.pump_on = nn.Linear(hid, 1)    # pump_on logit

        # Zone head sees [zone_emb, parent_ahu_emb, global_water_emb]
        self.zone_head = nn.Sequential(nn.Linear(hid * 3, hid), nn.GELU(), nn.Linear(hid, 2))

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.st_mean.copy_(torch.from_numpy(mean))
        self.st_std.copy_(torch.from_numpy(np.maximum(std, 1e-4)))

    def forward_components(
        self, st: torch.Tensor, zone_ahu: torch.Tensor, n_ahu: int
    ) -> dict[str, torch.Tensor]:
        x = (st - self.st_mean) / self.st_std
        hz = self.zone_enc(x)  # (V, hid)

        # Mean-pool zones into each parent AHU
        ahu_sum = torch.zeros((n_ahu, hz.shape[-1]), device=st.device, dtype=hz.dtype)
        ahu_cnt = torch.zeros((n_ahu, 1), device=st.device, dtype=hz.dtype)
        ahu_sum.index_add_(0, zone_ahu, hz)
        ahu_cnt.index_add_(0, zone_ahu, torch.ones((st.shape[0], 1), device=st.device, dtype=hz.dtype))
        ha = self.ahu_mlp(ahu_sum / ahu_cnt.clamp_min(1.0))  # (K, hid)

        hw = self.water_mlp(ha.mean(dim=0, keepdim=True))    # (1, hid)

        ahu_cont = torch.tanh(self.ahu_cont(ha))             # (K, 3)
        ahu_on_logit = self.ahu_on(ha).squeeze(-1)           # (K,)
        water_t = torch.tanh(self.water_temp(hw)).squeeze()  # scalar
        pump_logit = self.pump_on(hw).squeeze()              # scalar

        hw_broad = hw.expand(st.shape[0], -1)
        z_in = torch.cat([hz, ha[zone_ahu], hw_broad], dim=-1)
        z_cont = torch.tanh(self.zone_head(z_in))            # (V, 2) [damper, reheat]

        return {
            "z_cont": z_cont,
            "ahu_cont": ahu_cont,
            "ahu_on_logit": ahu_on_logit,
            "water_t": water_t,
            "pump_logit": pump_logit,
        }

    def forward_zone_matrix(
        self, st: torch.Tensor, zone_ahu: torch.Tensor, n_ahu: int, hard_discrete: bool = False
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out = self.forward_components(st, zone_ahu, n_ahu)
        ahu_prob = torch.sigmoid(out["ahu_on_logit"])
        pump_prob = torch.sigmoid(out["pump_logit"])
        if hard_discrete:
            ahu_on = (ahu_prob > 0.5).to(st.dtype)
            pump_on = (pump_prob > 0.5).to(st.dtype)
        else:
            ahu_on = ahu_prob
            pump_on = pump_prob

        v = st.shape[0]
        act_mat = torch.cat([
            out["z_cont"],
            out["ahu_cont"][zone_ahu],
            ahu_on[zone_ahu].unsqueeze(-1),
            out["water_t"].expand(v, 1),
            pump_on.expand(v, 1),
        ], dim=-1)
        return act_mat, out


class DPCPolicyWrapper:
    """Competition-compatible policy wrapper around a trained `PerZoneAHUPolicyNet`."""

    name = "dpc_gnurl_policy"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        ckpt_path: str | Path = "wm_lab/checkpoints/fold1_dpc.pt",
        device: str = "cpu",
    ) -> None:
        self.schema = BuildingSchema(building_meta_data, action_spec)
        self.device = torch.device(device)
        ckpt = torch.load(Path(ckpt_path), map_location=self.device, weights_only=True)
        self.net = PerZoneAHUPolicyNet(state_dim=int(ckpt.get("state_dim", 19)), hid=int(ckpt.get("hid", 64))).to(self.device)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.zone_ahu_t = torch.from_numpy(self.schema.zone_ahu.astype(np.int64)).to(self.device)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        st = self.schema.extract_zone_state(obs)
        with torch.no_grad():
            st_t = torch.from_numpy(st).to(self.device)
            out = self.net.forward_components(st_t, self.zone_ahu_t, self.schema.n_ahu)
            z_cont = out["z_cont"].cpu().numpy()
            ahu_cont = out["ahu_cont"].cpu().numpy()
            ahu_on = (torch.sigmoid(out["ahu_on_logit"]) > 0.5).cpu().numpy().astype(np.int32)
            water_t = float(out["water_t"].item())
            pump_on = int(bool(torch.sigmoid(out["pump_logit"]).item() > 0.5))

        return self.schema.pack_action(
            ahu_temp=ahu_cont[:, 0],
            ahu_press=ahu_cont[:, 1],
            ahu_recirc=ahu_cont[:, 2],
            ahu_on=ahu_on,
            water_temp=water_t,
            pump_on=pump_on,
            damper=z_cont[:, 0],
            reheat=z_cont[:, 1],
        )


def _imitation_loss(net: PerZoneAHUPolicyNet, ep: dict[str, Any], t_idx: int) -> torch.Tensor:
    st = ep["st"][t_idx]
    act_real = ep["act"][t_idx]
    za = ep["zone_ahu"]
    n_ahu = ep["n_ahu"]

    out = net.forward_components(st, za, n_ahu)
    # Zone continuous actions [damper, reheat]
    l_z = nn.functional.smooth_l1_loss(out["z_cont"], act_real[:, :2], beta=0.1)

    # Extract true per-AHU targets by averaging across zones belonging to each AHU
    ahu_sum = torch.zeros((n_ahu, 4), device=st.device, dtype=st.dtype)
    ahu_cnt = torch.zeros((n_ahu, 1), device=st.device, dtype=st.dtype)
    ahu_sum.index_add_(0, za, act_real[:, 2:6])
    ahu_cnt.index_add_(0, za, torch.ones((st.shape[0], 1), device=st.device, dtype=st.dtype))
    ahu_real = ahu_sum / ahu_cnt.clamp_min(1.0)

    l_ac = nn.functional.smooth_l1_loss(out["ahu_cont"], ahu_real[:, :3], beta=0.1)
    l_ao = nn.functional.binary_cross_entropy_with_logits(out["ahu_on_logit"], ahu_real[:, 3].clamp(0.0, 1.0))

    w_real = act_real[0, 6]
    p_real = act_real[0, 7].clamp(0.0, 1.0)
    l_wt = nn.functional.smooth_l1_loss(out["water_t"], w_real, beta=0.1)
    l_po = nn.functional.binary_cross_entropy_with_logits(out["pump_logit"], p_real)
    return l_z + l_ac + 0.5 * l_ao + 0.5 * l_wt + 0.5 * l_po


def main():
    parser = argparse.ArgumentParser(description="Train Gnu-RL Imitation + DPC Policy through World Model.")
    parser.add_argument("--fold", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--wm-ckpt", type=str, default="wm_lab/checkpoints/fold1_v2_wm.pt")
    parser.add_argument("--imit-epochs", type=int, default=12)
    parser.add_argument("--dpc-epochs", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--anchor", type=float, default=0.05, help="Crown action anchor weight during DPC")
    parser.add_argument("--data-dir", type=str, default="wm_lab/data")
    parser.add_argument("--out-dir", type=str, default="wm_lab/checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    d_tr_raw = np.load(data_dir / f"fold{args.fold}_v2_train.npz")
    trn_eps = _load_episodes(data_dir / f"fold{args.fold}_v2_train.npz")
    val_eps = _load_episodes(data_dir / f"fold{args.fold}_v2_val.npz")
    tr_is_crown = d_tr_raw["ep_is_crown"]
    d_va_raw = np.load(data_dir / f"fold{args.fold}_v2_val.npz")
    va_is_crown = d_va_raw["ep_is_crown"]

    crown_trn = [
        {
            "st": torch.from_numpy(ep["st"]).to(device),
            "act": torch.from_numpy(ep["act"]).to(device),
            "zone_ahu": torch.from_numpy(ep["zone_ahu"]).to(device),
            "n_ahu": ep["n_ahu"],
        }
        for ep, flag in zip(trn_eps, tr_is_crown) if flag == 1
    ]
    crown_val = [
        {
            "st": torch.from_numpy(ep["st"]).to(device),
            "act": torch.from_numpy(ep["act"]).to(device),
            "zone_ahu": torch.from_numpy(ep["zone_ahu"]).to(device),
            "n_ahu": ep["n_ahu"],
        }
        for ep, flag in zip(val_eps, va_is_crown) if flag == 1
    ]

    net = PerZoneAHUPolicyNet(state_dim=19, hid=64).to(device)
    st_all = np.concatenate([ep["st"].reshape(-1, 19) for ep in trn_eps], axis=0)
    net.set_norm(st_all.mean(axis=0), st_all.std(axis=0))

    wm_ckpt = torch.load(Path(args.wm_ckpt), map_location=device, weights_only=True)
    wm = ZoneWorldModel(hidden=int(wm_ckpt.get("hidden", 128))).to(device)
    wm.load_state_dict(wm_ckpt["state_dict"])
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imit_path = out_dir / f"fold{args.fold}_imit.pt"
    dpc_path = out_dir / f"fold{args.fold}_dpc.pt"

    rng = np.random.default_rng(42)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    print(f"=== Phase A: Gnu-RL Imitation on Crown v6 ({len(crown_trn)} trn / {len(crown_val)} val eps) ===")
    best_val = 1e9
    t0 = time.time()
    for ep_i in range(1, args.imit_epochs + 1):
        net.train()
        tot_l, n_u = 0.0, 0
        for ep in crown_trn:
            steps = rng.integers(0, ep["st"].shape[0], size=48)
            opt.zero_grad()
            loss = torch.stack([_imitation_loss(net, ep, int(s)) for s in steps]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tot_l += float(loss.item())
            n_u += 1

        if ep_i == 1 or ep_i % 3 == 0 or ep_i == args.imit_epochs:
            net.eval()
            with torch.no_grad():
                val_losses, ahu_accs, cont_maes = [], [], []
                for ep in crown_val:
                    T = ep["st"].shape[0]
                    for s in range(0, T, 24):
                        val_losses.append(float(_imitation_loss(net, ep, s).item()))
                        pred_m, _ = net.forward_zone_matrix(ep["st"][s], ep["zone_ahu"], ep["n_ahu"], hard_discrete=True)
                        cont_maes.append(float(torch.mean(torch.abs(pred_m[:, :5] - ep["act"][s, :, :5])).item()))
                        ahu_accs.append(float(torch.mean((pred_m[:, 5] == ep["act"][s, :, 5]).float()).item()))
                v_l = float(np.mean(val_losses))
                if v_l < best_val:
                    best_val = v_l
                    torch.save({"state_dict": net.state_dict(), "state_dim": 19, "hid": 64}, imit_path)
            print(f"  Imit Ep {ep_i:02d}/{args.imit_epochs} | TrnLoss={tot_l/n_u:.4f} | ValLoss={v_l:.4f} | ContMAE={np.mean(cont_maes):.4f} | AHU_Acc={100*np.mean(ahu_accs):.1f}%")

    # Load best Imitation weights before Phase B (DPC Fine-tuning)
    net.load_state_dict(torch.load(imit_path, map_location=device, weights_only=True)["state_dict"])
    opt_dpc = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)

    print(f"\n=== Phase B: DPC Fine-Tuning through Frozen World Model (H={args.horizon}, anchor={args.anchor}) ===")
    for ep_i in range(1, args.dpc_epochs + 1):
        net.train()
        tot_obj, n_u = 0.0, 0
        for ep in crown_trn:
            T = ep["st"].shape[0]
            if T <= args.horizon + 1:
                continue
            starts = rng.integers(0, T - args.horizon - 1, size=16)
            for t0_w in starts:
                cur = ep["st"][t0_w]
                obj = torch.tensor(0.0, device=device)
                V = cur.shape[0]
                sids = torch.zeros(V, dtype=torch.long, device=device)
                for h in range(args.horizon):
                    act_mat, _ = net.forward_zone_matrix(cur, ep["zone_ahu"], ep["n_ahu"], hard_discrete=False)
                    exog = ep["st"][t0_w + h + 1]
                    cur_next, t_pred = wm.rollout_step(cur, act_mat, exog, ep["zone_ahu"], ep["n_ahu"])
                    e_pred = wm.forward_energy(cur, act_mat, sids, 1).squeeze()

                    low_next = exog[:, 0] - exog[:, 1]
                    high_next = exog[:, 0] + exog[:, 2]
                    is_active = (exog[:, 16] > 0.5) | (exog[:, 17] > 0.5)
                    w_cmf = torch.where(is_active, torch.full_like(t_pred, 0.6), torch.full_like(t_pred, 0.15))
                    cmf_cost = torch.mean(w_cmf * _comfort_shortfall_torch(t_pred, low_next, high_next))
                    cont_idx = [0, 1, 2, 3, 4, 6]
                    anchor_pen = args.anchor * (
                        nn.functional.mse_loss(act_mat[:, cont_idx], ep["act"][t0_w + h][:, cont_idx])
                        + 0.5 * nn.functional.mse_loss(act_mat[:, [5, 7]], ep["act"][t0_w + h][:, [5, 7]])
                    )
                    obj = obj + cmf_cost + 0.2 * e_pred + anchor_pen
                    cur = cur_next

                obj = obj / args.horizon
                opt_dpc.zero_grad()
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt_dpc.step()
                tot_obj += float(obj.item())
                n_u += 1
        print(f"  DPC Ep {ep_i:02d}/{args.dpc_epochs} | Mean Imagined Cost={tot_obj/max(1,n_u):.4f}")

    torch.save({"state_dict": net.state_dict(), "state_dim": 19, "hid": 64}, dpc_path)
    print(f"Done in {time.time() - t0:.1f}s | Imitation={imit_path} | DPC={dpc_path}")


if __name__ == "__main__":
    main()
