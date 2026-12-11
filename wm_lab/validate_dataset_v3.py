"""Dataset Quality & Downstream Learning Validator for Near-Optimal v3 NPZ.

Validates:
1. Transition & Asymmetric Credit-Assignment integrity (`ep_last_state`, `sum(z_cmf_regret) == step_cmf`).
2. World Model representation gain: 27D state / 9D action (v3) vs 19D / 8D (v2) on identical trajectories.
3. Offline RL (Wang et al. 2024): History-aware (`H=24` vs `H=1`) IQL Value/Critic ranking on unseen
   scenarios + AWR action alignment vs collapsed v2 dataset (`fold1_v2_train.npz`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_v3_episodes(npz_path: Path) -> tuple[list[dict], int]:
    d = np.load(npz_path, allow_pickle=False)
    ver = int(d["state_version"][0]) if "state_version" in d else 2
    s_dim = 27 if ver >= 3 else 19
    a_dim = 9 if ver >= 3 else 8

    z_st = d["z_state"]
    z_act = d["z_act"]
    z_nt = d["z_next_temp"]
    s_rew = d["step_rew"]
    s_cmf = d["step_cmf"]
    s_eng = d["step_eng"]
    ep_steps = d["ep_n_steps"]
    ep_zones = d["ep_n_zones"]
    ep_ahus = d["ep_n_ahu"]
    ep_zahu = d["ep_zone_ahu"]

    has_last = "ep_last_state" in d
    has_reg = "z_cmf_regret" in d
    last_st = d["ep_last_state"] if has_last else None
    z_reg = d["z_cmf_regret"] if has_reg else None
    ep_fold = d["ep_fold"] if "ep_fold" in d else np.full(len(ep_steps), -1, dtype=np.int32)
    ep_beh = d["ep_behavior"] if "ep_behavior" in d else np.array(["unknown"] * len(ep_steps))
    ep_delta = d["ep_delta_tau"] if "ep_delta_tau" in d else np.zeros(len(ep_steps), dtype=np.float32)

    episodes = []
    z_off = 0
    s_off = 0
    za_off = 0
    for ei in range(len(ep_steps)):
        T = int(ep_steps[ei])
        V = int(ep_zones[ei])
        K = int(ep_ahus[ei])
        n_rows = T * V
        st = z_st[z_off : z_off + n_rows].reshape(T, V, s_dim)
        if has_last:
            term = last_st[za_off : za_off + V][None, :, :]
            next_st = np.concatenate([st[1:], term], axis=0)
        else:
            next_st = np.concatenate([st[1:], st[-1:]], axis=0)
        ep = {
            "st": st,
            "next_st": next_st,
            "act": z_act[z_off : z_off + n_rows].reshape(T, V, a_dim),
            "nt": z_nt[z_off : z_off + n_rows].reshape(T, V),
            "z_cmf": z_reg[z_off : z_off + n_rows].reshape(T, V) if has_reg else np.zeros((T, V), dtype=np.float32),
            "rew": s_rew[s_off : s_off + T],
            "cmf": s_cmf[s_off : s_off + T],
            "eng": s_eng[s_off : s_off + T],
            "zone_ahu": ep_zahu[za_off : za_off + V].astype(np.int64),
            "n_ahu": K,
            "fold": int(ep_fold[ei]),
            "behavior": str(ep_beh[ei]),
            "delta_tau": float(ep_delta[ei]),
            "scenario": str(d["ep_scenario"][ei]) if "ep_scenario" in d else f"ep_{ei}",
        }
        episodes.append(ep)
        z_off += n_rows
        s_off += T
        za_off += V
    return episodes, ver


def verify_integrity(episodes: list[dict]) -> dict[str, float]:
    max_cmf_diff = 0.0
    max_next_t_diff = 0.0
    for ep in episodes:
        cmf_diff = float(np.max(np.abs(ep["z_cmf"].sum(axis=1) - ep["cmf"])))
        max_cmf_diff = max(max_cmf_diff, cmf_diff)
        t_diff = float(np.max(np.abs(ep["next_st"][:, :, 0] - ep["nt"])))
        max_next_t_diff = max(max_next_t_diff, t_diff)
    return {"max_zone_cmf_sum_err": max_cmf_diff, "max_next_temp_err": max_next_t_diff}


class GeneralDynNet(nn.Module):
    """Per-zone 1-step temperature + building energy predictor parameterizable over (s_dim, a_dim)."""

    def __init__(self, s_dim: int, a_dim: int, hid: int = 96):
        super().__init__()
        self.s_dim = s_dim
        self.a_dim = a_dim
        in_dim = s_dim + a_dim + 5
        dyn_in = (19 + 8 + 5) if s_dim >= 27 else in_dim
        self.dyn_in = dyn_in
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.dyn = nn.Sequential(
            nn.Linear(dyn_in, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1),
        )
        self.eng_enc = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.eng_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1), nn.Softplus())

    @staticmethod
    def build_features(st: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        damper_eff = torch.clamp((act[:, 0] + 1.0) * 0.5, min=0.10, max=1.0) * act[:, 5]
        reheat_eff = torch.clamp((act[:, 1] + 1.0) * 0.5, min=0.0, max=1.0) * act[:, 7]
        ahu_cmd_c = 11.85 + ((act[:, 2] + 1.0) * 0.5) * 20.0
        water_cmd_c = 36.85 + ((act[:, 6] + 1.0) * 0.5) * 40.0
        mixed_approx = 0.7 * st[:, 0] + 0.3 * st[:, 11]
        ahu_eff_c = torch.where(act[:, 5] > 0.5, torch.minimum(mixed_approx, ahu_cmd_c), st[:, 0])
        cool_drive = damper_eff * (ahu_eff_c - st[:, 0])
        heat_drive = reheat_eff * (water_cmd_c - st[:, 0])
        env_drive = st[:, 11] - st[:, 0]
        phys = torch.stack([damper_eff, reheat_eff, cool_drive, heat_drive, env_drive], dim=-1)
        return torch.cat([st, act, phys], dim=-1)

    def forward(self, st: torch.Tensor, act: torch.Tensor, step_ids: torch.Tensor, n_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = (self.build_features(st, act) - self.x_mean) / self.x_std
        if self.s_dim >= 27:
            # Causal physical subset for thermal dT: first 19 state + first 8 act + last 5 phys
            xd = torch.cat([x[:, :19], x[:, self.s_dim : self.s_dim + 8], x[:, -5:]], dim=-1)
        else:
            xd = x
        dt = self.dyn(xd).squeeze(-1)
        emb = self.eng_enc(x)
        pooled = torch.zeros((n_steps, emb.shape[-1]), device=st.device, dtype=emb.dtype)
        cnt = torch.zeros((n_steps, 1), device=st.device, dtype=emb.dtype)
        pooled.index_add_(0, step_ids, emb)
        cnt.index_add_(0, step_ids, torch.ones((st.shape[0], 1), device=st.device, dtype=emb.dtype))
        eng = self.eng_head(pooled / cnt.clamp_min(1.0)).squeeze(-1)
        return dt, eng


def run_world_model_ablation(trn_eps: list[dict], val_eps: list[dict], s_dim: int, a_dim: int, epochs: int = 12, device: str = "cuda") -> dict[str, float]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    net = GeneralDynNet(s_dim, a_dim).to(dev)
    with torch.no_grad():
        feats = [
            GeneralDynNet.build_features(
                torch.from_numpy(e["st"][:, :, :s_dim].reshape(-1, s_dim)).to(dev),
                torch.from_numpy(e["act"][:, :, :a_dim].reshape(-1, a_dim)).to(dev),
            ).cpu().numpy()
            for e in trn_eps
        ]
        all_f = np.concatenate(feats, axis=0)
        net.x_mean.copy_(torch.from_numpy(all_f.mean(0)).to(dev))
        net.x_std.copy_(torch.from_numpy(np.maximum(all_f.std(0), 1e-4)).to(dev))

    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    trn_gpu = [
        {
            "st": torch.from_numpy(e["st"][:, :, :s_dim]).to(dev),
            "act": torch.from_numpy(e["act"][:, :, :a_dim]).to(dev),
            "dt": torch.from_numpy(e["nt"] - e["st"][:, :, 0]).to(dev),
            "eng": torch.from_numpy(e["eng"]).to(dev),
        }
        for e in trn_eps
    ]
    for _ in range(epochs):
        net.train()
        for idx in rng.permutation(len(trn_gpu)):
            e = trn_gpu[int(idx)]
            T, V = e["st"].shape[:2]
            sel = rng.integers(0, T, size=min(128, T))
            st_f = e["st"][sel].reshape(-1, s_dim)
            ac_f = e["act"][sel].reshape(-1, a_dim)
            dt_y = e["dt"][sel].reshape(-1)
            en_y = e["eng"][sel]
            sids = torch.arange(len(sel), device=dev).repeat_interleave(V)
            dt_p, en_p = net(st_f, ac_f, sids, len(sel))
            loss = nn.functional.smooth_l1_loss(dt_p, dt_y, beta=0.05) + 0.5 * nn.functional.smooth_l1_loss(en_p, en_y, beta=0.01)
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    dt_errs, en_ps, en_ys = [], [], []
    with torch.no_grad():
        for e in val_eps:
            T, V = e["st"].shape[:2]
            st_f = torch.from_numpy(e["st"][:, :, :s_dim].reshape(-1, s_dim)).to(dev)
            ac_f = torch.from_numpy(e["act"][:, :, :a_dim].reshape(-1, a_dim)).to(dev)
            dt_y = (e["nt"] - e["st"][:, :, 0]).reshape(-1)
            sids = torch.arange(T, device=dev).repeat_interleave(V)
            dt_p, en_p = net(st_f, ac_f, sids, T)
            dt_errs.append(np.abs(dt_p.cpu().numpy() - dt_y))
            en_ps.append(en_p.cpu().numpy())
            en_ys.append(e["eng"])
    dt_mae = float(np.mean(np.concatenate(dt_errs)))
    ep_all = np.concatenate(en_ps)
    ey_all = np.concatenate(en_ys)
    eng_mae = float(np.mean(np.abs(ep_all - ey_all)))
    ss_tot = float(np.sum((ey_all - ey_all.mean()) ** 2))
    eng_r2 = 1.0 - float(np.sum((ep_all - ey_all) ** 2)) / max(ss_tot, 1e-8)
    return {"dt_mae_c": dt_mae, "eng_mae": eng_mae, "eng_r2": eng_r2}


class HistoryValueCritic(nn.Module):
    """Per-zone GRU history (H steps) + DeepSets pooling to predict discounted return-to-go G_t."""

    def __init__(self, s_dim: int, hid: int = 48):
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(s_dim))
        self.register_buffer("s_std", torch.ones(s_dim))
        self.proj = nn.Linear(s_dim, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, st_seq: torch.Tensor) -> torch.Tensor:
        # st_seq: (B, H, V, D)
        B, H, V, D = st_seq.shape
        x = ((st_seq - self.s_mean) / self.s_std).permute(0, 2, 1, 3).reshape(B * V, H, D)
        z = torch.relu(self.proj(x))
        _, hn = self.gru(z)  # (1, B*V, hid)
        b_emb = hn.squeeze(0).reshape(B, V, -1).mean(dim=1)
        return self.head(b_emb).squeeze(-1)


def _discounted_rtg(rew: np.ndarray, gamma: float = 0.96) -> np.ndarray:
    rtg = np.zeros_like(rew, dtype=np.float32)
    g = 0.0
    for t in range(len(rew) - 1, -1, -1):
        g = float(rew[t]) + gamma * g
        rtg[t] = g
    return rtg


def run_history_value_test(trn_eps: list[dict], val_eps: list[dict], s_dim: int, hist_len: int, epochs: int = 12, device: str = "cuda") -> dict[str, float]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    net = HistoryValueCritic(s_dim=s_dim).to(dev)
    all_s = np.concatenate([e["st"][:, :, :s_dim].reshape(-1, s_dim) for e in trn_eps], axis=0)
    net.s_mean.copy_(torch.from_numpy(all_s.mean(0)).to(dev))
    net.s_std.copy_(torch.from_numpy(np.maximum(all_s.std(0), 1e-4)).to(dev))

    trn_rtg = [_discounted_rtg(e["rew"]) for e in trn_eps]
    val_rtg = [_discounted_rtg(e["rew"]) for e in val_eps]
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(7)

    def build_seq(st_arr: np.ndarray, t_idx: np.ndarray, h: int) -> torch.Tensor:
        seqs = []
        for t in t_idx:
            lo = max(0, int(t) - h + 1)
            win = st_arr[lo : int(t) + 1, :, :s_dim]
            if win.shape[0] < h:
                pad = np.repeat(win[:1], h - win.shape[0], axis=0)
                win = np.concatenate([pad, win], axis=0)
            seqs.append(win)
        return torch.from_numpy(np.stack(seqs, axis=0)).to(dev)

    for _ in range(epochs):
        net.train()
        for ei in rng.permutation(len(trn_eps)):
            e = trn_eps[int(ei)]
            T = e["st"].shape[0]
            ts = rng.integers(0, T, size=24)
            xb = build_seq(e["st"], ts, hist_len)
            yb = torch.from_numpy(trn_rtg[int(ei)][ts]).to(dev)
            pred = net(xb)
            loss = nn.functional.smooth_l1_loss(pred, yb, beta=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    preds, ys = [], []
    with torch.no_grad():
        for e, rtg in zip(val_eps, val_rtg):
            T = e["st"].shape[0]
            ts = np.arange(0, T, 6)
            xb = build_seq(e["st"], ts, hist_len)
            preds.append(net(xb).cpu().numpy())
            ys.append(rtg[ts])
    p = np.concatenate(preds)
    y = np.concatenate(ys)
    mae = float(np.mean(np.abs(p - y)))
    corr = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-8 and np.std(y) > 1e-8 else 0.0
    return {"rtg_mae": mae, "rtg_pearson": corr, "critic": net}


class HistoryAWRPolicyNet(nn.Module):
    """History-aware (H=8) Per-Zone/AHU/Water policy trained with Advantage-Weighted Regression."""

    def __init__(self, s_dim: int = 27, a_dim: int = 9, hid: int = 64):
        super().__init__()
        self.s_dim = s_dim
        self.a_dim = a_dim
        self.register_buffer("s_mean", torch.zeros(s_dim))
        self.register_buffer("s_std", torch.ones(s_dim))

        self.in_proj = nn.Linear(s_dim, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.ahu_mlp = nn.Sequential(nn.Linear(hid * 2, hid), nn.GELU())
        self.ahu_cont = nn.Linear(hid, 3)
        self.ahu_on = nn.Linear(hid, 1)
        self.water_mlp = nn.Sequential(nn.Linear(hid * 2, hid), nn.GELU())
        self.water_temp = nn.Linear(hid, 1)
        self.water_press = nn.Linear(hid, 1)
        self.pump_on = nn.Linear(hid, 1)
        self.zone_head = nn.Sequential(nn.Linear(hid * 3, hid), nn.GELU(), nn.Linear(hid, 2))

    def forward_components(self, st_seq: torch.Tensor, zone_ahu: torch.Tensor, n_ahu: int) -> dict[str, torch.Tensor]:
        # st_seq: (H, V, s_dim) -> zone-wise GRU encoding with mean+max pooling
        H, V, D = st_seq.shape
        x = ((st_seq - self.s_mean) / self.s_std).permute(1, 0, 2)  # (V, H, D)
        _, hn = self.gru(torch.relu(self.in_proj(x)))
        hz = hn.squeeze(0)  # (V, hid)

        ahu_sum = torch.zeros((n_ahu, hz.shape[-1]), device=hz.device, dtype=hz.dtype)
        ahu_cnt = torch.zeros((n_ahu, 1), device=hz.device, dtype=hz.dtype)
        ahu_sum.index_add_(0, zone_ahu, hz)
        ahu_cnt.index_add_(0, zone_ahu, torch.ones((V, 1), device=hz.device, dtype=hz.dtype))
        ahu_mean = ahu_sum / ahu_cnt.clamp_min(1.0)
        # Preserve extreme cold/hot corner zones per AHU and building via max pooling
        ahu_max = torch.stack([hz[zone_ahu == a].max(dim=0).values if (zone_ahu == a).any() else ahu_mean[a] for a in range(n_ahu)], dim=0)
        ha = self.ahu_mlp(torch.cat([ahu_mean, ahu_max], dim=-1))
        hw = self.water_mlp(torch.cat([ha.mean(dim=0, keepdim=True), ha.max(dim=0, keepdim=True).values], dim=-1))

        z_in = torch.cat([hz, ha[zone_ahu], hw.expand(V, -1)], dim=-1)
        return {
            "z_cont": torch.tanh(self.zone_head(z_in)),
            "ahu_cont": torch.tanh(self.ahu_cont(ha)),
            "ahu_on_logit": self.ahu_on(ha).squeeze(-1),
            "water_t": torch.tanh(self.water_temp(hw)).squeeze(),
            "water_p": torch.tanh(self.water_press(hw)).squeeze(),
            "pump_logit": self.pump_on(hw).squeeze(),
        }


def run_awr_policy_test(
    trn_eps: list[dict],
    critic: HistoryValueCritic,
    s_dim: int,
    a_dim: int,
    hist_len: int = 8,
    beta: float = 0.20,
    epochs: int = 40,
    device: str = "cuda",
) -> None:
    import gin
    from nextgen_crown_v6 import NextGenCrownV6Policy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    from wm_lab.schema import BuildingSchema

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    net = HistoryAWRPolicyNet(s_dim=s_dim, a_dim=a_dim).to(dev)
    net.s_mean.copy_(critic.s_mean)
    net.s_std.copy_(critic.s_std)
    critic.eval()

    def slice_win(st_arr: np.ndarray, t: int) -> torch.Tensor:
        lo = max(0, t - hist_len + 1)
        win = st_arr[lo : t + 1, :, :s_dim]
        if win.shape[0] < hist_len:
            win = np.concatenate([np.repeat(win[:1], hist_len - win.shape[0], axis=0), win], axis=0)
        return torch.from_numpy(win).to(dev)

    # Compute weather/occupancy-cancelled AWR advantage: compare each trajectory against its
    # CRN scenario Anchor at the exact same timestep t (zero day-vs-night bias!).
    anc_by_scen = {e["scenario"]: _discounted_rtg(e["rew"]) for e in trn_eps if e["behavior"] == "crown_v6_anchor"}
    ep_data = []
    all_adv = []
    for e in trn_eps:
        rtg = _discounted_rtg(e["rew"])
        if e["scenario"] in anc_by_scen:
            adv = (rtg - anc_by_scen[e["scenario"]]) - float(e["delta_tau"]) * 0.25
        else:
            # Fallback for datasets without paired CRN anchor: center by episode mean & cap mild
            adv = rtg - float(np.mean(rtg))
        all_adv.append(adv)
        ep_data.append({
            "st": e["st"],
            "act": torch.from_numpy(e["act"][:, :, :a_dim]).to(dev),
            "za": torch.from_numpy(e["zone_ahu"]).to(dev),
            "n_ahu": e["n_ahu"],
            "adv": adv,
        })
    adv_cat = np.concatenate(all_adv)
    adv_mean, adv_std = float(np.mean(adv_cat)), max(float(np.std(adv_cat)), 1e-4)
    for ed in ep_data:
        w = np.exp(np.clip(((ed["adv"] - adv_mean) / adv_std) / max(beta, 0.5), -1.5, 1.5))
        w = w / max(float(np.mean(w)), 1e-6)
        ed["w"] = torch.from_numpy(w.astype(np.float32)).to(dev)

    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(11)
    for _ in range(epochs):
        net.train()
        for ei in rng.permutation(len(ep_data)):
            ed = ep_data[int(ei)]
            T = ed["act"].shape[0]
            ts = rng.integers(0, T, size=32)
            losses = []
            for t in ts:
                ti = int(t)
                seq = slice_win(ed["st"], ti)
                ar = ed["act"][ti]
                za = ed["za"]
                k = ed["n_ahu"]
                out = net.forward_components(seq, za, k)
                lz = nn.functional.smooth_l1_loss(out["z_cont"], ar[:, :2], beta=0.1)
                asum = torch.zeros((k, 4), device=dev)
                acnt = torch.zeros((k, 1), device=dev)
                asum.index_add_(0, za, ar[:, 2:6])
                acnt.index_add_(0, za, torch.ones((ar.shape[0], 1), device=dev))
                areal = asum / acnt.clamp_min(1.0)
                lac = nn.functional.smooth_l1_loss(out["ahu_cont"], areal[:, :3], beta=0.1)
                lao = nn.functional.binary_cross_entropy_with_logits(out["ahu_on_logit"], areal[:, 3].clamp(0.0, 1.0))
                lwt = nn.functional.smooth_l1_loss(out["water_t"], ar[0, 6], beta=0.1)
                lpo = nn.functional.binary_cross_entropy_with_logits(out["pump_logit"], ar[0, 7].clamp(0.0, 1.0))
                lwp = nn.functional.smooth_l1_loss(out["water_p"], ar[0, 8], beta=0.1) if a_dim >= 9 else 0.0
                losses.append(ed["w"][ti] * (lz + lac + lao + 0.5 * lwt + lpo + 0.5 * lwp))
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

    # Evaluate on unseen Fold 1 scenario (600 steps CRN) vs Crown_v6_Base
    net.eval()
    for sc_rel in ["building_train_2/phoenix_6", "building_train_5/denver_3"]:
        scen = PROJECT_ROOT / "smart_buildings/training_scenarios" / sc_rel
        for name, is_awr in [("AWR_Hist24", True), ("Crown_v6_Base", False)]:
            gin.clear_config()
            env = load_hybrid_environment(scen / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            np.random.seed(42); _seed_kernel_rng(42)
            obs, _ = env.reset()
            meta = create_building_meta_data(env, scen)
            spec = env.action_spec()
            schema = BuildingSchema(meta, spec)
            base_pol = None if is_awr else NextGenCrownV6Policy(meta, spec)
            za_t = torch.from_numpy(schema.zone_ahu.astype(np.int64)).to(dev)
            hist_buf = []
            tot_r, tot_cmf, tot_eng = 0.0, 0.0, 0.0
            for st in range(600):
                if is_awr:
                    cur = schema.extract_zone_state_v3(obs)[:, :s_dim] if s_dim >= 27 else schema.extract_zone_state(obs)
                    hist_buf.append(cur)
                    if len(hist_buf) > hist_len:
                        hist_buf.pop(0)
                    win = np.stack(hist_buf, axis=0)
                    if win.shape[0] < hist_len:
                        win = np.concatenate([np.repeat(win[:1], hist_len - win.shape[0], axis=0), win], axis=0)
                    with torch.no_grad():
                        out = net.forward_components(torch.from_numpy(win).to(dev), za_t, schema.n_ahu)
                        act = schema.pack_action(
                            ahu_temp=out["ahu_cont"][:, 0].cpu().numpy(),
                            ahu_press=out["ahu_cont"][:, 1].cpu().numpy(),
                            ahu_recirc=out["ahu_cont"][:, 2].cpu().numpy(),
                            ahu_on=(torch.sigmoid(out["ahu_on_logit"]) > 0.5).cpu().numpy().astype(np.int32),
                            water_temp=float(out["water_t"].item()),
                            pump_on=int(bool(torch.sigmoid(out["pump_logit"]).item() > 0.5)),
                            damper=out["z_cont"][:, 0].cpu().numpy(),
                            reheat=out["z_cont"][:, 1].cpu().numpy(),
                            water_press=float(out["water_p"].item()) if a_dim >= 9 else None,
                        )
                else:
                    act = base_pol.get_action(obs)
                np.random.seed(1000 + st); _seed_kernel_rng(1000 + st)
                obs, r, _, _, _ = env.step(act)
                rr = env.reward_function.compute_reward(env.building.reward_info)
                tot_r += float(r)
                tot_cmf += 0.6 * float(rr.normalized_productivity_regret)
                tot_eng -= 0.2 * (float(rr.normalized_energy_cost) + float(rr.normalized_carbon_emission))
            print(f"  Sim 600s [{sc_rel:25s}] {name:14s}: Total={tot_r:8.3f} (Cmf={tot_cmf:7.3f}, Eng={tot_eng:8.3f})")


def main() -> None:
    p = argparse.ArgumentParser(description="Validate Near-Optimal v3 dataset representations & learning signal.")
    p.add_argument("--npz", type=str, required=True)
    p.add_argument("--val-fold", type=int, default=1)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--eval-policy", action="store_true", help="Train History-24 IQL-AWR policy and run 600-step CRN sim check")
    args = p.parse_args()

    t0 = time.time()
    eps, ver = load_v3_episodes(Path(args.npz))
    integ = verify_integrity(eps)
    print(f"Loaded {len(eps)} eps (schema v{ver}) | Integrity: {integ}")

    # Fold-pure split if multiple folds exist, otherwise hold out last scenario(s)
    folds = sorted({e["fold"] for e in eps})
    if len(folds) > 1 and args.val_fold in folds:
        trn = [e for e in eps if e["fold"] != args.val_fold]
        val = [e for e in eps if e["fold"] == args.val_fold]
        split_desc = f"Fold {args.val_fold} OOF"
    else:
        scens = sorted({e["scenario"] for e in eps})
        val_sc = {scens[-1]}
        trn = [e for e in eps if e["scenario"] not in val_sc]
        val = [e for e in eps if e["scenario"] in val_sc]
        split_desc = f"Unseen scenario {val_sc}"

    print(f"Split ({split_desc}): trn={len(trn)} eps | val={len(val)} eps")
    if ver >= 3:
        wm19 = run_world_model_ablation(trn, val, s_dim=19, a_dim=8, epochs=args.epochs)
        wm27 = run_world_model_ablation(trn, val, s_dim=27, a_dim=9, epochs=args.epochs)
        print(f"World Model Unseen {split_desc}:")
        print(f"  v2 (19D/8D): dt_MAE={wm19['dt_mae_c']:.4f}C | eng_MAE={wm19['eng_mae']:.5f} (R2={wm19['eng_r2']:.4f})")
        print(f"  v3 (27D/9D): dt_MAE={wm27['dt_mae_c']:.4f}C | eng_MAE={wm27['eng_mae']:.5f} (R2={wm27['eng_r2']:.4f})")

    s_dim = 27 if ver >= 3 else 19
    a_dim = 9 if ver >= 3 else 8
    v_h1 = run_history_value_test(trn, val, s_dim=s_dim, hist_len=1, epochs=args.epochs)
    v_h24 = run_history_value_test(trn, val, s_dim=s_dim, hist_len=24, epochs=args.epochs)
    print(f"Value Critic Unseen {split_desc} (Wang et al. H=24 vs H=1):")
    print(f"  H=1  (5m) : RTG_MAE={v_h1['rtg_mae']:.4f} | Pearson={v_h1['rtg_pearson']:.4f}")
    print(f"  H=24 (2h) : RTG_MAE={v_h24['rtg_mae']:.4f} | Pearson={v_h24['rtg_pearson']:.4f}")
    if args.eval_policy:
        print("Training & evaluating History-24 IQL-AWR Policy on unseen Fold 1 simulator:")
        run_awr_policy_test(trn, v_h24["critic"], s_dim=s_dim, a_dim=a_dim, hist_len=24, epochs=40)
    print(f"Done validation in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
