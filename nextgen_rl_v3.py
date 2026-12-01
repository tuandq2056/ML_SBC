"""Domain-Aligned Dual Offline RL (IQL-AWR + Twin-Q Reranker) on Data v3 for NextGen Physics Base.

Bridges `Data v3` (`warp_replay_v3_*.npz` + optional `thermal_residuals_v3_*.parquet`) onto
`NextGenSymmetricPhysicsPolicy` (Arm 5, confirmed Public LB 0.00984) and `NextGenArm6FullPolicy`
(Arm 6) with THREE strict safety & domain-alignment guarantees:

1. Zero Base-Physics Destruction:
   - Subclasses NextGen Base directly (preserving 2R2C ARX observer, 2-pass ForecastHeatGuard,
     91-point SAT/Economizer grid, inverse-VAV coil sizing, 1.001x float32-safe pump, and
     310.0 K zero-burner free-coasting when reheat == 0).
   - Exact Zero-Init Identity: when `alpha_param == 0` and `lambda_q == 0` (or at network init),
     actions match pure NextGen Base to `0.000000` float32 precision.

2. Coordinate-Frame Aligned Parameter-Space IQL-AWR (`ParamIQLValueNet` + `NextGenParamIQLActor`):
   - Extracts a 35D geometry-invariant, strictly causal state `s_35` (aggregating masked zone
     means/maxes + spatial neighbor delta & multi-scale dT momentum per shard BEFORE cross-shard
     concatenation, immune to variable `max_zones` across shards and excluding post-step `viol_flag`).
   - Fits a state-conditional Expectile Value & Scale network `V_psi(s_35)` (`tau = 0.72`) on
     Comfort-Guarded Counterfactual Advantage `DR_safe = (r_n - r_anc) + 2.5 * min(r_comfort_n, 0)`,
     preventing cold-climate variance from drowning mild/tropical gradients.
   - Aligns physical targets to NextGen Base's coordinate origin (`precondition_hours=1.0`,
     `comfort_margin=0.08`, and active-heating coil headroom, never overriding `310K` idle coasting).

3. Comfort-Shielded Multi-Step AHU Twin-IQL Reranker (`NextGenAHUTwinIQL`):
   - Exploits the ~50% of `Data v3` rows (`ortho_sat`, `ortho_press`, `ortho_recirc`, `anchor`)
     unused by parameter-only AWR via n-step Bellman Implicit Q-Learning (`Q1, Q2, V`).
   - Evaluates all 91 analytical AHU candidates in a single vectorized `[91, 3]` batch (< 0.2 ms CPU)
     and reranks STRICTLY among candidates whose 1-step comfort penalty is `<=` the base choice.
"""
from __future__ import annotations

import base64
import copy
import io
import math
import re
import zlib
from collections import deque
from typing import Any

import numpy as np
from scipy.ndimage import label as nd_label

from nextgen_physics_base import (
     NEXTGEN_POLICY_REGISTRY,
    NextGenArm6FullPolicy,
    NextGenSymmetricPhysicsPolicy,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None

STATE_35D_DIM = 35  # z_mean(9) + z_max(9) + z_ex4_mean(4) + g_cur(10) + g_ex3(3)
PARAM_RL_DIM = 3    # [u_precond, u_margin_cushion, u_active_water_headroom] in [-1, 1]^3
AHU_DELTA_DIM = 3   # [d_sat_norm, d_press_norm, d_recirc_norm] in [-2, 2]^3


def extract_wall_neighbors_fast(zone_map, zone_ids) -> list[list[int]]:
    """Extract wall-sharing neighbor zone index lists from 2D `zone_map` (~10 ms, cached once)."""
    n_zones = len(zone_ids)
    adj: list[list[int]] = [[] for _ in range(n_zones)]
    if zone_map is None:
        return adj
    grid = np.asarray(zone_map)
    if grid.ndim != 2 or grid.size > 5_000_000:
        return adj
    comp, n_comp = nd_label(grid == 0)
    if n_comp != n_zones:
        return adj
    comp_to_zone = {}
    for j, name in enumerate(zone_ids):
        m = re.search(r"(\d+)$", str(name))
        c_idx = int(m.group(1)) if m else (j + 1)
        if 1 <= c_idx <= n_comp:
            comp_to_zone[c_idx] = j
    if len(comp_to_zone) != n_zones:
        return adj
    raw_adj = [set() for _ in range(n_zones)]
    for step in (1, 2, 3):
        c1, c2 = comp[:, :-step], comp[:, step:]
        mask = (c1 > 0) & (c2 > 0) & (c1 != c2)
        if np.any(mask):
            for a, b in np.unique(np.column_stack([c1[mask], c2[mask]]), axis=0):
                za, zb = comp_to_zone[int(a)], comp_to_zone[int(b)]
                raw_adj[za].add(zb)
                raw_adj[zb].add(za)
        c1, c2 = comp[:-step, :], comp[step:, :]
        mask = (c1 > 0) & (c2 > 0) & (c1 != c2)
        if np.any(mask):
            for a, b in np.unique(np.column_stack([c1[mask], c2[mask]]), axis=0):
                za, zb = comp_to_zone[int(a)], comp_to_zone[int(b)]
                raw_adj[za].add(zb)
                raw_adj[zb].add(za)
    return [sorted(s) for s in raw_adj]


# ==============================================================================
# 1. Data v3 Shard Extraction Helpers (Variable-Zone Safe, Zero Post-Step Leak)
# ==============================================================================
def _masked_zone_summary(z_arr: np.ndarray, m_arr: np.ndarray, z_ex_arr: np.ndarray | None) -> np.ndarray:
    z = np.asarray(z_arr, dtype=np.float32)
    m = np.asarray(m_arr, dtype=np.float32)
    denom = np.maximum(m.sum(axis=1), 1.0)  # [N, 1]
    z_mean = (z * m).sum(axis=1) / denom    # [N, 9]
    z_masked = np.where(m > 0.5, z, -1e9)
    z_max = np.where(denom > 0.0, z_masked.max(axis=1), 0.0).astype(np.float32)  # [N, 9]

    if z_ex_arr is not None:
        # Columns 1..4 of z_extra_cur: [neighbor_temp_diff, dT_15m, dT_30m, temp_spread_ahu]
        # Strictly skips col 0 (zone_ua_norm) for cross-building geometry invariance!
        zex = np.asarray(z_ex_arr, dtype=np.float32)[:, :, 1:5]
        zex_feat = np.concatenate([np.abs(zex[:, :, :1]), zex[:, :, 1:]], axis=-1)
        zex_mean = (zex_feat * m).sum(axis=1) / denom  # [N, 4]
    else:
        zex_mean = np.zeros((len(z), 4), dtype=np.float32)
    return np.concatenate([z_mean, z_max, zex_mean], axis=1).astype(np.float32)


def extract_v3_shard_35d(npz_dict: Any) -> dict[str, np.ndarray]:
    """Extract clean, fixed-width [N, 35] causal states & NextGen-aligned RL targets from one Data v3 shard."""
    zm22_cur = _masked_zone_summary(
        npz_dict["z_cur"],
        npz_dict["m_cur"],
        npz_dict["z_extra_cur"] if "z_extra_cur" in npz_dict else None,
    )
    g_cur = np.asarray(npz_dict["g_cur"], dtype=np.float32)
    if "g_extra_cur" in npz_dict:
        g_ex3 = np.asarray(npz_dict["g_extra_cur"], dtype=np.float32)[:, :3]  # drops post-step viol_flag!
    else:
        g_ex3 = np.zeros((len(g_cur), 3), dtype=np.float32)

    s_cur = np.nan_to_num(
        np.concatenate([zm22_cur, g_cur, g_ex3], axis=1).astype(np.float32),
        nan=0.0, posinf=5.0, neginf=-5.0,
    )

    if "z_nxt" in npz_dict and "g_nxt" in npz_dict:
        zm22_nxt = _masked_zone_summary(npz_dict["z_nxt"], npz_dict["m_nxt"], None)
        # Approximate zex_mean at t+n_step cleanly with zeros when z_extra_nxt is not stored
        s_nxt = np.nan_to_num(
            np.concatenate([zm22_nxt, np.asarray(npz_dict["g_nxt"], dtype=np.float32), g_ex3], axis=1).astype(np.float32),
            nan=0.0, posinf=5.0, neginf=-5.0,
        )
    else:
        s_nxt = s_cur.copy()

    xb = np.asarray(npz_dict["xb_cur"], dtype=np.float32)
    xe = np.asarray(npz_dict["xe_cur"], dtype=np.float32)
    sched = (
        np.asarray(npz_dict["sched_cur"], dtype=np.float32)
        if "sched_cur" in npz_dict
        else np.tile(np.array([[1.0, 2.0, 0.12]], dtype=np.float32), (len(s_cur), 1))
    )

    tags = (
        np.asarray(npz_dict["policy_tag"]).astype(str)
        if "policy_tag" in npz_dict
        else np.full(len(s_cur), "anchor_empty_day")
    )
    is_anc = (
        np.asarray(npz_dict["is_anchor"], dtype=np.int32).reshape(-1) > 0
        if "is_anchor" in npz_dict
        else (tags == "anchor_empty_day")
    )
    is_act = (
        np.asarray(npz_dict["is_active"], dtype=np.int32).reshape(-1) > 0
        if "is_active" in npz_dict
        else np.ones(len(s_cur), dtype=bool)
    )

    # Coordinate-Frame Aligned 3D Parameter Targets around NextGen Base operating point:
    # u[0]: Preconditioning hours around 1.0h -> [-0.20, +1.00]
    u_precond = np.clip((sched[:, 0] - 1.0) / 1.25, -0.25, 1.0)
    # u[1]: Comfort cushion around NextGen Base's 0.08K -> [-0.25, +1.00]
    u_margin = np.clip((sched[:, 2] - 0.08) / 0.08, -0.25, 1.0)
    # u[2]: Active/precharge water target around 335K (ONLY on genuine cold/heating demand rows!)
    eff_water_k = 330.0 + 20.0 * xe[:, 3]
    u_water = np.clip((eff_water_k - 335.0) / 15.0, -1.0, 1.0)
    u_param = np.nan_to_num(np.column_stack([u_precond, u_margin, u_water]).astype(np.float32), nan=0.0)

    # Per-axis mask preventing unexcited blocks or off-domain idle-water release from corrupting NextGen Base
    param_mask = np.zeros((len(s_cur), PARAM_RL_DIM), dtype=np.float32)
    soon_or_morn = (g_cur[:, 5] > 0.5) | ((g_cur[:, 6] > 0.0) & (g_cur[:, 6] <= 3.0 / 24.0))
    sched_precond_rows = ((tags == "ortho_sched") & (np.abs(sched[:, 0] - 1.0) > 1e-4)) | (is_anc & soon_or_morn)
    margin_rows = (tags == "ortho_margin") | (np.abs(sched[:, 2] - 0.12) > 1e-4)
    # Active heating / cold precharge domain for water headroom (OAT < 13C and base water active or morning soon)
    oat_c_approx = g_cur[:, 2] * 15.0 + 16.85
    cold_heat_domain = (oat_c_approx < 13.0) & ((xb[:, 3] > 0.3) | soon_or_morn) & (z_mean_min_proxy := (zm22_cur[:, 0] < 0.8))
    water_rows = ((tags == "ortho_water") | (np.abs(xe[:, 3] - xb[:, 3]) > 1e-4)) & cold_heat_domain

    param_mask[sched_precond_rows, 0] = 1.0
    param_mask[margin_rows, 1] = 1.0
    param_mask[water_rows, 2] = 1.0
    # Anchor regularization on NextGen origin (0, 0, 0) where u_anchor_aligned == 0
    u_param[is_anc] = 0.0
    param_mask[is_anc, 0] = np.maximum(param_mask[is_anc, 0], 0.20)
    param_mask[is_anc, 1] = np.maximum(param_mask[is_anc, 1], 0.20)
    param_mask[is_anc & cold_heat_domain, 2] = np.maximum(param_mask[is_anc & cold_heat_domain, 2], 0.20)

    # AHU 3D Delta Action [d_sat, d_press, d_recirc] for Twin-IQL Critic
    da_ahu = np.clip(xe[:, :3] - xb[:, :3], -2.0, 2.0).astype(np.float32)
    ahu_rows = is_act & np.isin(tags, ["anchor_empty_day", "ortho_sat", "ortho_press", "ortho_recirc"])

    r_n = np.asarray(npz_dict["r_n"], dtype=np.float32).reshape(-1)
    r_anc = np.asarray(npz_dict["r_anc"], dtype=np.float32).reshape(-1)
    r_cmf = (
        np.asarray(npz_dict["r_comfort_n"], dtype=np.float32).reshape(-1)
        if "r_comfort_n" in npz_dict
        else np.zeros(len(s_cur), dtype=np.float32)
    )
    bldg = np.asarray(npz_dict["bldg"]).astype(str).reshape(-1)

    return {
        "s_cur": s_cur,
        "s_nxt": s_nxt,
        "u_param": u_param,
        "param_mask": param_mask,
        "da_ahu": da_ahu,
        "ahu_mask": ahu_rows.astype(np.float32),
        "dr": (r_n - r_anc).astype(np.float32),
        "r_cmf": r_cmf.astype(np.float32),
        "bldg": bldg,
    }


# ==============================================================================
# 2. Neural RL Modules (Zero-Init Identity + Expectile IQL)
# ==============================================================================
if nn is not None:

    class ParamIQLValueNet(nn.Module):
        """State-conditional Expectile Value V(s) & Advantage Scale network for IQL-AWR."""

        def __init__(self, in_dim: int = STATE_35D_DIM, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
            )
            self.v_head = nn.Linear(hidden, 1)
            self.q_mean_head = nn.Linear(hidden, 1)

        def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.net(s)
            return self.v_head(h).squeeze(-1), self.q_mean_head(h).squeeze(-1)

    class NextGenParamIQLActor(nn.Module):
        """Zero-Init Identity Parameter-Space IQL-AWR Actor (35D -> 3D in [-1, 1]^3)."""

        def __init__(self, in_dim: int = STATE_35D_DIM, hidden: int = 128, out_dim: int = PARAM_RL_DIM):
            super().__init__()
            self.in_dim = int(in_dim)
            self.out_dim = int(out_dim)
            self.in_norm = nn.LayerNorm(self.in_dim)
            self.fc1 = nn.Linear(self.in_dim, hidden)
            self.ln1 = nn.LayerNorm(hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.ln2 = nn.LayerNorm(hidden)
            self.delta_head = nn.Linear(hidden, self.out_dim)
            self.gate_head = nn.Linear(hidden, self.out_dim)

            nn.init.zeros_(self.delta_head.weight)
            nn.init.zeros_(self.delta_head.bias)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.constant_(self.gate_head.bias, 0.5)

        def forward(self, s: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.ln1(self.fc1(self.in_norm(s))))
            h = h + F.gelu(self.ln2(self.fc2(h)))
            return torch.sigmoid(self.gate_head(h)) * torch.tanh(self.delta_head(h))

    class NextGenAHUTwinIQL(nn.Module):
        """Compact Twin Action-Advantage Critic Q_{1,2}(s_35, da_ahu) + Expectile V(s_35).

        Designed so `Adv(s, 0) == 0.0` by construction (residual advantage parameterization
        `Q(s, da) = V_base(s) + da_advantage(s, da) - da_advantage(s, 0)`), guaranteeing exact
        zero shift on the base AHU candidate when `da == 0`!
        """

        def __init__(self, state_dim: int = STATE_35D_DIM, act_dim: int = AHU_DELTA_DIM, hidden: int = 128):
            super().__init__()
            self.state_dim = int(state_dim)
            self.act_dim = int(act_dim)
            self.s_enc = nn.Sequential(
                nn.LayerNorm(self.state_dim),
                nn.Linear(self.state_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
            )
            self.v_head = nn.Linear(hidden, 1)
            self.q1_net = nn.Sequential(
                nn.Linear(hidden + self.act_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            self.q2_net = nn.Sequential(
                nn.Linear(hidden + self.act_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.q1_net[-1].weight)
            nn.init.zeros_(self.q1_net[-1].bias)
            nn.init.zeros_(self.q2_net[-1].weight)
            nn.init.zeros_(self.q2_net[-1].bias)

        def encode_state(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            hs = self.s_enc(s)
            return hs, self.v_head(hs).squeeze(-1)

        def q_both(self, s: torch.Tensor, da: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hs, v = self.encode_state(s)
            z0 = torch.zeros((hs.shape[0], self.act_dim), dtype=hs.dtype, device=hs.device)
            inp = torch.cat([hs, da], dim=-1)
            inp0 = torch.cat([hs, z0], dim=-1)
            adv1 = (self.q1_net(inp) - self.q1_net(inp0)).squeeze(-1)
            adv2 = (self.q2_net(inp) - self.q2_net(inp0)).squeeze(-1)
            return v + adv1, v + adv2, v

        def encode_step_cache(self, s_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Pre-encode `[1, H]` state embedding and zero-delta baselines ONCE per environment step."""
            hs = self.s_enc(s_1d.unsqueeze(0))  # [1, H]
            z0 = torch.zeros((1, self.act_dim), dtype=hs.dtype, device=hs.device)
            inp0 = torch.cat([hs, z0], dim=-1)
            return hs, self.q1_net(inp0), self.q2_net(inp0)

        def score_candidates_cached(
            self,
            cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            da_grid: torch.Tensor,
        ) -> torch.Tensor:
            """Score K candidate AHU deltas `[K, 3]` reusing pre-encoded step cache -> `[K]`."""
            hs, q1_0, q2_0 = cache
            hs_rep = hs.expand(da_grid.shape[0], -1)
            inp = torch.cat([hs_rep, da_grid], dim=-1)
            adv1 = (self.q1_net(inp) - q1_0).squeeze(-1)
            adv2 = (self.q2_net(inp) - q2_0).squeeze(-1)
            return torch.minimum(adv1, adv2)

        def score_candidates(self, s_1d: torch.Tensor, da_grid: torch.Tensor) -> torch.Tensor:
            """Score K candidate AHU deltas `[K, 3]` for a single state `[35]` in one batch -> `[K]`."""
            return self.score_candidates_cached(self.encode_step_cache(s_1d), da_grid)

else:  # pragma: no cover
    ParamIQLValueNet = None
    NextGenParamIQLActor = None
    NextGenAHUTwinIQL = None


# ==============================================================================
# 3. Training Routines on Data v3 (3-Fold Out-Of-Fold Safe)
# ==============================================================================
def expectile_loss(diff: torch.Tensor, tau: float = 0.72) -> torch.Tensor:
    weight = torch.where(diff > 0, float(tau), 1.0 - float(tau))
    return (weight * diff.pow(2)).mean()


def train_param_iql_awr_fold(
    data: dict[str, np.ndarray],
    val_bldgs: list[str],
    device: Any,
    steps: int = 2400,
    batch_size: int = 512,
    tau: float = 0.72,
    beta: float = 2.2,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train 1 fold of Domain-Aligned Parameter-Space IQL-AWR on Data v3."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    s_all = data["s_cur"]
    u_all = data["u_param"]
    m_all = data["param_mask"]
    dr_safe = data["dr"] + 2.5 * np.minimum(data["r_cmf"], 0.0)
    r_cmf = data["r_cmf"]
    bldg = data["bldg"]

    active = m_all.sum(axis=1) > 1e-5
    val_set = set(val_bldgs)
    is_val = np.isin(bldg, list(val_set))
    tr_idx = np.flatnonzero((~is_val) & active)
    va_idx = np.flatnonzero(is_val & active)

    # Step 1: Fit State-Conditional Expectile Value V_psi(s) (`tau = 0.72`)
    vnet = ParamIQLValueNet(STATE_35D_DIM, hidden=128).to(device)
    opt_v = torch.optim.AdamW(vnet.parameters(), lr=5e-4, weight_decay=2e-4)
    v_steps = max(800, steps // 2)
    vnet.train()
    for _ in range(v_steps):
        bi = tr_idx[rng.integers(0, len(tr_idx), size=batch_size)]
        sb = torch.from_numpy(s_all[bi]).to(device)
        rb = torch.from_numpy(dr_safe[bi]).to(device)
        v_pred, m_pred = vnet(sb)
        loss_v = expectile_loss(rb - v_pred, tau=tau) + 0.5 * F.smooth_l1_loss(m_pred, rb, beta=0.1)
        opt_v.zero_grad(set_to_none=True)
        loss_v.backward()
        nn.utils.clip_grad_norm_(vnet.parameters(), 1.0)
        opt_v.step()

    vnet.eval()
    v_all = np.zeros(len(s_all), dtype=np.float32)
    m_baseline = np.zeros(len(s_all), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(s_all), 8192):
            sb = torch.from_numpy(s_all[st : st + 8192]).to(device)
            vp, mp = vnet(sb)
            v_all[st : st + 8192] = vp.cpu().numpy()
            m_baseline[st : st + 8192] = mp.cpu().numpy()

    # Local state-normalized IQL advantage: R_safe - m_baseline(s), scaled by local spread (v_tau - m_baseline)
    local_scale = np.clip((v_all - m_baseline) / 0.60, 0.015, 1.50)
    adv_norm = (dr_safe - m_baseline) / local_scale
    w_all = np.exp(np.clip(beta * adv_norm, -4.0, 3.0)).astype(np.float32)
    # Strict comfort shield: transitions that degraded comfort AND lost vs Anchor get near-zero weight
    bad_cmf = (r_cmf < -1e-4) & (dr_safe < 0.0)
    w_all[bad_cmf] = 0.03

    w_tr = w_all[tr_idx] / max(float(np.mean(w_all[tr_idx])), 1e-6)
    w_va = w_all[va_idx] / max(float(np.mean(w_all[va_idx])), 1e-6)

    # Step 2: Train Zero-Init Parameter Actor withCAPS smoothness + L2 trust-region
    actor = NextGenParamIQLActor(STATE_35D_DIM, hidden=128, out_dim=PARAM_RL_DIM).to(device)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=3.5e-4, weight_decay=3e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=steps, eta_min=2e-5)

    def _val_eval() -> tuple[float, np.ndarray]:
        actor.eval()
        with torch.no_grad():
            sb = torch.from_numpy(s_all[va_idx]).to(device)
            ub = torch.from_numpy(u_all[va_idx]).to(device)
            mb = torch.from_numpy(m_all[va_idx]).to(device)
            wb = torch.from_numpy(w_va).to(device)[:, None]
            pred = actor(sb)
            loss_val = (wb * mb * (pred - ub).pow(2)).sum() / mb.sum().clamp(min=1.0) + 4e-3 * pred.pow(2).mean()
            abs_u = pred.abs().mean(dim=0).cpu().numpy()
        return float(loss_val.item()), abs_u

    init_loss, _ = _val_eval()
    best_loss = init_loss
    best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    best_abs = np.zeros(PARAM_RL_DIM, dtype=np.float32)

    actor.train()
    for it in range(1, steps + 1):
        sel = rng.integers(0, len(tr_idx), size=batch_size)
        bi = tr_idx[sel]
        sb = torch.from_numpy(s_all[bi]).to(device)
        ub = torch.from_numpy(u_all[bi]).to(device)
        mb = torch.from_numpy(m_all[bi]).to(device)
        wb = torch.from_numpy(w_tr[sel]).to(device)[:, None]

        pred = actor(sb)
        pred_noisy = actor(sb + 0.03 * torch.randn_like(sb))
        loss_awr = (wb * mb * (pred - ub).pow(2)).sum() / mb.sum().clamp(min=1.0)
        loss_caps = 0.03 * (pred - pred_noisy).pow(2).mean()
        loss_reg = 4e-3 * pred.pow(2).mean()
        loss = loss_awr + loss_caps + loss_reg

        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt_a.step()
        sched_a.step()

        if it % 200 == 0 or it == steps:
            vl, va_abs = _val_eval()
            if vl <= best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
                best_abs = va_abs
            actor.train()

    stats = {
        "val_buildings": list(val_bldgs),
        "init_val_loss": round(init_loss, 6),
        "best_val_loss": round(best_loss, 6),
        "mean_abs_u": [round(float(x), 4) for x in best_abs],
    }
    return best_sd, stats


def train_ahu_twin_iql_fold(
    data: dict[str, np.ndarray],
    val_bldgs: list[str],
    device: Any,
    steps: int = 2400,
    batch_size: int = 512,
    tau: float = 0.70,
    gamma_n: float = 0.0,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train 1 fold of Counterfactual Twin Action-Advantage IQL Critic `Adv_{1,2}(s_35, da_ahu)` on Data v3.

    Because `Data v3` already provides exact paired counterfactual n-step returns `DR = r_n - r_anc`
    starting from the identical `(scenario, step_idx)` state (`DR == 0` when `da_ahu == 0`), fitting
    residual advantage `(q_net(s, da) - q_net(s, 0))` directly to `DR_safe / rew_scale` gives a
    100% stationary, weather-denoised validation target with exact zero-shift at `da == 0`.
    """
    _ = gamma_n  # Preserved in signature for backward compatibility
    torch.manual_seed(seed + 500)
    rng = np.random.default_rng(seed + 500)

    s_cur = data["s_cur"]
    da = data["da_ahu"]
    ahu_m = data["ahu_mask"] > 0.5
    dr_safe = data["dr"] + 2.5 * np.minimum(data["r_cmf"], 0.0)
    bldg = data["bldg"]

    val_set = set(val_bldgs)
    is_val = np.isin(bldg, list(val_set))
    tr_idx = np.flatnonzero((~is_val) & ahu_m)
    va_idx = np.flatnonzero(is_val & ahu_m)

    excited_tr = np.linalg.norm(da[tr_idx], axis=1) > 1e-3
    rew_scale = float(
        np.clip(
            np.std(dr_safe[tr_idx][excited_tr]) if np.any(excited_tr) else np.std(dr_safe[tr_idx]),
            0.01,
            2.0,
        )
    )
    r_scaled = np.clip(dr_safe / rew_scale, -6.0, 6.0).astype(np.float32)

    p_tr = np.where(excited_tr, 3.0, 0.5)
    p_tr = p_tr / p_tr.sum()

    model = NextGenAHUTwinIQL(STATE_35D_DIM, AHU_DELTA_DIM, hidden=128).to(device)
    # Break symmetry between Twin Q1 and Q2 hidden layers while keeping final layer exact zero-init!
    with torch.no_grad():
        for name, param in model.q2_net.named_parameters():
            if not name.startswith("2."):
                param.add_(0.02 * torch.randn_like(param))

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    va_exc = va_idx[np.linalg.norm(da[va_idx], axis=1) > 1e-3]
    eval_idx = va_exc if len(va_exc) >= 32 else va_idx

    def _val_adv_loss() -> tuple[float, float]:
        model.eval()
        with torch.no_grad():
            sb = torch.from_numpy(s_cur[eval_idx]).to(device)
            dab = torch.from_numpy(da[eval_idx]).to(device)
            yb = torch.from_numpy(r_scaled[eval_idx]).to(device)
            q1, q2, v = model.q_both(sb, dab)
            a1, a2 = q1 - v, q2 - v
            loss_e = 0.5 * (F.smooth_l1_loss(a1, yb, beta=0.4) + F.smooth_l1_loss(a2, yb, beta=0.4))
            adv_std = float(torch.minimum(a1, a2).std().item())
        return float(loss_e.item()), adv_std

    init_mse, _ = _val_adv_loss()
    best_mse = init_mse
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_adv_std = 0.0

    model.train()
    for it in range(1, steps + 1):
        bi = rng.choice(tr_idx, size=batch_size, p=p_tr)
        sb = torch.from_numpy(s_cur[bi]).to(device)
        dab = torch.from_numpy(da[bi]).to(device)
        yb = torch.from_numpy(r_scaled[bi]).to(device)

        q1, q2, v_cur = model.q_both(sb, dab)
        a1, a2 = q1 - v_cur, q2 - v_cur
        loss_q = F.smooth_l1_loss(a1, yb, beta=0.4) + F.smooth_l1_loss(a2, yb, beta=0.4)
        loss_v = expectile_loss(torch.minimum(a1, a2).detach() - v_cur, tau=tau)

        da_noisy = (dab + 0.05 * torch.randn_like(dab)).clamp(-2.0, 2.0)
        q1_n, q2_n, v_n = model.q_both(sb, da_noisy)
        loss_smooth = 0.02 * (((q1 - v_cur) - (q1_n - v_n)).pow(2).mean() + ((q2 - v_cur) - (q2_n - v_n)).pow(2).mean())

        loss = loss_q + 0.5 * loss_v + loss_smooth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if it % 200 == 0 or it == steps:
            vmse, vstd = _val_adv_loss()
            if vmse <= best_mse:
                best_mse = vmse
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_adv_std = vstd
            model.train()

    stats = {
        "val_buildings": list(val_bldgs),
        "init_val_td": round(init_mse, 6),
        "best_val_td": round(best_mse, 6),
        "val_adv_std": round(best_adv_std, 5),
        "rew_scale": round(rew_scale, 5),
    }
    return best_sd, stats


# ==============================================================================
# 4. Compact Base64 Bundle Helpers (Allows Optional Zero-Dataset Submission!)
# ==============================================================================
def pack_rl_bundle_to_b64(bundle: dict[str, Any]) -> str:
    """Compress state_dicts in float16 into a compact ASCII base64 string (~150-300 KB)."""
    compact = copy.deepcopy(bundle)
    for list_key in ("param_state_dicts", "ahu_q_state_dicts"):
        if list_key in compact and compact[list_key]:
            compact[list_key] = [
                {k: v.detach().cpu().to(torch.float16) for k, v in sd.items()}
                for sd in compact[list_key]
            ]
    buf = io.BytesIO()
    torch.save(compact, buf)
    raw = zlib.compress(buf.getvalue(), level=9)
    return base64.b85encode(raw).decode("ascii")


def unpack_rl_bundle_from_b64(b64_str: str) -> dict[str, Any]:
    raw = zlib.decompress(base64.b85decode(b64_str.encode("ascii")))
    bundle = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    for list_key in ("param_state_dicts", "ahu_q_state_dicts"):
        if list_key in bundle and bundle[list_key]:
            bundle[list_key] = [
                {k: v.to(torch.float32) for k, v in sd.items()}
                for sd in bundle[list_key]
            ]
    return bundle


# ==============================================================================
# 5. Closed-Loop Policy Wrapper Preserving 100% of NextGen Base Physics
# ==============================================================================
class NextGenRLMixin:
    """Non-invasive Dual-RL Mixin for NextGenSymmetricPhysicsPolicy (Arm 5) / NextGenArm6FullPolicy (Arm 6).

    - When `alpha_param == 0.0` and `lambda_q == 0.0` (or networks are at Zero-Init), produces
      bit-for-bit `0.000000` identical actions to the underlying NextGen Base class.
    - Never touches `310.0 K` zero-burner free-coasting when `reheat == 0`.
    - Reranks AHU candidates strictly within the 1-step zero-extra-violation comfort shield.
    """

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        parameters=None,
        param_actors=None,
        ahu_critics=None,
        alpha_param: float = 1.0,
        lambda_q: float = 180.0,
        rl_device=None,
    ):
        self._rl_dev = rl_device or (torch.device("cpu") if torch is not None else None)
        if param_actors is None:
            self._param_actors = []
        elif isinstance(param_actors, (list, tuple)):
            self._param_actors = [a for a in param_actors if a is not None]
        else:
            self._param_actors = [param_actors]

        if ahu_critics is None:
            self._ahu_critics = []
        elif isinstance(ahu_critics, (list, tuple)):
            self._ahu_critics = [q for q in ahu_critics if q is not None]
        else:
            self._ahu_critics = [ahu_critics]

        self._alpha_param = float(alpha_param)
        self._lambda_q = float(lambda_q)
        super().__init__(building_meta_data, action_spec, parameters)
        self._base_precond_default = float(self.parameters.get("precondition_hours", 1.0))
        self._base_margin_default = float(self.parameters.get("comfort_margin", 0.08))
        self._wall_nbrs = extract_wall_neighbors_fast(building_meta_data.get("zone_map"), self.zone_ids)

    def reset(self):
        super().reset()
        self._rl_temp_hist = deque(maxlen=7)
        self._rl_oat_hist = deque(maxlen=7)
        self._rl_oat_ema = None
        self._rl_u_ema = np.zeros(PARAM_RL_DIM, dtype=np.float32)
        self._rl_water_headroom_shift_k = 0.0
        self._cur_q_step_caches = None
        self._rl_eval_step = -1

    def _compute_live_s35(self, obs_arr: np.ndarray, temperature: np.ndarray, outside_ahu: np.ndarray) -> np.ndarray:
        outside = outside_ahu[self.zone_ahu]
        mean_oat_k = float(np.mean(outside_ahu)) if outside_ahu.size else 288.15
        oat_c = mean_oat_k - 273.15

        if self._rl_oat_ema is None:
            self._rl_oat_ema = mean_oat_k
        else:
            self._rl_oat_ema = 0.98 * self._rl_oat_ema + 0.02 * mean_oat_k

        self._rl_temp_hist.append(temperature.copy())
        self._rl_oat_hist.append(oat_c)

        t_15 = self._rl_temp_hist[-4] if len(self._rl_temp_hist) >= 4 else self._rl_temp_hist[0]
        t_30 = self._rl_temp_hist[0]
        oat_30 = self._rl_oat_hist[0]

        now = bool(obs_arr[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (
            self.start_hour <= self._hour(obs_arr) < self.end_hour
        )
        soon = bool(obs_arr[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now
        default_band = self.comfort_band if now else self.eco_band
        low_ref = np.full(self.n_zones, default_band[0] + (0.08 if (now or soon) else 0.0), dtype=float)
        high_ref = np.full(self.n_zones, default_band[1] - (0.08 if (now or soon) else 0.0), dtype=float)

        slow_ref = self.slow_temperature if self.slow_temperature is not None else temperature
        ref_obs = getattr(self, "reference_observer", self)
        if getattr(ref_obs, "slow_temperature", None) is None:
            ref_obs.slow_temperature = slow_ref.copy()
        free = ref_obs._free_drift(temperature, outside, now)
        ref_err = getattr(self, "reference_prefit_error", self.model_error)
        ref_res = getattr(ref_obs, "residual", self.residual)
        ref_gain = getattr(ref_obs, "theta", self.theta)[:, 5]

        z_feats = np.column_stack([
            np.clip((temperature - low_ref) / 2.0, -5.0, 5.0),
            np.clip((high_ref - temperature) / 2.0, -5.0, 5.0),
            np.clip(free / 2.0, -3.0, 3.0),
            np.clip((outside - temperature) / 20.0, -5.0, 5.0),
            np.clip((slow_ref - temperature) / 5.0, -5.0, 5.0),
            np.clip(ref_err, 0.0, 2.0),
            np.clip(ref_res / 2.0, -2.0, 2.0),
            np.log(np.clip(ref_gain, 1e-3, 10.0)),
            np.log1p(np.clip(self.zone_area, 0.0, 1e5)) / 5.0,
        ]).astype(np.float32)
        z_feats = np.nan_to_num(z_feats, nan=0.0, posinf=5.0, neginf=-5.0)
        z_mean = z_feats.mean(axis=0)
        z_max = z_feats.max(axis=0)

        nbr_abs = np.zeros(self.n_zones, dtype=np.float32)
        for j, nl in enumerate(self._wall_nbrs):
            if nl:
                nbr_abs[j] = abs(float(np.mean(temperature[nl])) - float(temperature[j])) / 5.0
        spread = np.zeros(self.n_zones, dtype=np.float32)
        for grp in self.groups:
            if grp.size > 1:
                spread[grp] = float(np.max(temperature[grp]) - np.min(temperature[grp])) / 2.0
        dT_15m = np.clip((temperature - t_15) / 2.0, -5.0, 5.0)
        dT_30m = np.clip((temperature - t_30) / 2.0, -5.0, 5.0)
        zex4_mean = np.array([
            float(np.mean(np.clip(nbr_abs, 0.0, 5.0))),
            float(np.mean(dT_15m)),
            float(np.mean(dT_30m)),
            float(np.mean(np.clip(spread, 0.0, 5.0))),
        ], dtype=np.float32)

        hour = self._hour(obs_arr)
        s_idx = self.field_index.get("hod_sin_000")
        c_idx = self.field_index.get("hod_cos_000")
        hod_sin = float(obs_arr[s_idx]) if (s_idx is not None and np.isfinite(obs_arr[s_idx])) else math.sin(hour * math.pi / 12.0)
        hod_cos = float(obs_arr[c_idx]) if (c_idx is not None and np.isfinite(obs_arr[c_idx])) else math.cos(hour * math.pi / 12.0)
        hours_to_start = ((self.start_hour - hour) % 24.0) / 24.0
        occ_raw = float(obs_arr[self.occupancy_index]) if self.occupancy_index is not None else 0.0
        occ_norm = math.log1p(max(occ_raw, 0.0)) / 5.0 if np.isfinite(occ_raw) else 0.0
        water_obs = self._temperature(obs_arr, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        heat_recency = math.exp(-max(0, self.step_count - self.last_heating_step) / 144.0)

        g_feats = np.array([
            hod_sin,
            hod_cos,
            np.clip((mean_oat_k - 290.0) / 15.0, -3.0, 3.0),
            np.clip((mean_oat_k - self._rl_oat_ema) / 5.0, -3.0, 3.0),
            float(now),
            float(soon),
            hours_to_start,
            occ_norm,
            np.clip((water_obs - 330.0) / 20.0, -3.0, 3.0),
            heat_recency,
        ], dtype=np.float32)

        ds_idx = self.field_index.get("dow_sin_000")
        dc_idx = self.field_index.get("dow_cos_000")
        if ds_idx is not None and dc_idx is not None and np.isfinite(obs_arr[ds_idx]) and np.isfinite(obs_arr[dc_idx]):
            dow_sin, dow_cos = float(obs_arr[ds_idx]), float(obs_arr[dc_idx])
        else:
            ang = 2.0 * math.pi * ((self.step_count / 12.0) % 168.0) / 168.0
            dow_sin, dow_cos = math.sin(ang), math.cos(ang)
        d_oat_30m = float(np.clip((oat_c - oat_30) / 5.0, -3.0, 3.0))
        g_ex3 = np.array([dow_sin, dow_cos, d_oat_30m], dtype=np.float32)

        s35 = np.concatenate([z_mean, z_max, zex4_mean, g_feats, g_ex3]).astype(np.float32)
        return np.nan_to_num(s35, nan=0.0, posinf=5.0, neginf=-5.0)

    def _band(self, obs, temperature):
        has_param = bool(self._param_actors) and self._alpha_param > 0.0 and torch is not None
        has_q = bool(self._ahu_critics) and self._lambda_q > 0.0 and torch is not None
        if (has_param or has_q) and self._rl_eval_step != self.step_count:
            self._rl_eval_step = self.step_count
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            outside_ahu = np.array([
                self._temperature(obs_arr, index, "outside_air_temperature_sensor", 290.0)
                for index in self.outside_obs
            ])
            s35 = self._compute_live_s35(obs_arr, temperature, outside_ahu)
            st = torch.from_numpy(s35).to(self._rl_dev)
            if has_q:
                with torch.no_grad():
                    self._cur_q_step_caches = [qnet.encode_step_cache(st) for qnet in self._ahu_critics]
            else:
                self._cur_q_step_caches = None

            if has_param:
                with torch.no_grad():
                    sb = st.unsqueeze(0)
                    preds = np.stack([net(sb).squeeze(0).cpu().numpy() for net in self._param_actors], axis=0)
                u_mean = np.mean(preds, axis=0).astype(np.float32)
                if len(preds) > 1:
                    u_std = np.std(preds, axis=0).astype(np.float32)
                    u_mean = u_mean * np.exp(-2.0 * u_std)
                self._rl_u_ema = 0.35 * np.clip(u_mean, -1.0, 1.0) + 0.65 * self._rl_u_ema
                u_eff = float(self._alpha_param) * self._rl_u_ema

                self.parameters["precondition_hours"] = float(
                    np.clip(self._base_precond_default + 0.85 * float(u_eff[0]), 0.85, 2.10)
                )
                self.parameters["comfort_margin"] = float(
                    np.clip(self._base_margin_default + 0.05 * float(u_eff[1]), 0.068, 0.145)
                )
                self._rl_water_headroom_shift_k = float(np.clip(5.5 * float(u_eff[2]), -3.5, 6.5))
            else:
                self.parameters["precondition_hours"] = self._base_precond_default
                self.parameters["comfort_margin"] = self._base_margin_default
                self._rl_water_headroom_shift_k = 0.0
        elif not has_param and not has_q:
            self.parameters["precondition_hours"] = self._base_precond_default
            self.parameters["comfort_margin"] = self._base_margin_default
            self._rl_water_headroom_shift_k = 0.0
            self._cur_q_step_caches = None

        return super()._band(obs, temperature)

    def _water_target(self):
        base_target = super()._water_target()
        # NEVER disturb 310.0 K zero-burner free-coasting when building has zero heating demand!
        if base_target <= 310.05 or abs(self._rl_water_headroom_shift_k) < 1e-5:
            return base_target
        shifted = float(np.clip(base_target + self._rl_water_headroom_shift_k, self.MIN_HEATING_TARGET_K, 348.0))
        heating_now = (
            self._step_selected_reheat_w > 10.0
            or self.required_water_target > 310.05
            or self.last_heating_step == self.step_count
        )
        if heating_now and self.water_observation_valid and np.isfinite(self.water_target_observed):
            floor_step = max(self.MIN_HEATING_TARGET_K, float(self.water_target_observed) - self.ACTIVE_STEPDOWN_LIMIT_K)
            shifted = max(shifted, min(float(self.parameters["hot_water_target"]), floor_step))
        self.held_water_target = shifted
        return shifted

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        data = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if (
            not self._ahu_critics
            or self._lambda_q <= 0.0
            or not self._cur_q_step_caches
            or torch is None
        ):
            return data

        obj = data["objective"]
        best_base = int(np.argmin(obj))
        # Never override an OFF base decision into turning the AHU ON (prevents cold-weather gas spikes!)
        if float(data["off_objective"]) <= float(obj[best_base]):
            return data
        pred = data["predicted"]
        lo = low[group][None, :]
        hi = high[group][None, :]
        viol = np.maximum(lo - pred, 0.0) + np.maximum(pred - hi, 0.0)
        pen = np.sum(viol + 2.0 * viol ** 2, axis=1)
        base_pen = float(pen[best_base])

        # 2-Layer Physical Trust-Region Shield:
        # 1) Hard Comfort Monotonicity: candidate must NEVER worsen 1-step thermal violation (`pen <= base_pen`).
        # 2) Cold-Weather Gas & Plant Power Cap: when `best_base` already has zero violation (`base_pen == 0`),
        #    forbid picking candidates that burn extra gas reheat (> +15 W) or extra plant cost (> +25 W),
        #    eliminating Arctic cold-air intake + gas reheat waste (e.g. B1/fairbanks_1 at -25C) while
        #    allowing full comfort-recovery improvements when `base_pen > 0`!
        cc = float(self.parameters["comfort_cost"])
        reheat_sum = data["reheat"].sum(axis=1)
        plant_cost = (obj - cc * pen) + 0.20 * reheat_sum  # includes true carbon marginal weight of gas
        base_reheat = float(reheat_sum[best_base])
        base_plant = float(plant_cost[best_base])

        comfort_ok = pen <= (base_pen + 1e-7)
        improves_comfort = pen < (base_pen - 1e-6)
        energy_ok = (reheat_sum <= base_reheat + 15.0) & (plant_cost <= base_plant + 25.0)
        recovery_ok = improves_comfort & (plant_cost <= base_plant + 180.0)
        safe_mask = comfort_ok & (energy_ok | recovery_ok)

        # 3) Cold-Weather 1-Step Reheat Trust-Region (OAT < 2 C):
        #    Strictly lock d_gas <= 20 W and forbid dropping recirculation below base
        #    so AHU-Twin-IQL can never pull extra freezing outdoor air and explode gas reheat
        #    on extreme-cold buildings like B1/fairbanks_1.
        if float(outside) < 275.15:
            recirc_b_guard = float(data["recirc"][best_base])
            safe_mask = safe_mask & (reheat_sum <= base_reheat + 20.0) & (data["recirc"] >= recirc_b_guard - 0.05)

        if int(np.sum(safe_mask)) <= 1:
            return data

        sat_b = float(data["setpoint"][best_base])
        press_b = float(data["pressure"][best_base])
        recirc_b = float(data["recirc"][best_base])
        da_np = np.column_stack([
            (data["setpoint"] - sat_b) / 10.0,
            (data["pressure"] - press_b) / 1000.0,
            (data["recirc"] - recirc_b) / 0.5,
        ]).astype(np.float32)

        da_t = torch.from_numpy(da_np).to(self._rl_dev)
        with torch.no_grad():
            advs = [
                qnet.score_candidates_cached(cache, da_t).cpu().numpy()
                for qnet, cache in zip(self._ahu_critics, self._cur_q_step_caches)
            ]
        adv_mean = np.mean(advs, axis=0)
        if len(advs) > 1:
            adv_std = np.std(advs, axis=0)
            adv_mean = adv_mean * np.exp(-1.5 * adv_std)

        bonus = np.where(safe_mask, float(self._lambda_q) * np.clip(adv_mean, -1.2, 1.2), 0.0)
        bonus[best_base] = 0.0
        data["objective"] = obj - bonus
        return data

    def get_action(self, obs):
        try:
            return super().get_action(obs)
        finally:
            self._cur_q_step_caches = None


class NextGenArm5RLPolicy(NextGenRLMixin, NextGenSymmetricPhysicsPolicy):
    """Arm 5 (0.00984 Public LB) + Domain-Aligned Data v3 Dual Offline RL."""

    name = "nextgen_arm5_rl_v3"


class NextGenArm6RLPolicy(NextGenRLMixin, NextGenArm6FullPolicy):
    """Arm 6 Full + Domain-Aligned Data v3 Dual Offline RL."""

    name = "nextgen_arm6_rl_v3"


NEXTGEN_RL_BASE_MAP = {
    "arm5_nextgen_sym_precool": NextGenArm5RLPolicy,
    "arm6_full_if_else": NextGenArm6RLPolicy,
}


def build_policy_from_bundle(bundle: dict[str, Any], device=None):
    """Construct a competition-ready `(building_meta_data, action_spec)` Policy class from a saved bundle."""
    dev = device or torch.device("cpu")
    base_arm = str(bundle.get("base_arm", "arm5_nextgen_sym_precool"))
    alpha_param = float(bundle.get("alpha_param", 0.0))
    lambda_q = float(bundle.get("lambda_q", 0.0))
    p_sds = bundle.get("param_state_dicts", []) if alpha_param > 0.0 else []
    q_sds = bundle.get("ahu_q_state_dicts", []) if lambda_q > 0.0 else []

    if not p_sds and not q_sds:
        return NEXTGEN_POLICY_REGISTRY[base_arm]

    rl_cls = NEXTGEN_RL_BASE_MAP[base_arm]

    class _ConfiguredNextGenRLPolicy(rl_cls):
        def __init__(self, building_meta_data, action_spec=None, parameters=None):
            torch.set_num_threads(1)
            p_nets = []
            for sd in p_sds:
                net = NextGenParamIQLActor(STATE_35D_DIM, hidden=128, out_dim=PARAM_RL_DIM).to(dev)
                net.load_state_dict(sd)
                net.eval()
                p_nets.append(net)
            q_nets = []
            for sd in q_sds:
                qnet = NextGenAHUTwinIQL(STATE_35D_DIM, AHU_DELTA_DIM, hidden=128).to(dev)
                qnet.load_state_dict(sd)
                qnet.eval()
                q_nets.append(qnet)
            super().__init__(
                building_meta_data,
                action_spec,
                parameters,
                param_actors=p_nets,
                ahu_critics=q_nets,
                alpha_param=alpha_param,
                lambda_q=lambda_q,
                rl_device=dev,
            )

    return _ConfiguredNextGenRLPolicy
