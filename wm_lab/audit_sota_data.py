"""4-Gate Legitimacy Auditor for SOTA Procedural / Offline HVAC Datasets.

Verifies objectively without future leakage or train-set tuning:
  Gate 1: Physical & Markov integrity (`ep_last_state`, `sum(z_cmf_regret)==step_cmf`).
  Gate 2: Causal CoDA excitation (`target_ahu` vs `untouched_ahu`), `Active VIF < 5`, safety band.
  Gate 3: Zero-leakage provenance vs `smart_buildings/training_set.yaml` (buildings/weathers/policies).
  Gate 4: Pure OOD utility on unseen shipped dev buildings:
          (a) `GeneralDynNet` 1-step thermal & energy prediction OOD,
          (b) Pure 1-step Bellman TD (`IQL` expectile V + TD Q) ranking `Crown` vs `Explore/PID`.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wm_lab.validate_dataset_v3 import GeneralDynNet, HistoryValueCritic, load_v3_episodes, verify_integrity


def check_gate1_integrity(npz_path: Path) -> tuple[bool, dict]:
    eps, ver = load_v3_episodes(npz_path)
    integ = verify_integrity(eps)
    d = np.load(npz_path, allow_pickle=False)
    finite_ok = bool(np.all(np.isfinite(d["z_state"])) and np.all(np.isfinite(d["z_act"])) and np.all(np.isfinite(d["step_rew"])))
    passed = finite_ok and integ["max_next_temp_err"] < 1e-4 and integ["max_zone_cmf_sum_err"] < 1e-4
    return passed, {**integ, "finite": finite_ok, "schema_v": ver, "episodes": len(eps)}


def check_gate2_excitation(npz_path: Path) -> tuple[bool, dict]:
    d = np.load(npz_path, allow_pickle=False)
    st, act, nt = d["z_state"], d["z_act"], d["z_next_temp"]
    ahu_on = act[:, 5] > 0.5
    pump_on = act[:, 7] > 0.5
    active = ahu_on | pump_on
    if active.sum() >= 5:
        ac = act[active][:, [0, 1, 2, 3, 4, 6]]
        keep = ac.std(0) > 1e-4
        corr_m = np.corrcoef(ac[:, keep], rowvar=False) if keep.sum() > 1 else np.eye(1)
        vifs = np.diag(np.linalg.pinv(corr_m)) if keep.sum() > 1 else np.array([1.0])
    else:
        vifs = np.array([1.0])

    # CoDA factored isolation check across matched (scenario, t) pairs
    eps, _ = load_v3_episodes(npz_path)
    by_sc = {}
    has_p_ahu = "step_perturbed_ahu" in d
    p_ahu_all = d["step_perturbed_ahu"] if has_p_ahu else None
    ep_steps = d["ep_n_steps"]
    s_off = 0
    for e, T in zip(eps, ep_steps):
        e["p_ahu"] = p_ahu_all[s_off : s_off + int(T)] if has_p_ahu else None
        s_off += int(T)
        by_sc.setdefault((e["scenario"], e.get("behavior", "").split("_")[0]), []).append(e)

    target_stds, nontarget_stds, dt_spreads = [], [], []
    for (sc, bk), lst in by_sc.items():
        if len(lst) < 2:
            continue
        anc = next((x for x in lst if "anchor" in x["behavior"]), lst[0])
        exp = next((x for x in lst if "anchor" not in x["behavior"]), None)
        if exp is None:
            continue
        if exp["p_ahu"] is not None:
            za = anc["zone_ahu"]
            for t in range(len(anc["step_rew"]) if "step_rew" in anc else anc["st"].shape[0]):
                pa = int(exp["p_ahu"][t])
                if pa < 0:
                    continue
                m_t = za == pa
                diff_a = np.abs(exp["act"][t, :, :5] - anc["act"][t, :, :5])
                if m_t.any():
                    target_stds.append(float(diff_a[m_t].mean()))
                    dt_spreads.append(float(np.abs(exp["nt"][t, m_t] - anc["nt"][t, m_t]).mean()))
                if (~m_t).any():
                    nontarget_stds.append(float(diff_a[~m_t].mean()))

    d_tau = d["ep_delta_tau"]
    exp_mask = (d["ep_coda_active"] == 1) if "ep_coda_active" in d else (d["ep_epsilon"] > 0)
    d_exp = d_tau[exp_mask] if exp_mask.any() else d_tau

    tgt_ex = float(np.mean(target_stds)) if target_stds else 0.0
    nontgt_ex = float(np.mean(nontarget_stds)) if nontarget_stds else 0.0
    dt_sp = float(np.mean(dt_spreads)) if dt_spreads else 0.0
    vif_max = float(vifs.max())
    pct_coll = float(100.0 * (d_exp > 0.50).mean())
    pct_sweet = float(100.0 * ((d_exp >= -0.05) & (d_exp <= 0.35)).mean())
    passed = vif_max < 5.0 and tgt_ex > 0.015 and pct_coll < 5.0
    return passed, {
        "vif_max": vif_max,
        "vif_mean": float(vifs.mean()),
        "coda_target_act_diff": tgt_ex,
        "coda_nontarget_act_diff": nontgt_ex,
        "coda_target_dt_diff_c": dt_sp,
        "mean_delta_tau": float(d_exp.mean()),
        "pct_near_opt": pct_sweet,
        "pct_collapsed": pct_coll,
        "active_plant_pct": float(100.0 * active.mean()),
    }


def check_gate3_provenance(npz_path: Path) -> tuple[bool, dict]:
    d = np.load(npz_path, allow_pickle=False)
    ts = yaml.safe_load((PROJECT_ROOT / "smart_buildings/training_set.yaml").read_text(encoding="utf-8"))
    dev_bldgs = {s["building"] for s in ts.get("scenarios", [])}
    dev_weathers = {s["weather"] for s in ts.get("scenarios", [])}

    data_bldgs = {str(x) for x in d["ep_building"]} if "ep_building" in d else set()
    data_weathers = {str(x) for x in d["ep_weather"]} if "ep_weather" in d else {str(x).split("/")[-1] for x in d["ep_scenario"]}
    behs = sorted({str(x) for x in d["ep_behavior"]}) if "ep_behavior" in d else []

    b_ov = sorted(data_bldgs & dev_bldgs)
    w_ov = sorted(data_weathers & dev_weathers)
    tuned = [b for b in behs if any(k in b for k in ("relax", "clean_v3", "occrelax"))]
    passed = (len(b_ov) == 0) and (len(w_ov) == 0) and (len(tuned) == 0)
    return passed, {
        "building_overlap_with_dev": b_ov,
        "weather_overlap_with_dev": w_ov,
        "train_tuned_behaviors": tuned,
        "n_unique_buildings": len(data_bldgs),
        "n_unique_weathers": len(data_weathers),
    }


class HistoryBellmanQNet(nn.Module):
    """Pure 1-step Bellman Q(s_{t-H:t}, a_t) with DeepSets zone+act encoding."""

    def __init__(self, s_dim: int = 27, a_dim: int = 9, hid: int = 48):
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(s_dim))
        self.register_buffer("s_std", torch.ones(s_dim))
        self.proj = nn.Linear(s_dim, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.z_act = nn.Sequential(nn.Linear(hid + a_dim, hid), nn.GELU())
        self.q_head = nn.Sequential(nn.Linear(hid * 2, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, st_seq: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        # st_seq: (B, H, V, s_dim), act: (B, V, a_dim)
        B, H, V, D = st_seq.shape
        x = ((st_seq - self.s_mean) / self.s_std).permute(0, 2, 1, 3).reshape(B * V, H, D)
        _, hn = self.gru(torch.relu(self.proj(x)))
        hz = hn.squeeze(0).reshape(B, V, -1)
        za = self.z_act(torch.cat([hz, act], dim=-1))
        pooled = torch.cat([za.mean(dim=1), za.max(dim=1).values], dim=-1)
        return self.q_head(pooled).squeeze(-1)


def check_gate4_ood(proc_npz: Path, dev_eval_npz: Path, epochs: int = 12) -> tuple[bool, dict]:
    """Train purely on procedural data; evaluate OOD World Model + Pure Bellman Q Ranking on unseen dev buildings."""
    trn_eps, ver = load_v3_episodes(proc_npz)
    dev_eps_all, _ = load_v3_episodes(dev_eval_npz)
    # Use shipped dev anchors (distinct unseen buildings from procedural train set!)
    dev_eps = [e for e in dev_eps_all if e.get("behavior") == "crown_v6_anchor"] or dev_eps_all[:6]
    s_dim, a_dim = (27, 9) if ver >= 3 else (19, 8)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (a) World Model OOD on unseen shipped dev buildings
    wm = GeneralDynNet(s_dim, a_dim).to(dev)
    with torch.no_grad():
        all_f = np.concatenate([
            GeneralDynNet.build_features(
                torch.from_numpy(e["st"][:, :, :s_dim].reshape(-1, s_dim)).to(dev),
                torch.from_numpy(e["act"][:, :, :a_dim].reshape(-1, a_dim)).to(dev),
            ).cpu().numpy()
            for e in trn_eps
        ], axis=0)
        wm.x_mean.copy_(torch.from_numpy(all_f.mean(0)).to(dev))
        wm.x_std.copy_(torch.from_numpy(np.maximum(all_f.std(0), 1e-4)).to(dev))

    opt_w = torch.optim.AdamW(wm.parameters(), lr=1.5e-3, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    trn_g = [{
        "st": torch.from_numpy(e["st"]).to(dev),
        "act": torch.from_numpy(e["act"]).to(dev),
        "dt": torch.from_numpy(e["nt"] - e["st"][:, :, 0]).to(dev),
        "eng": torch.from_numpy(e["eng"]).to(dev),
    } for e in trn_eps]
    for _ in range(epochs):
        wm.train()
        for ei in rng.permutation(len(trn_g)):
            e = trn_g[int(ei)]
            T, V = e["st"].shape[:2]
            sel = rng.integers(0, T, size=min(128, T))
            sids = torch.arange(len(sel), device=dev).repeat_interleave(V)
            dt_p, en_p = wm(e["st"][sel].reshape(-1, s_dim), e["act"][sel].reshape(-1, a_dim), sids, len(sel))
            loss = nn.functional.smooth_l1_loss(dt_p, e["dt"][sel].reshape(-1), beta=0.05) + 0.5 * nn.functional.smooth_l1_loss(en_p, e["eng"][sel], beta=0.01)
            opt_w.zero_grad(); loss.backward(); opt_w.step()

    wm.eval()
    dt_errs, en_errs = [], []
    with torch.no_grad():
        for e in dev_eps:
            T, V = e["st"].shape[:2]
            sids = torch.arange(T, device=dev) .repeat_interleave(V)
            dt_p, en_p = wm(torch.from_numpy(e["st"].reshape(-1, s_dim)).to(dev), torch.from_numpy(e["act"].reshape(-1, a_dim)).to(dev), sids, T)
            dt_errs.append(np.abs(dt_p.cpu().numpy() - (e["nt"] - e["st"][:, :, 0]).reshape(-1)))
            en_errs.append(np.abs(en_p.cpu().numpy() - e["eng"]))
    ood_dt_mae = float(np.mean(np.concatenate(dt_errs)))
    ood_eng_mae = float(np.mean(np.concatenate(en_errs)))

    # (b) Pure 1-step Bellman TD IQL (V expectile + Q backup, ZERO ep_delta_tau / future rtg!)
    hist_len = 24
    v_net = HistoryValueCritic(s_dim=s_dim).to(dev)
    q_net = HistoryBellmanQNet(s_dim=s_dim, a_dim=a_dim).to(dev)
    all_s = np.concatenate([e["st"].reshape(-1, s_dim) for e in trn_eps], axis=0)
    s_mean, s_std = torch.from_numpy(all_s.mean(0)).to(dev), torch.from_numpy(np.maximum(all_s.std(0), 1e-4)).to(dev)
    v_net.s_mean.copy_(s_mean); v_net.s_std.copy_(s_std)
    q_net.s_mean.copy_(s_mean); q_net.s_std.copy_(s_std)

    opt_vq = torch.optim.AdamW(list(v_net.parameters()) + list(q_net.parameters()), lr=2e-3, weight_decay=1e-4)
    gamma, tau = 0.96, 0.70

    def win_batch(st_arr: np.ndarray, idxs: np.ndarray) -> torch.Tensor:
        seqs = []
        for t in idxs:
            lo = max(0, int(t) - hist_len + 1)
            w = st_arr[lo : int(t) + 1]
            if w.shape[0] < hist_len:
                w = np.concatenate([np.repeat(w[:1], hist_len - w.shape[0], axis=0), w], axis=0)
            seqs.append(w)
        return torch.from_numpy(np.stack(seqs, axis=0)).to(dev)

    for _ in range(epochs):
        v_net.train(); q_net.train()
        for ei in rng.permutation(len(trn_eps)):
            e = trn_eps[int(ei)]
            T = e["st"].shape[0]
            ts = rng.integers(0, T, size=24)
            s_cur = win_batch(e["st"], ts)
            # True Markov next state from next_st (boundary-exact!)
            s_nxt = torch.cat([s_cur[:, 1:], torch.from_numpy(e["next_st"][ts])[:, None, :, :].to(dev)], dim=1)
            act_b = torch.from_numpy(e["act"][ts]).to(dev)
            rew_b = torch.from_numpy(e["rew"][ts]).to(dev)
            with torch.no_grad():
                v_next = v_net(s_nxt)
                q_targ = rew_b + gamma * v_next
                q_cur_sg = q_net(s_cur, act_b)
            q_pred = q_net(s_cur, act_b)
            v_pred = v_net(s_cur)
            diff_v = q_cur_sg - v_pred
            w_exp = torch.where(diff_v > 0, tau, 1.0 - tau)
            loss_v = torch.mean(w_exp * (diff_v ** 2))
            loss_q = nn.functional.smooth_l1_loss(q_pred, q_targ, beta=0.05)
            loss = loss_v + loss_q
            opt_vq.zero_grad(); loss.backward(); opt_vq.step()

    # Pure Bellman OOD Check: Does Q rank real Anchor actions higher than OU-perturbed Explore actions on unseen dev set?
    v_net.eval(); q_net.eval()
    by_dev_sc = {}
    for e in dev_eps_all:
        by_dev_sc.setdefault(e["scenario"], []).append(e)
    win_ranks = []
    with torch.no_grad():
        for sc, lst in by_dev_sc.items():
            anc = next((x for x in lst if x.get("behavior") == "crown_v6_anchor"), None)
            if anc is None:
                continue
            bad = [x for x in lst if x.get("behavior") != "crown_v6_anchor" and x.get("delta_tau", 0.0) > 0.05]
            if not bad:
                continue
            ts = np.arange(24, anc["st"].shape[0], 12)
            s_seq = win_batch(anc["st"], ts)
            q_anc = q_net(s_seq, torch.from_numpy(anc["act"][ts]).to(dev)).mean().item()
            for be in bad:
                q_bad = q_net(s_seq, torch.from_numpy(be["act"][ts]).to(dev)).mean().item()
                win_ranks.append(float(q_anc > q_bad))

    q_rank_acc = float(np.mean(win_ranks)) if win_ranks else 0.0
    passed = ood_dt_mae < 0.12 and q_rank_acc >= 0.55
    return passed, {
        "ood_dev_dt_mae_c": ood_dt_mae,
        "ood_dev_eng_mae": ood_eng_mae,
        "bellman_q_rank_acc_anchor_gt_noisy": q_rank_acc,
        "bellman_pairs_checked": len(win_ranks),
    }


def _rollout_dev_eval(task: tuple[str, bool, int, int]) -> dict:
    sc_str, noisy, n_steps, seed = task
    sc_dir = Path(sc_str)
    import gin
    from nextgen_crown_v6 import NextGenCrownV6Policy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    from wm_lab.schema import BuildingSchema

    gin.clear_config()
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    np.random.seed(42); _seed_kernel_rng(42)
    obs, _ = env.reset()
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()
    schema = BuildingSchema(meta, spec)
    pol = NextGenCrownV6Policy(meta, spec)
    rng = np.random.default_rng(seed)
    v = schema.n_zones
    zs = np.empty((n_steps, v, 27), dtype=np.float32)
    za = np.empty((n_steps, v, 9), dtype=np.float32)
    zn = np.empty((n_steps, v), dtype=np.float32)
    sr = np.empty((n_steps,), dtype=np.float32)
    sc_a = np.empty((n_steps,), dtype=np.float32)
    se_a = np.empty((n_steps,), dtype=np.float32)
    cur = schema.extract_zone_state_v3(obs)
    tot_r = 0.0
    for st in range(n_steps):
        act = pol.get_action(obs)
        if noisy:
            c = act["continuous_action"].copy()
            c = np.clip(c + rng.normal(0.0, 0.08, size=c.shape).astype(np.float32), -1.0, 1.0)
            act = {"continuous_action": c, "discrete_action": act["discrete_action"]}
        za[st] = schema.action_to_zone_matrix_v3(act)
        zs[st] = cur
        np.random.seed(1000 + st); _seed_kernel_rng(1000 + st)
        nobs, r, _, _, _ = env.step(act)
        rr = env.reward_function.compute_reward(env.building.reward_info)
        nz = schema.extract_zone_state_v3(nobs)
        zn[st] = nz[:, 0]
        sr[st] = float(r)
        sc_a[st] = float(rr.normalized_productivity_regret)
        se_a[st] = float(rr.normalized_energy_cost) + float(rr.normalized_carbon_emission)
        tot_r += float(r)
        cur = nz; obs = nobs
    return {
        "z_state": zs.reshape(-1, 27), "z_act": za.reshape(-1, 9), "z_next_temp": zn.reshape(-1),
        "ep_last_state": cur.astype(np.float32), "step_rew": sr, "step_cmf": sc_a, "step_eng": se_a,
        "ep_n_steps": np.array([n_steps], dtype=np.int32), "ep_n_zones": np.array([v], dtype=np.int32),
        "ep_n_ahu": np.array([schema.n_ahu], dtype=np.int32), "ep_zone_ahu": schema.zone_ahu.astype(np.int32),
        "behavior": "crown_v6_anchor" if not noisy else "noisy_dev",
        "total_r": tot_r,
        "noisy": noisy,
        "scenario": f"{sc_dir.parent.name}/{sc_dir.name}",
    }


def _ensure_dev_eval_npz(dev_path: Path) -> Path:
    if dev_path.exists():
        return dev_path
    import multiprocessing as mp

    print(f"[Gate 4] {dev_path} not found; generating 576-step (Sun+Mon) OOD dev eval set...", flush=True)
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    scens = [
        PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1",
        PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_4/denver_2",
    ]
    tasks = [(str(sc), noisy, 576, 300 + si) for si, sc in enumerate(scens) for noisy in (False, True)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2), mp_context=ctx) as ex:
        recs = list(ex.map(_rollout_dev_eval, tasks))
    anc = {r["scenario"]: r["total_r"] for r in recs if not r["noisy"]}
    deltas = [(anc[r["scenario"]] - r["total_r"]) / (abs(anc[r["scenario"]]) + 1e-6) for r in recs]
    merged = {
        k: np.concatenate([r[k] for r in recs], axis=0)
        for k in ("z_state", "z_act", "z_next_temp", "ep_last_state", "step_rew", "step_cmf", "step_eng",
                  "ep_n_steps", "ep_n_zones", "ep_n_ahu", "ep_zone_ahu")
    }
    merged["state_version"] = np.array([3], dtype=np.int32)
    merged["ep_behavior"] = np.asarray([r["behavior"] for r in recs])
    merged["ep_delta_tau"] = np.asarray(deltas, dtype=np.float32)
    merged["ep_scenario"] = np.asarray([r["scenario"] for r in recs])
    np.savez(dev_path, **merged)
    return dev_path


def main() -> None:
    import json

    p = argparse.ArgumentParser(description="Run 4-Gate Legitimacy Audit on SOTA dataset.")
    p.add_argument("--npz", type=str, required=True)
    p.add_argument("--dev-eval-npz", type=str, default="/tmp/ml_sbc_dev_eval_288.npz")
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()

    npz_p = Path(args.npz)
    dev_p = _ensure_dev_eval_npz(Path(args.dev_eval_npz))
    g1_ok, g1 = check_gate1_integrity(npz_p)
    g2_ok, g2 = check_gate2_excitation(npz_p)
    g3_ok, g3 = check_gate3_provenance(npz_p)
    g4_ok, g4 = check_gate4_ood(npz_p, dev_p, epochs=args.epochs)

    report = {
        "npz": str(npz_p),
        "all_passed": bool(g1_ok and g2_ok and g3_ok and g4_ok),
        "gates": {
            "gate1_integrity": {"passed": g1_ok, **g1},
            "gate2_coda_vif": {"passed": g2_ok, **g2},
            "gate3_provenance": {"passed": g3_ok, **g3},
            "gate4_pure_ood": {"passed": g4_ok, **g4},
        },
    }
    out_json = npz_p.with_name(npz_p.stem + "_4gate_audit.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== 4-GATE LEGITIMACY AUDIT: {npz_p} (Saved {out_json}) ===")
    for name, ok, info in [("Gate 1 Integrity", g1_ok, g1), ("Gate 2 CoDA/VIF", g2_ok, g2), ("Gate 3 Provenance", g3_ok, g3), ("Gate 4 Pure OOD", g4_ok, g4)]:
        print(f"  [{ 'PASS' if ok else 'FAIL' }] {name:18s}: {info}")


if __name__ == "__main__":
    main()

