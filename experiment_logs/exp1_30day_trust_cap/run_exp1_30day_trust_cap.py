import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

CODE_DIR = Path("/home/meoluoi/sbc_persist/code")
DATA_ROOT = Path("/home/meoluoi/sbc_persist/data")
EXP_DIR = Path("/home/meoluoi/sbc_persist/exp1_30day")
WEIGHTS_PATH = Path("/home/meoluoi/sbc_persist/out/hierarchical_ppo_weights.json")
N_STEPS_30D = 8640
N_WORKERS = 9


def _run_one(args):
    cfg_name, scen_dir_str, weights, trust_cap, n_steps = args
    t0 = time.time()
    for p in (str(DATA_ROOT), str(CODE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import hierarchical_residual_ppo as hppo

    if trust_cap is not None:
        orig_reset = hppo.SMDPOptionRuntime.reset
        orig_close = hppo.SMDPOptionRuntime._close_open_event
        cap_v = float(trust_cap)

        def capped_reset(self):
            orig_reset(self)
            for k in self.opt_trust:
                self.opt_trust[k] = min(float(self.opt_trust[k]), cap_v)

        def capped_close(self, st):
            orig_close(self, st)
            for k in self.opt_trust:
                self.opt_trust[k] = min(float(self.opt_trust[k]), cap_v)
            if self.ahu_trust is not None:
                self.ahu_trust = np.minimum(self.ahu_trust, cap_v)

        hppo.SMDPOptionRuntime.reset = capped_reset
        hppo.SMDPOptionRuntime._close_open_event = capped_close

    res = hppo._smdp_rollout_worker((
        scen_dir_str, str(CODE_DIR), str(DATA_ROOT),
        weights, None, int(n_steps), True, 42, "crown_v6",
    ))
    sr = np.asarray(res["step_r"], dtype=np.float64)
    sc = np.asarray(res["step_cmf"], dtype=np.float64)
    elapsed = time.time() - t0
    sc_path = Path(scen_dir_str)
    label = f"{sc_path.parts[-2]}/{sc_path.parts[-1]}"
    return {
        "config": cfg_name,
        "scenario": label,
        "total_r": float(np.sum(sr)),
        "total_cmf": float(np.sum(sc)),
        "w1_r": float(np.sum(sr[0:2016])),
        "w2_r": float(np.sum(sr[2016:4032])),
        "w3_r": float(np.sum(sr[4032:6048])),
        "w4_r": float(np.sum(sr[6048:8640])),
        "w1_cmf": float(np.sum(sc[0:2016])),
        "w2_cmf": float(np.sum(sc[2016:4032])),
        "w3_cmf": float(np.sum(sc[4032:6048])),
        "w4_cmf": float(np.sum(sc[6048:8640])),
        "sec": round(elapsed, 1),
    }


def main():
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    import hierarchical_residual_ppo as hppo

    all_gins = sorted((DATA_ROOT / "smart_buildings" / "training_scenarios").glob("*/*/config.gin"))
    val_scens = [p.parent for p in all_gins if p.parent.parts[-2] in hppo.MATERIAL_BALANCED_FOLDS[1]]
    assert len(val_scens) == 10, f"Expected 10 Fold-1 scenarios, got {len(val_scens)}"

    w = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    configs = [
        ("CrownV6_Base_0RL", None, None),
        ("010ac57_Stage1CF_cap1.00", w, None),
        ("010ac57_Stage1CF_cap0.45", w, 0.45),
    ]

    # Sort heaviest-first (building_train_2 85-zone before building_train_5 20-zone)
    tasks = []
    for cfg_name, wt, cap in configs:
        for sc in val_scens:
            bldg_prio = 0 if sc.parts[-2] == "building_train_2" else 1
            tasks.append((bldg_prio, cfg_name, str(sc), wt, cap, N_STEPS_30D))
    tasks.sort(key=lambda t: (t[0], t[2], t[1]))
    job_args = [(cfg, sc_s, wt, cap, ns) for _, cfg, sc_s, wt, cap, ns in tasks]

    csv_path = EXP_DIR / "exp1_30day_results.csv"
    fieldnames = [
        "config", "scenario", "total_r", "total_cmf",
        "w1_r", "w2_r", "w3_r", "w4_r",
        "w1_cmf", "w2_cmf", "w3_cmf", "w4_cmf", "sec",
    ]
    rows_by_cfg = {c[0]: {} for c in configs}
    t_start = time.time()

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        f.flush()
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [ex.submit(_run_one, arg) for arg in job_args]
            done_cnt = 0
            for fut in as_completed(futs):
                row = fut.result()
                done_cnt += 1
                rows_by_cfg[row["config"]][row["scenario"]] = row
                writer.writerow(row)
                f.flush()
                print(
                    f"[{done_cnt:2d}/{len(job_args)}] {row['config']:25s} | {row['scenario']:26s} | "
                    f"R={row['total_r']:9.4f} | cmf={row['total_cmf']:7.4f} | {row['sec']:5.1f}s",
                    flush=True,
                )

    base = rows_by_cfg["CrownV6_Base_0RL"]
    lines = [
        f"EXP1 30-DAY ROLLOUT (8640 steps, Fold-1 10 unseen scenarios) | elapsed={time.time()-t_start:.1f}s",
        "=" * 100,
    ]
    base_mean = float(np.mean([base[s]["total_r"] for s in base]))
    lines.append(f"Base CrownV6_Base_0RL : 30d mean_R = {base_mean:.5f}")

    for cfg_name in ("010ac57_Stage1CF_cap1.00", "010ac57_Stage1CF_cap0.45"):
        cur = rows_by_cfg[cfg_name]
        drs = [cur[s]["total_r"] - base[s]["total_r"] for s in base]
        dc_all = sum(cur[s]["total_cmf"] - base[s]["total_cmf"] for s in base)
        dw1 = float(np.mean([cur[s]["w1_r"] - base[s]["w1_r"] for s in base]))
        dw2 = float(np.mean([cur[s]["w2_r"] - base[s]["w2_r"] for s in base]))
        dw3 = float(np.mean([cur[s]["w3_r"] - base[s]["w3_r"] for s in base]))
        dw4 = float(np.mean([cur[s]["w4_r"] - base[s]["w4_r"] for s in base]))
        cw1 = sum(cur[s]["w1_cmf"] - base[s]["w1_cmf"] for s in base)
        cw2 = sum(cur[s]["w2_cmf"] - base[s]["w2_cmf"] for s in base)
        cw3 = sum(cur[s]["w3_cmf"] - base[s]["w3_cmf"] for s in base)
        cw4 = sum(cur[s]["w4_cmf"] - base[s]["w4_cmf"] for s in base)
        wins = sum(d > 1e-9 for d in drs)
        losses = sum(d < -1e-9 for d in drs)
        worst_sc = min(base.keys(), key=lambda s: cur[s]["total_r"] - base[s]["total_r"])
        lines.append(
            f"{cfg_name:25s} | mean_dR={np.mean(drs):+.5f} | sum_dCmf={dc_all:+.5f} | "
            f"W/L={wins}/{losses} | worst={min(drs):+.5f} ({worst_sc})"
        )
        lines.append(
            f"   Weekly mean dR : W1={dw1:+.5f} | W2={dw2:+.5f} | W3={dw3:+.5f} | W4+={dw4:+.5f}"
        )
        lines.append(
            f"   Weekly sum dCmf: W1={cw1:+.5f} | W2={cw2:+.5f} | W3={cw3:+.5f} | W4+={cw4:+.5f}"
        )

    summary_txt = "\n".join(lines) + "\n"
    (EXP_DIR / "exp1_30day_summary.txt").write_text(summary_txt, encoding="utf-8")
    print("\n" + summary_txt, flush=True)


if __name__ == "__main__":
    main()
