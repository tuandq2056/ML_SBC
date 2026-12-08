import csv
import gc
import gzip
import os
import pickle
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
EXP_DIR = Path("/home/meoluoi/sbc_persist/exp23_fast")
F1_CACHE = Path("/home/meoluoi/sbc_persist/out/base_cache_crn_crown_v6_f1_v2016_t1368.pkl.gz")
N_STEPS = 2016
TRAIN_STEPS = 1368
N_WORKERS = 4


def _run_phys_worker(args):
    cfg_name, scen_dir_str, base_key, extra_params, n_steps = args
    t0 = time.time()
    for p in (str(DATA_ROOT), str(CODE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import hierarchical_residual_ppo as hppo

    if cfg_name == "crown_v6_base":
        res = hppo._smdp_rollout_worker((
            scen_dir_str, str(CODE_DIR), str(DATA_ROOT),
            None, None, int(n_steps), True, 0, "crown_v6",
        ))
        return {
            "config": cfg_name,
            "scenario": res["scenario"],
            "building": res["building"],
            "climate": res["climate"],
            "total_r": float(res["total_r"]),
            "total_cmf": float(np.sum(res["step_cmf"])),
            "sec": round(time.time() - t0, 1),
            "raw_cache": res,
        }

    os.chdir(DATA_ROOT)
    import gin
    gin.clear_config()
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    try:
        from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
    except Exception:
        def _seed_kernel_rng(_s):
            return None

    sc_path = Path(scen_dir_str)
    label = f"{sc_path.parts[-2]}/{sc_path.parts[-1]}"
    env = load_hybrid_environment(sc_path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    hppo._seed_step_crn(label, -1, _seed_kernel_rng)
    obs, _ = env.reset()
    meta = create_building_meta_data(env, sc_path)
    pol = hppo.BASE_POLICY_MAP[base_key](meta, env.action_spec(), parameters=extra_params)

    tot_r = 0.0
    tot_cmf = 0.0
    for st in range(int(n_steps)):
        act = pol.get_action(np.asarray(obs, dtype=float).reshape(-1))
        hppo._seed_step_crn(label, st, _seed_kernel_rng)
        obs, r, _, _, _ = env.step(act)
        tot_r += float(r)
        try:
            rr = env.reward_function.compute_reward(env.building.reward_info)
            tot_cmf += float(rr.normalized_productivity_regret)
        except Exception:
            pass

    del env, pol
    gc.collect()
    return {
        "config": cfg_name,
        "scenario": label,
        "building": sc_path.parts[-2],
        "climate": sc_path.name.split("_")[0],
        "total_r": float(tot_r),
        "total_cmf": float(tot_cmf),
        "sec": round(time.time() - t0, 1),
        "raw_cache": None,
    }


def main():
    t_all = time.time()
    for p in (str(DATA_ROOT), str(CODE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import hierarchical_residual_ppo as hppo

    all_scens = sorted(p.parent for p in (DATA_ROOT / "smart_buildings" / "training_scenarios").glob("*/*/config.gin"))
    assert len(all_scens) == 30, f"Expected 30 scenarios, got {len(all_scens)}"

    all30_cache_path = EXP_DIR / "base_all30_crown_v6_2016.pkl.gz"
    m3_summary_path = EXP_DIR / "exp3_physics_summary.txt"

    if all30_cache_path.exists() and m3_summary_path.exists():
        with gzip.open(all30_cache_path, "rb") as fh:
            base_val_all30 = pickle.load(fh)
        print(f"[PHASE A: MODE 3] Already complete, loaded {len(base_val_all30)} base scenarios.", flush=True)
    else:
        with gzip.open(F1_CACHE, "rb") as fh:
            f1_blob = pickle.load(fh)
        base_val_all30 = dict(f1_blob["val_base_map"])
        print(f"[PHASE A: MODE 3] Loaded {len(base_val_all30)} cached Fold-1 Base scenarios from disk.", flush=True)

        rows_by_cfg = {
            "crown_v6_base": {},
            "crown_v6_mp2": {},
            "crown_v6_modestep": {},
            "crown_v6_full_both": {},
        }
        for lb, entry in base_val_all30.items():
            rows_by_cfg["crown_v6_base"][lb] = {
                "config": "crown_v6_base",
                "scenario": lb,
                "building": entry["building"],
                "climate": entry["climate"],
                "total_r": float(entry["total_r"]),
                "total_cmf": float(np.sum(entry["step_cmf"])),
                "sec": 0.0,
            }

        csv_path = EXP_DIR / "exp3_physics_results.csv"
        fieldnames = ["config", "scenario", "building", "climate", "total_r", "total_cmf", "sec"]
        if csv_path.exists():
            with open(csv_path, "r", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    cfg = r["config"]
                    sc_lb = r["scenario"]
                    if cfg in ("crown_v6_mp2", "crown_v6_modestep", "crown_v6_full_both"):
                        rows_by_cfg[cfg][sc_lb] = {
                            "config": cfg,
                            "scenario": sc_lb,
                            "building": r["building"],
                            "climate": r["climate"],
                            "total_r": float(r["total_r"]),
                            "total_cmf": float(r["total_cmf"]),
                            "sec": float(r["sec"]),
                        }
            preloaded_cnt = sum(len(rows_by_cfg[k]) for k in ("crown_v6_mp2", "crown_v6_modestep", "crown_v6_full_both"))
            print(f"[PHASE A: MODE 3] Resuming with {preloaded_cnt} already-completed variant rows from CSV.", flush=True)

        bldg_prio = {
            "building_train_2": 0,
            "building_train_1": 1,
            "building_train_4": 2,
            "building_train_7": 3,
            "building_train_8": 4,
            "building_train_5": 5,
        }
        jobs = []
        for sc in all_scens:
            lb = f"{sc.parts[-2]}/{sc.name}"
            pr = bldg_prio.get(sc.parts[-2], 3)
            if lb not in base_val_all30:
                jobs.append((pr, "crown_v6_base", str(sc), "crown_v6", None, N_STEPS))
            if lb not in rows_by_cfg["crown_v6_mp2"]:
                jobs.append((pr, "crown_v6_mp2", str(sc), "crown_v6", {"enable_v6_multi_pressure": True}, N_STEPS))
            if lb not in rows_by_cfg["crown_v6_modestep"]:
                jobs.append((pr, "crown_v6_modestep", str(sc), "crown_v6", {"enable_v6_mode_step_drift": True}, N_STEPS))
            if lb not in rows_by_cfg["crown_v6_full_both"]:
                jobs.append((pr, "crown_v6_full_both", str(sc), "crown_v6_full", None, N_STEPS))

        jobs.sort(key=lambda x: (x[0], x[2], x[1]))
        job_args = [(cfg, sc_s, bkey, params, ns) for _, cfg, sc_s, bkey, params, ns in jobs]
        print(f"[PHASE A: MODE 3] Dispatching {len(job_args)} remaining jobs across {N_WORKERS} light workers...", flush=True)

        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for cfg_k in ("crown_v6_base", "crown_v6_mp2", "crown_v6_modestep", "crown_v6_full_both"):
                for _, row in sorted(rows_by_cfg[cfg_k].items()):
                    writer.writerow(row)
            fh.flush()

            done_cnt = 0
            with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
                futs = [ex.submit(_run_phys_worker, a) for a in job_args]
                for fut in as_completed(futs):
                    out = fut.result()
                    done_cnt += 1
                    if out["raw_cache"] is not None:
                        base_val_all30[out["scenario"]] = out["raw_cache"]
                    row = {k: out[k] for k in fieldnames}
                    rows_by_cfg[row["config"]][row["scenario"]] = row
                    writer.writerow(row)
                    fh.flush()
                    if done_cnt % 10 == 0 or done_cnt == len(job_args):
                        print(
                            f"  [Mode 3 {done_cnt:3d}/{len(job_args)}] {row['config']:18s} | {row['scenario']:26s} | "
                            f"R={row['total_r']:8.4f} | cmf={row['total_cmf']:7.4f} | {row['sec']:5.1f}s",
                            flush=True,
                        )

        assert len(base_val_all30) == 30, f"Expected 30 cached base scenarios, got {len(base_val_all30)}"
        with gzip.open(all30_cache_path, "wb", compresslevel=3) as fh:
            pickle.dump(base_val_all30, fh)

        base_map = rows_by_cfg["crown_v6_base"]
        base_mean = float(np.mean([base_map[k]["total_r"] for k in base_map]))
        m3_lines = [
            f"MODE 3: CROWN V6 PHYSICS ABLATION (30 scenarios = 6 buildings x 5 climates, 2016 steps) | elapsed={time.time()-t_all:.1f}s",
            "=" * 100,
            f"crown_v6_base      : 30-scen mean_R = {base_mean:.5f}",
        ]
        for cfg in ("crown_v6_mp2", "crown_v6_modestep", "crown_v6_full_both"):
            cur = rows_by_cfg[cfg]
            drs = [cur[k]["total_r"] - base_map[k]["total_r"] for k in base_map]
            dc = sum(cur[k]["total_cmf"] - base_map[k]["total_cmf"] for k in base_map)
            w = sum(d > 1e-6 for d in drs)
            l = sum(d < -1e-6 for d in drs)
            worst_k = min(base_map.keys(), key=lambda k: cur[k]["total_r"] - base_map[k]["total_r"])
            m3_lines.append(
                f"{cfg:18s} | mean_dR={np.mean(drs):+.5f} | sum_dCmf={dc:+.5f} | W/L={w}/{l} | worst={min(drs):+.5f} ({worst_k})"
            )
            for fid, bldgs in sorted(hppo.MATERIAL_BALANCED_FOLDS.items()):
                f_keys = [k for k in base_map if base_map[k]["building"] in bldgs]
                f_drs = [cur[k]["total_r"] - base_map[k]["total_r"] for k in f_keys]
                f_dc = sum(cur[k]["total_cmf"] - base_map[k]["total_cmf"] for k in f_keys)
                m3_lines.append(
                    f"   Fold {fid} ({','.join(sorted(bldgs))}): mean_dR={np.mean(f_drs):+.5f} | sum_dCmf={f_dc:+.5f} | W/L={sum(d>1e-6 for d in f_drs)}/{sum(d<-1e-6 for d in f_drs)}"
                )

        m3_summary = "\n".join(m3_lines) + "\n"
        m3_summary_path.write_text(m3_summary, encoding="utf-8")
        print("\n" + m3_summary, flush=True)

    # Phase B: Mode 2 - Stage1_CF on Fold 0 and Fold 2 (n_iters=0, reusing 30-scen base cache)
    base_trn_all30 = {}
    for lb, ent in base_val_all30.items():
        sr = np.asarray(ent["step_r"], dtype=np.float64)[:TRAIN_STEPS]
        sc = np.asarray(ent["step_cmf"], dtype=np.float64)[:TRAIN_STEPS]
        base_trn_all30[lb] = {
            "scenario": ent["scenario"],
            "building": ent["building"],
            "climate": ent["climate"],
            "step_r": sr,
            "step_cmf": sc,
            "total_r": float(np.sum(sr)),
            "events": [],
        }

    m2_lines = [
        "MODE 2: STAGE1_CF ACROSS ALL 3 BUILDING-DISJOINT FOLDS (n_iters=0, Base=crown_v6, arch=smdp_options_v5)",
        "=" * 100,
        "Fold 1 (B2, B5) [from 010ac57]: base=-9.6956 | stage1_cf=-9.6949 | gain=+0.0007 | d_cmf=+0.0010 | W/L=7/2 | worst=-0.0005",
    ]
    for fid in (0, 2):
        t_f = time.time()
        fdir = EXP_DIR / f"fold_{fid}"
        fdir.mkdir(parents=True, exist_ok=True)
        os.chdir(fdir)
        w_path = fdir / f"weights_stage1cf_fold{fid}.json"
        print(f"\n[PHASE B: MODE 2] Running Stage1_CF on Fold {fid} (n_iters=0, 4 light workers)...", flush=True)
        best_v, base_v, det = hppo.train_smdp_options(
            repo_dir=CODE_DIR,
            data_root=DATA_ROOT,
            n_iters=0,
            n_workers=N_WORKERS,
            n_steps=N_STEPS,
            train_steps=TRAIN_STEPS,
            split_mode="building_fold",
            fold_id=fid,
            base_policy="crown_v6",
            arch="smdp_options_v5",
            zero_baseline=True,
            climate_balance=True,
            cf_warmstart=True,
            precomputed_val_base=base_val_all30,
            precomputed_trn_base=base_trn_all30,
            out_weights=w_path,
            return_details=True,
        )
        bldgs = ",".join(sorted(hppo.MATERIAL_BALANCED_FOLDS[fid]))
        m2_lines.append(
            f"Fold {fid} ({bldgs}) [in {time.time()-t_f:.1f}s]: base={base_v:.4f} | stage1_cf={best_v:.4f} | "
            f"gain={best_v - base_v:+.4f} | W/L={det['best_wins']}/{det['best_losses']} | worst={det['best_worst']:+.4f}"
        )

    m2_lines.append(f"\nALL PHASES COMPLETE | total_elapsed={time.time()-t_all:.1f}s")
    m2_summary = "\n".join(m2_lines) + "\n"
    (EXP_DIR / "exp2_3fold_summary.txt").write_text(m2_summary, encoding="utf-8")
    print("\n" + m2_summary, flush=True)


if __name__ == "__main__":
    main()
