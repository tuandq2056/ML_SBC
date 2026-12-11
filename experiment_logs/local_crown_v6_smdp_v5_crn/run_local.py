"""Runner cục bộ cho bản efb3d53 (CRN + Stage-1 Counterfactual + Stage-2 GePPO) trên máy cá nhân."""
import argparse
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from hierarchical_residual_ppo import train_smdp_options


def main():
    ap = argparse.ArgumentParser(description="Run Crown v6 + SMDP v5 (CRN + CF + GePPO) locally")
    ap.add_argument("--iters", type=int, default=10, help="0 = chi chay Iter0 + Stage1_CF (nhanh); 10 = full")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--train-steps", type=int, default=1368)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_weights = OUT_DIR / "hierarchical_ppo_weights.json"
    best_val, base_val, det = train_smdp_options(
        repo_dir=REPO_DIR,
        data_root=REPO_DIR,
        n_iters=args.iters,
        n_workers=args.workers,
        batch_scenarios=10,
        n_steps=args.steps,
        train_steps=args.train_steps,
        lr=2.5e-3,
        gamma_opt=0.55,
        beta_anchor=0.015,
        kl_stop=0.035,
        ppo_epochs=8,
        split_mode="building_fold",
        fold_id=1,
        seed=args.seed,
        out_weights=out_weights,
        base_policy="crown_v6",
        arch="smdp_options_v5",
        zero_baseline=True,
        climate_balance=True,
        cosine_lr=True,
        cf_warmstart=True,
        return_details=True,
    )
    print(
        f"\nDONE | base={base_val:.5f} | best={best_val:.5f} | gain={best_val - base_val:+.5f} "
        f"| W/L={det['wins']}/{det['losses']} | worst={det['worst_d']:+.5f} | best_iter={det['best_iter']}"
    )
    print(f"Logs & weights saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
