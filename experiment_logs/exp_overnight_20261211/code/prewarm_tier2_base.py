"""Pre-warm 18 Base Tier 2 30d scenarios under exact gateway.py seeding."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
EXP_DIR = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211")
for p in (str(REPO_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_runner import TIER2_18, run_batch, scenarios_from_pairs


def main() -> None:
    csv_path = EXP_DIR / "tier2" / "base_tier2_18x30d.csv"
    non_b2 = [(b, w) for b, w in TIER2_18 if b != "building_train_2"]
    b2_only = [(b, w) for b, w in TIER2_18 if b == "building_train_2"]
    run_batch(
        policy_name="CrownV6_Base_0RL",
        policy_spec="CrownV6_Base_0RL",
        scenarios=scenarios_from_pairs(non_b2),
        csv_path=csv_path,
        mode="gateway",
        n_steps=8640,
        workers=6,
    )
    run_batch(
        policy_name="CrownV6_Base_0RL",
        policy_spec="CrownV6_Base_0RL",
        scenarios=scenarios_from_pairs(b2_only),
        csv_path=csv_path,
        mode="gateway",
        n_steps=8640,
        workers=3,
    )


if __name__ == "__main__":
    main()
