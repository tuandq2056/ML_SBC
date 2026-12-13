#!/usr/bin/env bash
set -euo pipefail
cd "/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC"
VARIANTS='[
  ["Full_TwoNode", "two_node_dispatch:TwoNodeDispatchPolicy", {}],
  ["No_Piecewise5K", "two_node_ablation:Ablation_NoPiecewise5K", {}],
  ["No_3DPressure", "two_node_ablation:Ablation_No3DPressure", {}],
  ["No_Q90UseMax", "two_node_ablation:Ablation_NoQ90UseMax", {}],
  ["No_TwoNodeMass", "two_node_dispatch:TwoNodeDispatchPolicy", {"mass_w_per_m2k": 0.0}],
  ["No_OccSense", "two_node_dispatch:TwoNodeDispatchPolicy", {"occ_max_learn_moved": 0, "occ_release_cold": 0.0, "occ_release_warm": 0.0}],
  ["Occ_Moved1_Only", "two_node_dispatch:TwoNodeDispatchPolicy", {"occ_max_learn_moved": 1}],
  ["No_WarmIdle310", "two_node_dispatch:TwoNodeDispatchPolicy", {"hot_water_warm_idle": 313.5}]
]'
export PATH="/home/meoluoi/.venvs/sbc_ppo/bin:$PATH"
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py \
  --suite tier2_18 \
  --csv-out experiment_logs/exp_dual_track_20261212/results/tier2_18_two_node_ablation_modal.csv \
  --variants-json "$VARIANTS"
