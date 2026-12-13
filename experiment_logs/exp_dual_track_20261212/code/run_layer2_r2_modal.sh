#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PATH="/home/meoluoi/.venvs/sbc_ppo/bin:$PATH"
VARIANTS='[["A_Base","two_node_dispatch:TwoNodeDispatchPolicy",{}],["R2_MPC6_Only","two_node_mpc_layer2:Layer2_R2_MPC6_Only",{}],["R2_TailV2_Only","two_node_mpc_layer2:Layer2_R2_TailV2_Only",{}],["R2_TailV2_MPC6_Full","two_node_mpc_layer2:Layer2_R2_TailV2_MPC6_Full",{}]]'
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite tier2_18 --csv-out experiment_logs/exp_dual_track_20261212/results/tier2_18_layer2_r2_modal.csv --variants-json "$VARIANTS"
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite ood_v4 --csv-out experiment_logs/exp_dual_track_20261212/results/ood_v4_layer2_r2_modal.csv --variants-json "$VARIANTS"
