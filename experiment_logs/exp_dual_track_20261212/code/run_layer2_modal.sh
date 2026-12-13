#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PATH="/home/meoluoi/.venvs/sbc_ppo/bin:$PATH"
VARIANTS='[["A_Base","two_node_dispatch:TwoNodeDispatchPolicy",{}],["B_TailOnly","two_node_mpc_layer2:Layer2_B_TailOnly",{}],["C_Tail_MPC6_NoGate","two_node_mpc_layer2:Layer2_C_Tail_MPC6_NoGate",{}],["D_Full_Shielded_MPC6","two_node_mpc_layer2:Layer2_D_Full_Shielded_MPC6",{}]]'
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite tier2_18 --csv-out experiment_logs/exp_dual_track_20261212/results/tier2_18_layer2_r1_modal.csv --variants-json "$VARIANTS"
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite ood_v4 --csv-out experiment_logs/exp_dual_track_20261212/results/ood_v4_layer2_r1_modal.csv --variants-json "$VARIANTS"
