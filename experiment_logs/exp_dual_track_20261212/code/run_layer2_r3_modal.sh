#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PATH="/home/meoluoi/.venvs/sbc_ppo/bin:$PATH"
VARIANTS='[
  ["A_Base","two_node_dispatch:TwoNodeDispatchPolicy",{}],
  ["T_d10","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":10.0,"tail_freeze_k":12.0,"tail_persist_steps":6}],
  ["T_d13","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":13.0,"tail_freeze_k":14.0,"tail_persist_steps":6}],
  ["T_d16","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":16.0,"tail_freeze_k":16.0,"tail_persist_steps":6}],
  ["T_d19","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":19.0,"tail_freeze_k":19.0,"tail_persist_steps":6}],
  ["T_d22","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":22.0,"tail_freeze_k":22.0,"tail_persist_steps":6}],
  ["T_sp8_d12","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":12.0,"tail_freeze_k":12.0,"tail_min_spread_k":8.0,"tail_persist_steps":6}],
  ["T_sp10_d10","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":10.0,"tail_freeze_k":10.0,"tail_min_spread_k":10.0,"tail_persist_steps":6}],
  ["T_sp12_d12","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":false,"use_strict_gate":false,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":12.0,"tail_freeze_k":12.0,"tail_min_spread_k":12.0,"tail_persist_steps":6}],
  ["M6_k6_tight","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":false,"use_mpc6":true,"use_strict_gate":true,"use_fast_grid":true,"fast_grid_min_zones":95,"mpc_topk":6,"delta":0.005,"eps_c":0.0,"eps_T":0.02}],
  ["TM_d16_k6","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":true,"use_strict_gate":true,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":16.0,"tail_freeze_k":16.0,"tail_persist_steps":6,"mpc_topk":6,"delta":0.005,"eps_c":0.0,"eps_T":0.02}],
  ["TM_sp8_k6","two_node_mpc_layer2:RiskSensitiveMPC2NodePolicy",{"use_tail_guard":true,"use_mpc6":true,"use_strict_gate":true,"use_fast_grid":true,"fast_grid_min_zones":95,"tail_deficit_k":12.0,"tail_freeze_k":12.0,"tail_min_spread_k":8.0,"tail_persist_steps":6,"mpc_topk":6,"delta":0.005,"eps_c":0.0,"eps_T":0.02}]
]'
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite tier2_18 --csv-out experiment_logs/exp_dual_track_20261212/results/tier2_18_layer2_r3_modal.csv --variants-json "$VARIANTS"
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite ood_v4 --csv-out experiment_logs/exp_dual_track_20261212/results/ood_v4_layer2_r3_modal.csv --variants-json "$VARIANTS"
