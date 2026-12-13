#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PATH="/home/meoluoi/.venvs/sbc_ppo/bin:$PATH"
VARIANTS='[["A_Base","two_node_dispatch:TwoNodeDispatchPolicy",{}],["Probe_WaterM2","awr_layer2_policy:SafeAWRLayer2Policy",{"fixed_delta_water":-2.0}],["Probe_WaterP2","awr_layer2_policy:SafeAWRLayer2Policy",{"fixed_delta_water":2.0}],["RL_AWR_g15","awr_layer2_policy:SafeAWRLayer2Policy",{"model_path":"awr_ridge_weights.json","std_gate":1.5,"min_lcb_gain":0.0}],["RL_AWR_g08","awr_layer2_policy:SafeAWRLayer2Policy",{"model_path":"awr_ridge_weights.json","std_gate":0.8,"min_lcb_gain":0.001}],["WM_MLP_k01","wm_layer2_policy:ResidualWM2NodePolicy",{"model_path":"wm_mlp_weights.json","lcb_k":0.1,"min_lcb_gain":0.0,"max_cmf_drop":0.01}],["WM_MLP_k05","wm_layer2_policy:ResidualWM2NodePolicy",{"model_path":"wm_mlp_weights.json","lcb_k":0.5,"min_lcb_gain":0.001,"max_cmf_drop":0.005}],["WM_MLP_k15","wm_layer2_policy:ResidualWM2NodePolicy",{"model_path":"wm_mlp_weights.json","lcb_k":1.5,"min_lcb_gain":0.002,"max_cmf_drop":0.005}]]'
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite "$1" --csv-out "$2" --variants-json "$VARIANTS"
