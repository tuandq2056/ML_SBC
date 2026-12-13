#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PATH="/home/meoluoi/.venvs/sbc_ppo/bin:$PATH"
VARIANTS='[["A_Base","two_node_dispatch:TwoNodeDispatchPolicy",{}],["W_p2_all","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":2.0,"only_active":false}],["W_p4_act_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":4.0,"oat_gate_c":0.0,"only_active":true}],["W_p6_act_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":6.0,"oat_gate_c":0.0,"only_active":true}],["W_p8_act_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":8.0,"oat_gate_c":0.0,"only_active":true}],["W_p12_act_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":12.0,"oat_gate_c":0.0,"only_active":true}],["W_p6_all_o5","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":6.0,"oat_gate_c":5.0,"only_active":false}],["W_p10_all_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":10.0,"oat_gate_c":0.0,"only_active":false}]]'
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite "$1" --csv-out "$2" --variants-json "$VARIANTS"
