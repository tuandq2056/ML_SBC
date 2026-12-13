#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PATH="/home/meoluoi/.venvs/sbc_ppo/bin:$PATH"
VARIANTS='[["A_Base","two_node_dispatch:TwoNodeDispatchPolicy",{}],["W_p12_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":12.0,"oat_gate_c":0.0,"only_active":true}],["W_p16_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":16.0,"oat_gate_c":0.0,"only_active":true}],["W_p20_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":20.0,"oat_gate_c":0.0,"only_active":true}],["W_p24_o0","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":24.0,"oat_gate_c":0.0,"only_active":true}],["W_p12_om5","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":12.0,"oat_gate_c":-5.0,"only_active":true}],["W_p16_om5","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":16.0,"oat_gate_c":-5.0,"only_active":true}],["W_p20_om5","oat_water_policy:OATWaterBoostPolicy",{"water_delta_k":20.0,"oat_gate_c":-5.0,"only_active":true}]]'
modal run experiment_logs/exp_dual_track_20261212/code/modal_sweep.py --suite "$1" --csv-out "$2" --variants-json "$VARIANTS"
