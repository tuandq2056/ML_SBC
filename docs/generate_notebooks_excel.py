import csv
import json
import pathlib
import subprocess
from collections import Counter, defaultdict

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_XLSX = ROOT / "docs" / "ML_SBC_Notebooks_Catalog.xlsx"
SUBMISSIONS_CSV = ROOT / "paper_harness" / "artifacts" / "submissions.csv"

AUTHOR_MAP = {
    "tuandq2056": "Đinh Quang Tuân (24021654)",
    "dphongn": "Nguyễn Duy Phong (24020269)",
    "phongbvhn1234": "Nguyễn Duy Phong (24020269)",
    "meoluoi": "Hoàng Đức Nhuận (24021590)",
    "meoluoi3": "Hoàng Đức Nhuận (24021590)",
    "hackernhuan489": "Hoàng Đức Nhuận (24021590)",
    "smart-buildings-2026": "Upstream / Starter",
}


def map_author(raw_author: str, path_str: str) -> str:
    low = (raw_author or "").lower()
    for k, v in AUTHOR_MAP.items():
        if k in low:
            return v
    if "meoluoi" in path_str.lower() or "exp_dual_track" in path_str.lower() or "exp_two_node" in path_str.lower() or "exp_overnight" in path_str.lower() or "exp_score_drop" in path_str.lower():
        return "Hoàng Đức Nhuận (24021590)"
    if "crown_meo_30d" in path_str.lower() or "crown_v7_physics" in path_str.lower():
        return "Nguyễn Duy Phong (24020269)"
    if "wm_lab" in path_str.lower():
        return "Đinh Quang Tuân (24021654)"
    return raw_author or "Nhóm 16"


def git_info_for_file(rel_path: str):
    # Get first commit (creation) and latest commit touching this path (including deleted files via --all)
    cmd = [
        "git",
        "log",
        "--all",
        "--format=%h|%ad|%an",
        "--date=short",
        "--",
        rel_path,
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        return ("—", "—", "Nhóm 16")
    latest_hash, latest_date, latest_author = lines[0].split("|", 2)
    _, first_date, first_author = lines[-1].split("|", 2)
    # Prefer creator author if latest was just a cleanup/merge, else latest
    author = map_author(first_author, rel_path)
    return (latest_hash, latest_date, author)


def inspect_ipynb(rel_path: str):
    p = ROOT / rel_path
    if not p.exists():
        return ("Archived", "")
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        cells = data.get("cells", [])
        n_code = sum(1 for c in cells if c.get("cell_type") == "code")
        n_md = sum(1 for c in cells if c.get("cell_type") == "markdown")
        title = ""
        for c in cells:
            if c.get("cell_type") == "markdown":
                src = "".join(c.get("source", []))
                for ln in src.splitlines():
                    ln = ln.strip().lstrip("#").strip()
                    if len(ln) >= 6:
                        title = ln[:140]
                        break
                if title:
                    break
        return (f"{len(cells)} ({n_code}C/{n_md}M)", title)
    except Exception:
        return ("—", "")


# Curated metadata overrides: path -> (track, nb_type, goal, internal_res, lb, status)
CURATED = {
    # Data & Profiling
    "collect_and_profile.ipynb": (
        "Track A: Data Engineering",
        "Data / Profiling",
        "Thu thập dữ liệu Data V1 (45k–51.5k bước) và phân tích hồ sơ tòa nhà thiết lập Material-Balanced 3-Fold [1,7]|[2,5]|[4,8]",
        "Giảm độ lệch fold 1.175 -> 0.283; phát hiện VIF >> 5 ở Data V1",
        "—",
        "Kept (Foundational)",
    ),
    "profile_key_snapshots.ipynb": (
        "Track A: Data Engineering",
        "Data / Profiling",
        "Phân tích snapshot trạng thái chính với bản vá _collect_superlu_memo cho phân nhánh đối chứng H=24",
        "water_310K +0.1425 (POS_3), +0.0464 (POS_1)",
        "—",
        "Kept (Foundational)",
    ),
    "collect_and_audit_v2.ipynb": (
        "Track A: Data Engineering",
        "Data / Audit",
        "Thu thập & kiểm toán Data V2 (180.9k RL / 6.5M thermal) với kích thích đơn trục trực giao + Counterfactual Δr",
        "VIF ≈ 1.002; SNR phần thưởng 12.1×–16.9×; phát hiện zone_ua_norm giảm 58% OOD",
        "—",
        "Kept (Data V2)",
    ),
    "verify_data_v2_downstream.ipynb": (
        "Track A: Data Engineering",
        "Verify / Audit",
        "Kiểm chứng downstream của Data V2 trên bài toán dự báo nhiệt và kiểm thử mù minneapolis",
        "Khẳng định loại bỏ đặc trưng tĩnh zone_ua_norm nâng 11f -> 17f an toàn",
        "—",
        "Kept (Audit)",
    ),
    "collect_and_audit_v3.ipynb": (
        "Track A: Data Engineering",
        "Data / Audit",
        "Thu thập & kiểm toán Data V3 (18 tòa = 6 dev + 12 procedural, 42 episodes, 18D động học thuần)",
        "-32.22% Val MAE (-44.70% peak); +0.0961 (4/4 blind)",
        "—",
        "Kept (Data V3)",
    ),
    "audit_data_v3.ipynb": (
        "Track A: Data Engineering",
        "Data / Audit",
        "Kiểm toán phân phối hối tiếc và độ lệch phủ trạng thái của tập Data V3 (arm0-locked)",
        "Phát hiện 90.5% mẫu có δ_τ < 0.03, chỉ 4.8% sweet-spot",
        "—",
        "Kept (Audit)",
    ),
    "verify_data_v3_downstream.ipynb": (
        "Track A: Data Engineering",
        "Verify / Audit",
        "Kiểm chứng downstream của Data V3 trên 31D/35D Param-RL và World Model",
        "35D Param-IQL +0.0157; phát hiện tank shift 338.5 -> 326.3 K làm AHU-IQL -1.6875",
        "—",
        "Kept (Audit)",
    ),
    "wm_lab/run_near_optimal_kaggle.ipynb": (
        "Track A: Data & World Model",
        "Data / Train",
        "Thu thập Near-Optimal V3 (1.40M mẫu, Bernoulli+OU ρ=0.80, H=24) và huấn luyện HistoryAWRPolicyNet",
        "Sửa room_* (1.247->1.19e-7), ep_last_state (6.48->0.0); denver_3 -15.763 (r=0.8763)",
        "—",
        "Kept (Near-Opt V3)",
    ),
    "wm_lab/run_sota_kaggle.ipynb": (
        "Track A: Data & World Model",
        "Data / Audit",
        "Sinh tập dữ liệu không rò rỉ SOTA Proc 7d (10 tòa UED seed>=500 × 18 thời tiết = 10.13M mẫu) & kiểm định 4-Gate",
        "4/4 Gates PASS: 0 leakage, VIF=1.585, Pure-OOD MAE=0.0445°C, Q-rank=1.0",
        "—",
        "Final (Data SOTA)",
    ),
    # Early RL & Wave 1-7b
    "train_stage1_thermal.ipynb": (
        "Track A: Safe Offline RL",
        "Train / Eval",
        "Huấn luyện Stage 1 ThermalResidualResNet (11D -> 18D) dự báo phần dư biến thiên nhiệt độ phòng",
        "Wave 1: -5.0692 -> -4.9062 (+0.1630, 6/6 bldgs)",
        "0.00997",
        "Kept (Wave 1)",
    ),
    "train_and_evaluate.ipynb": (
        "Track A: Safe Offline RL",
        "Train / Eval",
        "Pipeline huấn luyện & đánh giá tổng hợp Stage 1 + Stage 2 DeepSets Warp-IQL",
        "Đánh giá Material-Balanced 3-Fold CV",
        "—",
        "Superseded",
    ),
    "unified_e2e_v2.ipynb": (
        "Track A: Safe Offline RL",
        "Train / Eval",
        "Pipeline huấn luyện End-to-End v2 (Stage 1 + Stage 2 Safe Residual IQL)",
        "Kiểm chứng trên 3-Fold 7d",
        "—",
        "Superseded",
    ),
    "evolve_and_submit.ipynb": (
        "Track A: Safe Offline RL",
        "Train / Submit",
        "Thử nghiệm tiến hóa chính sách nền (EvolvedBasePolicy GA 8-gen / TorchWarmStartNES)",
        "Thử nghiệm ban đầu trên thang sớm",
        "—",
        "Negative / Superseded",
    ),
    "submission_notebook.ipynb": (
        "Baseline & Early Submit",
        "Submit",
        "Notebook nộp bài mẫu ban đầu trên Kaggle cho chuỗi Wave 1",
        "Wave 1: -4.9062",
        "0.00997",
        "Superseded",
    ),
    # notebooks_meoluoi3 Wave 2b-7b & Boost
    "notebooks_meoluoi3/run_all_stage0_stage2.ipynb": (
        "Track A: Safe Offline RL",
        "Train / Eval",
        "Chạy trọn bộ Stage 0 -> Stage 2 Offline RL (Wave 2b)",
        "Khung thực nghiệm tổng hợp Wave 2b",
        "—",
        "Superseded",
    ),
    "notebooks_meoluoi3/run4_brea_d_upgraded.ipynb": (
        "Track A: Safe Offline RL",
        "Ablation",
        "Wave 2b Run 4a: ChannelAwareSplineWarp + Soft-Margin Shield = 0.05 Pareto + DAWN (bỏ Actor LayerNorm)",
        "Pilot 7d: -4.9018; biên đóng góp RL tăng +0.0001 -> +0.0077",
        "0.00998",
        "Kept (Ablation)",
    ),
    "notebooks_meoluoi3/run5a_softshield_actorLN.ipynb": (
        "Track A: Safe Offline RL",
        "Ablation",
        "Wave 2b Run 5a: Đối chứng giữ Actor LayerNorm với Soft-Margin Shield",
        "Chứng minh giữ Actor LayerNorm gây bão hòa residual (+0.0001)",
        "—",
        "Negative / Ablation",
    ),
    "notebooks_meoluoi3/run5b_linear_residual_baseline.ipynb": (
        "Track A: Safe Offline RL",
        "Ablation",
        "Wave 2b Run 5b: Đối chứng phép chiếu tuyến tính vs. RationalQuadraticSplineWarp",
        "Chứng minh Spline Warp vượt trội Linear Residual",
        "—",
        "Ablation",
    ),
    "notebooks_meoluoi3/run6a_full_3papers_pareto015.ipynb": (
        "Track A: Safe Offline RL",
        "Ablation",
        "Wave 2b Run 6a: Quét điểm Pareto Soft-Margin = 0.15 kết hợp CAPS + DAWN + Shielding",
        "Xác lập điểm Pareto tối ưu nằm ở 0.05 (0.15 quá lỏng)",
        "—",
        "Ablation",
    ),
    "notebooks_meoluoi3/run6b_wave3_stage1_plus_stage2.ipynb": (
        "Track A: Safe Offline RL",
        "Train / Eval",
        "Wave 3 Run 6b: Huấn luyện đồng bộ Stage 1 + Stage 2 (MRO diff = 0)",
        "30×7d OOF: -4.8954 (thắng 3/3 Fold)",
        "0.00997",
        "Kept (Wave 3)",
    ),
    "notebooks_meoluoi3/run7a_overnight_reward_insights.ipynb": (
        "Track A: Safe Offline RL",
        "Ablation",
        "Wave 4: Kiểm toán phần thưởng qua đêm & Counterfactual Δr khử phương sai thời tiết",
        "Khử 99.58% phương sai thời tiết; -4.8891",
        "—",
        "Kept (Wave 4)",
    ),
    "notebooks_meoluoi3/run7b_overnight_true_wave3_coadapt.ipynb": (
        "Track A: Safe Offline RL",
        "Train / Eval",
        "Wave 4–5: Đồng thích nghi Stage 1 + Stage 2 qua đêm trên Counterfactual Δr",
        "Cải thiện ổn định đa kịch bản trên Data V2",
        "—",
        "Kept (Wave 4–5)",
    ),
    "notebooks_meoluoi3/run8a_enriched_loocv6_wave3.ipynb": (
        "Track A: Safe Offline RL",
        "Verify / Eval",
        "Wave 5–6: Kiểm định LOOCV-6 tòa × 3 seeds + Extrinsic Probe (EPI)",
        "LOOCV-6: -4.8834 ± 0.0005; tắt EPI mất -16.6%",
        "—",
        "Kept (Wave 5–6)",
    ),
    "notebooks_meoluoi3/run8b_enriched_crossweather_boptest_reward.ipynb": (
        "Track A: Safe Offline RL",
        "Ablation",
        "Kiểm định chéo thời tiết & đối chứng phân rã phần thưởng đa khí hậu",
        "Đánh giá độ ổn định cross-weather của Warp-IQL",
        "—",
        "Ablation",
    ),
    "notebooks_meoluoi3/run9a_loocv6_alpha_sweep_5day_rl.ipynb": (
        "Track A: Safe Offline RL",
        "Ablation",
        "Wave 7a: Quét hệ số alpha trên LOOCV-6 & phát hiện thiên lệch chọn lọc pilot12",
        "Phát hiện selection bias khi chọn trên tập pilot ngắn",
        "—",
        "Negative / Insight",
    ),
    "notebooks_meoluoi3/run9b_climate_gated_and_30day_eval.ipynb": (
        "Track A: Safe Offline RL",
        "Verify / Eval",
        "Wave 7b: Water-only Residual Masking (wateronly_tau60) & kiểm định 30 ngày đầu tiên",
        "-4.8778 (17W/13T/0L 7d; 6/6 thắng 30d)",
        "—",
        "Kept (Best Wave 1–7b)",
    ),
    "notebooks_meoluoi3/submit_run4a_inference_only.ipynb": (
        "Track A: Safe Offline RL",
        "Submit",
        "Bản nộp Kaggle suy luận thuần cho Wave 2b Run 4a",
        "-4.9018 (pilot)",
        "0.00998",
        "Submitted",
    ),
    "notebooks_meoluoi3/submit_run6b_wave3_inference_only.ipynb": (
        "Track A: Safe Offline RL",
        "Submit",
        "Bản nộp Kaggle suy luận thuần cho Wave 3 Run 6b (S1+S2 MRO=0)",
        "-4.8954 (3/3 Fold)",
        "0.00997",
        "Submitted",
    ),
    "notebooks_meoluoi3/submit_run8_enriched_wave3_inference_only.ipynb": (
        "Track A: Safe Offline RL",
        "Submit",
        "Bản nộp Kaggle suy luận cho Wave 5–6 Enriched LOOCV-6",
        "-4.8834 ± 0.0005",
        "—",
        "Not Submitted (Internal)",
    ),
    "notebooks_meoluoi3/submit_run9b_online_adaptive_base.ipynb": (
        "Track A/B Bridge",
        "Submit",
        "Đóng gói OnlineAdaptiveThermalPolicy (Pure-NumPy <2 ms, epistemic shrinkage)",
        "1.56–2.69 ms/step; 18/18 unit tests pass",
        "—",
        "Kept (Online Adaptive)",
    ),
    "notebooks_meoluoi3/submit_smooth_and_online_adaptive.ipynb": (
        "Track A/B Bridge",
        "Submit",
        "Kết hợp Smooth Base và OnlineAdaptiveThermalPolicy",
        "Kiểm thử nội bộ trước chuyển sang NextGen",
        "—",
        "Superseded",
    ),
    "notebooks_meoluoi3/submit_team_refined_base_run9b.ipynb": (
        "Track A/B Bridge",
        "Submit",
        "Bản nộp gộp nền cải tiến của nhóm (Run 9b)",
        "Chuyển tiếp sang nhánh Boost / NextGen",
        "—",
        "Superseded",
    ),
    "notebooks_meoluoi3/submit_boost1_ultra_hybrid.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit / Ablation",
        "NextGen Boost 1: Mô hình lai TOU/Carbon/Pump chuẩn",
        "Tiền thân hợp nhất vào Crown v4",
        "—",
        "Merged -> Crown v4",
    ),
    "notebooks_meoluoi3/submit_boost2_tank_coolguard.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit / Ablation",
        "NextGen Boost 2: Bảo vệ bồn nước nóng & phân loại Boiler/ASHP",
        "Tiền thân hợp nhất vào Crown v4",
        "—",
        "Merged -> Crown v4",
    ),
    "notebooks_meoluoi3/submit_boost3_online_residual.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit / Ablation",
        "NextGen Boost 3: Tích hợp 8-Feature Online RLS dự báo phần dư",
        "Tiền thân hợp nhất vào Crown v4",
        "—",
        "Merged -> Crown v4",
    ),
    "notebooks_meoluoi3/submit_boost4_safe_ultra_hybrid.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit / Ablation",
        "NextGen Boost 4: Hợp nhất toàn bộ 4 tầng Boost an toàn",
        "Hợp nhất cùng Apex v2 -> Crown v4 (0.00971 LB)",
        "—",
        "Merged -> Crown v4",
    ),
    # Smooth Base, Param-RL & NextGen/Apex/Crown v4-v6
    "run_smooth_base_parameter_awr_v3.ipynb": (
        "Track A/B Bridge",
        "Train / Eval",
        "Run 10b: Sửa lỗi cập nhật RLS kép ở Smooth Base + 31D Causal Parameter-Space AWR",
        "30×7d (hậu vá): -12.6006 (+0.1417, 27/30 thắng)",
        "—",
        "Kept (Run 10b)",
    ),
    "run_smooth_climate_gated_v3.ipynb": (
        "Track A/B Bridge",
        "Ablation",
        "Thử nghiệm cổng khí hậu cho Smooth Base v3",
        "Kiểm chứng tách biệt khí hậu lạnh/nóng",
        "—",
        "Superseded",
    ),
    "submit_run10b_smooth_param_awr_inference_only.ipynb": (
        "Track A/B Bridge",
        "Submit",
        "Bản nộp suy luận thuần cho Run 10b (31D Param-AWR, /tmp/sbc_mods isolation)",
        "-12.6006 (27/30 wins)",
        "—",
        "Not Submitted (Merged)",
    ),
    "run_nextgen_base_ablation_v1.ipynb": (
        "Track B: Grey-Box Physics",
        "Ablation",
        "Ablation Arm 0..5 của NextGen Physics Base (91-pt SAT/Econ, atan2, 310K Free-Coast, Hermite 3p²-2p³)",
        "Arm 5: -12.2830 (+0.4593 7d); -72.0519 (6/6 thắng 30d)",
        "0.00984",
        "Kept (Arm 5)",
    ),
    "submit_nextgen_base_inference_only.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit",
        "Bản nộp Kaggle suy luận thuần cho NextGen Physics Base (Arm 5)",
        "30×7d: -12.2830 | 6×30d: -72.0519",
        "0.00984",
        "Submitted",
    ),
    "run_nextgen_rl_v3_train_eval.ipynb": (
        "Track A/B Hybrid",
        "Train / Eval",
        "Huấn luyện & đánh giá NextGen Arm 5 + 35D Coordinate-Aligned Param-IQL & AHU-IQL",
        "Param-IQL +0.0157 (-12.2673); AHU-IQL thua -1.6875 do tank shift",
        "0.00984",
        "Kept (Insight)",
    ),
    "submit_nextgen_rl_v3_inference_only.ipynb": (
        "Track A/B Hybrid",
        "Submit",
        "Bản nộp Kaggle suy luận cho NextGen + 35D Param-IQL",
        "30×7d: -12.2673 (+0.0157 vs Arm 5)",
        "0.00984",
        "Submitted",
    ),
    "submit_nextgen_rl_v3_selfcontained.ipynb": (
        "Track A/B Hybrid",
        "Submit",
        "Bản nộp độc lập (self-contained) cho NextGen + 35D Param-IQL",
        "Hòa 0.00984 trên LB 30d",
        "0.00984",
        "Submitted",
    ),
    "submit_nextgen_apex_inference_only.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit",
        "Poisson-Safe NextGen Apex v2: Biên lạnh OAT>=14°C (Fairbanks +0.1158) + Poisson Vacancy (5.0%->0.24%/ngày)",
        "30×7d: -12.2322 (5/5 khí hậu dương; B7/phx +0.4565)",
        "—",
        "Merged -> Crown v4",
    ),
    "run_arm6_patch_and_v3_kaggle.ipynb": (
        "Track B: Grey-Box Physics",
        "Ablation",
        "Nhánh vật lý trung gian Arm 6 (điều chỉnh cân bằng tải nhiệt sau bản vá)",
        "Tiền thân cho chuỗi Arm 7–8",
        "—",
        "Merged -> Crown v4",
    ),
    "run_arm7_fast_ablation_kaggle.ipynb": (
        "Track B: Grey-Box Physics",
        "Ablation",
        "Ablation nhanh Arm 7a..d (tối ưu lưới & nước nóng trước 5-Step MPC Arm 8)",
        "Định hình 5-Step Shielded MPC trong Crown v4",
        "—",
        "Merged -> Crown v4",
    ),
    "submit_nextgen_crown_v4_inference_only.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit",
        "Bản nộp Kaggle hợp nhất NextGen Crown v4 (Apex + Boost 1..4 + CtrlY RLS + C_tot + 5-Step MPC)",
        "30×7d: -12.0703 | Fold-1 OOF: -9.72266 (6.70 ms/step)",
        "0.00971",
        "Submitted",
    ),
    "submit_nextgen_crown_v5_inference_only.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit",
        "NextGen Crown v5: Căn chỉnh khởi động sáng 05:55 AM khớp observation_delay=1 cổng OAT<8°C (H1b)",
        "Kịch bản lạnh OOF: +0.01036 (4W/0L)",
        "—",
        "Merged -> Crown v6",
    ),
    "submit_nextgen_crown_v6_inference_only.ipynb": (
        "Track B: Grey-Box Physics",
        "Submit",
        "Bản nộp Kaggle NextGen Crown v6: Causal Lag-Aligned Thermal OccSense 70 W (SNR -0.42->+30.01, cầu chì tự ngắt)",
        "Fold-1 OOF: -9.6974 (+0.02503/+0.0252, 9W/1T/0L)",
        "0.00958",
        "Submitted",
    ),
    # SMDP Options v4/v5 & Verify Snapshots
    "run_hierarchical_ppo_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Train / Eval",
        "Huấn luyện SMDP Options PPO v4 trên nền Crown v4 (phát hiện Nợ Nhiệt Liên-Option γ_opt=0.20)",
        "Chẩn đoán 96.8%–99.8% tổn thất O2 từ γ_opt=0.20 + sigmoid(-3)",
        "—",
        "Negative / Diagnostic",
    ),
    "run_hierarchical_ppo_crown_v5_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Train / Eval",
        "Huấn luyện SMDP Options PPO v5 trên nền Crown v5 (đã sửa γ_opt=1.0 & zero_anchor_relax)",
        "Xác nhận triệt tiêu nợ nhiệt liên-option",
        "—",
        "Superseded -> v6",
    ),
    "run_hierarchical_ppo_crown_v6_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Train / Eval",
        "Huấn luyện GPU SMDP Options PPO v5 trên nền Crown v6 (1,369 params, Pure-NumPy INLINE_RL_WEIGHTS)",
        "Kỷ lục Fold-1 7d OOF: -9.6949 (+0.0025, 8W/2L, worst=-0.00083)",
        "0.00960",
        "Submitted (7d->30d Overfit)",
    ),
    "run_rl_smdp_v5_ablation_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Ablation",
        "Ablation đa trường hợp SMDP Options v5 (Zero-Baseline RMS, Climate Balance, POMDP noise, comfort_guard)",
        "Đo ảnh hưởng từng thành phần chính quy hóa SMDP v5",
        "—",
        "Ablation",
    ),
    "verify_crown_v4_and_rl_snapshots_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Verify / Snapshot",
        "Đánh giá snapshot quá trình học RL trên nền Crown v4 (theo dõi động học học tập qua các epoch)",
        "Xác nhận hiện tượng lệch pha O2 ở v4",
        "—",
        "Verify",
    ),
    "verify_crown_v5_and_smdp_snapshots_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Verify / Snapshot",
        "Đánh giá snapshot quá trình học SMDP v5 trên nền Crown v5",
        "Đối chứng ổn định hội tụ với Crown v6 + SMDP",
        "—",
        "Verify",
    ),
    "verify_crown_v6_and_smdp_snapshots_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Verify / Snapshot",
        "Đánh giá snapshot quá trình học SMDP v5 trên nền Crown v6 (đối chiếu với nhánh Crown v5)",
        "Đạt -9.6949 OOF 7d; phát hiện cold-start cliff 1.65h",
        "—",
        "Verify",
    ),
    "verify_ablation_all_cases_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Verify / Ablation",
        "Kiểm chứng tổng hợp toàn bộ biến thể ablation SMDP v5 trên Kaggle",
        "Đối chứng Per-Step CRN đa biến thể",
        "—",
        "Verify",
    ),
    "experiment_logs/test_rl_withnewbase_latest/submit_crown_v6_smdp_trained.ipynb": (
        "Track D: Hierarchical SMDP",
        "Submit",
        "Bản nộp Crown v6 + SMDP v5 (INLINE_RL_WEIGHTS, kỷ lục 7d OOF)",
        "Fold-1 7d OOF: -9.6949 (8W/2L)",
        "0.00960",
        "Submitted (Overfit 7d->30d)",
    ),
    "experiment_logs/wave_crown_v6_smdp_v5_efb3d53/submit_crown_v6_smdp_trained.ipynb": (
        "Track D: Hierarchical SMDP",
        "Submit",
        "Bản nộp SMDP v5 Anti-Overfit (Per-Step CRN + 7-pt Gauss-Hermite + GePPO, commit efb3d53)",
        "Giảm khoảng cách 7d->30d so với 0.00960",
        "0.00959",
        "Submitted",
    ),
    "experiment_logs/wave_crown_v6_smdp_v5_010ac57/submit_crown_v6_smdp_trained.ipynb": (
        "Track D: Hierarchical SMDP",
        "Submit",
        "Bản nộp SMDP v5 Stage1_CF (Mode 1 30d +0.00359, Mode 2 3-Fold +0.0086, commit 010ac57)",
        "Mode 1 30d +0.00359 | Mode 2 +0.0086",
        "0.00959",
        "Submitted",
    ),
    "experiment_logs/exp2_exp3_fast_suite/submit_crown_v6_modestep.ipynb": (
        "Track D: Hierarchical SMDP",
        "Submit",
        "Bản nộp SMDP Mode 3: Crown v6 ModeStep Variant",
        "7d +0.00977 (92.8% do outlier B1)",
        "0.00960",
        "Submitted (Negative)",
    ),
    # Crown v7 Physics
    "notebooks/crown_v7_physics/01_crown_occ6.ipynb": (
        "Track B: Crown v7 Physics",
        "Ablation (30d)",
        "Crown v7 OccRelax6: Nâng biên xả lạnh chiều occ_release_cold_k từ 3.0 K lên 6.0 K trên 30×30d CRN",
        "J_30d = 0.0066601819 (-124.14 kWh gas, 7W/23T/0L)",
        "—",
        "Kept (Base 00_base6)",
    ),
    "notebooks/crown_v7_physics/02_crown_weather.ipynb": (
        "Track B: Crown v7 Physics",
        "Ablation (30d)",
        "Thử nghiệm 02_WeatherCtrlY (+10 phút slack tiền gia nhiệt theo thời tiết) trên 30×30d CRN",
        "Thua: 0W/27T/3L (+229.23 kWh gas dư thừa)",
        "—",
        "Negative (Rejected)",
    ),
    "notebooks/crown_v7_physics/03_crown_combined.ipynb": (
        "Track B: Crown v7 Physics",
        "Ablation (30d)",
        "Thử nghiệm ghép OccRelax6 + WeatherCtrlY trên 30×30d CRN",
        "Kém hơn OccRelax6 thuần do phần WeatherCtrlY",
        "—",
        "Negative (Rejected)",
    ),
    "notebooks/crown_v7_physics/04_compare.ipynb": (
        "Track B: Crown v7 Physics",
        "Verify / Compare",
        "Tổng hợp so sánh 30×30d CRN các nhánh Crown v7 Pure-Physics (bao gồm đảo chiều Exact Air)",
        "Khóa OccRelax6 làm chuẩn và loại Exact Air (7d WIN -> 30d LOSS)",
        "—",
        "Kept (Verification)",
    ),
    "notebooks/crown_v7_physics/run_crown_v6_six_buildings.ipynb": (
        "Track B: Crown v7 Physics",
        "Verify / Eval",
        "Chạy chuẩn hóa Crown v6 trên toàn bộ 6 tòa nhà làm mốc đối chứng",
        "Mốc chuẩn 00_base_crown_v6 (J_30d = 0.0066620636)",
        "0.00958",
        "Kept (Baseline)",
    ),
    "notebooks/crown_v7_physics/verify_crown_v6_energy_flow.ipynb": (
        "Track B: Crown v7 Physics",
        "Verify / Audit",
        "Kiểm toán hộp trắng dòng năng lượng (gas, chiller, fan, pump) của Crown v6",
        "97.1%–97.3% tổn thất là Energy+Carbon",
        "—",
        "Kept (Audit)",
    ),
    "notebooks/crown_v7_physics/submit_occ6__occ6.ipynb": (
        "Track B: Crown v7 Physics",
        "Submit",
        "Bản nộp suy luận cho Crown v7 OccRelax6 (dùng làm nền cho CleanV3 × Crown)",
        "J_30d = 0.0066601819 (7W/23T/0L vs v6)",
        "—",
        "Merged -> 07_h34",
    ),
    # CleanV3 & 2^3 Factorial CleanV3 x Crown
    "experiment_logs/exp_overnight_20261211/notebooks/submit_clean_v2_branch_a_final.ipynb": (
        "Track B/C: Clean-Room Audit",
        "Submit / Negative",
        "Clean-Room Overnight BranchA_Final_v1 (tau_rev = 0.45): phát hiện sụp đổ tuần 2–4 trên 30d",
        "Thắng tuần 1 nhưng sụp đổ tuần 2–4 -> khai sinh cổng Gate 1",
        "—",
        "Negative (Gate 1)",
    ),
    "experiment_logs/exp_score_drop_20261211/notebooks/submit_clean_v3_comp2.ipynb": (
        "Track B/C: Clean-Room Audit",
        "Submit",
        "Bản nộp CleanV3_Comp2 (Kaggle ref 59697638): căn chỉnh trễ corr=1.0 + H1 + H3 + H4",
        "+0.20419 (18×30d, 15/18W) | +0.32619 (12×30d OOD, 10/12W)",
        "0.00959",
        "Submitted",
    ),
    "notebooks/crown_meo_30d/01_full6.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (30d)",
        "Nhánh giai thừa 01_full6: OccRelax6 (6.0 K) + H1 + H3 + H4 (259,200 bước CRN)",
        "J_30d = 0.0066480194 (+12.163e-6, 9W/17T/4L)",
        "0.00957",
        "Kept (Factorial)",
    ),
    "notebooks/crown_meo_30d/02_h1.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (30d)",
        "Nhánh giai thừa 02_h1: OccRelax6 + H1 (multi-mover >=2) đơn lẻ",
        "J_30d = 0.0066611398 (-0.958e-6, 4W/20T/6L)",
        "—",
        "Ablation (Rejected)",
    ),
    "notebooks/crown_meo_30d/03_h4.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (30d)",
        "Nhánh giai thừa H4 đơn lẻ: OccRelax6 + tiền gia nhiệt sáng OAT < -5°C",
        "J_30d = 0.0066477174 (+12.465e-6 = 95.5% lợi ích, 5W/25T/0L)",
        "—",
        "Kept (Main Driver)",
    ),
    "notebooks/crown_meo_30d/04_h14.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (30d)",
        "Nhánh giai thừa 04_h14: OccRelax6 + H1 + H4 (tắt H3 trộn gió theo lưu lượng)",
        "J_30d = 0.0066494193 (+10.763e-6, 8W/18T/4L)",
        "0.00959",
        "Ablation (LB Control)",
    ),
    "notebooks/crown_meo_30d/05_h3.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (30d)",
        "Nhánh giai thừa 05_h3: OccRelax6 + H3 (flow-weighted return air) đơn lẻ",
        "J_30d = 0.0066610975 (-0.916e-6, 5W/18T/7L)",
        "—",
        "Ablation (Interaction)",
    ),
    "notebooks/crown_meo_30d/06_h13.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (30d)",
        "Nhánh giai thừa H1 + H3 (thiếu H4 tiền gia nhiệt sáng âm sâu)",
        "J_30d = 0.0066619866 (-1.805e-6, 6W/14T/10L)",
        "—",
        "Ablation (Rejected)",
    ),
    "notebooks/crown_meo_30d/07_h34.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (30d)",
        "Nhánh giai thừa tối ưu 07_h34: OccRelax6 + H3 + H4 (tương tác +1.507e-6, 0 thua)",
        "J_30d = 0.0066471258 (+13.056e-6 vs base6, 5W/25T/0L)",
        "0.00957",
        "Final (Best 1-Node)",
    ),
    "notebooks/crown_meo_30d/09_h3_load.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (7d)",
        "Thử nghiệm phụ 09_h3_load (điều chỉnh tải H3 trên 7d CRN)",
        "Thua -0.14013% (1W/13T/16L)",
        "—",
        "Negative (Rejected)",
    ),
    "notebooks/crown_meo_30d/10_gas_plan_mode.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Ablation (7d)",
        "Thử nghiệm phụ 10_gas_plan_mode (chế độ lập kế hoạch gas trên 7d CRN)",
        "Hòa tuyệt đối 0W/30T/0L",
        "—",
        "Neutral (Rejected)",
    ),
    "notebooks/crown_meo_30d/submit_01_full6.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Submit",
        "Bản nộp Kaggle cho nhánh 01_full6 (OccRelax6 + H1 + H3 + H4)",
        "J_30d = 0.0066480194 (9W/17T/4L)",
        "0.00957",
        "Submitted (Best 1-Node)",
    ),
    "notebooks/crown_meo_30d/submit_02_h1.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Submit",
        "Bản nộp đóng gói cho nhánh 02_h1 (giữ nội bộ không nộp LB)",
        "J_30d = 0.0066611398 (-0.958e-6)",
        "—",
        "Not Submitted (Gate 1)",
    ),
    "notebooks/crown_meo_30d/submit_03_h4.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Submit",
        "Bản nộp đóng gói cho nhánh H4 đơn lẻ",
        "J_30d = 0.0066477174 (+12.465e-6, 5W/25T/0L)",
        "—",
        "Not Submitted (Ablation)",
    ),
    "notebooks/crown_meo_30d/submit_04_h14.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Submit",
        "Bản nộp Kaggle đối chứng nhánh 04_h14 (kiểm chứng LB khi tắt H3)",
        "J_30d = 0.0066494193 (+10.763e-6)",
        "0.00959",
        "Submitted (LB Control)",
    ),
    "notebooks/crown_meo_30d/submit_05_h3.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Submit",
        "Bản nộp đóng gói cho nhánh 05_h3 đơn lẻ (giữ nội bộ)",
        "J_30d = 0.0066610975 (-0.916e-6)",
        "—",
        "Not Submitted (Gate 1)",
    ),
    "notebooks/crown_meo_30d/submit_06_h13.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Submit",
        "Bản nộp đóng gói cho nhánh H1 + H3 (giữ nội bộ)",
        "J_30d = 0.0066619866 (-1.805e-6)",
        "—",
        "Not Submitted (Gate 1)",
    ),
    "notebooks/crown_meo_30d/submit_07_h34.ipynb": (
        "Track B: 2^3 Factorial (30d)",
        "Submit",
        "Bản nộp Kaggle tối ưu nhánh Crown 1 nút: 07_h34 (OccRelax6 + H3 + H4)",
        "J_30d = 0.0066471258 (5W/25T/0L)",
        "0.00957",
        "Submitted (Best 1-Node)",
    ),
    # TwoNodeDispatchPolicy & TwoNodeOATWaterPolicy (Final SOTA)
    "experiment_logs/exp_two_node_dispatch_20261212/notebooks/submit_two_node_dispatch.ipynb": (
        "Track C: 2-Node 3D Dispatch",
        "Submit (Final SOTA)",
        "Bản nộp Kaggle chính thức TwoNodeDispatchPolicy (ref 59740050): 2-Node Euler NLMS + 504-pt 3D Grid + 6 nâng cấp",
        "+1.20860 (18/18 Dev, 2.68 ms) | +0.76694 (11/12 OOD, 4.33 ms)",
        "0.00931",
        "Final (Best Public LB)",
    ),
    "experiment_logs/exp_dual_track_20261212/notebooks/submit_two_node_dispatch.ipynb": (
        "Track C: 2-Node 3D Dispatch",
        "Submit (Final SOTA)",
        "Bản đồng bộ trong bộ thí nghiệm Dual-Track của TwoNodeDispatchPolicy (0.00931 LB)",
        "+1.20860 (18/18 Dev) | +0.76694 (11/12 OOD)",
        "0.00931",
        "Final (Best Public LB)",
    ),
    "experiment_logs/exp_dual_track_20261212/notebooks/submit_clean_hbd_v3_final.ipynb": (
        "Track C: 2-Node 3D Dispatch",
        "Submit",
        "Phiên bản nội bộ CleanHBDV3Final (tiền thân tên gói TwoNodeDispatchPolicy)",
        "Khớp cấu trúc 2-Node 504-pt 3D Dispatch",
        "0.00931",
        "Kept (Alias Final)",
    ),
    "experiment_logs/exp_dual_track_20261212/notebooks/submit_two_node_oat_water_w20_o0.ipynb": (
        "Track C: 2-Node OAT-Water Ext.",
        "Submit (Extension)",
        "TwoNodeOATWaterPolicy: Nâng hot_water_active +20 K (340 K) khi outside_ema < 0°C giải quyết bão hòa dàn sưởi",
        "+0.01849 Dev (3/14/1, 2.53 ms) | +0.14449 OOD (denver_1 +1.580)",
        "Pending LB",
        "Final (Best 30d CRN)",
    ),
    # 6 Historical Archived notebooks in Git
    "run_hierarchical_ppo_crown_v6_3fold_ensemble_kaggle.ipynb": (
        "Track D: Hierarchical SMDP",
        "Train / Eval",
        "Thử nghiệm ensemble 3-Fold cho SMDP v5 trên Crown v6 (đã lưu trữ trong git)",
        "Đã gộp/dọn sau khi chốt nhánh SMDP v5 chính",
        "—",
        "Archived (Git History)",
    ),
    "run_hierarchical_ppo_crown_v6_value_mpc_3fold_kaggle.ipynb": (
        "Track D: Value-Guided MPC",
        "Train / Eval",
        "Thử nghiệm 3-Fold Value-Guided MPC trên Crown v6 (đã lưu trữ trong git)",
        "Chuyển hướng sang 2-Node Closed-Form Dispatch",
        "—",
        "Archived (Git History)",
    ),
    "run_hierarchical_ppo_crown_v6_value_mpc_kaggle.ipynb": (
        "Track D: Value-Guided MPC",
        "Train / Eval",
        "Huấn luyện Value-Guided MPC trên Crown v6 (đã lưu trữ trong git)",
        "Chuyển hướng sang 2-Node Closed-Form Dispatch",
        "—",
        "Archived (Git History)",
    ),
    "submit_nextgen_crown_v6_value_mpc_inference_only.ipynb": (
        "Track D: Value-Guided MPC",
        "Submit",
        "Bản đóng gói suy luận Value-Guided MPC trên Crown v6 (chưa nộp LB, đã lưu trữ)",
        "Không vượt được nhánh 2-Node 3D Dispatch",
        "—",
        "Archived (Git History)",
    ),
    "verify_tv_value_mpc_kaggle.ipynb": (
        "Track D: Value-Guided MPC",
        "Verify",
        "Kiểm chứng Value-Guided MPC theo biến thiên thời gian (đã lưu trữ trong git)",
        "Đánh giá nội bộ",
        "—",
        "Archived (Git History)",
    ),
    "verify_value_mpc_base_kaggle.ipynb": (
        "Track D: Value-Guided MPC",
        "Verify",
        "Kiểm chứng nền Value-Guided MPC (đã lưu trữ trong git)",
        "Đánh giá nội bộ",
        "—",
        "Archived (Git History)",
    ),
}


def get_all_notebooks():
    res = subprocess.run(
        ["git", "log", "--all", "--pretty=format:", "--name-only", "--", "*.ipynb"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    paths = sorted({ln.strip().replace("\\", "/") for ln in res.stdout.splitlines() if ln.strip().endswith(".ipynb")})
    # Also add any untracked/local current ipynb just in case
    for p in ROOT.rglob("*.ipynb"):
        s = p.relative_to(ROOT).as_posix()
        if ".venv" in s or ".git/" in s:
            continue
        if s not in paths:
            paths.append(s)
    paths = sorted(set(paths))

    records = []
    for rel in paths:
        commit_hash, git_date, author = git_info_for_file(rel)
        cells_str, md_title = inspect_ipynb(rel)
        exists = (ROOT / rel).exists()
        if rel in CURATED:
            track, nb_type, goal, internal_res, lb, status = CURATED[rel]
        else:
            track = "Other / Experiment"
            nb_type = "Submit" if "submit" in rel.lower() else ("Verify" if "verify" in rel.lower() else "Train / Eval")
            goal = md_title or f"Notebook thực nghiệm {pathlib.Path(rel).stem}"
            internal_res = "—"
            lb = "—"
            status = "Kept" if exists else "Archived (Git History)"
        records.append({
            "date": git_date,
            "track": track,
            "type": nb_type,
            "filename": pathlib.Path(rel).name,
            "path": rel,
            "author": author,
            "cells": cells_str,
            "goal": goal,
            "internal": internal_res,
            "lb": lb,
            "status": status,
            "commit": commit_hash,
            "exists": exists,
        })
    # Sort chronologically by date, then track, then filename
    records.sort(key=lambda r: (r["date"] if r["date"] != "—" else "9999-99-99", r["track"], r["filename"]))
    return records


def load_submissions():
    rows = []
    if SUBMISSIONS_CSV.exists():
        with SUBMISSIONS_CSV.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    # Append latest TwoNodeOATWaterPolicy extension matching PDF Table 12
    rows.append({
        "milestone_id": "M30 (Ext.)",
        "date_approx": "2026-12-13",
        "phase_track": "Track C: 2-Node OAT-Water Ext.",
        "version_name": "TwoNodeOATWaterPolicy (W_p20_o0: +20K hot_water_active when outside_ema < 0C)",
        "primary_authors": "meoluoi",
        "file_or_notebook": "experiment_logs/exp_dual_track_20261212/notebooks/submit_two_node_oat_water_w20_o0.ipynb",
        "commit_or_kaggle_ref": "a1c5faf",
        "internal_eval_protocol": "18x30d Dev + 12x30d Unseen OOD (CRN)",
        "internal_score": "+0.01849 Dev (3/14/1, 2.53 ms) | +0.14449 OOD (denver_1 +1.580)",
        "public_lb_score": "Pending LB",
        "status_and_key_insight": "Giải quyết bão hòa dàn sưởi dưới 0C bằng cách nâng nước nóng lên 340K; giữ nguyên 14/18 tòa ấm/ôn hòa (0.00000)",
    })
    return rows


def style_header_row(ws, row_idx, ncols, fill_hex="1F4E78"):
    fill = PatternFill("solid", fgColor=fill_hex)
    font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    ws.row_dimensions[row_idx].height = 28
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row_idx, column=c)
        cell.fill = fill
        cell.font = font
        cell.alignment = align
        cell.border = border


def status_fill(status: str):
    s = status.lower()
    if "final" in s or "best" in s:
        return PatternFill("solid", fgColor="E2EFDA")  # soft green
    if "negative" in s or "rejected" in s or "overfit" in s:
        return PatternFill("solid", fgColor="FCE4D6")  # soft red/orange
    if "archived" in s:
        return PatternFill("solid", fgColor="EDEDED")  # light gray
    if "submitted" in s:
        return PatternFill("solid", fgColor="DDEBF7")  # soft blue
    return PatternFill("solid", fgColor="FFF2CC") if "ablation" in s or "superseded" in s else None


def build_workbook():
    records = get_all_notebooks()
    submissions = load_submissions()

    wb = openpyxl.Workbook()
    thin = Side(style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    base_font = Font(name="Calibri", size=10)
    bold_font = Font(name="Calibri", size=10, bold=True)
    title_font = Font(name="Calibri", size=14, bold=True, color="1F4E78")
    sec_font = Font(name="Calibri", size=11, bold=True, color="1F4E78")

    # ==========================================================
    # SHEET 1: Summary_Dashboard
    # ==========================================================
    ws1 = wb.active
    ws1.title = "Summary_Dashboard"
    ws1.views.sheetView[0].showGridLines = True

    ws1["A1"] = "DANH MỤC TỔNG HỢP NOTEBOOK DỰ ÁN SMART BUILDINGS CONTROL (NHÓM 16 — INT3405E2___ML_TNP)"
    ws1["A1"].font = title_font
    ws1.merge_cells("A1:F1")
    ws1.row_dimensions[1].height = 28

    ws1["A2"] = "Thành viên: Đinh Quang Tuân (24021654) | Hoàng Đức Nhuận (24021590) | Nguyễn Duy Phong (24020269)"
    ws1["A2"].font = Font(name="Calibri", size=10, italic=True, color="404040")
    ws1.merge_cells("A2:F2")

    n_total = len(records)
    n_active = sum(1 for r in records if r["exists"])
    n_arch = n_total - n_active

    # KPI Summary
    ws1["A4"] = "1. THỐNG KÊ TỔNG QUAN"
    ws1["A4"].font = sec_font
    kpis = [
        ("Chỉ số", "Giá trị", "Ghi chú"),
        ("Tổng số Notebook duy nhất toàn dự án", n_total, "Bao phủ toàn bộ quá trình nghiên cứu & kiểm chứng"),
        ("Notebook hiện có trên nhánh main", n_active, "Sẵn sàng chạy lại / kiểm tra trực tiếp trong repo"),
        ("Notebook lịch sử đã lưu trữ (Git History)", n_arch, "Các thử nghiệm Value-MPC & 3-Fold Ensemble cũ"),
        ("Tổng số cột mốc chính (Kaggle & Internal)", len(submissions), "Từ M01 (~0.01000) đến M29 (0.00931) + M30 OATWater"),
        ("Điểm Public LB tốt nhất (Best SOTA)", "0.00931", "TwoNodeDispatchPolicy (giảm -6.90% so với starter)"),
    ]
    for i, row in enumerate(kpis, start=5):
        for j, val in enumerate(row, start=1):
            c = ws1.cell(row=i, column=j, value=val)
            c.font = bold_font if j == 1 else base_font
            c.border = border
            c.alignment = Alignment(vertical="center", horizontal="center" if j == 2 else "left", wrap_text=True)
    style_header_row(ws1, 5, 3)

    # Breakdown by Track
    row_ptr = 13
    ws1.cell(row=row_ptr, column=1, value="2. PHÂN BỔ NOTEBOOK THEO GIAI ĐOẠN / TRACK").font = sec_font
    row_ptr += 1
    ws1.cell(row=row_ptr, column=1, value="Giai đoạn / Track")
    ws1.cell(row=row_ptr, column=2, value="Số lượng")
    ws1.cell(row=row_ptr, column=3, value="Tỷ lệ (%)")
    style_header_row(ws1, row_ptr, 3)
    by_track = Counter(r["track"] for r in records)
    for tr, cnt in by_track.most_common():
        row_ptr += 1
        ws1.cell(row=row_ptr, column=1, value=tr).font = base_font
        ws1.cell(row=row_ptr, column=2, value=cnt).alignment = Alignment(horizontal="center")
        ws1.cell(row=row_ptr, column=3, value=f"{cnt/n_total*100:.1f}%").alignment = Alignment(horizontal="center")
        for j in range(1, 4):
            ws1.cell(row=row_ptr, column=j).border = border

    # Breakdown by Type
    row_ptr += 2
    ws1.cell(row=row_ptr, column=1, value="3. PHÂN BỔ THEO LOẠI NOTEBOOK").font = sec_font
    row_ptr += 1
    ws1.cell(row=row_ptr, column=1, value="Loại Notebook")
    ws1.cell(row=row_ptr, column=2, value="Số lượng")
    ws1.cell(row=row_ptr, column=3, value="Tỷ lệ (%)")
    style_header_row(ws1, row_ptr, 3)
    by_type = Counter(r["type"] for r in records)
    for tp, cnt in by_type.most_common():
        row_ptr += 1
        ws1.cell(row=row_ptr, column=1, value=tp).font = base_font
        ws1.cell(row=row_ptr, column=2, value=cnt).alignment = Alignment(horizontal="center")
        ws1.cell(row=row_ptr, column=3, value=f"{cnt/n_total*100:.1f}%").alignment = Alignment(horizontal="center")
        for j in range(1, 4):
            ws1.cell(row=row_ptr, column=j).border = border

    # Breakdown by Member
    row_ptr += 2
    ws1.cell(row=row_ptr, column=1, value="4. PHÂN BỔ NOTEBOOK THEO THÀNH VIÊN CHÍNH").font = sec_font
    row_ptr += 1
    ws1.cell(row=row_ptr, column=1, value="Thành viên")
    ws1.cell(row=row_ptr, column=2, value="Số Notebook")
    ws1.cell(row=row_ptr, column=3, value="Tỷ lệ (%)")
    style_header_row(ws1, row_ptr, 3)
    by_author = Counter(r["author"] for r in records)
    for au, cnt in by_author.most_common():
        row_ptr += 1
        ws1.cell(row=row_ptr, column=1, value=au).font = base_font
        ws1.cell(row=row_ptr, column=2, value=cnt).alignment = Alignment(horizontal="center")
        ws1.cell(row=row_ptr, column=3, value=f"{cnt/n_total*100:.1f}%").alignment = Alignment(horizontal="center")
        for j in range(1, 4):
            ws1.cell(row=row_ptr, column=j).border = border

    ws1.column_dimensions["A"].width = 46
    ws1.column_dimensions["B"].width = 16
    ws1.column_dimensions["C"].width = 58

    # ==========================================================
    # SHEET 2: All_Notebooks (97 rows, NO hyperlinks!)
    # ==========================================================
    ws2 = wb.create_sheet("All_Notebooks")
    headers2 = [
        "STT",
        "Ngày (Git)",
        "Giai đoạn / Track",
        "Loại Notebook",
        "Tên File (.ipynb)",
        "Đường dẫn trong Repo",
        "Tác giả chính",
        "Số Cell (Code/MD)",
        "Mục tiêu & Thay đổi cốt lõi",
        "Kết quả nội bộ (CRN / OOF)",
        "Public LB",
        "Trạng thái",
        "Commit",
    ]
    ws2.append(headers2)
    style_header_row(ws2, 1, len(headers2))
    ws2.freeze_panes = "A2"
    ws2.auto_filter.ref = f"A1:{get_column_letter(len(headers2))}{len(records)+1}"

    for idx, r in enumerate(records, start=1):
        row_vals = [
            idx,
            r["date"],
            r["track"],
            r["type"],
            r["filename"],
            r["path"],
            r["author"],
            r["cells"],
            r["goal"],
            r["internal"],
            r["lb"],
            r["status"],
            r["commit"],
        ]
        ws2.append(row_vals)
        row_num = idx + 1
        fill = status_fill(r["status"])
        for col_idx in range(1, len(headers2) + 1):
            c = ws2.cell(row=row_num, column=col_idx)
            c.font = bold_font if col_idx == 5 else base_font
            c.border = border
            if fill:
                c.fill = fill
            align_h = "center" if col_idx in (1, 2, 8, 11, 13) else "left"
            c.alignment = Alignment(horizontal=align_h, vertical="center", wrap_text=True)

    widths2 = [6, 12, 26, 18, 42, 48, 28, 16, 52, 42, 13, 22, 10]
    for i, w in enumerate(widths2, start=1):
        ws2.column_dimensions[get_column_letter(i)].width = w

    # ==========================================================
    # SHEET 3: Kaggle_Submissions (M01-M30)
    # ==========================================================
    ws3 = wb.create_sheet("Kaggle_Submissions")
    headers3 = [
        "Mã Mốc",
        "Ngày",
        "Nhánh / Track",
        "Tên Phiên bản",
        "Tác giả chính",
        "Notebook / File Đại diện",
        "Commit / Kaggle Ref",
        "Giao thức Đánh giá Nội bộ",
        "Điểm Nội bộ Đã Kiểm chứng",
        "Public LB (↓)",
        "Insight & Quyết định Chính",
    ]
    ws3.append(headers3)
    style_header_row(ws3, 1, len(headers3), fill_hex="2F5597")
    ws3.freeze_panes = "A2"
    ws3.auto_filter.ref = f"A1:{get_column_letter(len(headers3))}{len(submissions)+1}"

    for idx, s in enumerate(submissions, start=1):
        row_vals = [
            s["milestone_id"],
            s["date_approx"],
            s["phase_track"],
            s["version_name"],
            s["primary_authors"],
            s["file_or_notebook"],
            s["commit_or_kaggle_ref"],
            s["internal_eval_protocol"],
            s["internal_score"],
            s["public_lb_score"],
            s["status_and_key_insight"],
        ]
        ws3.append(row_vals)
        row_num = idx + 1
        lb_val = s["public_lb_score"]
        fill = None
        if lb_val in ("0.00931", "0.00957", "Pending LB"):
            fill = PatternFill("solid", fgColor="E2EFDA")
        elif "Not Submitted" in lb_val and ("Negative" in s["version_name"] or "World Model" in s["phase_track"] or "v4" in s["version_name"]):
            fill = PatternFill("solid", fgColor="FCE4D6")
        elif lb_val.startswith("0.00"):
            fill = PatternFill("solid", fgColor="DDEBF7")
        for col_idx in range(1, len(headers3) + 1):
            c = ws3.cell(row=row_num, column=col_idx)
            c.font = bold_font if col_idx in (1, 10) else base_font
            c.border = border
            if fill:
                c.fill = fill
            c.alignment = Alignment(horizontal="center" if col_idx in (1, 2, 10) else "left", vertical="center", wrap_text=True)

    widths3 = [12, 12, 24, 38, 22, 42, 22, 32, 40, 20, 52]
    for i, w in enumerate(widths3, start=1):
        ws3.column_dimensions[get_column_letter(i)].width = w

    # ==========================================================
    # SHEET 4: By_Member
    # ==========================================================
    ws4 = wb.create_sheet("By_Member")
    headers4 = [
        "Thành viên",
        "STT",
        "Ngày (Git)",
        "Giai đoạn / Track",
        "Loại Notebook",
        "Tên File (.ipynb)",
        "Đường dẫn trong Repo",
        "Mục tiêu & Đóng góp chính",
        "Public LB",
        "Trạng thái",
    ]
    ws4.append(headers4)
    style_header_row(ws4, 1, len(headers4), fill_hex="385723")
    ws4.freeze_panes = "A2"

    grouped = defaultdict(list)
    for r in records:
        grouped[r["author"]].append(r)

    row_num = 2
    member_order = [
        "Đinh Quang Tuân (24021654)",
        "Hoàng Đức Nhuận (24021590)",
        "Nguyễn Duy Phong (24020269)",
    ]
    extra_members = [m for m in grouped if m not in member_order]
    for mem in member_order + extra_members:
        for i, r in enumerate(grouped[mem], start=1):
            ws4.append([
                mem,
                i,
                r["date"],
                r["track"],
                r["type"],
                r["filename"],
                r["path"],
                r["goal"],
                r["lb"],
                r["status"],
            ])
            fill = status_fill(r["status"])
            for col_idx in range(1, len(headers4) + 1):
                c = ws4.cell(row=row_num, column=col_idx)
                c.font = bold_font if col_idx in (1, 6) else base_font
                c.border = border
                if fill:
                    c.fill = fill
                c.alignment = Alignment(horizontal="center" if col_idx in (2, 3, 9) else "left", vertical="center", wrap_text=True)
            row_num += 1

    ws4.auto_filter.ref = f"A1:{get_column_letter(len(headers4))}{row_num-1}"
    widths4 = [28, 6, 12, 26, 18, 42, 46, 52, 13, 22]
    for i, w in enumerate(widths4, start=1):
        ws4.column_dimensions[get_column_letter(i)].width = w

    wb.save(OUT_XLSX)
    print(f"[OK] Saved {OUT_XLSX} with {n_total} notebooks ({n_active} active + {n_arch} archived) and {len(submissions)} milestones.")


if __name__ == "__main__":
    build_workbook()
