# Notebooks Thực Nghiệm Stage 2, Reward & Wave 3 — `meoluoi3` (`@brea_d`)

Thư mục này lưu toàn bộ các notebook huấn luyện, ablation và inference của `meoluoi3` (tách riêng để không ghi đè các file gốc ở thư mục root của repo). Chi tiết kết quả xem tại [`../EXPERIMENTS.md`](../EXPERIMENTS.md).

## Danh Sách Notebook

### Wave 2b & Wave 3 (Nền `EmptyDay` / `Stage 1 11D`)
- `run4_brea_d_upgraded.ipynb` (`Run 4a` / `4b`): Soft-Margin Shield `0.05` + bỏ `LayerNorm` Actor (`DAWN`) + mở giới hạn kênh nước (`unc_water = 1.0`) + Multi-Weather Pilot (**LB `0.00998`**).
- `run5a_softshield_actorLN.ipynb` (`Run 5a`): Ablation giữ lại `LayerNorm` trên Actor (`+0.0001`).
- `run5b_linear_residual_baseline.ipynb` (`Run 5b`): Ablation thay `Spline-Warp` bằng cộng tuyến tính `a_base + Δa` (`-0.0043`).
- `run6a_full_3papers_pareto015.ipynb` (`Run 6a`): Ablation `Soft-Margin Shield = 0.15` + `dawn_diagnostics.json`.
- `run6b_wave3_stage1_plus_stage2.ipynb` (`Run 6b`): Ghép tầng `Stage 1 + Stage 2` với MRO Parity `0.00000000` (**LB `0.00997`**).

### Wave 4 & Wave 5 (Reward Shaping & Co-Adapted Replay)
- `run7a_overnight_reward_insights.ipynb` (`Run 7a`): So sánh `Counterfactual Δr` vs `2× Asymmetric` vs `Pure BC`.
- `run7b_overnight_true_wave3_coadapt.ipynb` (`Run 7b`): Thu replay trực tiếp trên `Stage 1` (`Material-Balanced 3-Fold`) + kiểm thử `6 ngày` (`1728` bước).

### Wave 6 (`Enrichment v2` `17D/12D-13D`, `LOOCV-6` & `BOPTEST`)
- `run8a_enriched_loocv6_wave3.ipynb` (`Run 8a` — **Kỷ lục hiện tại, OOF `-4.8782`**): `17D` Stage 1 `7 ngày` + `6-Fold LOOCV` + `ChannelAwareSplineWarp` + `Demand Water Shield` + `Water-Only` (`17/13/0`).
- `run8b_enriched_crossweather_boptest_reward.ipynb` (`Run 8b`): `Cross-Weather 48` (có `minneapolis`) + phân rã `BOPTEST` + `3 Seeds (42, 123, 2026)` + Ablation `EPI_PENALTY = 0.0`.
- `run9a_loocv6_alpha_sweep_5day_rl.ipynb` (`Run 9a`): Quét `alpha_nn` cho `17D` + replay `5 ngày` (`1440` bước) + `IQL_TAU 0.70 vs 0.80`.
- `run9b_climate_gated_and_30day_eval.ipynb` (`Run 9b`): `IQL_TAU` sensitivity (`0.60/0.70/0.80`) + `Climate-Adaptive Gating` + đánh giá chuẩn `30 ngày` (`8640` bước).

### Inference-Only Submission Notebooks
- `submit_run4a_inference_only.ipynb`: Submit `Run 4a` (3-Fold).
- `submit_run6b_wave3_inference_only.ipynb`: Submit `Run 6b` (3-Fold Stage 1 + Stage 2).
- `submit_run8_enriched_wave3_inference_only.ipynb`: Submit `Run 8a` (6-Fold) / `Run 8b` (3-Fold) / `Run 9a-9b`.
- `run_all_stage0_stage2.ipynb`: Notebook gộp Stage 0–2 bản đầu.
