# Nhật ký thử nghiệm đêm 10-11/12/2026 (`exp_overnight_20261211`)

| Giờ (+07) | Bước | Cấu hình / file | Tập test | Tóm tắt kết quả | Trạng thái |
|---|---|---|---|---|---|
| 00:17 | Step 0 | Kiểm tra môi trường | Git, Kaggle CLI, Opus 5.5, Fable 5.1 | Git sạch `285f552`, còn `2` slot UTC, `fallbackUsed=false` | PASS |
| 00:30 | Step 0 | `build_ood_12x30d.py` | `12x30d` OOD | `6` tòa tự sinh (`53-125` zone), `6` lạnh + `6` nóng, `2` ASHP, smoke-test OK | PASS (LOCKED) |
| 01:03 | Step 1 | `run_discovery_7d.py` | `12x7d` + `6x5d` Oracle | Oracle 5d `+0.188..+0.860/scen`; `B2/fb2` recall `0.0%`; `action_t` giảm `13-18%` MAE; lưu `oof_traj_7d.npz` | PASS |
| 01:18 | Step 2 | `eval_oof_ml_metrics.py` | `oof_traj_7d.npz` (3/3 Fold) | `Lag-Aligned 2R2C` thắng `t-1` trên 12/12 kịch bản (tới `-41%` 3-step MAE); lọc Bayes bảo toàn tổng thắng uniform 3/3 Fold | PASS (ML OOF) |
| 01:52 | Step 2 | `prewarm_tier2_base.py` | `18x30d` Base (`gateway`) | Cache xong 18/18 kịch bản `CrownV6_Base_0RL` 30d (`results/base_tier2_18x30d.csv`) | PASS |
| 02:05 | Step 3 | `BranchB_CleanSlate_v1` | Canary `8x7d` | `mean_dR=-7548.85`, `sum_dCmf=-97570.61` (lỗi thiếu lưu lượng quạt ở tải thấp) | DROPPED |
| 02:05-02:52 | Step 3 | `BranchA_WM_v1..v8` | Canary `8x7d` | Tăng dần từ `-0.98244` (`v1`) lên `+0.00768`, `sum_dCmf=+0.59264` (`v8`) | REFINED |
| 02:35 | Step 3 | Đo trễ trực tiếp | `B1/phx5` + `B2/fb2` | Xác nhận `corr(counts[2:], gt_sum[:-2])==1.0`; `applied[-2] + prev-older` cho `SNR=+30.01` (`94.9%` hit) so với `-0.42` | KEY INSIGHT |
| 03:12 | Step 3 | `BranchA_WM_v8` | Tier 1 `30x7d` | `mean_dR=-0.03835`, `6W/24L`, `sum_dCmf=-0.50688`, `B4/fb4=-0.65317` | FAIL GATE 1 |
| 03:19 | Step 3 | `BranchA_Final_v1` | Canary `8x7d` | `mean_dR=+0.01499`, `5W/3L`, `sum_dCmf=+0.64809`, `B7/fb7=+0.19608` | PROMOTED -> TIER 1 |
| 03:24 | Step 3 | `BranchA_Final_noGamma` | Canary `8x7d` | `mean_dR=+0.01490`, `5W/3L`, `sum_dCmf=+0.64812` | ABLATION |
| 03:29 | Step 3 | `BranchA_Final_occ8` | Canary `8x7d` | `mean_dR=-0.01570`, `2W/4L`, `sum_dCmf=+0.28041` (`B7/fb7=-0.10123`) | ABLATION |
| 03:49 | Step 3 | `BranchA_Final_v1` | Tier 1 `30x7d` | `mean_dR=+0.00005`, `11W/15L`, `sum_dCmf=+0.61204`, `min_dCmf=-0.03575`, Folds `{0:+0.01612, 1:-0.00208, 2:-0.01389}` | FAIL GATE 1 |
| 03:56 | Step 4 | `BranchA_Abl_noRev` | Canary `8x7d` | `mean_dR=+0.09169`, `8W/0L`, `min=+0.00014`, `sum_dCmf=+0.69811`, `min_dCmf=-0.00447` | ABLATION (`tau_rev=999`) |
| 04:01 | Step 4 | `BranchA_Sens_revM10` | Canary `8x7d` | `mean_dR=+0.01841`, `5W/3L`, `sum_dCmf=+0.69495` | SENSITIVITY (`-10%`) |
| 04:06 | Step 4 | `BranchA_Sens_revP10` | Canary `8x7d` | `mean_dR=+0.01543`, `5W/3L`, `sum_dCmf=+0.64818` | SENSITIVITY (`+10%`) |
| 04:17 | Step 4 | `BranchA_Final_v1` | Stress `3x30d` (`gateway`) | `B7/fb7=-0.53990` (`W1:+0.2261`, `W2..4:-0.7660`, `dCmf=+0.48147`), `B5/dv3=-0.03592`, `B2/fb2=-0.00138` | WEEK 2-4 DRIFT |
| 04:21 | Step 5 | `build_and_verify_e2e.py` | Gate 4 E2E + Gate 5 | `nbclient 288` `25.5s` `1030B`, Day-4 harness `1.68-4.22 ms/step`, `sha256` OK, `0` PyTorch/sklearn, `7` params | PASS GATE 4+5 (0-SUBMIT) |
