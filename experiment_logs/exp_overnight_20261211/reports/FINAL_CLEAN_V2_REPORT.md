# Báo cáo thực nghiệm đêm 10-11/12/2026 (`exp_overnight_20261211`)

## Tóm tắt

Đợt chạy đêm này kiểm tra xem liệu việc sửa lệch pha cảm biến và thêm bộ lọc chiếm dụng kết hợp mô hình nhiệt hộp xám `2R2C` (grey-box World Model học online bằng số học đơn giản, không dùng mạng neural) có cải thiện được `CrownV6_Base_0RL` hay không. Kết quả đo trực tiếp trên simulator cho thấy `corr(counts[2:], gt_sum[:-2]) = 1.0` (`max_abs_diff = 0.0`), tức cả cảm biến nhiệt độ phòng lẫn `obs['num_occupants']` đều trễ 1 bước trong wrapper môi trường. Khi ghép đúng pha `applied[-2] + prev - older` trên `building_train_1/phoenix_5`, tỷ số tín hiệu trên nhiễu (SNR) của bộ lọc chiếm dụng đạt `+30.01` với `94.9%` `top-m hit rate`, còn nếu ghép lệch `applied[-1]` thì chỉ đạt `-0.42` (`4.5%`). Trên bộ quỹ đạo `oof_traj_7d.npz`, mô hình nhiệt `Lag-Aligned 2R2C` giảm sai số dự báo MAE 1-step và 3-step trên cả 12/12 kịch bản (giảm tới `-41%` ở 3-step MAE trên `B8/fairbanks_8`), còn bộ lọc `CausalBayesianOccFilter` vượt baseline `legacy_uniform` về F1 trên cả 3/3 Fold. Đo trần cơ hội Afternoon-Only Oracle (`>= 13:00`, 5 ngày) cho thấy dư địa tiết kiệm nằm trong khoảng `+0.188` đến `+0.860` điểm mỗi kịch bản.

Khi đưa vào điều khiển khép kín, nhánh `Branch B` (`code/branch_b_cleanslate_policy.py`, `CleanSlateWMDispatchPolicy`) tự viết lại từ đầu bị tụt nặng (`-7548.85`) do thiếu điều phối quạt và van nền ở tải thấp nên bị loại ngay. Nhánh `Branch A` (`code/branch_a_wm_occ_policy.py`, `BranchAWMFinalPolicy`) kế thừa thân điều khiển của `NextGenCrownV6Policy`, giữ mô hình nhiệt `2R2C` online sẵn có và thêm 7 siêu tham số toàn cục gồm tự thu hồi buổi chiều từ phần dư `+70 W`, hiệu chuẩn sớm `occ_min_samples=4`, và chuẩn hóa trọng số `comfort_cost` theo `1/max(N_t, N_0)` và `K`-AHU. Bản này đạt `+0.01499` trên Canary `8x7d` (`5W/3L`, `sum_dCmf = +0.64809`), nhưng sang Tier 1 `30x7d` chỉ còn `+0.00005` (`sum_dCmf = +0.61204`, Fold `0: +0.01612`, `1: -0.00208`, `2: -0.01389`) nên chưa đạt điều kiện qua Gate 1. Bản ablation tắt tự thu hồi `BranchA_Abl_noRev` (`tau_rev=999.0`) đạt `8W/0L` (`+0.09169`, `sum_dCmf = +0.69811`) trên Canary `8x7d`, còn khi kiểm tra `BranchA_Final_v1` trên Stress `3x30d` thì thấy bị tụt từ tuần 2 đến tuần 4 trên `B7/fb7` (Tuần 1 `+0.2261`, Tuần 2-4 `-0.7660`). Dù phần đóng gói E2E (`nbclient 288` bước hết `25.5s`, tạo `submission.parquet` `1030` bytes, tốc độ `1.68-4.22 ms/step`, `0` PyTorch/sklearn) và kiểm tra 7 tham số đều đạt, chúng tôi dừng không nộp (`0/2` slot Kaggle) và giữ nguyên tập OOD `12x30d` chưa mở.

## Tổng hợp theo 3 nhóm (`INT3405E 2`)

| Nhóm | Lý thuyết và huấn luyện | Kiến trúc và phân tích | Dữ liệu và đặc trưng | Tốc độ và kiểm định |
|---|---|---|---|---|
| Model | Mô hình nhiệt `Lag-Aligned 2R2C` + `CausalBayesianOccFilter` (bảo toàn tổng $\sum_z \hat{n}_z = N_t$) + tự thu hồi `+70 W` + `1/max(N_t, N_0)` và `K`-AHU | MAE 1-step và 3-step giảm trên 12/12 kịch bản (tới `-41%`); F1 vượt uniform trên 3/3 Fold | Xác nhận độ trễ wrapper 1 bước: `corr(counts[2:], gt_sum[:-2]) = 1.0`; `0` bức xạ mặt trời | Căn đúng pha `applied[-2] + prev - older`: `SNR = +30.01` (`94.9%` hit) so với `-0.42` (`applied[-1]`) |
| Data | `oof_traj_7d.npz` (`12x7d`, 3/3 Fold) + Canary `8x7d` + `18x30d` Base (`gateway.py`) + OOD `12x30d` khóa kín (`2` `ASHP`) | Afternoon Oracle 5d: `+0.188..+0.860/scen`; `B2/fb2` recall cũ `0.0%`; `B7/fb7` mất `-0.427` prod chiều | Lọc nhiễu `num_occupants` an toàn int/float; loại feature `solar` giả | Stress `3x30d`: `B7/fb7` `+0.2261` W1, `-0.7660` W2-4 nên chặn nộp Gate 1 (`+0.00005` `30x7d`) |
| Speed và gọn nhẹ | `0` PyTorch, `0` pickle `sklearn`, `0` `import sklearn` lúc inference, `7` siêu tham số toàn cục | Đạt E2E (`nbclient 288` bước, `25.5s`, `1030B` parquet) | Day-4 harness (`1152` bước `B2/fb2`, `B7/fb7`, `ASHP`, tiêm `NaN`) `0` lỗi | `1.68-4.22 ms/step` (`< 5.0 ms/step`); giữ `0/2` slot Kaggle và chưa mở OOD `12x30d` |

## Kết quả đo thực chứng và kiểm định ML độc lập (3/3 Fold)

### Đo trần cơ hội và lỗi pha wrapper (`code/run_discovery_7d.py`)

So với `CrownV6_Base_0RL` trong 5 ngày (`1,440` bước) chỉ xét khung giờ chiều `>= 13:00`:
- `B7/fairbanks_7`: `+0.8597` (`dCmf = +0.4423`, legacy recall `0.125`, `fp = 29`)
- `B1/fairbanks_1`: `+0.7321` (`dCmf = +0.1937`, legacy recall `0.035`, `fp = 8`)
- `B2/fairbanks_2`: `+0.5992` (`dCmf = -0.0633`, legacy recall `0.000`, `0/13,184`)
- `B8/fairbanks_8`: `+0.5841` (`dCmf = -0.0267`, legacy recall `0.038`)
- `B5/denver_3`: `+0.3032` (`dCmf = -0.0051`, legacy recall `0.119`)
- `B4/denver_2`: `+0.1879` (`dCmf = -0.0113`, legacy recall `0.283`)

Phép đo độ trễ cảm biến (`task-1773`, `task-1781`) cho `corr(counts[2:], gt_sum[:-2]) = 1.0`, chứng minh `obs_{t+1}` phản ánh trạng thái bước `t-1` và `counts` trễ 1 bước theo `t-2`. Nhờ căn lại pha này, `applied[-2] + prev - older` đạt `SNR = +30.01` (`94.9%` hit rate) trên `B1/phx5` và `SNR = +6.64` trên `B2/fb2`.

### Kiểm định mô hình ML ngoài mẫu (`code/eval_oof_ml_metrics.py`, `oof_traj_7d.npz`)

Mô hình nhiệt `2R2C` dùng đúng pha `action_t` giảm cả 1-step lẫn 3-step `T_{t+k}` MAE trên toàn bộ 12/12 kịch bản so với `action_{t-1}`:
- `B8/fairbanks_8`: 1-step `0.00721` so với `0.00934` (`-22.8%`), 3-step `0.01318` so với `0.02241` (`-41.2%`)
- `B1/phoenix_5`: 1-step `0.00467` so với `0.00542`, 3-step `0.01131` so với `0.01459` (`-22.5%`)
- `B7/fairbanks_7`: 1-step `0.00391` so với `0.00439`, 3-step `0.00803` so với `0.01052` (`-23.7%`)

Bộ lọc chiếm dụng Bayes bảo toàn tổng người vượt `legacy_uniform` khi xét `cmode > 0.5 & hod >= 13:00`:
- Fold 0 (`n = 54,000`): F1 `0.7856` so với `0.7821` (Brier `0.1803` so với `0.1811`; tại `tau = 0.80` đạt Precision `0.8595`, Recall `0.4852`)
- Fold 1 (`n = 118,080`): F1 `0.7163` so với `0.7068` (tại `tau = 0.80` đạt Precision `0.7253`, Recall `0.4481`)
- Fold 2 (`n = 60,480`): F1 `0.7905` so với `0.7835` (tại `tau = 0.80` đạt Precision `0.8321`, Recall `0.4779`)

## Kết quả đấu loại, ablation, sensitivity và stress 30 ngày

| Nhánh / cấu hình | Tập kiểm thử | `mean_dR` | `W / L` | `sum_dCmf` | `min_dCmf` | Nhận xét |
|---|---|---:|---:|---:|---:|---|
| `BranchB_CleanSlate_v1` | Canary `8x7d` | `-7548.85` | `0 / 8` | `-97570.61` | `-49840.44` | Loại vì thiếu điều phối quạt nền ở tải thấp |
| `BranchA_WM_v1 -> v8` | Canary `8x7d` | `-0.982 -> +0.00768` | `0/8 -> 3/5` | `-12.21 -> +0.59264` | `-5.18 -> -0.00870` | Cải thiện dần nhưng `v8` rớt `30x7d` (`-0.03835`) |
| `BranchA_Final_v1` | Canary `8x7d` | `+0.01499` | `5 / 3` | `+0.64809` | `-0.03575` | Thắng `B7/fb7 +0.19608`, `B1/fb1 +0.01587` |
| `BranchA_Final_noGamma` (`gamma_occ=0`) | Canary `8x7d` | `+0.01490` | `5 / 3` | `+0.64812` | `-0.03575` | `gamma_occ=0.25` giữ nguyên phần lợi |
| `BranchA_Final_occ8` (`occ_min_samples=8`) | Canary `8x7d` | `-0.01570` | `2 / 4` | `+0.28041` | `-0.00030` | Mất `B7/fb7` (`-0.10123`) |
| `BranchA_Abl_noRev` (`tau_rev=999.0`) | Canary `8x7d` | `+0.09169` | `8 / 0` | `+0.69811` | `-0.00447` | Tắt thu hồi thắng sạch; `tau_rev=0.45` quá nhạy trên `B1/B7` |
| `BranchA_Sens_revM10` (`tau_rev=0.405`) | Canary `8x7d` | `+0.01841` | `5 / 3` | `+0.69495` | `-0.00136` | Sensitivity `-10%` |
| `BranchA_Sens_revP10` (`tau_rev=0.495`) | Canary `8x7d` | `+0.01543` | `5 / 3` | `+0.64818` | `-0.03575` | Sensitivity `+10%` |
| `BranchA_Final_v1` | Tier 1 `30x7d` | `+0.00005` | `11 / 15` | `+0.61204` | `-0.03575` | Rớt Gate 1 (`F0:+0.01612, F1:-0.00208, F2:-0.01389`) |
| `BranchA_Final_v1` | Stress `3x30d` (`gateway`) | `-0.19240` | `0 / 3` | `+0.49005` | `+0.00262` | `B7/fb7` W1 `+0.2261`, W2-4 `-0.7660` (tụt dài hạn) |

## Trạng thái các cổng kiểm định và việc cần làm tiếp

1. Gate 1 (`30x7d` + OOF ML): không đạt (`ml_oof_pass = True`, nhưng `30x7d` có Fold 1 và 2 âm nhẹ, `min_dCmf = -0.03575`).
2. Gate 2 (`18x30d`): bỏ qua sau khi rớt Gate 1 (18 kịch bản Base `gateway.py` đã cache sẵn ở `results/base_tier2_18x30d.csv`).
3. Gate 3 (`12x30d` OOD): vẫn khóa kín (`0` lần chạy policy).
4. Gate 4 (chạy thử E2E): đạt. Notebook [submit_clean_v2_branch_a_final.ipynb](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_overnight_20261211/notebooks/submit_clean_v2_branch_a_final.ipynb) (`0` saved outputs, đã kiểm sha256, `0` PyTorch, `0` `import sklearn`) chạy `nbclient` 288 bước hết `25.5s` (`submission.parquet = 1,030` bytes). Day-4 harness đạt `4.224 ms` (`B2/fb2` 1152 bước), `2.717 ms` (`B7/fb7` 1152 bước), `1.834 ms` (`ASHP` 288 bước), `1.683 ms` (tiêm `NaN` 288 bước).
5. Gate 5 (clean-room và gọn nhẹ): đạt, gồm `7` siêu tham số toàn cục mới, không hardcode kịch bản hay hằng số đối thủ.

Hướng tiếp theo cho ca ngày (khi có `5` slot UTC mới sau `07:00 +07`):
- Thử `BranchA_Abl_noRev` (`occ_min_samples=4 + gamma_occ=0.25`, vừa thắng `8W/0L +0.09169` trên Canary `8x7d`) trên Tier 1 `30x7d` (~13 phút), nếu đạt thì đối chiếu tiếp với `18x30d` Base đã cache rồi mới mở OOD `12x30d`.
- Nếu muốn giữ thu hồi buổi chiều trên `B7/fb7` mà không làm tụt `B1/fb1` ở tuần 2-4, nâng ngưỡng lên `tau_rev in [1.2, 2.0]` để chỉ kích hoạt khi phần dư `+70 W` dương liên tục.
- Phiên đêm nay giữ nguyên mốc `0.00958` (`0/2` slot đã dùng); bất kỳ bản nào nộp sau đều mất `6-7h` trên Kaggle để trả điểm Public LB.
