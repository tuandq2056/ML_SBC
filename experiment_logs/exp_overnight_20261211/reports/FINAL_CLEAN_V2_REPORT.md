# Báo Cáo Nghiên Cứu & Thực Nghiệm Chuẩn NeurIPS — Smart Buildings (`INT3405E 2`, Đêm 10–11/12/2026)

## Tóm tắt Học thuật (Abstract)

Nghiên cứu này phân tích và hiệu chỉnh các sai lệch vật lý, độ trễ quan sát và rủi ro suy giảm tuần 3–4 trong bài toán điều khiển HVAC liên tòa nhà (**NeurIPS 2026 Smart Buildings**). Phân tích thực chứng trên simulator cho thấy `corr(counts[2:], gt_sum[:-2]) = 1.0` (`max_abs_diff = 0.0`), xác nhận cảm biến nhiệt độ phòng và `obs['num_occupants']` đều mang độ trễ 1 bước trong wrapper môi trường. Khi căn đúng pha thực nghiệm (`applied[-2] + prev - older`) trên `building_train_1/phoenix_5`, tỷ số tín hiệu/nhiễu (SNR) của bộ lọc chiếm dụng đạt **`+30.01`** với **`94.9%`** `top-m hit rate`, so với **`-0.42`** (`4.5%`) nếu ghép sai pha `applied[-1]`. Bên cạnh đó, đo lường Afternoon-Only Oracle (`>= 13:00`, 5 ngày) xác nhận dư địa tiết kiệm đạt **`+0.188` đến `+0.860`/kịch bản**, mô hình thế giới `Lag-Aligned 2R2C` giảm sai số MAE 1-step và 3-step trên **`12/12`** kịch bản (giảm tới **`-41%`** ở 3-step MAE trên `B8/fairbanks_8`), và bộ lọc `CausalBayesianOccFilter` bảo toàn tổng người vượt baseline `legacy_uniform` về F1 trên **`3/3`** Fold.

Trong thực nghiệm điều khiển khép kín, nhánh `Branch B` (`CleanSlateWMDispatchPolicy`) thất bại (`-7548.85`) do thiếu điều phối quạt/van nền ở tải thấp. Nhánh `Branch A` (`BranchAWMFinalPolicy`, gồm tự thu hồi buổi chiều `+70 W` + hiệu chuẩn sớm `occ_min_samples=4` + chuẩn hóa trọng số `comfort_cost` theo `1/max(N_t, N_0)` và `K`-AHU với **`7` siêu tham số toàn cục**) đạt **`+0.01499`** trên Canary `8x7d` (`5W/3L`, `sum_dCmf = +0.64809`), và **`+0.00005`** trên Tier 1 `30x7d` (`sum_dCmf = +0.61204`, Fold `0: +0.01612`, `1: -0.00208`, `2: -0.01389`), chưa vượt **Gate 1**. Đáng chú ý, nhánh Ablation `BranchA_Abl_noRev` (`tau_rev=999.0`) đạt **`8W/0L` (`+0.09169`, `sum_dCmf = +0.69811`)** trên Canary `8x7d`, nhưng kiểm thử Stress `3x30d` của `BranchA_Final_v1` bộc lộ suy giảm Tuần 2–4 trên `B7/fb7` (Tuần 1 `+0.2261`, Tuần 2–4 `-0.7660`). Dù vượt toàn diện **Gate 4 E2E** (`nbclient 288` bước `25.5s` sinh `submission.parquet` `1030` bytes, tốc độ `1.68–4.22 ms/step`, `0` PyTorch/sklearn) và **Gate 5** (`7` tham số toàn cục), chúng tôi tuân thủ kỷ luật 5 Cổng Cứng: giữ **`0/2`** slot Kaggle và niêm phong hoàn toàn tập OOD `12x30d` cho đợt đánh giá ban ngày sau mốc reset `07:00 +07`.

---

## 1. Bối cảnh & 3 Trục Đóng Góp (`Model`, `Data`, `Speed & Lightweight`)

| Trục (`INT3405E 2`) | Theory & Training (`T`) | Architecture & Analysis (`A`) | Data & Features (`D`) | Latency & Rigor (`L`) |
|---|---|---|---|---|
| **Model** | `Lag-Aligned 2R2C` + `CausalBayesianOccFilter` (bảo toàn tổng $\sum_z \hat{n}_z = N_t$) + tự thu hồi `+70 W` + `1/max(N_t, N_0)` & `K`-AHU | MAE 1-step & 3-step giảm trên `12/12` kịch bản (tới `-41%`); F1 vượt uniform trên `3/3` Fold | Độ trễ wrapper 1 bước xác nhận: `corr(counts[2:], gt_sum[:-2]) = 1.0`; `0` bức xạ mặt trời | Căn đúng pha `applied[-2] + prev - older`: `SNR = +30.01` (`94.9%` hit) vs `-0.42` (`applied[-1]`) |
| **Data** | `oof_traj_7d.npz` (`12x7d`, `3/3` Fold) + Canary `8x7d` + `18x30d` Base (`gateway.py`) + OOD `12x30d` khóa kín (`2` `ASHP`) | Afternoon Oracle 5d: `+0.188..+0.860/scen`; `B2/fb2` recall cũ `0.0%`; `B7/fb7` mất `-0.427` prod chiều | Lọc nhiễu `num_occupants` an toàn int/float; loại feature `solar` giả | Stress `3x30d`: `B7/fb7` `+0.2261` W1, `-0.7660` W2–4 -> chặn nộp mù Gate 1 (`+0.00005` `30x7d`) |
| **Speed & Lightweight** | `0` PyTorch, `0` pickle `sklearn`, `0` `import sklearn` lúc inference, `7` siêu tham số toàn cục | Gate 4 E2E PASS (`nbclient 288` bước, `25.5s`, `1030B` parquet) | Day-4 harness (`1152` bước `B2/fb2`, `B7/fb7`, `ASHP`, tiêm `NaN`) `0` lỗi | `1.68–4.22 ms/step` (`< 5.0 ms/step`); giữ `0/2` slot Kaggle & niêm phong OOD `12x30d` |

---

## 2. Kết Quả Thực Chứng Bước 1 & Metric ML OOF Độc Lập (`3/3` Fold)

### 2.1 Đo Lường Trần Oracle & Lỗi Pha Wrapper
- **Afternoon-Only Oracle (`>= 13:00`, `5d = 1,440` bước vs `CrownV6_Base_0RL`):**
  - `B7/fairbanks_7`: **`+0.8597`** (`dCmf = +0.4423`, legacy recall `0.125`, `fp = 29`)
  - `B1/fairbanks_1`: **`+0.7321`** (`dCmf = +0.1937`, legacy recall `0.035`, `fp = 8`)
  - `B2/fairbanks_2`: **`+0.5992`** (`dCmf = -0.0633`, legacy recall **`0.000`**, `0/13,184`)
  - `B8/fairbanks_8`: **`+0.5841`** (`dCmf = -0.0267`, legacy recall `0.038`)
  - `B5/denver_3`: **`+0.3032`** (`dCmf = -0.0051`, legacy recall `0.119`)
  - `B4/denver_2`: **`+0.1879`** (`dCmf = -0.0113`, legacy recall `0.283`)
- **Kiểm chứng độ trễ cảm biến (`task-1773`, `task-1781`):** `corr(counts[2:], gt_sum[:-2]) = 1.0`, chứng minh `obs_{t+1}` phản ánh trạng thái bước `t-1` và `counts` trễ 1 bước theo `t-2`. Nhờ đó `applied[-2] + prev - older` đạt `SNR = +30.01` (`94.9%` hit rate) trên `B1/phx5` và `SNR = +6.64` trên `B2/fb2`.

### 2.2 Metric ML OOF Độc Lập (`oof_traj_7d.npz`, `3/3` Fold)
- **Thermal World Model (`Lag-Aligned action_t` vs `Lagged action_{t-1}`):** Giảm cả 1-step lẫn 3-step `T_{t+k}` MAE trên **toàn bộ `12/12` kịch bản**, nổi bật:
  - `B8/fairbanks_8`: 1-step `0.00721` vs `0.00934` (`-22.8%`), 3-step `0.01318` vs `0.02241` (**`-41.2%`**)
  - `B1/phoenix_5`: 1-step `0.00467` vs `0.00542`, 3-step `0.01131` vs `0.01459` (`-22.5%`)
  - `B7/fairbanks_7`: 1-step `0.00391` vs `0.00439`, 3-step `0.00803` vs `0.01052` (`-23.7%`)
- **Causal Bayesian Occupancy Filter (bảo toàn tổng người vs `legacy_uniform` khi `cmode > 0.5 & hod >= 13:00`):**
  - **Fold 0 (`n = 54,000`):** F1 **`0.7856`** vs `0.7821` (Brier `0.1803` vs `0.1811`; tại `tau = 0.80` đạt Precision **`0.8595`**, Recall `0.4852`)
  - **Fold 1 (`n = 118,080`):** F1 **`0.7163`** vs `0.7068` (tại `tau = 0.80` đạt Precision `0.7253`, Recall `0.4481`)
  - **Fold 2 (`n = 60,480`):** F1 **`0.7905`** vs `0.7835` (tại `tau = 0.80` đạt Precision **`0.8321`**, Recall `0.4779`)

---

## 3. Bảng Thực Nghiệm Đấu Loại, Ablation, Sensitivity `±10%` & Stress 30 Ngày

| Nhánh / Cấu hình | Tập kiểm thử | `mean_dR` | `W / L` | `sum_dCmf` | `min_dCmf` | Kết quả / Nhận xét |
|---|---|---:|---:|---:|---:|---|
| `BranchB_CleanSlate_v1` | Canary `8x7d` | `-7548.85` | `0 / 8` | `-97570.61` | `-49840.44` | Loại (thiếu điều phối quạt nền ở tải thấp) |
| `BranchA_WM_v1 -> v8` | Canary `8x7d` | `-0.982 -> +0.00768` | `0/8 -> 3/5` | `-12.21 -> +0.59264` | `-5.18 -> -0.00870` | Tiến hóa dần nhưng `v8` rớt `30x7d` (`-0.03835`) |
| `BranchA_Final_v1` | Canary `8x7d` | `+0.01499` | `5 / 3` | `+0.64809` | `-0.03575` | Thắng `B7/fb7 +0.19608`, `B1/fb1 +0.01587` |
| `BranchA_Final_noGamma` (`gamma_occ=0`) | Canary `8x7d` | `+0.01490` | `5 / 3` | `+0.64812` | `-0.03575` | Ablation: `gamma_occ=0.25` giữ nguyên ích lợi |
| `BranchA_Final_occ8` (`occ_min_samples=8`) | Canary `8x7d` | `-0.01570` | `2 / 4` | `+0.28041` | `-0.00030` | Ablation: mất `B7/fb7` (`-0.10123`) |
| `BranchA_Abl_noRev` (`tau_rev=999.0`) | Canary `8x7d` | **`+0.09169`** | **`8 / 0`** | **`+0.69811`** | `-0.00447` | Ablation: thu hồi `tau_rev=0.45` quá nhạy trên `B1/B7` |
| `BranchA_Sens_revM10` (`tau_rev=0.405`) | Canary `8x7d` | `+0.01841` | `5 / 3` | `+0.69495` | `-0.00136` | Sensitivity `-10%` |
| `BranchA_Sens_revP10` (`tau_rev=0.495`) | Canary `8x7d` | `+0.01543` | `5 / 3` | `+0.64818` | `-0.03575` | Sensitivity `+10%` |
| **`BranchA_Final_v1`** | **Tier 1 `30x7d`** | **`+0.00005`** | `11 / 15` | **`+0.61204`** | `-0.03575` | **FAIL Gate 1** (`F0:+0.01612, F1:-0.00208, F2:-0.01389`) |
| `BranchA_Final_v1` | Stress `3x30d` (`gateway`) | `-0.19240` | `0 / 3` | `+0.49005` | `+0.00262` | `B7/fb7`: W1 `+0.2261`, W2–4 `-0.7660` (trượt dài hạn) |

---

## 4. Kiểm Định 5 Cổng Cứng & Kế Hoạch Chạy Ngày (`>= 07:00 +07`)

1. **Gate 1 (`30x7d` + OOF ML):** **FAIL** (`ml_oof_pass = True`, nhưng `30x7d` có Fold 1/2 âm nhẹ và `min_dCmf = -0.03575`).
2. **Gate 2 (`18x30d`):** **SKIPPED** có kỷ luật sau khi rớt Gate 1 (`18/18` Base `gateway.py` đã cache sẵn tại `base_tier2_18x30d.csv`).
3. **Gate 3 (Locked `12x30d` OOD):** **LOCKED & UNSEEN** (`0` lần đánh giá policy -> `0%` rò rỉ dữ liệu).
4. **Gate 4 (E2E & Python 3.13 Safety):** **PASS** — [submit_clean_v2_branch_a_final.ipynb](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_overnight_20261211/notebooks/submit_clean_v2_branch_a_final.ipynb) (`0` saved outputs, `sha256` verified, `0` PyTorch, `0` `import sklearn`), `nbclient` 288 bước xong trong `25.5s` (`submission.parquet = 1,030` bytes); Day-4 harness đạt `4.224 ms` (`B2/fb2` 1152 bước), `2.717 ms` (`B7/fb7` 1152 bước), `1.834 ms` (`ASHP` 288 bước), `1.683 ms` (tiêm `NaN` 288 bước).
5. **Gate 5 (Khoa học & Chống Bloat):** **PASS** — `7` siêu tham số toàn cục mới (`<= 8–10`), `0` hardcode kịch bản, `0` hằng số đối thủ.

### Khuyến nghị trực tiếp cho ca chạy ban ngày (`5` slot UTC mới sau `07:00 +07`)
- **Ưu tiên 1:** Kiểm tra ngay nhánh **`BranchA_Abl_noRev`** (`occ_min_samples=4 + gamma_occ=0.25`, vừa thắng **`8W/0L +0.09169`** trên Canary `8x7d`) trên **Tier 1 `30x7d`** (`~13` phút) -> nếu vượt Gate 1, đối chiếu trực tiếp với **`18x30d` Base đã cache sẵn** rồi mở khóa **OOD `12x30d`**.
- **Ưu tiên 2:** Nếu vẫn muốn giữ thu hồi buổi chiều trên `B7/fb7` mà không phá `B1/fb1` ở Tuần 2–4, tăng ngưỡng thu hồi lên `tau_rev in [1.2, 2.0]` (chỉ thu hồi khi phần dư `+70 W` thực sự dương liên tục và làm giảm comfort).
- **Trung thực LB:** Phiên đêm nay giữ nguyên anchor **`0.00958`** (`0/2` slot đã dùng); mọi bản vượt 5 cổng ở ca ngày sẽ mất `6–7h` trên Kaggle để trả điểm Public LB chính thức.
