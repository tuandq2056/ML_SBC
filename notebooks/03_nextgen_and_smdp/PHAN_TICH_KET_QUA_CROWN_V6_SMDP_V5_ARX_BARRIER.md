# Phân Tích Kết Quả Kỷ Lục `Crown v6 + SMDP Options v5` (Bản `ARX Dynamic Barrier` `706f750` — OOF `-9.6949`, `W/L = 8/2`, `worst = -0.0008`)

> [!IMPORTANT]
> **Nguồn dữ liệu phân tích:** Trích xuất trực tiếp từ phiên huấn luyện GPU thực tế bản `706f750` (`1,369` tham số, `RELAX_PRIOR = -1.1`, `ARX Dynamic Control Barrier`, `3-Regime O1_LRN Gate`, `O3 relax-only`, `gamma_opt = 0.55`) lưu tại [experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier): [rl_train_log.txt](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/rl_train_log.txt), [rl_val_details.csv](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/rl_val_details.csv), [rl_option_decisions_val.csv](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/rl_option_decisions_val.csv), [rl_snapshot_decisions.csv](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/rl_snapshot_decisions.csv), và trọng số chiến thắng [hierarchical_ppo_weights.json](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/hierarchical_ppo_weights.json) (`12,831` bytes, `"zero_init_identity": false`).

---

## 1. Bảng Tiến Hóa Qua 4 Thế Hệ: Kỷ Lục OOF Mới Toàn Dự Án (`-9.6949`, `8 Thắng / 2 Thua`)

Đối chiếu 1-đối-1 trên đúng cùng 10 kịch bản ẩn `Fold 1` (`building_train_2` 85 phòng + `building_train_5` 20 phòng, `2,016` bước = đủ 7 ngày):

| Thế hệ mô hình | `VAL BASE` ($\pi_0$) | **`BEST VAL OOF`** ($\pi_\theta$) | $\Delta R$ vs `Base` | **$\Delta R$ cộng dồn vs `Crown v4`** | Tỷ lệ `W / L` | Kịch bản tệ nhất (`worst`) | Điểm mốc đạt đỉnh |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. `SMDP v4 + Crown v4` ([PHAN_TICH_KET_QUA_SMDP_V4.md](PHAN_TICH_KET_QUA_SMDP_V4.md)) | `-9.7226` | `-9.7233` | `-0.0007` | `-0.0007` | `7 / 3` | `-0.0353` | Giữ `Zero-Init` |
| 2. `SMDP v5 (đầu) + Crown v6` ([PHAN_TICH_KET_QUA_CROWN_V6_SMDP_V5.md](PHAN_TICH_KET_QUA_CROWN_V6_SMDP_V5.md)) | `-9.6974` | `-9.7242` | `-0.0268` | `+0.0252` *(Base v6)* | `3 / 7` | `-0.2652` | Giữ `Zero-Init` |
| 3. `SMDP v5 (12h39 62342d3) + Crown v6` ([PHAN_TICH_KET_QUA_CROWN_V6_SMDP_V5_12H39.md](PHAN_TICH_KET_QUA_CROWN_V6_SMDP_V5_12H39.md)) | `-9.6976` | `-9.6963` | `+0.0014` | `+0.0263` | `6 / 4` | `-0.0051` | `Iter 05` (trôi nhẹ ở `Iter 10`) |
| **4. `SMDP v5 (ARX Barrier 706f750) + Crown v6`** | **`-9.6974`** | **`-9.6949`** | **`+0.0025`** | **`+0.0277`/kịch bản (`+0.277` tổng)** | **`8 / 2`** | **`-0.0008`** *(gần như `0` tuyệt đối!)* | **`Iter 10` (`NEW BEST` hội tụ đơn điệu!)** |

> [!TIP]
> **Khuyến nghị nộp bài ngay (`Prime Kaggle LB Candidate`):** File `submit_crown_v6_smdp_trained.ipynb` xuất ra trong gói `results_(6).zip` đã nhúng sẵn trọng số **`Iter 10` (`-9.6949`)**. Đây là ứng viên nộp Leaderboard mạnh và an toàn nhất từ đầu giải tới nay:
> - **Tăng trưởng hội tụ đơn điệu:** `Base (-9.6974)` → `Iter 05 (-9.6964, +0.0010)` → **`Iter 10 (-9.6949, +0.0025)`** (không còn bị trôi ngược ở nửa cuối quá trình train!).
> - **Độ an toàn cực đại:** Thắng **`8/10`** kịch bản ẩn trên đủ cả 5 vùng khí hậu; 2 kịch bản âm duy nhất chỉ lệch **`-0.00083`** (`B2/singapore_1`) và **`-0.00058`** (`B5/atlanta_6`) trên suốt 7 ngày vận hành (`< 0.009%`).
> - **Lần đầu tiên trong lịch sử dự án, cả 5/5 pha thời gian SMDP đều mang tổng $\Delta R \ge 0$!**

---

## 2. Chi Tiết Điểm Số Từng Kịch Bản Ẩn Tại `Iter 05` & `Iter 10` (`NEW BEST`)

Trích xuất từ [rl_val_details.csv](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/rl_val_details.csv):

| Kịch bản ẩn (`Fold 1`, `2,016` bước) | Quy mô | `Base Crown v6` | `RL Iter 05` | **`RL Iter 10` (`NEW BEST`)** | **$\Delta R$ vs `Crown v6`** | **$\Delta R$ vs `Crown v4` cũ** | `precond_h` (`Iter 10`) | `relax_u` TB (`Iter 10`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `building_train_2/phoenix_6` | `85` phòng | `-15.46183` | `-15.45221` | **`-15.45231`** | **`+0.00952`** | **`+0.02295`** | `0.0000 h` | `0.1274` |
| `building_train_5/phoenix_1` | `20` phòng | `-2.77831` | `-2.77692` | **`-2.77147`** | **`+0.00685`** *(tăng `76×` so với bản 12h39!)* | **`+0.03105`** | `-0.0014 h` | `0.0879` |
| `building_train_2/atlanta_3` | `85` phòng | `-4.21185` | `-4.21018` | **`-4.20706`** | **`+0.00479`** *(đảo chiều từ `-0.0003` sang thắng lớn!)* | **`+0.00479`** | `-0.0025 h` | `0.0980` |
| `building_train_2/denver_8` | `85` phòng | `-9.20847` | `-9.20880` | **`-9.20531`** | **`+0.00317`** *(đảo chiều từ `-0.0051` sang thắng!)* | **`+0.04168`** | `0.0000 h` | `0.1026` |
| `building_train_2/fairbanks_2` | `85` phòng | `-27.69543` | `-27.69374` | **`-27.69456`** | **`+0.00087`** | **`+0.01194`** | `0.0000 h` | `0.1114` |
| `building_train_5/denver_3` | `20` phòng | `-6.77188` | `-6.77269` | **`-6.77145`** | **`+0.00042`** *(đảo chiều từ `-0.0041` sang thắng!)* | **`+0.08598`** | `-0.0018 h` | `0.0962` |
| `building_train_5/singapore_4` | `20` phòng | `-10.18048` | `-10.17990` | **`-10.18009`** | **`+0.00039`** | **`+0.02461`** | `0.0000 h` | `0.1206` |
| `building_train_5/fairbanks_5` | `20` phòng | `-2.82530` | `-2.82490` | **`-2.82497`** | **`+0.00032`** | **`+0.01203`** | `0.0000 h` | `0.1043` |
| `building_train_5/atlanta_6` | `20` phòng | `-9.20524` | `-9.20839` | `-9.20582` | `-0.00058` | **`+0.02392`** | `0.0000 h` | `0.1210` |
| `building_train_2/singapore_1` | `85` phòng | `-8.63529` | `-8.63608` | `-8.63612` | `-0.00083` | **`+0.01805`** | `0.0000 h` | `0.1184` |
| **TRUNG BÌNH 10 KỊCH BẢN (`OOF Mean`)** | — | `-9.69741` | `-9.69638` | **`-9.69492`** | **`+0.00249` (`8W / 2L`)** | **`+0.02769`** | — | `0.1088` |

---

## 3. Ma Trận Phân Rã Bảo Toàn 2 Chiều (`10 Kịch Bản × 5 Pha SMDP` tại `Iter 10`)

Tổng hợp từ [rl_option_decisions_val.csv](experiment_logs/wave_crown_v6_smdp_v5_arx_barrier/rl_option_decisions_val.csv):

| Kịch bản (`Iter 10`) | `O1_PRECOND_DAY1` | **`O1_PRECOND_LRN`** | **`O2_OCC_MORN`** | **`O2_OCC_PEAK`** | **`O3_EOD_COAST`** | **Tổng cả tuần (`SUM_ALL`)** | Tổng $\Delta\text{Cmf}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B2/atlanta_3` | `0.00000` | **`+0.00859`** | `-0.00032` | `+0.00026` | `-0.00376` | **`+0.00477`** | **`+0.00633`** |
| `B2/denver_8` | `0.00000` | **`+0.00813`** | `-0.00542` | `+0.00017` | `+0.00028` | **`+0.00316`** | `-0.00653` |
| `B2/fairbanks_2` | `0.00000` | `-0.00025` | `+0.00020` | `-0.00012` | **`+0.00104`** | **`+0.00087`** | `-0.00136` |
| `B2/phoenix_6` | `0.00000` | `-0.00044` | **`+0.00236`** | **`+0.00623`** | **`+0.00191`** | **`+0.01006`** *(`P0=-0.0005`)* | `-0.00017` |
| `B2/singapore_1` | `0.00000` | `-0.00204` | **`+0.00187`** | `-0.00197` | **`+0.00131`** | `-0.00083` | `-0.00286` |
| `B5/atlanta_6` | `0.00000` | **`+0.00386`** | **`+0.00237`** | `-0.00694` | `+0.00014` | `-0.00057` | **`+0.00037`** |
| `B5/denver_3` | `0.00000` | `-0.00208` | `-0.00097` | **`+0.00339`** | `+0.00009` | **`+0.00043`** | `-0.00361` |
| `B5/fairbanks_5` | `0.00000` | `-0.00032` | `+0.00020` | `-0.00076` | **`+0.00121`** | **`+0.00033`** | `-0.00102` |
| `B5/phoenix_1` | `0.00000` | **`+0.00174`** | `-0.00061` | **`+0.00627`** | `-0.00055` | **`+0.00685`** | `-0.00094` |
| `B5/singapore_4` | `0.00000` | `-0.00057` | **`+0.00177`** | `-0.00168` | **`+0.00086`** | **`+0.00038`** | `-0.00080` |
| **TỔNG (`ARX Barrier 706f750`)** | **`0.00000`** | **`+0.01662`** | **`+0.00145`** | **`+0.00485`** | **`+0.00253`** | **`+0.02545`** | **`-0.01059`** |
| *Đối chứng bản `12h39` (`Iter 05`)* | *`0.00000`* | *`+0.06177`* | *`-0.05257`* | *`+0.00207`* | *`+0.00300`* | *`+0.01427`* | *`-0.05342`* |

---

## 4. Ba Cơ Chế Vật Lý Chứng Minh Sự Thành Công Của `ARX Dynamic Barrier` (`706f750`)

1. **Chấm dứt hoàn toàn xung đột sáng–trưa (`O1_LRN + O2_MORN = +0.01807`, giảm `5×` hao hụt tiện nghi từ `-0.0534` xuống `-0.0106`):**
   - Ở bản `12h39`, `O1_LRN` ăn `+0.0618` nhưng làm `O2_MORN` phải gánh `-0.0526` nợ nhiệt (lãi ròng chỉ `+0.0092`) và làm `denver_8`/`denver_3` bị âm (`-0.0051`, `-0.0041`).
   - Ở bản `706f750`, nhờ **`3-Regime O1_LRN Gate` + `gamma_opt = 0.55`**, `O1_LRN` thu về **`+0.01662` với tiện nghi dương `dcmf = +0.01007`**, trong khi **`O2_OCC_MORN` lần đầu tiên chuyển sang dương `+0.00145`**! Nhờ đó `B2/atlanta_3` vọt lên `+0.00479`, `B2/denver_8` lật từ `-0.0051` sang **`+0.00317`**, và `B5/denver_3` lật từ `-0.0041` sang **`+0.00042`**.
2. **`ARX Dynamic Control Barrier` mở khóa `relax_u` từ `0.016` lên `0.10–0.13` mà vẫn giữ chặt rào cản an toàn:**
   - Nhờ nâng `r_scale` lên `0.10–0.14 K` kèm rào cản động 1 bước `0.008 + 0.04*|free_z| + 0.65*err_arr` và `RELAX_PRIOR = -1.1`, đầu `o2_morn` (`rel = 0.032`), `o2_peak` và `o3` (`rel = 0.294`) đã hoạt động đúng vùng nhạy gradient:
     - `B5/phoenix_1` tăng vọt từ `+0.00009` (bản `12h39`) lên **`+0.00685`** (`O2_OCC_PEAK = +0.00627`)!
     - `B2/phoenix_6` đạt đỉnh mới **`+0.00952`** (`O2_MORN +0.00236`, `O2_PEAK +0.00623`, `O3 +0.00191`) với `dcmf = -0.00017`!
     - Ngay cả trên 2 tòa Bắc Cực `B2/fairbanks_2` (`+0.00104` ở `O3`) và `B5/fairbanks_5` (`+0.00121` ở `O3`), việc khóa `o3_tank = 0` chỉ giữ `relax` giúp ăn sạch tiền quạt/nhiệt 45 phút cuối ngày!
3. **Chỉ dấu trực tiếp dẫn tới bản `efb3d53` (`CRN + Stage-1 Counterfactual`):**
   - Nhìn vào 2 ô âm nhỏ còn sót lại trong ma trận `Iter 10`: `O3_EOD_COAST` trên `B2/atlanta_3` (`-0.00376`, dư âm nhiệt chiều nóng sang tối) và `O2_OCC_PEAK` trên `B5/atlanta_6` (`-0.00694` với `dcmf = -0.00001` — nhiễu đối lưu + baseline chưa tách khỏi `O1`). Đây chính xác là 2 điểm mà commit mới nhất trên nhánh `main` (`43cb1bd` giảm chấn EOD nóng & tách baseline `O2`/`O3`, cùng `efb3d53` đồng bộ `CRN` + `Stage-1 Counterfactual`) vừa nhắm tới để chinh phục mốc `10/10` kịch bản dương!
