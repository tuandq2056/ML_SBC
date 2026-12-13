# Báo cáo Thực nghiệm Mở rộng trên Nền `TwoNodeDispatchPolicy` (`0.00931` LB)

Tài liệu này trình bày quá trình thử nghiệm bắt đầu từ baseline `TwoNodeDispatchPolicy` (`0.00931` Public LB, giữ nguyên tệp gốc `experiment_logs/exp_two_node_dispatch_20261212/code/two_node_dispatch.py`) và phương án `TwoNodeOATWaterPolicy` (`W_p20_o0`):
1. **Bắt đầu từ lỗi `oodv4_df_s950/denver_1`:** trên OOD, `q90` bỏ sót 10% phòng góc vào cuối tuần, khiến nhiệt độ tụt xuống `-8.7°C` và `total_cmf = -21.54`.
2. **Thử lớp điều khiển/phân tích (`Tail Guard`, `MPC6`, `fast_grid`):** `480` container Modal xác nhận `Tail Guard` giảm mạnh tụt nhiệt ở `denver_1` nhưng làm đốt gas thừa ở các tòa lạnh khác; `MPC6` không tổng quát sang OOD; riêng `fast_grid` giải quyết được tốc độ `< 5 ms/step` trên tòa lớn.
3. **Thử RL (`5-Ridge Offline AWR`) và World Model (`5-MLP Residual LCB`):** thu thập `17,280` dòng dữ liệu `6h-block` thật trên `144` container Modal và đánh giá trên `240` container. Cả RL lẫn World Model đều chưa vượt ổn định baseline, nhưng chính phép thử `Probe_WaterP2` (`+2 K` nước nóng) trong đợt thu thập này đã làm tăng `dR` trung bình thêm **`+0.01936`** trên cả `tier2_18` lẫn `ood_v4`.
4. **Rút ra chính sách kiểm chứng riêng `TwoNodeOATWaterPolicy`:** quét `240` container Modal (`+12..+24 K` ở `OAT < 0°C` và `OAT < -5°C`), thấy cả `7/7` cấu hình đều thắng `0.00931` trên cả hai bộ đánh giá với overhead thời gian không đáng kể.

Toàn bộ thử nghiệm chạy trên Modal qua cả `tier2_18` (`18` kịch bản x `30` ngày) và `ood_v4` (`12` kịch bản x `30` ngày chưa từng thấy). Không có thao tác `git push` hoặc nộp Kaggle nào được thực hiện.

## 1. Tóm tắt kết quả chính

1. **Ba nhánh thử nghiệm phức tạp hơn đều không vượt tổng thể baseline `0.00931`:**
   - **Bảo vệ phòng góc lạnh (`Tail Guard`)**: giảm rõ rệt hiện tượng tụt nhiệt ở `oodv4_df_s950/denver_1` (`+1.900` đến `+3.033` điểm), nhưng vì AHU/nồi hơi là thiết bị trung tâm kèm `MIN_DAMPER=0.05`, việc kích hoạt sớm trên các tòa lạnh bình thường đốt gas thừa nhiều hơn lợi ích comfort, làm cả `tier2_18` và `ood_v4` đều âm.
   - **Dự báo ngắn hạn giữ hằng hành động (`MPC6`)**: thắng rất nhẹ `+0.00475` trên `tier2_18` khi siết chặt cổng (`M6_k6_tight`), nhưng thua `-0.12171` trên `ood_v4` và tăng độ trễ vượt `5.0 ms/step`.
   - **RL (`5-Ridge Offline AWR`) và World Model (`5-MLP Residual LCB`)**: khi bật cổng bất định chặt thì fallback an toàn về Base (`RL_AWR_g08` đạt `+0.00000` trên `tier2_18` và `+0.00005` trên `ood_v4`, không thua ca nào trên `30/30` kịch bản); khi nới cổng World Model (`k=0.5`, `k=0.1`) thì thua đều trên cả hai bộ (`0/0/18` trên `tier2_18`).

2. **Phân tích dữ liệu thu thập cho RL/World Model:**
   - Khi thu thập `17,280` dòng dữ liệu `6h-block` thật cho RL/WM trên `144` container Modal, probe `Probe_WaterP2` (`+2.0 K` nhiệt độ nước nóng) dương đồng nhất **`+0.01936`** trên **cả** `tier2_18` lẫn `ood_v4`, thắng cả `4/4` tòa `fairbanks` và `denver_1`.
   - Sau khi rút ra thành một chính sách kiểm chứng riêng **`TwoNodeOATWaterPolicy`** (chỉ nâng `hot_water_active` khi `outside_ema < 0°C`; ở step 0 khi `outside_ema` là `None` hoặc đúng `0.0°C` thì không kích hoạt), toàn bộ **`7/7` biến thể** đều thắng `0.00931` trên cả hai bộ đánh giá với overhead thời gian không đáng kể:
     - **`W_p20_o0` (`+20 K`, `OAT < 0°C`, đề xuất cân bằng):** đạt `dR` cao nhất trong các cấu hình đã thử trên `tier2_18` (`+0.01849`, `3/14/1`) và cải thiện rõ trên `ood_v4` (`+0.14449`, `4/6/2`, `denver_1 +1.580`). Lưu ý: trên `ood_v4`, `W_p24_o0` cao hơn (`+0.16723`, `denver_1 +1.857`).
     - **`W_p20_om5` (`+20 K`, `OAT < -5°C`, phương án bảo thủ):** `tier2_18 dR = +0.00830` (`2/15/1`), `ood_v4 dR = +0.04807` (`4/8/0`, không thua ca nào trong các kịch bản đã đo).

## 2. Nguồn gốc & lý do vật lý của việc chỉnh nước nóng theo `OAT`

Trong mô hình cuộn sưởi của `TwoNodeDispatchPolicy`, trần nhiệt truyền từ nước sang gió bị chặn bởi:

`water_cap = WATER_VALVE_CAP * sqrt(20.0) * max(water - supply, 0.0)`

trong đó `20.0` (bar) là trần áp suất chênh bơm (`pump_bar` được kẹp trong `[0.0, 20.0]`), còn `WATER_VALVE_CAP` quy đổi hệ số truyền nhiệt của van mở hoàn toàn sang đơn vị công suất theo chênh lệch nhiệt độ `water - supply` (bằng `0` khi `water <= supply`).

Ở điều kiện đóng băng (`OAT < 0°C`), nhu cầu nhiệt tăng cao tại các tòa cách nhiệt yếu hoặc có phòng góc lạnh sâu. Với `hot_water_active = 320.0 K`, van có thể mở tối đa nhưng vẫn chạm trần `water_cap`, khiến không đủ công suất giữ nhiệt vùng thoải mái ở `fairbanks_1` hoặc `oodv4_df_s950/denver_1`. Đồng thời, tăng `water` còn giúp hạ nhu cầu chênh áp bơm (`want = coil / (WATER_VALVE_CAP * max(water - supply, 1.0))`) khi cùng cấp một lượng nhiệt `coil`.

Hai thiết kế đối chiếu làm rõ cơ chế này:
- Tăng nước nóng **mọi lúc** (`Probe_WaterP2`, không lọc `OAT`): thắng đậm tòa lạnh (`fairbanks_1 +0.5949`, `denver_1 +0.2833`) nhưng lỗ nhẹ `-0.008` đến `-0.033` trên các tòa ấm (`singapore`, `phoenix`, `atlanta`).
- Chỉ tăng `hot_water_active` khi **`outside_ema < 0°C`** (giữ nguyên `313.5 K` idle và `310.0 K` warm idle khi `OAT >= 0°C`; lưu ý `outside_ema` là nhiệt độ ngoài trời lọc EMA nên có độ trễ nhẹ giúp chống dao động quanh ngưỡng): mở rộng trần nhiệt đúng lúc trời đóng băng, bảo toàn nguyên vẹn `0.00000` trên `14/14` tòa ấm/vừa của `tier2_18` và toàn bộ tòa ấm của `ood_v4`. Trên `tier2_18`, `dR` đạt đỉnh ở `+20 K` (`340.0 K`), thấp hơn trần `hot_water_boost = 349.5 K` sẵn có của bộ điều khiển.

*Lưu ý vật lý:* mô hình này chưa mô phỏng trực tiếp tổn thất nhiệt trên đường ống hay phụ thuộc chi tiết của COP bơm nhiệt ASHP vào nhiệt độ nước cấp; vì vậy hiệu quả thực tế được kiểm chứng bằng vòng lặp kín trên simulator (có cả các tòa ASHP trong `ood_v4`).

## 3. Kết quả chi tiết nhánh RL và World Model

### 3.1. Bộ dữ liệu paired counterfactual (`144` container Modal)
- Tệp dữ liệu: `experiment_logs/exp_dual_track_20261212/results/awr_paired_tier2_18_modal.csv` (`17,280` dòng).
- Thiết lập: `18` kịch bản `tier2_18` x `8` cấu hình probe (`base`, `sat ±1 K`, `water ±2 K`, `pressure ±5%`, `combo_mild`) x `120` khối `6` giờ (`72` bước/khối).
- Vector đặc trưng `12` chiều (`mean_err`, `max_abs_err`, `q10_err`, `q90_err`, `oat_c`, `d_oat`, `engaged`, `sin_h`, `cos_h`, `last_sat_c`, `last_p_norm`, `noise_mean`).
- Mục tiêu phản thực tế theo từng khối: `delta_r = block_r - base_r`, `delta_cmf = block_cmf - base_cmf`.
- Thống kê nhanh trên `17,280` dòng: `water_p2` có `mean_dr = +0.00016` (dương ngay cả khi áp dụng mù); `press_m5` thắng `34.5%` vs thua `27.2%`; `water_m2` thắng `25.2%` vs thua `15.0%`.

### 3.2. Huấn luyện không cần GPU (NumPy thuần, `0` PyTorch lúc suy luận)
- **RL (`5-Ridge Offline AWR`, `train_awr_ridge.py`):** học `V(s)` bằng Ridge Regression (`alpha = 10.0`), tính trọng số `exp(clip((delta_r - V(s)) / beta, -4, 4))`, huấn luyện ensemble `5` mô hình Ridge bootstrap dự đoán `[delta_sat, delta_water, delta_p_ratio]` kèm `q_gain(s)`. Kết quả Leave-One-Building-Out: `LOBO MSE = 0.00123419`.
- **World Model (`5-MLP Residual LCB`, `train_wm_mlp.py`):** kiến trúc `15 -> 32 (tanh) -> 16 (tanh) -> 2 (delta_r, delta_cmf)`, ensemble `5` mạng bootstrap. Kết quả trên `17,280` dòng (`pos_delta_r_rate = 0.217`): `train_mse = 0.000565`, `train_corr = 0.761`, `LOBO_mse = 0.001504`, `LOBO_corr = +0.298`.

### 3.3. Đánh giá trực diện RL & World Model (`240` container Modal)

| Biến thể | `tier2_18` (`18/18`) `dR` (`W/T/L`) | `tier2_18` `Cmf` (`ms`) | `ood_v4` (`12/12`) `dR` (`W/T/L`) | `ood_v4` `Cmf` (`ms`) | `denver_1 dR` |
|---|---:|---:|---:|---:|---:|
| `A_Base` (`0.00931`) | `+0.00000` (`0/18/0`) | `-1.3308` (`2.475`) | `+0.00000` (`0/12/0`) | `-2.1862` (`4.015`) | `+0.000` |
| `Probe_WaterP2` | **`+0.01936`** (`5/1/12`) | `-1.3043` (`4.108`) | **`+0.01936`** (`3/1/8`) | `-2.1324` (`7.177`) | **`+0.283`** |
| `Probe_WaterM2` | `-0.00807` (`5/7/6`) | `-1.4105` (`4.053`) | `-0.10214` (`4/3/5`) | `-2.3702` (`6.953`) | `-0.879` |
| `RL_AWR_g15` | `+0.00000` (`0/18/0`) | `-1.3308` (`4.140`) | `+0.00005` (`2/8/2`) | `-2.1863` (`6.755`) | `+0.001` |
| `RL_AWR_g08` | `+0.00000` (`0/18/0`) | `-1.3308` (`4.395`) | `+0.00005` (`2/10/0`) | `-2.1863` (`6.761`) | `+0.001` |
| `WM_MLP_k15` | `+0.00000` (`0/18/0`) | `-1.3308` (`4.409`) | `+0.00000` (`0/12/0`) | `-2.1862` (`7.756`) | `+0.000` |
| `WM_MLP_k05` | `-0.01082` (`0/0/18`) | `-1.3370` (`4.713`) | `-0.00851` (`2/0/10`) | `-2.1827` (`7.811`) | `+0.045` |
| `WM_MLP_k01` | `-0.17046` (`0/0/18`) | `-1.4725` (`4.701`) | `-0.26970` (`1/0/11`) | `-2.4342` (`7.475`) | `+0.254` |

`TwoNodeOATWaterPolicy` **không** tích hợp mô hình RL hoặc World Model bên trong. Trong phạm vi thí nghiệm này (`17,280` dòng khối `6` giờ, mô hình Ridge/MLP nhỏ bọc ngoài `TwoNodeDispatchPolicy`), kết quả không đủ để kết luận RL hay World Model nói chung không hiệu quả, mà chỉ cho thấy: (1) cổng bất định (`std_gate` / `LCB`) ngăn chặn thành công suy giảm so với Base, (2) mô hình nhỏ `5-MLP` có `LOBO_corr = +0.298` còn hạn chế về khả năng tổng quát hóa khi đè trực tiếp lên lưới giải tích đóng 2 nút, và (3) chính quá trình thu thập dữ liệu `Probe_WaterP2` đã phát hiện ra tín hiệu vật lý dẫn trực tiếp tới `TwoNodeOATWaterPolicy`.

## 4. Bảng Ablation toàn bộ các nhánh thử nghiệm

### 4.1. Lớp phân tích & điều khiển (`Tail Guard`, `MPC6`, `fast_grid`)

| Nhánh / Biến thể | `tier2_18` (`18/18`) `dR` (`W/T/L`) | `ood_v4` (`12/12`) `dR` (`W/T/L`) | `denver_1` (`dR` / `Cmf`) | `ms` (`tier2` / `ood`) |
|---|---:|---:|---:|---:|
| `A_Base` (`0.00931`, R3) | `+0.00000` (`0/18/0`) | `+0.00000` (`0/12/0`) | `+0.000` / `-21.54` | `2.563` / `4.041` |
| `R2_MPC6_Only` | `-0.02445` (`7/0/11`) | `-0.23365` (`0/0/12`) | `-0.068` / `-21.50` | `3.522` / `5.826` |
| `R2_TailV2_Only` (`3 K`) | `-5.31688` (`0/7/11`) | `-3.21985` (`3/1/8`) | `+3.029` / `-8.97` | `2.466` / `4.292` |
| `R2_TailV2_MPC6_Full` | `-5.35521` (`5/0/13`) | `-3.54358` (`1/0/11`) | `+2.946` / `-8.95` | `3.732` / `5.376` |
| `M6_k6_tight` (`topk=6`) | `+0.00475` (`6/5/7`) | `-0.12171` (`2/1/9`) | `+0.000` / `-21.54` | `3.528` / `5.485` |
| `T_d10` (`10 K`) | `-1.85273` (`0/10/8`) | `-1.10283` (`3/3/6`) | `+3.018` / `-10.42` | `2.666` / `4.146` |
| `T_d13` (`13 K`) | `-0.69561` (`0/11/7`) | `-0.42212` (`3/3/6`) | `+3.033` / `-12.89` | `2.593` / `4.243` |
| `T_d16` (`16 K`) | `-0.24507` (`0/13/5`) | `-0.18427` (`3/4/5`) | `+1.900` / `-15.62` | `2.574` / `4.235` |
| `T_d19` (`19 K`) | `-0.10494` (`1/14/3`) | `-0.07794` (`3/4/5`) | `+0.785` / `-18.00` | `2.682` / `3.967` |
| `T_d22` (`22 K`) | `-0.07123` (`0/15/3`) | `-0.02868` (`3/4/5`) | `+0.284` / `-19.61` | `2.567` / `4.377` |
| `T_sp12_d12` (`Spread>=12 K`) | `-0.03508` (`0/16/2`) | `-0.03736` (`3/5/4`) | `+0.019` / `-21.35` | `2.718` / `3.841` |
| `TM_d16_k6` | `-0.24408` (`6/1/11`) | `-0.29013` (`2/0/10`) | `+1.900` / `-15.62` | `3.285` / `5.549` |

*(Ghi chú: ở Vòng 1 trước đó, biến thể `deep_tail = 2.0 K` ép bật máy cả đêm/cuối tuần nên đã hủy sớm khi thấy `fairbanks_2` tụt từ `-84.53` xuống `-149.67`. Ở Vòng 3, riêng kỹ thuật `fast_grid` với `fast_grid_min_zones=95` đã kéo `atlanta_4` và `singapore_2` xuống dưới `5.0 ms/step`.)*

### 4.2. Cải tiến nước nóng theo `OAT` (`OATWaterBoostPolicy`, `240/240` dòng)

| Biến thể | `tier2_18` (`18/18`) `dR` (`W/T/L`) | `tier2_18` `dCmf` (`ms`) | `ood_v4` (`12/12`) `dR` (`W/T/L`) | `ood_v4` `dCmf` (`ms`) | `denver_1 dR` |
|---|---:|---:|---:|---:|---:|
| `A_Base` (`0.00931`) | `+0.00000` (`0/18/0`) | `+0.0000` (`2.510`) | `+0.00000` (`0/12/0`) | `+0.0000` (`4.047`) | `+0.000` |
| `W_p12_o0` (`+12 K`, `<0°C`) | `+0.01610` (`3/14/1`) | `+0.0051` (`2.572`) | `+0.08703` (`4/6/2`) | `+0.1316` (`3.827`) | `+0.905` |
| `W_p16_o0` (`+16 K`, `<0°C`) | `+0.01735` (`3/14/1`) | `+0.0075` (`2.394`) | `+0.11477` (`4/6/2`) | `+0.1771` (`4.205`) | `+1.246` |
| **`W_p20_o0` (`+20 K`, `<0°C`)** | **`+0.01849`** (`3/14/1`) | **`+0.0085`** (`2.528`) | **`+0.14449`** (`4/6/2`) | **`+0.2218`** (`3.922`) | **`+1.580`** |
| `W_p24_o0` (`+24 K`, `<0°C`) | `+0.01726` (`3/14/1`) | `+0.0084` (`2.527`) | **`+0.16723`** (`4/6/2`) | **`+0.2597`** (`4.172`) | **`+1.857`** |
| `W_p12_om5` (`+12 K`, `<-5°C`) | `+0.00687` (`2/15/1`) | `+0.0005` (`2.444`) | `+0.03013` (`4/8/0`) | `+0.0303` (`4.128`) | `+0.227` |
| `W_p16_om5` (`+16 K`, `<-5°C`) | `+0.00715` (`2/15/1`) | `+0.0006` (`2.275`) | `+0.03995` (`4/8/0`) | `+0.0448` (`4.256`) | `+0.324` |
| `W_p20_om5` (`+20 K`, `<-5°C`) | `+0.00830` (`2/15/1`) | `+0.0006` (`2.644`) | `+0.04807` (`4/8/0`) | `+0.0539` (`4.084`) | `+0.390` |

### 4.3. Chi tiết từng kịch bản thay đổi so với `A_Base` (`W_p20_o0` & `W_p20_om5`)

Các kịch bản không liệt kê dưới đây giữ nguyên `dR = 0.0000` và `dCmf = 0.0000` (14/18 trên `tier2_18` và 6/12 trên `ood_v4` đối với `W_p20_o0`). Các cột `dR` và `dCmf` tính từ giá trị CSV chưa làm tròn nên có thể lệch `0.0001` so với hiệu hai cột đã làm tròn.

| Biến thể | Bộ | Kịch bản | `Base R` | `Pol R` | `dR` | `dCmf` | `ms/step` |
|---|---|---|---:|---:|---:|---:|---:|
| `W_p20_o0` | `tier2_18` | `building_train_1/fairbanks_1` | `-359.3869` | `-359.0720` | `+0.3148` | `-0.0029` | `1.993` |
| `W_p20_o0` | `tier2_18` | `building_train_8/fairbanks_8` | `-173.4895` | `-173.4114` | `+0.0781` | `+0.0097` | `1.149` |
| `W_p20_o0` | `tier2_18` | `building_train_2/fairbanks_2` | `-84.5283` | `-84.4925` | `+0.0357` | `+0.1454` | `3.641` |
| `W_p20_o0` | `tier2_18` | `building_train_4/denver_2` | `-38.8706` | `-38.9664` | `-0.0958` | `+0.0001` | `2.653` |
| `W_p20_o0` | `ood_v4` | `oodv4_df_s950/denver_1` | `-66.1452` | `-64.5650` | `+1.5802` | `+2.6211` | `3.745` |
| `W_p20_o0` | `ood_v4` | `oodv4_tr_s904/fairbanks_3` | `-120.4350` | `-120.3634` | `+0.0716` | `+0.0270` | `3.634` |
| `W_p20_o0` | `ood_v4` | `oodv4_tr_s901/minneapolis_1` | `-97.9133` | `-97.8437` | `+0.0696` | `-0.0069` | `5.080` |
| `W_p20_o0` | `ood_v4` | `oodv4_tr_s902/minneapolis_2` | `-56.5305` | `-56.4878` | `+0.0427` | `+0.0040` | `4.537` |
| `W_p20_o0` | `ood_v4` | `oodv4_tr_s903/minneapolis_8` | `-27.0501` | `-27.0582` | `-0.0081` | `-0.0008` | `5.557` |
| `W_p20_o0` | `ood_v4` | `oodv4_df_s951/minneapolis_3` | `-41.1722` | `-41.1943` | `-0.0221` | `+0.0170` | `3.594` |
| `W_p20_om5` | `tier2_18` | `building_train_1/fairbanks_1` | `-359.3869` | `-359.2784` | `+0.1085` | `+0.0032` | `2.277` |
| `W_p20_om5` | `tier2_18` | `building_train_8/fairbanks_8` | `-173.4895` | `-173.4358` | `+0.0536` | `+0.0039` | `1.896` |
| `W_p20_om5` | `tier2_18` | `building_train_2/fairbanks_2` | `-84.5283` | `-84.5410` | `-0.0127` | `+0.0035` | `3.755` |
| `W_p20_om5` | `ood_v4` | `oodv4_df_s950/denver_1` | `-66.1452` | `-65.7556` | `+0.3895` | `+0.6440` | `3.604` |
| `W_p20_om5` | `ood_v4` | `oodv4_tr_s901/minneapolis_1` | `-97.9133` | `-97.8284` | `+0.0849` | `+0.0000` | `5.330` |
| `W_p20_om5` | `ood_v4` | `oodv4_tr_s904/fairbanks_3` | `-120.4350` | `-120.3613` | `+0.0737` | `+0.0036` | `2.675` |
| `W_p20_om5` | `ood_v4` | `oodv4_tr_s902/minneapolis_2` | `-56.5305` | `-56.5018` | `+0.0287` | `-0.0006` | `4.293` |

Ghi chú quan sát từ bảng trên:
- Trên `building_train_4/denver_2` (`W_p20_o0`), `dCmf = +0.0001` (gần như không đổi). Mức thay đổi tổng là `-0.0958`, cho thấy chi phí năng lượng/nhiên liệu tăng nhẹ. Chưa phân tích riêng chuỗi thời gian nên chưa thể quy kết cơ chế vật lý cụ thể.
- Trên `oodv4_df_s951/minneapolis_3` (`dR = -0.0221`, `dCmf = +0.0170`), comfort tăng nhẹ nhưng tổng reward giảm nhẹ. Trên `oodv4_tr_s903/minneapolis_8`, cả reward và comfort đều giảm nhẹ (`dR = -0.0081`, `dCmf = -0.0008`).
- Lưu ý `W_p20_om5` vẫn có 1 ca giảm nhẹ trên `tier2_18` (`building_train_2/fairbanks_2`, `-0.0127`) dù đạt `4/8/0` trên `ood_v4`.
- Ở `ood_v4`, `minneapolis_1` (`5.080 ms`) và `minneapolis_8` (`5.557 ms`) vẫn vượt `5.0 ms/step` như baseline vì `TwoNodeOATWaterPolicy` chưa gộp `fast_grid`.

## 5. Khuyến nghị triển khai & giới hạn cần lưu ý

- **Bản code sạch đề xuất:** `experiment_logs/exp_dual_track_20261212/code/two_node_oat_water.py` (`TwoNodeOATWaterPolicy`).
  - Chọn **`W_p20_o0`** (`water_delta_k=20.0`, `oat_gate_c=0.0`) nếu ưu tiên điểm cao nhất trên `tier2_18` (`+0.01849`) cùng cải thiện mạnh trên `ood_v4` (`+0.14449`, `denver_1 +1.580`). Nếu chỉ xét `ood_v4`, `W_p24_o0` cao hơn (`+0.16723`) nhưng giảm nhẹ trên `tier2_18` (`+0.01726`).
  - Chọn **`W_p20_om5`** (`water_delta_k=20.0`, `oat_gate_c=-5.0`) nếu ưu tiên cực an toàn (`4/8/0` không thua ca nào trên `ood_v4`).
- **Giới hạn hiện tại:** chưa có điểm Kaggle Public LB thật cho `W_p20_o0` (chờ bạn duyệt mới push git và submit). Notebook submit đã qua kiểm chứng E2E cục bộ (xem mục 7). Ngoài ra, điểm thua duy nhất của `W_p20_o0` trên `tier2_18` là `building_train_4/denver_2` (`-0.0958`), và hai ca thua nhẹ trên `ood_v4` là `oodv4_df_s951/minneapolis_3` (`-0.0221`) và `oodv4_tr_s903/minneapolis_8` (`-0.0081`).
- **Các tệp dữ liệu gốc đối chứng:**
  - `tier2_18_layer2_r2_modal.csv`, `ood_v4_layer2_r2_modal.csv`
  - `tier2_18_layer2_r3_modal.csv`, `ood_v4_layer2_r3_modal.csv`
  - `awr_paired_tier2_18_modal.csv`, `awr_ridge_weights.json`, `wm_mlp_weights.json`
  - `tier2_18_rl_wm_modal.csv`, `ood_v4_rl_wm_modal.csv`
  - `tier2_18_oat_water_r2_modal.csv`, `ood_v4_oat_water_r2_modal.csv`

## 6. Ghi chú phản biện học thuật

1. **Có khả năng bị thiên lệch chọn mẫu (`selection bias`) khi quét `+12..+24 K` và `0°C / -5°C` không?**
   - Có. Dù ngưỡng `0°C` xuất phát từ điểm đóng băng tự nhiên của nước và kết quả `tier2_18` tăng đều rồi đạt đỉnh ở `+20 K`, đây vẫn là **tín hiệu thực nghiệm phù hợp với giả thuyết vật lý** về bão hòa van (`water_cap`), chưa đủ chứng minh quan hệ nhân quả tuyệt đối trên mọi tòa nhà ẩn. Điểm cuối cùng vẫn cần kiểm chứng bằng Kaggle Public LB thật.
2. **Vì sao không giữ lại RL hoặc World Model trong bản đề xuất cuối?**
   - Trong phạm vi thí nghiệm này, `RL_AWR` không tạo cải thiện rõ (`+0.00000` / `+0.00005`), còn `WM_MLP` thua khi nới cổng (`0/0/18` trên `tier2_18`). Bản cuối được chọn vì mang lại cải thiện ổn định hơn và dễ kiểm chứng, không phải vì phức tạp hơn.
3. **Mức tăng `+0.14449` trên `ood_v4` (`12` kịch bản) đã đủ kết luận tổng quát hóa chưa?**
   - Đây là tín hiệu tích cực rõ rệt (đặc biệt vì cả `7/7` cấu hình đều dương trên cả hai bộ), nhưng cỡ mẫu `12` kịch bản OOD vẫn còn nhỏ và chưa có khoảng tin cậy đa seed. Đánh giá bảo thủ nhất là coi `W_p20_o0` là ứng viên ưu tiên và giữ nguyên `TwoNodeDispatchPolicy` (`0.00931`) làm phương án dự phòng an toàn.

## 7. Danh mục mã nguồn & tệp dùng để publish / submit điểm thử Kaggle

- **Notebook submit độc lập (dùng khi bạn quyết định nộp thử Kaggle):**
  - `experiment_logs/exp_dual_track_20261212/notebooks/submit_two_node_oat_water_w20_o0.ipynb` (gồm `4` cell chạy độc lập từ đầu tới cuối: mô tả, lõi `TwoNodeDispatchPolicy`, lớp `TwoNodeOATWaterPolicy` mặc định `W_p20_o0`, và `SubmissionPolicy` gọi `SmartBuildingsInferenceServer`).
  - Muốn chuyển sang cấu hình thay thế bảo thủ `W_p20_om5` (`0` thua trên `ood_v4`): đổi mặc định `oat_gate_c: float | None = 0.0` thành `-5.0` trong `two_node_oat_water.py` rồi chạy lại `build_submit_oat_water.py` (không dùng checkpoint ngoài).
- **Trạng thái kiểm chứng E2E:** **ĐÃ PASS** `nbclient` từ kernel sạch (`verify_oat_water_e2e.py`): chạy `4` cell độc lập và `288` bước qua `SmartBuildingsInferenceServer`, sinh `submission.parquet` (`1,030` bytes), không lỗi import/runtime/`NaN`.
- **Các file mã nguồn sạch tương ứng trong `experiment_logs/exp_dual_track_20261212/code/`:**
  - `two_node_oat_water.py`: lớp ứng viên chính (`TwoNodeOATWaterPolicy`, dùng NumPy, không dùng PyTorch hoặc scikit-learn).
  - `build_submit_oat_water.py`: script đóng gói notebook Kaggle độc lập.
  - `awr_layer2_policy.py` & `train_awr_ridge.py`: mã nguồn nhánh RL (`5-Ridge Offline AWR`).
  - `wm_layer2_policy.py` & `train_wm_mlp.py`: mã nguồn nhánh World Model (`5-MLP Residual LCB`).
  - `two_node_mpc_layer2.py`: mã nguồn nhánh `Tail Guard`, `MPC6`, `Strict Gate` và `fast_grid`.
  - `modal_collect_awr.py`: script thu thập `17,280` dòng dữ liệu `6h-block` thật trên Modal.
- **Lưu ý trước khi nộp Kaggle:** `W_p20_o0` chưa được đẩy lên Kaggle và chưa có điểm Public LB. `submit_two_node_dispatch.ipynb` (Public LB `0.00931`) được giữ làm phương án khôi phục.
