# Báo cáo kỹ thuật và đối chứng thực nghiệm TwoNodeDispatchPolicy

Báo cáo này ghi lại quá trình thiết kế, cơ sở vật lý, thành phần học trực tuyến, kết quả kiểm chứng 30 ngày trên hai tập đánh giá (`18x30d` và tập OOD độc lập `ood_v4`), các thí nghiệm loại bỏ giả thuyết sai, và đóng gói bài nộp Kaggle `ref 59740050` cho `TwoNodeDispatchPolicy` ([two_node_dispatch.py](../code/two_node_dispatch.py)).

## 1. Bối cảnh và động lực thiết kế

Sau khi `CleanV3_Comp2` (kế thừa từ chuỗi `Crown v6` với `2R2C ARX`, `8-feature RLS`, `CtrlY RLS`, `5-step MPC` và 3 mở rộng vật lý) đạt `0.00959` trên Public Leaderboard, hai hạn chế lớn của hướng tiếp cận cũ lộ ra khi kiểm chứng sang các tòa nhà chưa từng thấy (`ood_v4`, `12` kịch bản từ 74 đến 139 phòng, có `4` tòa dùng `DEFAULT_RANGES` và `2` cấu hình bơm nhiệt `ASHP`):

1. **Mất ổn định khi gắn mô hình neural học từ tập train:** Khi bật bộ suy đoán người rời phòng huấn luyện bằng GPU (`enable_gpu_occ=True` trong `ood_diag4_gpu_occ_modal.csv`), điểm trên tòa `DEFAULT_RANGES` `oodv4_df_s951/denver_4` sụt `-6.126` đến `-8.728` điểm thưởng (mất `-10.178` đến `-14.565` điểm comfort) so với `CleanV3_Comp2`, còn `minneapolis_5` sụt `-0.686` đến `-1.439`. Tốc độ chạy cũng tăng lên `8.33` đến `12.79 ms/bước`.
2. **Nút thắt của kiến trúc kế thừa nhiều tầng:** Chuỗi `Crown` đánh giá lưới `(SAT, hồi lưu)` ở một mức áp suất tĩnh duy nhất `p_exact` tính từ phòng cần lưu lượng lớn nhất, khiến một vài phòng lệch nhẹ dễ kéo áp suất cả AHU lên cao và làm tốn điện quạt. Ngoài ra việc duy trì nhiều tầng hồi quy RLS nối tiếp cộng `5-step MPC` khiến thời gian chạy trên OOD tăng lên `5.0` đến `10.6 ms/bước`.

Vì vậy `TwoNodeDispatchPolicy` được viết mới thành một module độc lập trong [two_node_dispatch.py](../code/two_node_dispatch.py) (không kế thừa từ `Crown`, không nạp PyTorch hay scikit-learn), tập trung vào hai mục tiêu: mô hình hóa gọn để không overfit sang tòa mới và giải tối ưu đồng thời trên lưới 3 chiều `(áp suất tĩnh, SAT, hồi lưu)`.

## 2. Kiến trúc mã nguồn và cơ chế hoạt động

Toàn bộ bài nộp tại [submit_two_node_dispatch.ipynb](../notebooks/submit_two_node_dispatch.ipynb) gồm `3` cell (`0` output) và `2` lớp:

1. `TwoNodeDispatchPolicy` (`795` dòng, `21` phương thức, `23` tham số trong `DEFAULTS`):
   - **Hình học và giải mã I/O (`__init__`, `_cache_indices`, `_geometry_areas`, `_zone_temps`, `_clock`, `_encode`, `_decode_scalar`):** Đọc danh sách vùng và ánh xạ vào/ra từ metadata. Diện tích từng phòng được trích từ bản đồ `zone_map` qua `scipy.ndimage.label` (`0.04 * pixel`, tối thiểu `4.0 m2`, dự phòng `55.0 m2` nếu thiếu SciPy).
   - **Mô hình nhiệt hai nút và học trực tuyến (`_step_model`, `_observe`):** Mỗi phòng được mô phỏng bằng hai nút nhiệt độ: nút không khí `est` và nút khối nhiệt sàn `self.mass` cập nhật với `mass_rate = 0.025`, hệ số ghép nối `coupling = 11.5 * area`, nhiệt dung `zone_j_per_m2k = 3800.0`. Ở mỗi bước 5 phút, bộ lọc dùng hành động đã phát ở bước trễ 1 nhịp (`self.applied[-2]`) so với nhiệt độ quan sát để tính sai số dự báo `err` (cắt trong `[-3.0, 3.0]`) và cập nhật 4 đại lượng từng phòng: độ nhiễu `noise` (EMA `0.95 / 0.05`), bước nhảy tải chế độ ngày/đêm `mode_step` (khi chuyển ca ngày/đêm ở `applied[-3][3] != md`), tải nền `load` (tốc độ học `disturbance_rate = 0.78`), và độ lợi truyền nhiệt `gain` (bước gradient chuẩn hóa `gain_rate = 0.042 * err * ... * drive / (drive^2 + 400^2)`, giữ trong `[0.35 * gain0, 3.0 * gain0]`).
   - **Phát hiện người rời phòng (`_sense`):** Dùng biến thiên tổng số người `num_occupants` và phần dư nhiệt đã khử trung vị từng AHU. Hệ thống lọc mẫu sạch bằng thống kê `MAD` (`kth > 6.5 * spread`, `kth > 2.4 * runner`), giữ tối đa 400 mẫu chữ ký nhiệt trong `self.samples`, cho phép học ngay khi có `1..6` người rời đi cùng lúc (`occ_max_learn_moved = 6`). Khi số lượt rời phòng đạt sức chứa ước lượng của phòng, biên nhiệt tiết kiệm được mở rộng thêm `occ_release_cold = 7.0 K` và `occ_release_warm = 10.5 K`.
   - **Lập lịch và thích nghi giờ bật sưởi (`_targets`, `_hours_to_start`):** Trước giờ vào ca (`wait <= lead`), mục tiêu `low`/`high` được dẫn tuyến tính về `comfort_band` trong khoảng `lead` từ `0.55` đến `6.50` giờ, tính theo phân vị 90% độ hụt nhiệt (`q90`). Tại 06:00 sáng, độ lệch `q90` (`late`) chỉnh hệ số `lead_scale` (`* 1.15` nếu `late > 0.35`, `* 0.95` nếu `late < 0.08`, kẹp trong `[0.70, 2.00]`). Nếu sáng sớm chưa có người (`count == 0`, ví dụ ngày nghỉ lễ), cập nhật được tạm giữ ở `_pending_late` và hủy nếu cả ngày không có người (`empty_confirm_h = 0.25 h`). Ngoài giờ hoặc khi tòa trống, `_targets()` trả về `engaged = False`.
   - **Điều độ lưới đóng 3 chiều và thủy lực (`_eval_dispatch`, `_exact_elec_to_gas_ratio`, `get_action`, `_safe_action`):** Trên mỗi AHU đang hoạt động, hàm đánh giá đồng thời lưới `9` mức áp suất tĩnh (`200..2000 Pa`) x `14` mức nhiệt độ cấp SAT (`285..305 K`) x `4` mức hồi lưu (`0.70, 0.50, 0.25, 0.0`) = `504` tổ hợp. Với mỗi tổ hợp, thuật toán giải trực tiếp độ mở damper (`>= 0.10`), lưu lượng khí, công suất coil (`DISCHARGE_LIMIT_K = 308.15 K`), nhiệt độ phòng sau 1 bước, phạt comfort khớp đường tuyến tính tới `5.0 K` rồi bậc hai của simulator (`comfort_base_w = 34000.0`), điện quạt, điện lạnh (`COOLING_COP = 3.5`), điện bơm (`PUMP_EFF = 0.70`) và chi phí gia nhiệt theo biểu giá TOU + carbon từng giờ (`_exact_elec_to_gas_ratio`). Trong `get_action()`, hệ thống tự phân biệt nồi hơi bình chứa với bơm nhiệt `ASHP` qua số phiếu phản hồi nước cấp (`_ashp_votes` so với `_tank_votes`), điều chỉnh áp suất bơm `pump_bar`, nung nước cấp `349.5 K` trước sáng cực lạnh (`cold_pre` kiểm tra trước nhánh `heat_clock < 24`), và hạ nước chờ về `310.0 K` khi `outside_ema > 286.15 K`.
2. `SubmissionPolicy(TwoNodeDispatchPolicy)` ở Cell 2 của notebook: bọc quanh lớp lõi để nối với `SmartBuildingsInferenceServer`, kiểm tra hữu hạn cho đầu ra và gọi `_deterministic_fallback()` nếu gặp lỗi bất thường.

## 3. Vị trí trong Machine Learning và so sánh với `Crown v6 / CleanV3_Comp2`

Xét đúng bản chất thuật toán, `TwoNodeDispatchPolicy` **không dùng mạng neural, World Model hay Offline RL** (0 trọng số huấn luyện trước). Thành phần học máy của nó thuộc nhánh **Online Learning (học trực tuyến trên luồng dữ liệu từng tòa nhà mới)**:

- `_observe()` thực hiện **Online Normalized-LMS / Stochastic Gradient Regression** bậc 1 trên chuỗi thời gian để ước lượng `load`, `mode_step` và `gain` của từng phòng (tương đương vai trò của Online `RLS` bậc 2 trong `Crown`, nhưng giảm số chiều tham số để hạn chế overfit khi sang tòa mới).
- `_sense()` thực hiện **Online Unsupervised Calibration** (lọc ngoại lai bằng `MAD`, ước lượng chuẩn 1 người dùng) để gán nhãn phòng trống.
- `get_action()` và `_targets()` thực hiện phân loại nhị phân trực tuyến (`Boiler` vs `ASHP`) và điều chỉnh tham số `lead_scale` theo phản hồi sai số từng ngày.
- `_eval_dispatch()` là bộ **tối ưu hóa giải tích đóng** chạy trên mô hình vừa học.

Bảng dưới đây đối chiếu trực tiếp hai kiến trúc (đã kiểm tra chéo trên toàn bộ mã nguồn):

| Tiêu chí | `Crown v6 / CleanV3_Comp2` (`0.00959`) | `TwoNodeDispatchPolicy` (`ref 59740050`) |
|---|---|---|
| Cấu trúc code | Kế thừa 6 file (`physics_foundation` tới `clean_v3_hypotheses`) | 1 file độc lập, 1 lớp chính, 23 tham số `DEFAULTS` |
| Mô hình nhiệt | `2R2C ARX` + `8-feat Solar/Occ RLS` + `CtrlY RLS` + observer phụ cho occupancy | 1 mô hình 2 nút hợp nhất (không khí + `mass`) học `load`, `mode_step`, `gain` |
| Tìm kiếm AHU | `SAT` x `recirc` + lưới `economizer` 5%, khóa 1 mức áp suất `p_exact` | Lưới 3 chiều đồng thời `9` áp suất x `14` SAT x `4` hồi lưu (`504` điểm) |
| Lookahead | `5-step MPC` (top-12) + `Cooling Guard` | Tối ưu 1 bước đóng + dẫn trước qua `mass_now` và `_targets` |
| Hàm phạt comfort | Bậc hai ngay từ `0 K` (`violation + 2*violation^2`, `65000`) | Tuyến tính tới `5 K`, bậc hai trên `5 K` (`34000`, khớp simulator) |
| Giờ vào ca | `CtrlY` theo trung bình cụm AHU (`max_lead 3.5h`) + bước `05:55` | Phản hồi `q90` (`max_lead 6.5h`) + hoãn ngày nghỉ `_pending_late` |
| Rời phòng | Học 1 người (`V6`) + `H1` (`2..8` người), nới `-3 K / +10 K` | Học ngay `1..6` người trên bộ lọc chính, nới `-7 K / +10.5 K` |
| Tốc độ trên OOD | `~5.0` đến `10.6 ms/bước` | Trung bình `4.332 ms/bước` (`2.678 ms/bước` trên train) |

## 4. Kết quả đối chứng thực nghiệm trên Modal

### 4.1. Thất bại của mô hình neural GPU trên tòa OOD (`ood_diag4_gpu_occ_modal.csv`)

Thử nghiệm trên 4 kịch bản OOD (`12` container) cho thấy khi bật mạng neural dự đoán người dùng học từ tập train (`enable_gpu_occ=True`), mô hình sụp nặng trên tòa `DEFAULT_RANGES`:

| Biến thể | Kịch bản OOD | Chênh thưởng vs `CleanV3` | Chênh comfort vs `CleanV3` | Tốc độ (`ms/bước`) |
|---|---|---:|---:|---:|
| `V4A_NoEarlyRamp` (GPU Occ BẬT) | `oodv4_df_s951/denver_4` | `-8.7281` | `-14.565` | `9.68` |
| `V4A_OpusGated` (GPU Occ BẬT) | `oodv4_df_s951/denver_4` | `-6.1262` | `-10.178` | `9.68` |
| `V4A_NoGPUOcc` (GPU Occ TẮT) | `oodv4_df_s951/denver_4` | `-0.3182` | `-0.325` | `6.77` |
| `V4A_NoEarlyRamp` (GPU Occ BẬT) | `oodv4_df_s950/minneapolis_5` | `-1.4387` | `-1.757` | `8.34` |
| `V4A_OpusGated` (GPU Occ BẬT) | `oodv4_df_s950/minneapolis_5` | `-0.6864` | `-0.467` | `8.33` |
| `V4A_NoGPUOcc` (GPU Occ TẮT) | `oodv4_df_s950/minneapolis_5` | `-0.2602` | `+0.342` | `6.30` |
| `V4A_NoEarlyRamp` (GPU Occ BẬT) | `oodv4_tr_s903/atlanta_4` | `-0.5737` | `-0.810` | `12.00` |
| `V4A_NoGPUOcc` (GPU Occ TẮT) | `oodv4_tr_s903/atlanta_4` | `+0.1637` | `+0.469` | `10.05` |
| `V4A_NoEarlyRamp` (GPU Occ BẬT) | `oodv4_tr_s901/singapore_2` | `+0.0830` | `+0.250` | `10.99` |
| `V4A_NoGPUOcc` (GPU Occ TẮT) | `oodv4_tr_s901/singapore_2` | `+0.4027` | `+0.800` | `9.40` |

### 4.2. Kết quả 18 kịch bản train 30 ngày (`tier2_18_two_node_modal.csv`)

Trên `18x30d`, `TwoNodeDispatchPolicy` thắng `18/18` trước `CrownV6` (`+1.20860`, bỏ kịch bản cao nhất còn `+0.93589`, `sum_dCmf = +0.834`, trung bình 3 fold `[+1.28324, +1.05949, +1.28307]`, 4 tuần `[+0.43633, +0.37730, +0.17009, +0.22488]`, khí hậu lạnh `+2.25376` thắng `7/7`, khí hậu ấm `+0.54350` thắng `11/11`) và thắng `17/18` trước `CleanV3_Comp2` (`+1.00441`):

| Kịch bản | `CrownV6` | `CleanV3_Comp2` | `TwoNode` | Chênh vs V6 | Chênh vs V3 | `ms/bước` |
|---|---:|---:|---:|---:|---:|---:|
| `building_train_1/denver_7` | `-12.767` | `-12.671` | `-12.596` | `+0.1711` | `+0.0754` | `2.26` |
| `building_train_1/fairbanks_1` | `-365.231` | `-363.736` | `-359.387` | `+5.8446` | `+4.3496` | `1.90` |
| `building_train_1/phoenix_5` | `-121.801` | `-121.897` | `-120.984` | `+0.8169` | `+0.9134` | `2.22` |
| `building_train_2/atlanta_3` | `-23.571` | `-23.605` | `-23.305` | `+0.2656` | `+0.2999` | `4.05` |
| `building_train_2/fairbanks_2` | `-86.984` | `-86.427` | `-84.528` | `+2.4553` | `+1.8991` | `3.62` |
| `building_train_2/singapore_1` | `-40.152` | `-40.170` | `-39.662` | `+0.4897` | `+0.5078` | `3.61` |
| `building_train_4/atlanta_5` | `-53.814` | `-53.850` | `-52.987` | `+0.8272` | `+0.8635` | `3.04` |
| `building_train_4/denver_2` | `-39.789` | `-39.648` | `-38.871` | `+0.9184` | `+0.7776` | `2.63` |
| `building_train_4/singapore_3` | `-56.239` | `-56.283` | `-55.185` | `+1.0539` | `+1.0981` | `3.10` |
| `building_train_5/denver_3` | `-28.633` | `-28.574` | `-28.138` | `+0.4953` | `+0.4361` | `3.35` |
| `building_train_5/phoenix_1` | `-16.550` | `-16.474` | `-16.535` | `+0.0154` | `-0.0605` | `3.78` |
| `building_train_5/singapore_4` | `-45.463` | `-45.455` | `-45.107` | `+0.3562` | `+0.3479` | `3.28` |
| `building_train_7/atlanta_8` | `-49.749` | `-49.430` | `-49.055` | `+0.6946` | `+0.3747` | `2.14` |
| `building_train_7/fairbanks_7` | `-61.569` | `-61.183` | `-59.505` | `+2.0648` | `+1.6788` | `1.71` |
| `building_train_7/phoenix_3` | `-45.816` | `-45.793` | `-45.429` | `+0.3870` | `+0.3634` | `2.06` |
| `building_train_8/atlanta_1` | `-33.684` | `-33.649` | `-33.360` | `+0.3242` | `+0.2886` | `1.76` |
| `building_train_8/fairbanks_8` | `-177.316` | `-176.614` | `-173.489` | `+3.8268` | `+3.1248` | `1.80` |
| `building_train_8/singapore_7` | `-44.915` | `-44.908` | `-44.167` | `+0.7479` | `+0.7412` | `1.89` |

### 4.3. Kết quả 12 kịch bản OOD độc lập (`ood_v4_two_node_modal.csv`)

Trên `ood_v4` (`12x30d`), `TwoNodeDispatchPolicy` thắng `11/12` kịch bản trước cả `CrownV6` (`+0.76694`, 4 tuần `[+0.3621, +0.1799, +0.1342, +0.0907]`) lẫn `CleanV3_Comp2` (`+0.47583`, bỏ `minneapolis_1` còn `+0.23297`, trung bình 11 kịch bản ngoài `denver_1` là `+0.89711`) và thắng `11/12` trước nhánh kế thừa `CleanV4_S2_0600` (`+0.45622`):

| Kịch bản OOD | `CrownV6` | `CleanV3` | `CleanV4_S2` | `TwoNode` | Chênh vs V6 | Chênh vs V3 | `ms/bước` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oodv4_df_s950/denver_1` | `-62.603` | `-61.987` | `-61.972` | `-66.145` | `-3.5425` | `-4.1583` | `4.12` |
| `oodv4_df_s950/minneapolis_5` | `-61.374` | `-61.352` | `-61.612` | `-61.285` | `+0.0897` | `+0.0671` | `3.74` |
| `oodv4_df_s951/denver_4` | `-34.795` | `-34.722` | `-35.040` | `-34.198` | `+0.5975` | `+0.5243` | `4.00` |
| `oodv4_df_s951/minneapolis_3` | `-42.196` | `-41.755` | `-41.748` | `-41.172` | `+1.0237` | `+0.5830` | `4.15` |
| `oodv4_tr_s901/minneapolis_1` | `-101.739` | `-101.061` | `-101.068` | `-97.913` | `+3.8259` | `+3.1473` | `4.64` |
| `oodv4_tr_s901/singapore_2` | `-40.794` | `-40.793` | `-40.390` | `-40.283` | `+0.5112` | `+0.5106` | `5.32` |
| `oodv4_tr_s902/minneapolis_2` | `-57.527` | `-57.380` | `-57.348` | `-56.530` | `+0.9965` | `+0.8492` | `4.28` |
| `oodv4_tr_s902/singapore_5` | `-52.726` | `-52.736` | `-52.469` | `-52.376` | `+0.3500` | `+0.3605` | `4.92` |
| `oodv4_tr_s903/atlanta_4` (ASHP) | `-33.962` | `-33.959` | `-33.795` | `-33.723` | `+0.2387` | `+0.2359` | `5.64` |
| `oodv4_tr_s903/minneapolis_8` | `-28.139` | `-27.958` | `-27.957` | `-27.050` | `+1.0892` | `+0.9084` | `4.60` |
| `oodv4_tr_s904/fairbanks_3` | `-123.818` | `-122.527` | `-122.541` | `-120.435` | `+3.3829` | `+2.0919` | `3.81` |
| `oodv4_tr_s904/phoenix_7` | `-39.712` | `-39.662` | `-39.716` | `-39.072` | `+0.6405` | `+0.5901` | `2.78` |

### 4.4. Thử nghiệm loại bỏ cơ chế nới đuôi `cliff_tail` (`all30_cliff_tail_v4_modal.csv`)

Để kiểm tra xem có thể cứu `oodv4_df_s950/denver_1` mà không làm hỏng các tòa lạnh khác hay không, `3` biến thể (`HBDV4_CliffTail`, `HBDV4_CliffBoost`, `HBDV4_StrongTail` trong [clean_hbd_v4.py](../code/clean_hbd_v4.py)) đã được chạy đối chứng đủ `90/90` container trên toàn bộ `18x30d + 12x30d OOD`:

| Biến thể | `18x30d` vs `CrownV6` | `18x30d` vs bản chốt | `ood_v4` vs `CrownV6` | `ood_v4` vs bản chốt | Nhận xét thực nghiệm |
|---|---:|---:|---:|---:|---|
| Bản chốt (`TwoNode`) | `+1.20860` | `0.00000` | **`+0.76694`** | `0.00000` | Tổng quát OOD tốt nhất (`11/12` thắng) |
| `HBDV4_CliffTail` | `+1.18408` | `-0.02452` | `+0.73726` | `-0.02968` | Thua ở cả 2 tập (`0` trận thắng) |
| `HBDV4_CliffBoost` | **`+1.22626`** | `+0.01766` | `+0.73240` | `-0.03454` | `denver_1` tăng `+0.264`, nhưng `fairbanks_3` mất `-0.727` và `fairbanks_2` mất `-0.459` |
| `HBDV4_StrongTail` | `+1.21946` | `+0.01086` | `+0.71762` | `-0.04932` | Kéo tụt OOD sâu hơn |

Kết quả bác bỏ `cliff_tail` trên tập OOD. Điểm sáng duy nhất là công tắc `enable_preheat_boost` giúp cải thiện trên `7/18` kịch bản train (`fairbanks_1 +0.229`, `atlanta_1 +0.206`, `fairbanks_7 +0.195`), sẽ được tách riêng kiểm tra nếu làm vòng kế tiếp.

## 5. Tinh gọn mã nguồn, kiểm thử đóng gói và bài nộp Kaggle

Trước khi đóng gói nộp bài, toàn bộ phần mã thừa đã được loại bỏ khỏi [two_node_dispatch.py](../code/two_node_dispatch.py) và [submit_two_node_dispatch.ipynb](../notebooks/submit_two_node_dispatch.ipynb) (bỏ các tham số ngưỡng chờ không dùng đến, khối kiểm tra mã băm, lệnh ghi file tạm và các dòng kiểm tra lặp). Kiểm chứng cuối trong [two_node_dispatch_audit.json](../results/two_node_dispatch_audit.json) (`ALL_GATES_PASS = True`) ghi nhận:

- **Kiểm tra AST:** `0` từ khóa dư thừa, `0` dấu chấm phẩy `;`, `0` import/thuộc tính không dùng, `23/23` tham số `DEFAULTS` đều được đọc khi chạy.
- **Khớp bit `0.0` (288 bước):** `building_train_1/fairbanks_1` (`max_cont_diff = 0.0`, `max_disc_diff = 0`) và `building_train_4/singapore_3` (`max_cont_diff = 0.0`, `max_disc_diff = 0`).
- **Chạy thực tế notebook (`nbclient` 288 bước):** hoàn tất trong `20.0s`, tạo `submission.parquet` (`1030 bytes`).
- **Day-4 Stress Harness (`< 5.0 ms/bước`):** `B2_fb2_day4` (`1152` bước, `2.671 ms/bước`), `B7_fb7_day4` (`1152` bước, `1.346 ms/bước`), `ASHP_oodv4_tr_s903_at4` (`288` bước, `1.200 ms/bước`), `NaN_injection_B1_phx5` (`288` bước, `0.619 ms/bước`, `nan_safe = True`).
- **Bài nộp Kaggle:** kernel `https://www.kaggle.com/code/meoluoi3/submit-two-node-dispatch` (Version 1, private, `KernelWorkerStatus.COMPLETE`), mã `Submission ref 59740050` trên cuộc thi `neurips-2026-smart-buildings`.

## 6. Hạn chế còn lại và hướng theo dõi

1. Trên các tòa có 10% phòng góc cách nhiệt yếu như `oodv4_df_s950/denver_1` (`U = 1.84 W/m2K`), việc ngắt hoàn toàn HVAC ngoài giờ kết hợp phân vị `q90` khiến phòng góc tụt sâu cuối tuần và bị trừ comfort sáng thứ Hai (`-4.158` so với `CleanV3_Comp2`).
2. Hai tòa OOD quy mô lớn chạy trên 1 CPU Modal đạt `5.643 ms/bước` (`atlanta_4`) và `5.315 ms/bước` (`singapore_2`), nhỉnh hơn ngưỡng `5.0 ms`.
3. Sau khi có điểm Public LB của `ref 59740050`, bước hợp lý tiếp theo nếu cần cải thiện thêm là tách riêng `enable_preheat_boost` (không kèm `cliff_tail`) và vectorize giảm thời gian `_eval_dispatch` cho tòa trên 100 phòng.
