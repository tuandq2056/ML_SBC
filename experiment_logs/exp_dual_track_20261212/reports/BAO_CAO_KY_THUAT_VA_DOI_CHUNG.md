# Báo cáo kỹ thuật & đối chứng thực nghiệm `CleanHBDV2FinalPolicy` (Track B)

## 1. Phạm vi và tuân thủ quy chuẩn bài thi

- **Mã nguồn sạch độc lập:** [clean_hbd_final.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/code/clean_hbd_final.py) (lớp `CleanHBDV2FinalPolicy`), **không kế thừa** bất kỳ lớp nào từ `nextgen_crown_v*` hay `physics_foundation.py`.
- **Thư viện runtime:** chỉ dùng thư viện chuẩn Python, `numpy` và `scipy.ndimage` (để tính diện tích phòng từ `zone_map`, có fallback nếu thiếu). Hoàn toàn không nạp `torch` hay `sklearn`.
- **Notebook đóng gói:** [submit_clean_hbd_v3_final.ipynb](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/notebooks/submit_clean_hbd_v3_final.ipynb), kiểm tra mã băm SHA-256 khi chạy và có `SubmissionPolicy._deterministic_fallback` dùng cận từ `action_spec`.
- **Khớp bit tuyệt đối:** đối chứng 288 bước trên `building_train_1/fairbanks_1` và `building_train_4/singapore_3` giữa `CleanHBDV2FinalPolicy()` và `CleanHBDV2Policy` cấu hình `HBDV3_Robust_Fine` đạt sai khác tối đa `0.0` ở cả hành động liên tục và rời rạc.

## 2. Kiến trúc vật lý trong `clean_hbd_final.py`

1. **Quan sát nhiệt 2 nút (`_step_model`, `_observe`):**
   Mô hình hóa từng phòng theo phương trình ẩn 2 nút giữa nhiệt độ không khí và khối nhiệt sàn (`zone_j_per_m2k=3800.0`, `mass_w_per_m2k=11.5`, `mass_rate=0.025`). Ở mỗi bước, bộ lọc dùng replay độ trễ 1 bước (`self.applied[-2]`) để cập nhật nhiễu quan sát `self.noise`, tải nền `self.load`, bước nhảy chế độ ngày/đêm `self.mode_step` và hệ số độ lợi nhiệt `self.gain`.
2. **Đếm người rời phòng đa nhóm (`_sense`):**
   Chuẩn hóa sai số nhiệt bằng `PERSON_W = 70.0 W` và độ nhạy phòng, trừ trung vị theo từng AHU để triệt nhiễu chung. Hỗ trợ học cả khi có 1 đến 6 người rời đi cùng lúc (`occ_max_learn_moved=6`, ngưỡng mẫu tối thiểu `5`), từ đó mở rộng dải nhiệt tiết kiệm (`occ_release_cold=7.0 K`, `occ_release_warm=10.5 K`) riêng cho các phòng đã về hết.
3. **Điều độ lưới đóng theo giá điện/carbon thực (`_eval_dispatch`, `_exact_elec_to_gas_ratio`):**
   Lưới đóng 9 mức áp suất tĩnh (`200..2000 Pa`) x 14 mức nhiệt độ cấp SAT (`285..305 K`) x 4 mức hồi lưu (`0.70, 0.50, 0.25, 0.0`). Trọng số quy đổi điện sang gas tính trực tiếp từ biểu giá TOU theo giờ và cường độ carbon giờ trong hàm thưởng của simulator, có tự động phân biệt nồi hơi thường và bơm nhiệt `ASHP` (`_ashp_votes` vs `_tank_votes`) và tính cả công suất bơm nước nóng `pump_w`.
4. **Khởi động sớm bền vững và nung nồi hơi (`_targets`, `get_action`):**
   - Dùng phân vị 90% (`np.quantile(..., 0.90)`) cho độ lệch sáng `late` và `gap`, khóa `lead_scale` trong `[0.70, 2.00]` (`lead_max_h=6.5`) để 1 phòng góc lệch nhẹ không kéo cả tòa 85 phòng bật sưởi từ nửa đêm.
   - Hoãn cập nhật `lead_scale` qua biến `_pending_late` nếu `num_occupants == 0` đầu giờ sáng để ngày nghỉ lễ không làm phình `lead_scale`.
   - Đưa nhánh nung nóng trước ca sáng (`cold_pre`: `target_w = 349.5 K` khi `outside_ema < 268.15 K`, `w_hrs <= 1.75 h`) lên trước nhánh `heat_clock < 24` để không bị ngắt khi vừa bắt đầu ramp, và hạ `target_w = 310.0 K` khi trời ấm (`outside_ema > 286.15 K`).

## 3. Diễn tiến đối chứng trên Modal (từng vòng cải tiến)

### Vòng 1: Tập 7 kịch bản chốt (`diag7`, 30 ngày, `task-4748`, `35/35` container)
- Bản nền trước đó `HBDV2_Pre65` thua `-1.104` trên `fairbanks_2`, `-0.120` trên `phoenix_1` và tụt tuần 3, tuần 4 ở `fairbanks_1`.
- Khi sửa `robust_lead` + `occ_holiday_guard` + `fix_precharge` + `warm_idle_water` + `finer_sat_grid` (`HBDV2_V3_WarmIdleFine`), điểm trung bình trên 7 kịch bản đạt **`+2.0397` / 30 ngày** so với `CrownV6` và **thắng cả `7/7`**: `fairbanks_1` từ `+1.103` lên `+5.845`, `fairbanks_2` từ `-1.104` lên `+2.455`, `phoenix_1` từ `-0.120` lên `+0.015`.
- Ngược lại, `reachable_ramp=True` làm giảm điểm (`+1.830` so với `+2.092`) nên bị loại bỏ.

### Vòng 2: Đủ `18` kịch bản 30 ngày (`tier2_18`, `task-4777`, `36/36` container)
So sánh giữa 2 ứng viên hàng đầu (tính tương đối so với `CrownV6`):

| Cấu hình | Mean vs `CrownV6` | Bỏ best1 (`trim1`) | Thắng vs V6 | Mean vs `CleanV3_Comp2` | Tổng dCmf vs V6 | Theo tuần (`W1, W2, W3, W4`) | Tốc độ |
|---|---:|---:|---:|---:|---:|---|---:|
| `HBDV2_Pre65` | `+0.66020` | `+0.54825` | `16/18` | `+0.45601` (`15/18`) | `+7.669` | `+0.405, +0.282, +0.012, -0.039` | `2.272 ms` |
| `HBDV3_AHU_Fine` | `+1.23857` | `+0.96313` | `17/18` | `+1.03438` (`17/18`) | `-2.281` | `+0.416, +0.377, +0.199, +0.246` | `2.982 ms` |
| **`HBDV3_Robust_Fine`** | **`+1.20860`** | **`+0.93589`** | **`18/18`** | **`+1.00441` (`17/18`)** | **`+0.834`** | **`+0.436, +0.377, +0.170, +0.225`** | **`2.678 ms`** |

Chi tiết 3 fold trên `HBDV3_Robust_Fine` đều cân bằng: Fold 0 = `+1.28324`, Fold 1 = `+1.05949`, Fold 2 = `+1.28307`; khí hậu lạnh (7 kịch bản) đạt `+2.25376` (`7/7` thắng), khí hậu ấm/vừa (11 kịch bản) đạt `+0.54350` (`11/11` thắng).

### Vòng 3: Tập OOD độc lập `ood_v4` (`12x30d`, `task-4824`, `24/24` container)
Tập OOD gồm 12 kịch bản mới chưa từng thấy (`74–139` phòng, có 4 tòa `DEFAULT_RANGES` và 2 cấu hình `AirSourceHeatPump`):
- **`HBDV3_Robust_Fine`**:
  - Vượt `CrownV6`: **`+0.76694` / 30 ngày** (`11/12` thắng, `W1=+0.362, W2=+0.180, W3=+0.134, W4=+0.091`, tốc độ `4.332 ms/step`).
  - Vượt `CleanV3_Comp2`: **`+0.47583` / 30 ngày** (`11/12` thắng; bỏ best1 `minneapolis_1` vẫn còn `+0.23297`).
  - Vượt Track A (`CleanV4_S2_0600`): **`+0.45622` / 30 ngày** (`11/12` thắng).
- **`HBDV3_AHU_Fine`**: đạt `+0.74709` vs `CrownV6` (`11/12` thắng, `4.789 ms/step`), tổng `dCmf = -9.231` (tệ hơn `Robust_Fine` trên cả OOD lẫn `dCmf` tập train).
- Vì `HBDV3_Robust_Fine` thắng `18/18` trên `tier2_18`, giữ `sum_dCmf = +0.834` dương, và thắng hơn `HBDV3_AHU_Fine` trên `ood_v4` (`+0.76694` vs `+0.74709`) với tốc độ nhanh hơn, **`HBDV3_Robust_Fine` là lựa chọn tốt hơn rõ rệt**.

### Chẩn đoán Track A trên OOD (`ood_diag4`, `task-4756`, `12/12` container)
Đối chứng 3 biến thể của `CleanV4TrackAPolicy` trên `singapore_2`, `atlanta_4`, `minneapolis_5`, `denver_4`:
- Tắt `enable_gpu_occ` (`V4A_NoGPUOcc`) cho kết quả trùng với `CleanV4_S2_0600` (`singapore_2 +0.4027`, `atlanta_4 +0.1637`, `minneapolis_5 -0.2602`, `denver_4 -0.3182`).
- Bật `enable_gpu_occ` (`V4A_NoEarlyRamp`, `V4A_OpusGated`) làm tụt nghiêm trọng trên tòa OOD (`denver_4` tụt `-15.25` và `-10.86` comfort, `minneapolis_5` tụt `-2.35` và `-1.06` comfort), xác nhận bộ suy đoán occupancy huấn luyện trên tập train không tổng quát sang tòa `DEFAULT_RANGES`.

## 4. Nguồn dữ liệu đối chứng

- `tier2_18` HBD v3: [tier2_18_hbd_v3_modal.csv](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/results/tier2_18_hbd_v3_modal.csv)
- `diag7` HBD v3: [diag7_hbd_v3_modal.csv](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/results/diag7_hbd_v3_modal.csv)
- `ood_v4` HBD v3: [ood_v4_hbd_v3_modal.csv](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/results/ood_v4_hbd_v3_modal.csv)
- `ood_v4` baselines & Track A: [ood_v4_anchors_and_track_a_modal.csv](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/results/ood_v4_anchors_and_track_a_modal.csv)
- `ood_diag4` Track A: [ood_diag4_track_a_modal.csv](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/results/ood_diag4_track_a_modal.csv)
- Notebook dựng sạch: [submit_clean_hbd_v3_final.ipynb](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/notebooks/submit_clean_hbd_v3_final.ipynb)

- Kiểm chứng E2E & Stress Test: [final_verification_audit.json](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/results/final_verification_audit.json)

## 5. Kết quả kiểm thử đóng gói E2E & Stress Test (`ALL_GATES_PASS = True`)

- **SHA-256 `clean_hbd_final.py`:** `6b52a7095364d2ef7903dd659850d708990cc7c351f4948fead10381d0cabdca`
- **Khớp bit `0.0` (288 bước):** `B1_fb1` (`max_cont_diff=0.0, max_disc_diff=0`), `B4_sg3` (`max_cont_diff=0.0, max_disc_diff=0`).
- **Chạy thực tế notebook (`nbclient` 288 bước):** `PASS` trong `23.9s`, tạo `submission.parquet = 1030 bytes`.
- **Day-4 Stress Harness (`< 5.0 ms/step`):**
  - `B2_fb2_day4` (`1152` bước): `3.158 ms/step`, `PASS`
  - `B7_fb7_day4` (`1152` bước): `1.605 ms/step`, `PASS`
  - `ASHP_oodv4_tr_s903_at4` (`288` bước): `1.407 ms/step`, `PASS`
  - `NaN_injection_B1_phx5` (`288` bước, tiêm `obs[:]=NaN` tại bước 50): `0.787 ms/step`, `nan_safe=True`, `PASS`
