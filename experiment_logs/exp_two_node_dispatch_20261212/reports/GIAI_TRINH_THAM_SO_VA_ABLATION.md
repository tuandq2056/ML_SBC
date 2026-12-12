# Giải trình Tham số, Kết quả Test Buổi Sáng & Ablation 144 Container (`TwoNodeDispatchPolicy`)

Tài liệu này tổng hợp đầy đủ nguồn gốc toàn bộ hằng số và `23` tham số `DEFAULTS` trong [two_node_dispatch.py](../code/two_node_dispatch.py), kèm số liệu thực đo từ các đợt test buổi sáng và bảng Ablation `144` container trên Modal (`12/12/2026`).

Mốc thực tế trên Kaggle Public LB (`ref 59740050`): **`0.00931`** (giảm từ `0.00959` của `Crown v6` / `CleanV3_Comp2` và `0.00957` của đồng đội).

---

## 1. Giải trình toàn bộ tham số của `TwoNodeDispatchPolicy`

Để tránh nhầm lẫn giữa quy ước môi trường với tham số điều chỉnh, toàn bộ các con số trong [two_node_dispatch.py](../code/two_node_dispatch.py) được tách thành **3 tầng rõ ràng**:

### Tầng A: Hằng số bất biến của simulator `smart_buildings` (không phải hyperparameter)

| Nhóm | Biến & Giá trị | Nguồn gốc & Vai trò |
| :--- | :--- | :--- |
| Nhiệt & Khí động | `AIR_CP = 1207.2` | Nhiệt dung riêng thể tích không khí ($1.2 \times 1006\text{ J/m}^3\text{K}$). |
| Van nước | `WATER_VALVE_CAP = 125.4` | $4180 \times 1000 \times 0.108 / 3600\text{ W/K}$ ở `1 bar` từ thông số van simulator. |
| Giới hạn AHU | `DISCHARGE_LIMIT_K = 308.15`, `DESIGN_PRESSURE_PA = 2000.0`, `MIN_PRESSURE_PA = 200.0`, `MIN_DAMPER = 0.10`, `MAX_RECIRC = 0.70` | Biên vận hành phần cứng AHU trong simulator. |
| Hiệu suất | `FAN_EFF = 0.90`, `COOLING_COP = 3.5`, `PUMP_EFF = 0.70` | Hiệu suất quạt, chiller và bơm nước của simulator. |
| Thời gian & Người | `STEP_SECONDS = 300.0`, `PERSON_W = 70.0` | Bước mô phỏng 5 phút (`300 s`) và thân nhiệt danh định 1 người (`70 W`). |
| Giá điện & Carbon | `_ELEC_WEEKDAY_CENTS` (`16/18/20`), `_CARBON_BY_HOUR` (`87.8..104.7`), `_GAS_CENTS_KWH = 2.661`, `_GAS_CARBON_KG_MWH = 181.25`, `_GAS_TO_ELEC_DENOM = 205/80` | Trích trực tiếp từ hàm tính thưởng của simulator trong `_exact_elec_to_gas_ratio`. |
| Phạt comfort | Ngưỡng `5.0 K` trong `shape` | Khớp hàm phạt tuyến tính tới `5.0 K`, vượt `5.0 K` mới chuyển bậc hai. |
| Lưới tìm kiếm | `PRESSURES` (`9` mức `200..2000 Pa`), `SETPOINTS` (`14` mức `285..305 K`), `RECIRCULATIONS` (`4` mức `0.70, 0.50, 0.25, 0.0`) | Rời rạc hóa vùng hành động hợp lệ của AHU thành `504` tổ hợp. |

### Tầng B & C: Bảng phân loại trung thực toàn bộ 23 tham số `DEFAULTS`

Không phải cả `23` số dưới đây đều là kết quả quét lưới (exhaustive sweep). Ta tách rõ `4` nhóm theo nguồn gốc và mức độ kiểm chứng (`5 + 5 + 6 + 7 = 23`):
1. **Quy ước simulator / ngưỡng thiết bị (`5` tham số):** Kế thừa từ môi trường, quy đổi hàm thưởng hoặc giới hạn phần cứng.
2. **Prior động lực học & hằng số thời gian (`5` tham số):** Chọn theo đơn vị vật lý và thời gian đáp ứng (`dt = 300s`), chưa chạy sweep từng nấc riêng lẻ.
3. **Tinh chỉnh có dấu vết thí nghiệm / lineage (`6` tham số):** Có xuất xứ từ phép thử trước (`canary_ofat.py`, `diag7`, `OccRelax6`, `Poisson Vacancy`, `Crown v6`), nhưng không phải tất cả đều có bảng sweep liên tục.
4. **Prior điều khiển & heuristic (`7` tham số):** Lựa chọn kỹ thuật hợp lý theo kinh nghiệm vận hành, chưa có bảng sweep độc lập.

| Tham số (`DEFAULTS`) | Giá trị | Phân loại trung thực | Nguồn gốc & Giải trình chi tiết |
| :--- | :---: | :--- | :--- |
| `zone_j_per_m2k` | `3800.0` | Quy ước vật lý / repo | Nhiệt dung sàn $3800\text{ J/m}^2\text{K}$ dùng chung quy ước với `physics_foundation.py` (`L95`), chuẩn hóa `gain0 = 300 / (3800 * area)`. |
| `comfort_base_w` | `34000.0` | Quy đổi từ reward | Suy ra từ tỷ trọng `0.6` (comfort) và `0.2` (năng lượng/carbon) của simulator sang Watt. |
| `hot_water_active` | `320.0` | Ngưỡng thiết bị / repo | Kế thừa ngưỡng sàn `320 K` của nhánh `arm2_hyd_water_pump` (`nextgen_physics_base.py`). |
| `hot_water_warm_idle` | `310.0` | Ngưỡng thiết bị | Cận dưới để tắt đầu đốt lò hơi khi trời ấm hết tải; có kiểm chứng bỏ đi trong Ablation (`-0.01257`). |
| `hot_water_boost` | `349.5` | Ngưỡng trần thiết bị | Đặt sát trần `350.0 K` của simulator để nung tối đa khi rét sâu hoặc áp suất bơm cao. |
| `mass_w_per_m2k` | `11.5` | Prior động lực học | Hệ số ghép nối không khí và khối kết cấu sàn (`coupling = 11.5 * area`), chưa sweep từng nấc; Ablation xác nhận nút thứ 2 đóng góp `+9.65071`. |
| `mass_rate` | `0.025` | Prior hằng số thời gian | Tương ứng hằng số thời gian chậm $\tau_m \approx 300 / 0.025 = 12000\text{ s} \approx 3.33\text{ giờ}$ của bê tông (chưa sweep từng nấc). |
| `gain_step_w_per_m2` | `7.0` | Prior mô hình | Khởi tạo tải ngày `mode_step = 7.0 * area` tại `reset()` (`L314`), sau đó tự học online (chưa sweep từng nấc). |
| `disturbance_rate` | `0.78` | Prior lọc NLMS | Tốc độ cập nhật nhanh (vài phút) cho tải nền tức thời (chưa sweep từng nấc). |
| `gain_rate` | `0.042` | Prior lọc NLMS | Tốc độ học chậm (vài giờ) cho `self.gain` để tránh nhiễu ngắn hạn (chưa sweep từng nấc). |
| `lead_max_h` | `6.50` | Có nguồn test OFAT | Kế thừa từ phép thử `A2_EarlyCold65` (`early_max_lead_h = 6.5` trong `canary_ofat.py` trên `CleanV4`). |
| `empty_confirm_h` | `0.25` | Test-informed (`Apex v2`) | Chọn `15 phút` (`3` bước) theo thiết kế `Poisson Vacancy` (chưa quét liên tục nhiều nấc trên `TwoNode`). |
| `hot_water_idle` | `313.5` | Tinh chỉnh từ test | Tinh chỉnh từ `idle_freeze_floor_k = 313.0` (`canary_ofat.py`) và kiểm tra trên `diag7` (`WarmIdleFine`). |
| `occ_max_learn_moved` | `6` | Kế thừa & mở rộng | Mở rộng từ `1` (`Crown v6`) lên `6` để bắt nhóm rời phòng; Ablation xác nhận tốt hơn `1` (`+0.03384`). |
| `occ_release_cold` | `7.0` | Tinh chỉnh từ test | Nới từ `3.0` (`Crown v6`) -> `6.0` (`OccRelax6`) -> `7.0` (chưa quét toàn bộ dải liên tục). |
| `occ_release_warm` | `10.5` | Tinh chỉnh từ phiên bản | Nới nhẹ từ `10.0` (`Crown v6`) lên `10.5` (chưa có bảng sweep độc lập). |
| `base_margin` | `0.015` | Prior điều khiển | Đệm an toàn tối thiểu khi nhiễu dự đoán bằng `0` (chưa sweep). |
| `margin_sigma` | `1.40` | Prior điều khiển | Hệ số nhân độ nhiễu `self.noise` để mở rộng đệm động (chưa sweep). |
| `max_margin` | `0.38` | Prior điều khiển | Trần chặn trên của đệm động để không co dải nhiệt quá hẹp (chưa sweep). |
| `lead_base_h` | `0.16` | Prior heuristic | Độ trễ khởi động tối thiểu trước khi cộng phần theo độ thiếu nhiệt (chưa sweep). |
| `lead_h_per_k` | `0.11` | Prior heuristic | Hệ số quy đổi mỗi `1 K` thiếu nhiệt sang giờ bật sớm (chưa sweep). |
| `lead_min_h` | `0.55` | Prior heuristic | Sàn bật sớm tối thiểu `33 phút` (chưa sweep). |
| `boost_pressure_bar` | `9.0` | Prior vận hành | Ngưỡng áp lực bơm để kích hoạt giữ nước nóng `349.5 K` trong `36` bước (chưa sweep). |

*(Ghi chú kỹ thuật về mã nguồn: trong `two_node_dispatch.py`, thuộc tính `self.sats = SETPOINTS` ở `L152` là alias đọc 1 lần tại `L153`; giữ nguyên code path không đổi so với bản `59740050`, và trong kiểm tra tái lập `build_and_verify_two_node.py` sai khác đo được là `0.0`.)*

### Tầng D: Các ngưỡng nội bộ cố định bên trong các hàm (`_observe`, `_sense`, `_targets`, `get_action`)

Ngoài `23` tham số `DEFAULTS` và `18` hằng số Tầng A, bên trong các hàm còn có các ngưỡng kẹp ổn định số học và logic trạng thái. Đây là các **ngưỡng nội bộ cố định (fixed implementation thresholds)** kế thừa từ `Crown v4/v6` và simulator, không nằm trong `DEFAULTS` và không thuộc không gian sweep:

| Hàm & Dòng | Ngưỡng cố định | Vai trò & Nguồn gốc |
| :--- | :--- | :--- |
| `_observe` (`L401-L416`) | `err` clip `[-3.0, 3.0]`; `noise` EMA `0.95/0.05`; `mode_step` rate `0.5`, trần `40.0 * area`; NLMS `400.0^2`, `gain` clip `[0.35, 3.0] * gain0` | Chống nhiễu cảm biến làm nổ trọng số; `400.0^2` giữ bước cập nhật ổn định khi công suất thấp. |
| `_sense` (`L465-L486`) | `0.30 < kth < 3.0`, `6.5 * spread`, `2.4 * runner`, tối đa `400` mẫu, tối thiểu `5` mẫu, `MAD <= 0.32`, `[0.60, 1.50]`, `two_tol = 0.42`, `gray = 0.45` | Kế thừa từ logic lọc chữ ký `Crown v6` (`occ_sig_lo/hi`, `occ_one_lo/hi`, `occ_two_tol`, `occ_gray`) nhằm tránh ghi nhận nhầm nhiễu thời tiết thành người rời phòng. |
| `_targets` (`L510-L513`) | Phân vị `0.90` (`q90`), ngưỡng trễ `0.35 K` (`1.15x`) và `0.08 K` (`0.95x`), kẹp `lead_scale` `[0.70, 2.00]` | Tự chỉnh giờ bật sớm sáng hôm sau theo sai số thực tế hôm nay; kiểm chứng `q90` vs `max` trong bảng Ablation (`+0.15632`). |
| `_eval_dispatch` (`L616`) | `ashp_cop = clip(3.2 + (oat_c - 7.0) * 0.05, 1.0, 5.0)` | Đường đặc tính COP của bơm nhiệt theo nhiệt độ ngoài trời, khớp công thức simulator và `Crown v4/v6`. |
| `get_action` (`L695-L703`) | Đổi lệnh nước `>= 3.0 K`: sai số `<= 0.6 K` -> phiếu `ASHP`, `< 0.65 * cmd_d` -> phiếu `Tank`, chốt khi `>= 2` phiếu | Phân loại tự động bơm nhiệt tức thời vs lò hơi có quán tính nước lớn. |
| `get_action` (`L755-L770`) | `warm_idle` khi `outside_ema > 286.15 K (13°C)`; `cold_pre` khi `< 268.15 K (-5°C)`, `w_hrs <= 1.75`, `min(est) < band[0] - 0.5`; `boost_until = k + 36` (`3h`), `heat_clock < 24` (`2h`) | Chuyển trạng thái lò hơi theo ngưỡng nhiệt độ mùa và thời gian giữ áp lực bơm. |

---

## 2. Chi tiết các đợt chạy kiểm chứng buổi sáng (`12/12/2026` trên Modal)

> **Quy ước chiều tối ưu trong toàn bộ các bảng bên dưới:** `Mean_R` (tổng reward) và `Mean_Cmf` (comfort regret âm) **càng lớn / càng gần `0` càng tốt**; `ms/step` (runtime) và `Public LB` (`0.00931`) **càng nhỏ càng tốt**.

Trước khi chốt bản nộp `59740050`, nhóm đã chạy `5` bộ dữ liệu kiểm chứng (`4` đợt chạy) trên Modal (`OMP_NUM_THREADS=1`, mỗi kịch bản `8,640` bước = 30 ngày):

1. **Đợt 1 (`diag7_two_node_modal.csv`, 7 kịch bản × 5 biến thể = 35 container):**
   - Biến thể AHU cơ bản (`diag7` dòng 1): `Mean_R = -111.89191`, `Mean_Cmf = -3.0120`, `2.677 ms/step`
   - Biến thể `WarmIdleFine` (hạ nước chờ trời ấm `310 K`): `Mean_R = -111.94410`, `Mean_Cmf = -2.6094`, `2.685 ms/step`
   - Biến thể `Robust` (`q90` + khóa ngày lễ): `Mean_R = -111.97260`, `Mean_Cmf = -2.6159`, `2.272 ms/step`
   - Biến thể `Full`: `Mean_R = -112.08591`, `Mean_Cmf = -3.3648`, `2.796 ms/step`
   - Biến thể `AHU_Ramp`: `Mean_R = -112.15408`, `Mean_Cmf = -3.4175`, `2.582 ms/step`
   - *Kết luận tổng hợp (lựa chọn kỹ thuật theo trade-off đa mục tiêu: tại sao chọn `Robust_Fine` làm bản nộp `59740050` thay vì `AHU_Fine`):*
     - Trên `diag7` (`-111.97260` vs `-111.89191`, lệch `-0.081`) và `tier2_18` (`-71.23832` vs `-71.20835`, lệch `-0.030`), `AHU_Fine` nhỉnh hơn chút về tổng reward trên tập train.
     - Tuy nhiên, `Robust_Fine` được ưu tiên theo tiêu chí tổng thể vì: (1) thắng điểm tổng trên tập unseen `ood_v4` (`-55.84848` vs `-55.86833`, nhỉnh `+0.01985`), (2) giảm phạt comfort (giá trị `Mean_Cmf` gần `0` hơn) trên cả 3 bộ (`diag7`: `-2.6159` vs `-3.0120`; `tier2_18`: `-1.3308` vs `-1.5039`; `ood_v4`: `-2.1862` vs `-2.2662`), và (3) chạy nhanh hơn (`2.678 ms` vs `2.982 ms` trên `tier2_18`, giảm `0.304 ms` tức `~10.2%`). Đây là lựa chọn cân bằng giữa khái quát hóa OOD, comfort và tốc độ.

2. **Đợt 2 (`ood_diag4_gpu_occ_modal.csv`, 4 kịch bản OOD × 3 biến thể = 12 container):**
   - `V4A_NoGPUOcc`: `Mean_R = -42.70950`, `Mean_Cmf = -0.3626`, `8.131 ms/step`
   - `V4A_OpusGated`: `Mean_R = -44.42709`, `Mean_Cmf = -3.3038`, `10.437 ms/step`
   - `V4A_NoEarlyRamp`: `Mean_R = -45.37086`, `Mean_Cmf = -4.9046`, `10.252 ms/step`
   - Trên nhánh đối chứng A dùng GPU Occ/Residual (`ood_diag4_gpu_occ_modal.csv`), tắt `GPU Occ` lại cho kết quả OOD an toàn hơn (`-42.71` vs `-44.43`).

3. **Đợt 3 (`tier2_18_two_node_modal.csv` & `ood_v4_two_node_modal.csv`, 30 kịch bản 30 ngày):**
   - Trên **`tier2_18` (18 kịch bản train):** Bản `Robust_Fine` (`TwoNodeDispatchPolicy`, bit-parity `0.0`) đạt **`Mean_R = -71.23832`**, `Mean_Cmf = -1.3308`, `2.678 ms/step`, thắng **`18/18`** trước `Crown v6` (`+1.20860`/30 ngày) và **`17/18`** trước `CleanV3_Comp2` (`+1.00441`/30 ngày).
   - Trên **`ood_v4` (12 kịch bản chưa từng thấy):** Bản `Robust_Fine` đạt **`Mean_R = -55.84848`**, `Mean_Cmf = -2.1862`, `4.332 ms/step`, thắng **`11/12`** trước `CleanV3_Comp2` (`-56.32431`, `+0.47583`) và `Crown v6` (`-56.61541`, `+0.76694`), nhưng bị tụt nặng ở ca **`oodv4_df_s950/denver_1`** (`-4.158` so với `CleanV3_Comp2`).

4. **Đợt 4 (`all30_cliff_tail_v4_modal.csv`, 90 container thử sửa `denver_1`):**
   - Thử 3 biến thể `cliff_tail` (`CliffTail`, `CliffBoost`, `StrongTail`) trên cả `30` kịch bản. Dù `CliffBoost` nhích `+0.01766` trên `18x30d`, cả 3 đều bị **thụt lùi trên `ood_v4`** (`-0.02968` đến `-0.04932`), nên đã bác bỏ và giữ nguyên bản `TwoNodeDispatchPolicy` (`0.00931`).

---

## 3. Bảng Ablation chi tiết 144 Container trên Modal (`tier2_18`)

Để đánh giá mức độ đóng góp của từng thành phần trong `TwoNodeDispatchPolicy` trong phạm vi tập chuẩn `tier2_18`, ta chạy phép thử **loại bỏ từng thành phần (Leave-One-Out)** trên `18` kịch bản × `8` biến thể = `144` container song song trên Modal ([tier2_18_two_node_ablation_modal.csv](../results/tier2_18_two_node_ablation_modal.csv)). Cột `Chênh lệch vs Full` âm nghĩa là bỏ thành phần đó làm giảm điểm so với `Full_TwoNode`:

| Biến thể | Mean 30d Reward | Chênh lệch vs `Full` | Mean Comfort | Thắng / Hòa / Thua | Kịch bản tụt nặng nhất | Kịch bản tốt nhất | Tốc độ (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: |
| **`Full_TwoNode` (Gốc `0.00931`)** | **`-71.23832`** | **`0.00000`** | **`-1.3308`** | - | - | - | `2.706` |
| `No_3DPressure` *(Cố định `2000 Pa`)* | `-125.71983` | **`-54.48151`** | `-2.0638` | `0 / 0 / 18` | `B1/fairbanks_1` (`-87.3701`) | `B5/phoenix_1` (`-40.8237`) | `1.870` |
| `No_TwoNodeMass` *(Tắt nút thứ 2)* | `-80.88903` | **`-9.65071`** | `-9.8797` | `0 / 0 / 18` | `B1/fairbanks_1` (`-34.4222`) | `B2/atlanta_3` (`-1.4357`) | `2.690` |
| `No_OccSense` *(Tắt đếm rời phòng)* | `-72.13007` | **`-0.89175`** | `-1.4211` | `0 / 0 / 18` | `B7/fairbanks_7` (`-2.1978`) | `B5/phoenix_1` (`-0.1694`) | `2.698` |
| `No_Q90UseMax` *(Dùng `max` thay `q90`)* | `-71.39464` | **`-0.15632`** | `-1.0735` | `2 / 4 / 12` | `B2/fairbanks_2` (`-1.7956`) | `B2/singapore_1` (`+0.0445`) | `2.603` |
| `Occ_Moved1_Only` *(Chỉ `moved == 1`)* | `-71.27216` | **`-0.03384`** | `-1.3894` | `9 / 3 / 6` | `B4/denver_2` (`-0.6098`) | `B1/fairbanks_1` (`+0.1352`) | `2.698` |
| `No_WarmIdle310` *(Giữ `313.5 K`)* | `-71.25089` | **`-0.01257`** | `-1.3308` | `0 / 10 / 8` | `B8/singapore_7` (`-0.0605`) | `B8/atlanta_1` (`+0.0000`) | `2.581` |
| `No_Piecewise5K` *(Phạt bậc 2 từ `0 K`)* | `-71.24894` | **`-0.01062`** | `-1.3240` | `4 / 0 / 14` | `B1/phoenix_5` (`-0.0803`) | `B1/fairbanks_1` (`+0.0451`) | `2.435` |

### Kết luận phân tầng độ tin cậy
- **Bằng chứng rất mạnh (cốt lõi):** `No_3DPressure` (`-54.48`) và `No_TwoNodeMass` (`-9.65`, comfort sụp `-1.33 -> -9.88`), thua `18/18` kịch bản.
- **Bằng chứng vừa:** `No_OccSense` (`-0.89`), thua `18/18` kịch bản.
- **Tinh chỉnh phụ trợ (micro-optimization):** `q90` (`-0.16`), học nhóm `1..6` (`-0.034`), hạ nước `310 K` (`-0.013`), phạt từng khúc `5 K` (`-0.011`).
