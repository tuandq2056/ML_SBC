# Đánh giá Base `EmptyDayConsistentPolicy` & Lộ trình Cải tiến vào Top 150

Tài liệu này tổng hợp kết quả đo đạc trực tiếp trên [`physics_foundation.py`](physics_foundation.py), bộ dữ liệu 7 ngày `Data v2` (`60,300` bước Anchor / `180,900` transitions RL / `6,505,220` mẫu thermal) và chuỗi thực nghiệm `Wave 0 → Wave 5`, nhằm chốt rõ: **phần nào của Base đã tốt (giữ nguyên)** và **phần nào đang gây mất điểm thật sự (phải sửa để bứt khỏi LB `0.00997` / Rank `#308`)**.

---

## 1. Bối cảnh Điểm số & Bài toán Toán học để vào Top 150

- **Thước đo Leaderboard (LB):** MAE so với `0` trên trung bình per-step reward của các tòa ẩn & weather 30 ngày (`8,640` bước/kịch bản).
- **Mốc hiện tại của team:**
  - `Wave 1` (`Stage 1 ThermalResidualResNet`): `-4.9062` (`+0.1630` vs Base `-5.0692` @ 864s) → **LB `0.00997` (`#308`)**
  - `Wave 2b` (`Run 4a` Stage 2 độc lập): `-5.0615` (`+0.0077`) → **LB `0.00998`**
  - `Wave 3` (`Run 6b` Stage 1 + Stage 2): `-4.8954` (`+0.1738`) → **LB `0.00997`**
- **Thực tế phũ phàng:** Cộng thêm `+0.005` đến `+0.010` trên 864 bước chỉ tương đương **`0.6e-5 – 1.25e-5` mỗi bước** — hoàn toàn chìm trên thang LB 4–5 chữ số thập phân. Muốn leo từ `#308` vào **Top 150**, cần mở những đòn bẩy có sức tác động **lớn hơn mức `+0.01` hiện tại nhiều lần**, nhắm đúng vào các khối loss lớn nhất của Base.

---

## 2. Giải phẫu Base `EmptyDayConsistentPolicy`: Giữ gì & Bỏ gì?

### A. 4 điểm ĐÃ TỐT SẴN của Base (Bảo toàn tuyệt đối, không để RL đè lại)
1. **Tắt máy ban đêm & ngày trống (`Inactive` / `Hours 18–4`):**
   - Trong `Data v2` (7 ngày): `32.4%` tổng thời gian AHU tắt đạt **`0.00000` loss**; toàn bộ khung đêm `18h–4h` (`46.3%` thời gian) chỉ chiếm **`7.7%`** tổng mất mát (`mean_rn = -0.00571`).
2. **Phương trình cân bằng gió – van VAV từng Zone (`_choose_ahu` & `get_action`, dòng 309–331, 413–420):**
   - Giải sẵn lưu lượng gió tối thiểu, áp suất quạt, góc mở `damper` và `reheat_valve` bảo toàn năng lượng giữa hàng chục zone. Không nên vứt đi để RL học lại từ đầu (`Legacy v1` từng sập `-19.9 / -81.3` vì mất ràng buộc này).
3. **Nền AHU steady-state ban ngày (`Hours 8–17`, 3 trục `SAT, Press, Recirc`):**
   - Soi trực tiếp `Data v2`: khi `ortho_sat`, `ortho_press`, `ortho_recirc` lệch khỏi Anchor lúc đang có người (`Act+Occ`), **mean reward đều âm (`-0.0016` đến `-0.0039`)**. Thực nghiệm `Wave 2/2b/5` cũng xác nhận warp AHU liên tục gần như không có dư địa (`+0.0003` đến `+0.0108`).
4. **Cơ chế RLS nhân quả + nhận diện `ErrorReserve` & `EmptyDay`:** khung nền tảng cực sạch nếu sửa đúng các hằng số cứng bên dưới.

---

### B. 5 Lỗ hổng Cấu trúc đang Giữ Gần Hết Loss của Base

#### Lỗ hổng 1: Cú sốc `06:00 AM` (`15.78%` tổng loss cả tuần trong 1 giờ!) & `precondition_hours = 1.0`
Phân rã theo giờ của Anchor trong `Data v2` (60,300 bước across 30 scenarios × 7 ngày):

| Khung giờ | Tỷ trọng Loss cả tuần | Comfort Regret TB (`r_comfort_n`) | Energy TB | Carbon TB |
| :--- | :---: | :---: | :---: | :---: |
| `Hour 05` (Bật tiền điều hòa) | `5.94%` | `0.00000` | `0.1096` | `0.1575` |
| **`Hour 06` (Vào giờ làm)** | **`15.78%`** *(Đỉnh #1)* | **`-0.03926`** *(Gấp ~200–1,900× giờ trưa)* | **`0.2201`** | **`0.3043`** |
| `Hour 07` | `9.51%` | `-0.00627` | `0.1853` | `0.2231` |
| **`Hours 05–07` (cộng lại)** | **`31.23%`** | Nặng nhất tuần | Đỉnh | Đỉnh |
| `Hours 10–18` (từng giờ) | `4.9% – 6.8%` | `-0.00001` đến `-0.00021` | `~0.14` | `~0.08–0.11` |

- **Nguyên nhân trong code `physics_foundation.py`:**
  1. `precondition_hours = 1.0` ([dòng 16, 232](physics_foundation.py#L230-L234)): chỉ bắt đầu kéo dải nhiệt trước đúng 1 tiếng (`05:00`), hoàn toàn không đủ với tòa quán tính nhiệt lớn hoặc khí hậu lạnh (`Fairbanks`), khiến đúng `06:00` phòng chưa kịp vào dải → phạt comfort `-0.03926` và đốt gas/điện tối đa.
  2. `recovery_steps = 1.0` ([dòng 542](physics_foundation.py#L542)): ép thu hồi độ lệch nhiệt chỉ trong **1 bước (5 phút)**, buộc quạt kéo áp suất cực đại.
  3. **Sai số dự báo nhiệt RLS (`>0.3K`) tập trung gần như hoàn toàn ở Giờ `5` (`5.3%`) & Giờ `6` (`2.8%`)** (và Giờ `19`: `~0.9%`), khiến `_choose_ahu` định giá sai lượng sưởi/làm mát cần thiết lúc chuyển pha.

#### Lỗ hổng 2: Luật đợi trống 2 tiếng `EMPTY_CONFIRMATION_HOURS = 2.0` ([dòng 547–563](physics_foundation.py#L547-L563))
- Dù `occupants == 0.0`, Base **ép phải đợi đủ 2.0 tiếng sau `start_hour` (`06:00 → 08:00`)** mới cho nới band về standby.
- Hậu quả đo được trong `Data v2`: riêng trong **`Hour 06`**, **`9.46%` tổng loss cả tuần (gần 60% phần mất mát của 6h sáng)** xảy ra khi tòa đang trống (`act & ~occ`)! Tính chung cả tuần, pha `Active + Unoccupied` (`30.5%` số bước) chiếm **`17.1%` tổng loss**.

#### Lỗ hổng 3: Khóa nước nóng 72 giờ `HOLD_STEPS = 72 * 12` & `345.0K` cứng ([dòng 525–538](physics_foundation.py#L525-L538))
- `WeekendWaterHoldPolicy._native_action` ép `supply_water_temperature_setpoint = 345.0K` liên tục **72 giờ** sau mỗi lần có nhu cầu sưởi nhỏ.
- **Bằng chứng thực nghiệm trên `Data v2`:**
  - Khi `Active + Empty`: **`92.8%` thời gian Base bị kẹt ở `345.0K`** (`mean = 342.48K`)!
  - Vào cuối tuần (`Weekend`): **`30.5%`** vẫn giữ `345.0K`!
  - Thậm chí khi **toàn bộ AHU đã tắt (`AHU_ON = False`)**, `water_target` trung bình vẫn giữ **`322–326K`** thay vì hạ về `310K`.
- Cả `Snapshots` (`water_310K` thắng **`4/4`** vị trí, `POS_3 +0.1425 [100%]`) lẫn `Data v2` (`ortho_water` thắng **`44.1%`** lúc `Act+Occ` và **`22.2% thắng / 0% thua`** lúc `Inactive`) đều xác nhận đây là mỏ vàng năng lượng/carbon lớn nhất chưa được khai thác hết (vì Stage 2 cũ bị giới hạn `N_STEP = 6` = 30 phút, quá ngắn so với quán tính nhiệt của hệ thống nước nóng!).

#### Lỗ hổng 4: Bộ giải `_choose_ahu` "Cận thị 1 bước" & Trọng số giá cố định ([dòng 17–18, 338–339](physics_foundation.py#L338-L339))
- `_choose_ahu` tối ưu `fan + chiller + 0.30 * gas + 65000 * thermal_penalty` chỉ cho **1 bước tiếp theo (`t → t+1`)**, dùng hai hằng số cố định **`gas_cost_ratio = 0.30`** và **`comfort_cost = 65000.0`** cho mọi khí hậu.
- Trong thực tế (`Data v2`): `Fairbanks` bị `carbon_emission` đè gấp `~2.5×` `energy_cost`, còn `Singapore/Phoenix` bị `energy_cost` đè gấp `~3.5–4×` `carbon`. Trọng số 1-bước cố định không thể tự thích nghi theo khí hậu cũng như không biết chiến lược đa bước (như pre-cooling / điều tiết `comfort_margin = 0.12`).

#### Lỗ hổng 5: Loss dồn vào 3 tòa & Điểm mù `Singapore` / `building_train_1`
- Phân bổ loss 7 ngày (`Data v2`): **`B1 (32.5%) + B8 (19.2%) + B2 (18.5%) = 70.2%`** tổng loss tập trung ở 3 tòa; `Top 6/30` kịch bản gánh `49.0%`.
- `Stage 1` hiện tại cải thiện mạnh ở `B8 (+0.4588)` và `B2 (+0.2762)`, nhưng **gần như bất lực ở `Singapore (+0.0024)`**, yếu ở **`B1 (+0.0395)`** và **`phoenix_5 (+0.0091)`** — đặc biệt sau ngày 3, `B1/fairbanks_1` tăng cường độ lỗ **`2.74×/step`** (`-17.41 @ 864s → -81.11 @ 2016s`).

---

## 3. Lộ trình Cải tiến Thực chiến hướng tới Top 150 (4 Trụ cột)

Để thực sự dịch chuyển LB từ `0.00997` sang dải Top 150, **không tiếp tục chạy thêm biến thể Stage 2 nhỏ lẻ trên cùng không gian cũ**, mà chuyển trọng tâm sang 4 hướng sau:

1. **Trụ cột 1 — Nâng cấp Stage 1 lên 7 Ngày + Chống cú sốc Giờ `5–7` & `19`:**
   - Hoàn tất `verify_data_v2_downstream.ipynb` để chốt bản Stage 1 trên `Data v2 (2016s, 6.5M mẫu)` và kiểm định `11f vs 17f` (`zone_ua_norm`, `dT_30m`, `temp_spread_ahu`, `dow`, `d_oat_30m`).
   - Sau đó thử **tăng trọng số mẫu (hoặc focal/residual weighting) trong DataLoader tại khung chuyển pha `Hours 5–7 & 19`** (nơi `>0.3K` tập trung cao gấp chục lần ban ngày) để cắt trực diện lỗi nhiệt lúc sáng sớm mà không làm lệch phân phối Data gốc.

2. **Trụ cột 2 — Gỡ xích `72h Hold` bằng RL Horizon Dài cho `Water Target` (`N = 24..48` steps / `TD(λ)`):**
   - Tận dụng chuỗi liên tiếp `0..2009` bước (`ep_id`, `reward_1step`) đã lưu sẵn trong `warp_transitions_v2_s2016_n30.parquet` để dựng target dài hạn `2–4 giờ` cho hệ nước nóng.
   - Bỏ ép cứng `345.0K` suốt 72h ở `WeekendWaterHoldPolicy`, để RL điều khiển mượt `water_target ∈ [310K, 350K]` theo tải thực và lịch tuần (đánh thẳng vào `92.8%` `Active+Empty` và `30.5%` cuối tuần).

3. **Trụ cột 3 — Chuyển Stage 2 từ "bẻ action hậu kỳ" sang "Contextual Parameter-Space RL" cho Base:**
   - Thay vì dùng RL sửa `x_eff` *sau* `_choose_ahu`, cho `RL Actor(state)` dự đoán phần bù nhỏ (khởi tạo `= 0` tại Base) cho **chính 4 tham số cứng bên trong Base**:
     1. **`Δ precondition_hours / Δ low_target` lúc `comfort_soon`:** tự động mở tiền sưởi sớm hơn (`Hours 4–5`) cho tòa nặng ở `Fairbanks/B1` để triệt tiêu cú phạt `-0.03926` ở `06:00 AM`.
     2. **`empty_relax_gate` thay cho `EMPTY_CONFIRMATION_HOURS = 2.0` cứng:** cắt phần loss `9.46%` ở `06:00` khi tòa trống nhưng vẫn giữ an toàn comfort khi có người vào.
     3. **`Δ recovery_steps` & `Δ comfort_margin`:** thu hồi êm trong vài bước khi chuyển pha, tránh bật quạt đỉnh.
     4. **`Δ log(gas_cost_ratio)` & `Δ log(comfort_cost)` ngay trong `_choose_ahu`:** để chính bộ giải vật lý VAV tự cân bằng lại `SAT / Press / Recirc / Reheat` theo trọng số thực của từng trạm (giải bài toán `Singapore` `+0.0024` mà không phá bảo toàn gió/van).

4. **Trụ cột 4 — Kỷ luật Kiểm chứng Chống "Ăn may trên 864s" (`IS_RERUN` Reality Check):**
   - Bỏ hẳn việc so sánh thành tích ở `864` steps; mọi phiên bản ứng viên Top 150 phải:
     - Thắng rõ trên đủ **`2016` steps (7 ngày)** — đặc biệt kiểm tra riêng `B1/fairbanks_1`, `phoenix_5`, và `Singapore`.
     - Thắng được trên **Blind Holdout (`synthetic buildings × minneapolis`)** để chắc chắn tổng quát sang tập ẩn khi Kaggle chạy `IS_RERUN = True`.
     - Xuất bằng **Inference-Only Submission Notebook** (gắn `.pt` qua `/kaggle/input/`, chạy nhanh, zero train-on-submit).
