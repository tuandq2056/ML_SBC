# Báo Cáo Thực Nghiệm Chống Overfitting: Mode 1, Mode 2 & Mode 3 (`Crown v6 + SMDP Options v5`)

> **Tài liệu này tổng hợp:** (1) Kiến trúc Dataset & Thuật toán đang dùng, (2) Code & Lý do thiết kế của cả **3 Mode** thực nghiệm chống overfit, (3) **Kết quả hoàn chỉnh của Mode 1 (30 ngày = `8,640` bước)**, và (4) Trạng thái chạy ngầm của **Mode 3 -> Mode 2**.

---

## 1. Dataset & Kiến Trúc Thuật Toán 2 Lớp

### 1.1 Dataset (`30` kịch bản mô phỏng tòa nhà)
- **Nguồn môi trường:** `smart_buildings/training_scenarios` gồm **6 tòa nhà khác nhau** (`B1, B2, B4, B5, B7, B8`, quy mô từ `20` đến `85` phòng, khác cấu trúc nhiệt & thiết bị sưởi) nhân **5 vùng khí hậu** (`atlanta`, `denver`, `fairbanks`, `phoenix`, `singapore`) = **`30` kịch bản**.
- **Độ dài chuỗi & hàm phạt:** Mỗi bước = 5 phút (`7 ngày` = `2,016` bước ở nhà; **`30 ngày` = `8,640` bước trên đề thi Kaggle**). Chi phí mất tiện nghi (Comfort) bị phạt nặng gấp **`65,000x`** tiền điện.
- **Chia 3 Fold rời nhau theo tòa nhà (`MATERIAL_BALANCED_FOLDS`):**
  - `Fold 0`: Val = `{building_train_1, building_train_7}` (`10` kịch bản)
  - `Fold 1`: Val = `{building_train_2, building_train_5}` (`10` kịch bản — tập nhóm hay dùng)
  - `Fold 2`: Val = `{building_train_4, building_train_8}` (`10` kịch bản)

### 1.2 Kiến trúc 2 lớp
1. **Lớp dưới — `Crown v6 Base` (`0` RL, thuần vật lý):** Mô hình `2R2C ARX` + `CtrlY` RLS + `5-Step MPC` + `OccSense`. Không học vẹt tòa nhà, đang giữ kỷ lục nhóm **`0.00958`** trên Kaggle LB.
2. **Lớp trên — `SMDP Options v5` (`1,369` tham số):**
   - **Pha 1 (`Stage1_CF`):** Học có giám sát Counterfactual 1 bước (rất sạch: trên `010ac57` `Fold 1` 7 ngày đạt `+0.0007`, `d_cmf = +0.0010`).
   - **Pha 2 (`Stage-2 PPO`, 10 iter):** Fine-tune closed-loop (trên `010ac57` gây tụt điểm `-0.0017` -> `-0.0036` và nợ tiện nghi `-0.0282`, đã bị `Zero-Comfort-Debt Gate` chặn).
   - **Test-Time Online Safe Calibration (`opt_trust`):** Khởi tạo thận trọng `0.50–0.65`, tự cắt về `0` khi có lỗi và tăng dần lên `1.0` nếu ổn định.

---

## 2. Thiết Kế, Thuật Toán & Lý Do Của 3 Mode Thực Nghiệm

| Mode | Script thực nghiệm | Dataset & Cấu hình | Lý do chống Overfit |
|---|---|---|---|
| **Mode 1** | [run_exp1_30day_trust_cap.py](exp1_30day_trust_cap/run_exp1_30day_trust_cap.py) | `Fold 1` (`10` kịch bản ẩn) × **`30 ngày` (`8,640` bước)**; so `Base` vs `010ac57 Stage1_CF (cap 1.00)` vs `010ac57 Stage1_CF (cap 0.45)` | Kiểm tra xem `Stage1_CF` có bị sập ở Tuần 2–4 trên horizon `30 ngày` giống Kaggle hay không, và khóa trần `opt_trust_max = 0.45` có giúp an toàn hơn không. |
| **Mode 2** | [run_modes_3_and_2_fast.py](exp2_exp3_fast_suite/run_modes_3_and_2_fast.py) *(Phase B)* | Chạy **`Stage1_CF`** trên cả `Fold 0` (`B1, B7`) & `Fold 2` (`B4, B8`) với **`n_iters = 0`** (tắt hẳn PPO gây hại) | Kiểm chứng `Stage1_CF` thắng đều trên 4 tòa còn lại hay chỉ hợp `Fold 1`; đồng thời thu đủ 3 bộ trọng số rời nhau để tạo **3-Fold Median Ensemble**. |
| **Mode 3** | [run_modes_3_and_2_fast.py](exp2_exp3_fast_suite/run_modes_3_and_2_fast.py) *(Phase A)* | Toàn bộ **`30` kịch bản (`6` tòa × `5` khí hậu)** × `7 ngày`, `0` RL; bật `enable_v6_multi_pressure` và `enable_v6_mode_step_drift` | Tìm điểm cộng thuần vật lý (`0%` overfit neural) ngay trên `Crown v6 Base` (`0.00958`) trên đủ cả 6 tòa nhà. |

---

## 3. Kết Quả Hoàn Chỉnh Mode 1 (`30` Ngày = `8,640` Bước)

Nguồn dữ liệu gốc: [exp1_30day_summary.txt](exp1_30day_trust_cap/exp1_30day_summary.txt) và [exp1_30day_results.csv](exp1_30day_trust_cap/exp1_30day_results.csv) (`elapsed = 6,603.1s`).

### 3.1 Tổng hợp & Phân rã theo từng Tuần (`W1 -> W4+`)

`CrownV6_Base_0RL` trung bình 30 ngày: **`-38.01451`**

| Cấu hình (`Fold 1`, `30 ngày`) | `mean_dR` vs `Base` | `sum_dCmf` | `W / L` | Kịch bản tệ nhất (`worst`) | Tuần 1 (`dR`) | Tuần 2 (`dR`) | Tuần 3 (`dR`) | Tuần 4+ (`dR`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`010ac57_Stage1CF_cap1.00`** *(Nguyên bản)* | **`+0.00359`** | `-0.00752` | **`7 / 3`** | `-0.00218` (`B5/fairbanks_5`) | `+0.00051` | **`+0.00321`** | `-0.00201` | **`+0.00187`** |
| `010ac57_Stage1CF_cap0.45` *(Khóa trần `0.45`)* | `+0.00041` | `-0.00214` | `5 / 5` | `-0.00312` (`B2/fairbanks_2`) | `-0.00060` | `+0.00326` | `-0.00225` | `+0.00000` |

### 3.2 Chi tiết 10 kịch bản ẩn (`30 ngày`)

| Kịch bản (`Fold 1`) | `Base 30d` | `cap1.00` (`dR` vs Base) | `cap0.45` (`dR` vs Base) | `cap1.00` (`dCmf` vs Base) |
|---|---:|---:|---:|---:|
| `building_train_2/phoenix_6` | `-61.64777` | **`+0.01483`** | `-0.00169` | `-0.00214` |
| `building_train_2/fairbanks_2` | `-86.98619` | **`+0.01171`** | `-0.00312` | **`+0.00414`** |
| `building_train_2/denver_8` | `-30.71330` | **`+0.00470`** | `+0.00248` | `-0.00017` |
| `building_train_2/atlanta_3` | `-23.58930` | **`+0.00440`** | **`+0.00623`** | `-0.00371` |
| `building_train_5/singapore_4` | `-45.46394` | **`+0.00166`** | **`+0.00166`** | **`+0.00076`** |
| `building_train_5/denver_3` | `-28.63328` | **`+0.00106`** | **`+0.00106`** | `-0.00032` |
| `building_train_5/atlanta_6` | `-35.01015` | **`+0.00002`** | **`+0.00002`** | `-0.00527` |
| `building_train_5/phoenix_1` | `-16.55064` | `-0.00007` | `-0.00007` | `-0.00006` |
| `building_train_2/singapore_1` | `-40.14536` | `-0.00026` | `-0.00026` | `-0.00103` |
| `building_train_5/fairbanks_5` | `-11.40511` | `-0.00218` | `-0.00218` | **`+0.00028`** |

### 3.3 Kết luận rút ra từ Mode 1
1. **`010ac57 Stage1_CF` không bị sập ở 30 ngày:** Lãi tăng gấp 5 lần từ `+0.0007` (7 ngày) lên **`+0.00359`** (30 ngày, `7W/3L`), ăn lớn trên các tòa 85 phòng (`phoenix_6 +0.01483`, `fairbanks_2 +0.01171` kèm tiện nghi dương `+0.00414`).
2. **Khóa trần cứng `0.45` không tối ưu:** Bóp nghẹt toàn bộ phần lãi hợp pháp ở Tuần 4+ (`W4+ = 0.00000` so với `+0.00187`), làm `fairbanks_2` và `phoenix_6` đảo chiều sang âm.
3. **Bằng chứng phân biệt rõ 2 bản LB cũ vs `010ac57`:** Hai bản `706f750` (`0.00960`) và `efb3d53` (`0.00959`) đều dùng **10-iter Stage-2 PPO**, còn `010ac57` đã tự động loại bỏ Stage-2 PPO để giữ nguyên **`Stage1_CF` + `opt_trust`**. Điểm cần theo dõi duy nhất là Tuần 3 hơi âm nhẹ (`-0.00201`, `sum_dCmf = -0.00752`).

---

## 4. Trạng Thái Mode 3 & Mode 2 (Đang Chạy Nền Chế Độ Nhẹ)

- Pipeline [run_modes_3_and_2_fast.py](exp2_exp3_fast_suite/run_modes_3_and_2_fast.py) hiện đang chạy nền trên WSL (`4` worker ưu tiên thấp `nice -n 19` để không gây lag Windows), dùng lại cache `Fold 1` để chạy xong **Mode 3** trước rồi tự nối tiếp sang **Mode 2** (`Fold 0` & `Fold 2`, `n_iters = 0`).
- Ngay khi Mode 3 & Mode 2 hoàn tất, nhóm sẽ cập nhật bảng tổng kết đủ 3 Fold + 30 kịch bản vật lý vào thư mục [exp2_exp3_fast_suite/](exp2_exp3_fast_suite/) để quyết định nộp **`010ac57 Stage1_CF`** trực tiếp hay ghép **3-Fold Ensemble**.
