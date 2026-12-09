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

## 4. Kết Quả Hoàn Chỉnh Mode 2 (`Stage1_CF` Đủ 3 Fold, Tắt PPO `n_iters=0`)

Nguồn dữ liệu: [exp2_3fold_summary.txt](exp2_exp3_fast_suite/exp2_3fold_summary.txt), [fold_0/rl_val_details.csv](exp2_exp3_fast_suite/fold_0/rl_val_details.csv), [fold_2/rl_val_details.csv](exp2_exp3_fast_suite/fold_2/rl_val_details.csv).

| Fold (Tòa nhà ẩn) | `Base Crown v6` | `Stage1_CF` | `gain` vs `Base` | `d_cmf` (Tiện nghi) | `W / L` | Kịch bản tệ nhất (`worst`) | Điểm sáng nổi bật |
|---|---:|---:|---:|---:|---:|---|---|
| **Fold 0 (`B1, B7`)** | `-16.0947` | **`-16.0689`** | **`+0.0258`** | **`+0.2305`** | `4 / 6` | `-0.0270` (`B7/fairbanks_7`) | `B1/fairbanks_1 +0.3203` |
| **Fold 1 (`B2, B5`)** *(từ `010ac57`)* | `-9.6956` | **`-9.6949`** | **`+0.0007`** | **`+0.0010`** | **`7 / 2`** *(1 hòa)* | **`-0.0005`** (`B2/singapore_1`) | `B5/atlanta_6 +0.0032` |
| **Fold 2 (`B4, B8`)** | `-10.2637` | `-10.2645` | `-0.0007` | **`+0.0088`** | **`6 / 3`** *(1 hòa)* | `-0.0111` (`B8/fairbanks_8`) | `B8/denver_6 +0.0064` |
| **TRUNG BÌNH 30 KỊCH BẢN (3 Fold)** | `-12.0180` | **`-12.0094`** | **`+0.0086`** | **`+0.2403`** | **`17 / 11`** *(2 hòa)* | — | **3/3 Fold có `d_cmf > 0`** |

**Nhận xét Mode 2:**
- `Stage1_CF` giữ được **tiện nghi dương ở cả 3/3 Fold** (`+0.2403` tổng cộng) và thắng **`17/28` trận phân định** trên toàn bộ 6 tòa nhà.
- Tuy nhiên từng Fold đơn lẻ vẫn có độ lệch theo tòa (ví dụ `Fold 2` thắng `6/3` kịch bản nhưng âm nhẹ trung bình `-0.0007` do `B8/fairbanks_8 = -0.0111`), cho thấy nếu chỉ nộp 1 Fold đơn lẻ vẫn dễ hên xui theo từng tòa nhà lạ.

---

## 5. Kết Quả Hoàn Chỉnh Mode 3 (Thuần Vật Lý `Crown v6`, `30` Kịch Bản = `6` Tòa, `0%` Overfit Neural)

Nguồn dữ liệu: [exp3_physics_summary.txt](exp2_exp3_fast_suite/exp3_physics_summary.txt) và [exp3_physics_results.csv](exp2_exp3_fast_suite/exp3_physics_results.csv).
`crown_v6_base` trung bình 30 kịch bản (`2,016` bước): **`-12.01802`**

| Cấu hình thuần vật lý | `mean_dR` (30 scens) | `sum_dCmf` | `W / L` (30 scens) | `Fold 0` (`B1,B7`) | `Fold 1` (`B2,B5`) | `Fold 2` (`B4,B8`) | Đánh giá |
|---|---:|---:|---:|---:|---:|---:|---|
| **`crown_v6_modestep`** (`enable_v6_mode_step_drift=True`) | **`+0.00977`** | **`+0.06470`** | **`18 / 12`** | **`+0.02511`** (`4/6`) | **`+0.00132`** (**`7/3`**) | **`+0.00288`** (**`7/3`**) | **THẮNG ĐỀU CẢ 3/3 FOLD (`0` RL)** |
| `crown_v6_mp2` (`enable_v6_multi_pressure=True`) | `+0.00970` | `+0.25853` | `7 / 23` | `+0.03726` (`2/8`) | `-0.00578` (`2/8`) | `-0.00239` (`3/7`) | Lệch nặng `Fold 0`, thua `Fold 1 & 2` |
| `crown_v6_full_both` (`crown_v6_full`, bật cả 2) | `+0.00755` | `+0.08412` | `11 / 19` | `+0.02109` (`3/7`) | `-0.00363` (`4/6`) | `+0.00520` (`4/6`) | Bị `mp2` kéo âm ở `Fold 1` |

---

## 6. Kết Luận Chốt & Đề Xuất Bước Tiếp Theo

1. **Phát hiện số 1 (Ít rủi ro nhất — `0%` overfit neural):** Công tắc thuần vật lý **`enable_v6_mode_step_drift=True`** (`crown_v6_modestep`) thắng **`+0.00977`** trên 30 kịch bản (`18W/12L`, `sum_dCmf = +0.06470`) và **thắng dương ở cả 3/3 Fold rời nhau** (`Fold 0: +0.02511`, `Fold 1: +0.00132`, `Fold 2: +0.00288`).
2. **Phát hiện số 2 (Nhánh RL sạch):** Đóng băng 10-iter PPO, giữ **`Stage1_CF`** cho tiện nghi dương trên cả 3/3 Fold (`+0.0086` trung bình 30 kịch bản) và chạy tốt suốt 30 ngày (`+0.00359`, `7W/3L` trên `Fold 1`).
3. **Hướng đề xuất mạnh nhất để bàn với Đình Tuấn:**
   - **Phương án A (An toàn cực đại):** Đóng gói và nộp thử **`crown_v6_modestep`** (`Crown v6` + `enable_v6_mode_step_drift=True`, `0` RL) — vừa thắng đều cả 3/3 Fold vừa miễn nhiễm hoàn toàn với overfit neural!
   - **Phương án B (3-Fold Ensemble):** Ghép **3-Fold Ensemble `Stage1_CF`** (`fold_0 + fold_1 + fold_2` vừa train xong) đặt lên trên `Crown v6` hoặc `crown_v6_modestep`, rồi test nhanh trên 30 ngày trước khi nộp Kaggle.
