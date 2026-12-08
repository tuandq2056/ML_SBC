# Nghiên Cứu Chống Overfitting Cho `Crown v6 + SMDP Options v5` (Hướng Tới Vượt Mốc `0.00958` LB)

> **Tóm tắt nhanh:** Hai lần nộp gần nhất cho thấy nghịch lý rõ rệt: mô hình RL càng thắng đậm trên tập kiểm thử `Fold 1` (`7` ngày, `building_train_2` và `building_train_5`) thì điểm thi thật trên **Kaggle Public Leaderboard** (`30` ngày, tòa nhà chưa từng thấy) lại **nhích xấu hơn** bản thuần vật lý `Crown v6 Base` (`0.00958`). Tài liệu này phân tích nguyên nhân gốc rễ, đánh giá cơ chế phanh an toàn mà Tuấn (`tdq`) vừa thêm ở commit `3a47bc7` / `010ac57`, và đề xuất 5 giải pháp ưu tiên theo mức tác động trước hạn `14/12/2026`.

---

## 1. Bảng Đối Chứng Thực Nghiệm: `Fold 1 OOF` vs `Kaggle Public LB`

> Lưu ý quy ước dấu:
> - Trên **OOF tại máy**: dùng `Reward` (âm của Cost), nên **càng lớn (gần `0`) càng tốt**.
> - Trên **Kaggle Public LB**: dùng `Cost` (dương), nên **càng nhỏ càng tốt** (`0.00953` của `nmindui` tốt hơn `0.00958`).

| Phiên bản nộp | `Ref` Kaggle | Thành phần RL | `Fold 1 OOF` (`2,016` bước = 7 ngày) | $\Delta R$ vs `Base` ở nhà | **Kaggle Public LB** (`30` ngày, tòa lạ) | Chênh lệch LB vs `Base` |
|---|---|---|---:|---:|---:|---:|
| **`Crown v6 Base` (`TuanDinhVN`)** | `59472870` | **0 RL** (thuần vật lý) | `-9.6974` | `0.0000` | **`0.00958`** *(Tốt nhất nhóm)* | `0.00000` |
| **`SMDP v5 ARX Barrier` (`706f750`)** | `59504716` | `1,369` params (`Fold 1`) | **`-9.6949`** *(Kỷ lục OOF, 8W/2L)* | `+0.0025` | `0.00960` | `+0.00002` *(Tệ hơn)* |
| **`SMDP v5 CRN + CF` (`efb3d53`)** | `59506719` | `1,369` params (`Fold 1`) | `-9.6942` *(CRN Base `-9.6956`, 7W/3L)* | `+0.0014` | `0.00959` | `+0.00001` *(Vẫn tệ hơn)* |
| **`SMDP v5 Safe Self-Calib` (`010ac57`)** | *(Chưa nộp)* | `1,369` params (`Stage1_CF` được giữ) | **`-9.6949`** *(CRN Base `-9.6956`, `7W/2L`, `d_cmf=+0.0010`)* | `+0.0007` | *(Đợi chốt phương án)* | — |

**Kết luận từ dữ liệu (kèm phát hiện thực nghiệm mới từ `010ac57`):**
- Bản `efb3d53` có tín hiệu tốt hơn `706f750` trên LB (`0.00959` so với `0.00960`) vì độ lớn $\Delta R$ hiền hòa hơn (`+0.0014` thay vì `+0.0025` gắt trên Fold 1).
- Ở phiên bản **`010ac57`** ([wave_crown_v6_smdp_v5_010ac57/](wave_crown_v6_smdp_v5_010ac57/)):
  - **`Stage1_CF`** (học trực tiếp Counterfactual 1 bước, chưa chạy PPO) rất sạch: `VAL OOF = -9.6949` (`+0.0007`), `d_cmf = +0.0010` (tiện nghi DƯƠNG), `W/L = 7/2` (1 hòa), `worst = -0.0005` (`B2/singapore_1`), thắng cả `B2/fairbanks_2 (+0.00034)` và `B5/fairbanks_5 (+0.00011)`.
  - **`Stage-2 GePPO` (10 iter)** chính là nguồn gây tụt tiện nghi và overfit: `Iter 05` tụt `-9.6973` (`-0.0017`, `d_cmf = -0.0265`, `W/L = 5/5`, `worst = -0.0090`), `Iter 10` tụt sâu hơn `-9.6992` (`-0.0036`, `d_cmf = -0.0282`, `W/L = 4/6`, `worst = -0.0192` tại `B2/denver_8`, khi `O1_PRECOND_LRN` ăn `+0.0474` nhưng nợ tiện nghi `-0.0244` và đẩy lỗ sang `O2_OCC_MORN = -0.0346` / `O2_OCC_PEAK = -0.0492`).
  - May mắn là **`Zero-Comfort-Debt Gate`** của Tuấn đã chặn cả `Iter 05` lẫn `Iter 10`, giữ đúng trọng số sạch của **`Stage1_CF`**!

---

## 2. Đánh Giá Phanh An Toàn Mới Trong `3a47bc7` / `010ac57`

Trong `3a47bc7` (và bản vá lỗi `KeyError` ở `010ac57`), `tdq` đã bổ sung 3 lớp bảo vệ quan trọng trong `SMDPOptionRuntime` và vòng chọn model:

1. **Test-Time Online Safe Self-Calibration (`online_adapt=True`):**
   - Khởi tạo độ tin cậy thận trọng khi sang tòa nhà mới: `opt_trust = {o1_lrn: 0.65, o2_morn: 0.50, o2_peak: 0.65, o3: 0.50}` và `ahu_trust`.
   - Nếu xuất hiện thiếu hụt nhiệt khi vào giờ làm (`arrival deficit`) hoặc vi phạm tiện nghi (`comfort violation`), `opt_trust` lập tức giảm mạnh / cắt về `0`, trả quyền về `Crown v6 Base`.
   - Chỉ khi `min_margin >= 0.04` thì `opt_trust` mới tăng dần trở lại hướng `1.0`.
2. **Stage-1 Counterfactual Utility chặt hơn (`cf_oracle_crn2`):**
   - Phạt gấp `2.0x` phần sụt giảm downside và `4.0x` phần vượt tiện nghi quá `0.001`, đồng thời khóa `no_pos_precond` khi `OAT >= -5°C`.
3. **Zero-Comfort-Debt Gate khi chọn checkpoint:**
   - Yêu cầu `worst_d >= -0.005`, `wins >= losses + 2`, và `total_dcmf >= -0.003`.

### Điểm yếu còn lại của `3a47bc7` / `010ac57`
- **Vẫn đánh giá và chọn checkpoint trên đúng `Fold 1` (`B2, B5`, `7` ngày):** Nếu `Fold 1` không kích hoạt phạt tiện nghi mạnh, checkpoint lọt qua gate vẫn có thể mang thiên lệch của 4 tòa train.
- **`opt_trust` được phép bò ngược lên `1.0` trên chuỗi `30` ngày:** Trong 3-5 ngày đầu tòa nhà ôn hòa (margin cao), `opt_trust` có thể tự nâng lên gần `1.0`. Đến tuần thứ 2-3 khi thời tiết đột ngột gắt hơn hoặc rơi vào ngày nghỉ lễ giữa tuần trên horizon `30` ngày, mạng RL lúc đó đang ở mức `1.0` không kịp lùi trước khi ăn cú phạt tiện nghi đầu tiên.

---

## 3. Năm Nguyên Nhân Gốc Rễ Gây Overfitting & Giải Pháp Ưu Tiên

### P0-1: Thiên lệch chọn lọc trên 1 Fold duy nhất (`Fold 1` = `B2, B5`)
- **Nguyên nhân:** Nhóm chỉnh feature, mask, prior, ngưỡng an toàn qua hàng chục commit trong khi chỉ nhìn bảng điểm của `10` kịch bản thuộc `B2, B5`. Đây là **Iterative Validation Leakage**: tập validation trở thành một phần của vòng tối ưu.
- **Giải pháp (`P0-1`):**
  1. Đánh giá chéo trên **đủ cả 3 Fold rời nhau theo tòa nhà**:
     - `Fold 1`: Val = `{B2, B5}`, Train = `{B1, B4, B7, B8}`
     - `Fold 2`: Val = `{B1, B7}`, Train = `{B2, B4, B5, B8}`
     - `Fold 3`: Val = `{B4, B8}`, Train = `{B1, B2, B5, B7}`
  2. **3-Fold Cross-Building Ensemble + Shrinkage:** Khi suy luận trên Kaggle, chạy cả 3 bộ trọng số từ 3 Fold và lấy **trung vị (median)** (hoặc trung bình cắt tỉa) của latent action, rồi nhân hệ số co `alpha in [0.35, 0.50]` (tương đương chặn trần `opt_trust_max <= 0.50`, không cho bò lên `1.0`).

### P0-2: Dịch chuyển độ dài chuỗi (`3.5–7 ngày` ở nhà vs `30 ngày` trên Kaggle LB)
- **Nguyên nhân:** Bộ ước lượng vật lý trực tuyến (`CtrlY` / `2R2C ARX` dùng RLS) mất vài ngày đầu để hội tụ. Trên tập train `3.5` ngày (`1,368` bước) và val `7` ngày (`2,016` bước), mạng RL học cách bù sai số cho bộ RLS chưa hội tụ. Sang tuần 2-4 của chuỗi `30` ngày (`8,640` bước), RLS đã hội tụ chuẩn nên phần bù của RL trở nên **thừa thãi hoặc quá tay**, ngoài ra chuỗi 30 ngày có các ngày nghỉ lễ giữa tuần (`holiday`) không xuất hiện dày ở cửa sổ ngắn.
- **Giải pháp (`P0-2`):**
  1. Chạy bài kiểm tra ngoại suy **30 ngày (`8,640` bước)** trên các tòa ẩn trước khi quyết định nộp LB.
  2. **Giảm dần biên độ residual RL theo độ tin cậy RLS / số ngày:** Khi `model_error` của ARX/RLS giảm xuống dưới ngưỡng ổn định (hoặc sau ngày thứ 5-7), giảm biên độ can thiệp của RL thay vì giữ nguyên như những ngày đầu.

### P1-1: Quá nhiều tham số so với số tòa nhà (`p >> n`) & Feature "nhớ mặt" tòa nhà
- **Nguyên nhân:** `1,369` tham số (`233–321` tham số mỗi head) chỉ học trên **4 tòa nhà** (`60–76` sự kiện option mỗi iter). Một số đặc trưng quy mô tĩnh như `log_n_zones`, `log_c_tot`, `prev_day_occ_peak` dễ đóng vai trò như "ID nhận diện tòa nhà" hơn là quy luật vật lý phổ quát, khiến mạng học thuộc lòng hành vi riêng của 4 tòa train.
- **Giải pháp (`P1-1`):**
  1. **Ẩn danh hóa quy mô tòa nhà (De-identify):** Loại bỏ hoặc chuẩn hóa triệt để các feature đặc trưng kích thước tĩnh (`log_n_zones`, `log_c_tot`, `prev_day_occ_peak`), chỉ giữ các tỷ số vật lý bất biến theo quy mô (`margin`, `OAT - T_set`, `reheat_conflict_norm`, `ahu_tg_spread`, độ dốc nhiệt).
  2. **Ép dung lượng mô hình xuống thấp:** Giảm `SMDP_HID_DIM` từ `12` xuống `4` hoặc dùng head tuyến tính có L2/Ridge regularization (`< 300` tham số tổng cộng) để giảm phương sai (`Variance`) theo đúng nguyên lý Bias-Variance Tradeoff.

### P1-2: Vách đá phạt tiện nghi bất đối xứng (`65,000x` so với tiết kiệm điện)
- **Nguyên nhân:** Một bước làm phòng tụt `0.1°C` ra ngoài vùng tiện nghi bị phạt nặng gấp `65,000` lần số tiền điện tiết kiệm được từ vài bước cô lập. Mạng tối ưu kỳ vọng (`Expected Return`) trên 4 tòa quen có xu hướng ép sát biên để ăn điểm trung bình, nhưng chỉ cần sai số 1 tòa lạ là mất sạch lãi cả tháng.
- **Giải pháp (`P1-2`):**
  - Chặn `opt_trust_max <= 0.50`, mở rộng `comfort_margin` an toàn trên các tòa ngoài phân phối, và áp đặt tính đơn điệu vật lý (ví dụ: không nới nhiệt khi `min_margin` đang co lại hoặc `OAT` đổi dốc mạnh).

### P1-3: Mỏ vàng `0-Overfit` ngay trong `Crown v6 Base` (hướng `0.00958 -> 0.00953`)
- **Nguyên nhân:** Các đối thủ top đầu như `nmindui` (`0.00953`) khai thác rất tốt phần vật lý thuần (không trọng số neural nên rủi ro overfit cực thấp). Trong `nextgen_crown_v6.py`, hai cờ **`enable_v6_multi_pressure = False`** và **`enable_v6_mode_step_drift = False`** hiện vẫn đang tắt, chưa được bật để tối ưu hóa quạt đa áp suất (`multi-pressure fan sub-grid`) và biên an toàn nhiễu khí hậu lạnh (`Fairbanks`, `Singapore`).
- **Giải pháp (`P1-3`):**
  - Song song với việc làm sạch RL, kiểm thử bật/tinh chỉnh có kiểm soát 2 mô-đun vật lý trong `Crown v6.1` trên **cả 3 Fold + rollout 30 ngày**. Nếu bản vật lý cải tiến thắng đều trên cả 3 Fold và 30 ngày, đây là con đường an toàn nhất để tiệm cận mốc `0.00953`.

---

## 4. Lộ Trình Hành Động Đề Xuất Trước Hạn `14/12/2026`

1. **Bước 1 (Đã hoàn tất & kiểm thử E2E):** Đã chạy xong toàn bộ bản `010ac57` trên `Fold 1`, đóng gói notebook sạch 11 cell `%%writefile` (`0 PyTorch`), xác minh qua `SmartBuildingsInferenceServer` (`submission.parquet = 1,030 bytes`) và lưu tại [wave_crown_v6_smdp_v5_010ac57/](wave_crown_v6_smdp_v5_010ac57/). Kết quả khẳng định nên **đóng băng 10-iter Stage-2 PPO** và lấy **`Stage1_CF`** làm ứng viên sạch để kiểm định tiếp.
2. **Bước 2 (Thử nghiệm chống Overfit thực tế - Chạy nhiều lần có kiểm soát):**
   - Chạy **`Stage1_CF`** (hoặc bản bỏ static building-ID + `SMDP_HID_DIM=4`) trên **cả 3 Fold (`Fold 1, 2, 3`)** và **rollout 30 ngày (`8,640` bước)**.
   - Nếu `Stage1_CF` thắng đều `>= 2/3` Fold và thắng trên `30` ngày, ghép **3-Fold Median Ensemble + Shrinkage (`opt_trust_max = 0.45`)** rồi mới nộp Kaggle.
3. **Bước 3 (Song song - 0 Overfit):**
   - Thử nghiệm `Crown v6.1` vật lý (`enable_v6_multi_pressure`, `enable_v6_mode_step_drift`, noise margin) trên cả 3 Fold và 30 ngày; chỉ cần thắng Base `0.00958` đều trên 3 Fold là có ứng viên cực kỳ vững cho Public & Private LB.
