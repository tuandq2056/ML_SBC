# Phân Tích Chi Tiết Kết Quả Thực Nghiệm `SMDP Options v4` Trên Kaggle (`f8abb39` / `0dbf2ec`)

> [!IMPORTANT]
> **Nguồn dữ liệu phân tích:** Toàn bộ số liệu trong tài liệu này được trích xuất trực tiếp từ 5 tệp kết quả chạy thực tế trên Kaggle GPU ([experiment_logs/wave_smdp_options_v4/](experiment_logs/wave_smdp_options_v4)): [rl_train_log.txt](experiment_logs/wave_smdp_options_v4/rl_train_log.txt), [rl_val_details.csv](experiment_logs/wave_smdp_options_v4/rl_val_details.csv), [rl_option_decisions_val.csv](experiment_logs/wave_smdp_options_v4/rl_option_decisions_val.csv) (`582` quyết định pha), [rl_snapshot_decisions.csv](experiment_logs/wave_smdp_options_v4/rl_snapshot_decisions.csv) (`20` phép thử phản thực tế cô lập), và [hierarchical_ppo_weights.json](experiment_logs/wave_smdp_options_v4/hierarchical_ppo_weights.json).

---

## 1. Tóm Tắt Cấu Hình & Kết Quả Tổng Thể

### 1.1. Thiết lập huấn luyện & kiểm chứng chống rò rỉ (`Building-Disjoint OOF`)
- **Chính sách nền cấp thấp ($\pi_0$, chu kỳ 5 phút):** `NextGenCrownV4Policy` (`0.00971` Public LB).
- **Chính sách giám sát cấp cao ($\pi_\theta$, Semi-MDP Options):** `SMDPOptionTorchPolicy` (`539` tham số huấn luyện, chia thành 3 đầu độc lập `o1`, `o2`, `o3` hoạt động trên 4 cửa sổ thời gian rời nhau trong ngày; ban đêm, cuối tuần và ngày nghỉ rỗng khóa cứng `P0_PASSIVE` $u \equiv 0$).
- **Phân hoạch dữ liệu (`Fold 1` Material-Balanced):**
  - **Tập Train (`20` kịch bản × `1,080` bước = Chủ Nhật `06:00` → hết Thứ Tư `24:00`):** 4 tòa `building_train_1, 4, 7, 8` (chia làm 2 nửa đối xứng 10 kịch bản/vòng × `replay = 2` → mỗi cập nhật GePPO phủ đủ `100%` 20 kịch bản train).
  - **Tập Validation OOF (`10` kịch bản × `2,016` bước = `7` ngày đủ):** **2 tòa hoàn toàn ẩn chưa từng thấy khi train** là `building_train_2` (**tòa nặng nhất 85 phòng**) và `building_train_5` (`20` phòng), trải đều đủ 5 vùng khí hậu.
- **Tổng thời gian chạy thực tế trên Kaggle GPU:** `~3.05` giờ (`10,985` giây).

### 1.2. Quỹ đạo hội tụ qua 12 vòng lặp GePPO

| Mốc đánh giá | Điểm OOF Mean (`10` kịch bản ẩn) | $\Delta R$ trung bình vs `Crown v4` | Tổng $\Delta R$ (`10` kịch bản) | Tỷ lệ Thắng / Thua (`W/L`) | Kịch bản tệ nhất (`worst_d`) | Quyết định của Cổng An Toàn (`is_best`) |
|---|---:|---:|---:|---:|---:|---|
| **Iter 00 (`Crown v4` Base $\pi_0$)** | **`-9.7226`** | `0.0000` | `0.0000` | — | `0.0000` | Mốc chuẩn xuất phát (`Zero-Init`) |
| **Iter 04** *($\sigma = 0.28, 0.99$)* | `-9.7401` | `-0.0175` | `-0.1750` | **`9 / 1`** | `-0.2103` *(`B2/fairbanks_2`)* | Từ chối (lỗ Ngày 1 Bắc Cực chưa hội tụ) |
| **Iter 08** *($\sigma = 0.22, 0.77$)* | `-9.7243` | `-0.0017` | `-0.0170` | `7 / 3` | `-0.0309` *(`B2/fairbanks_2`)* | Từ chối (`-9.7243 < -9.7226`, dù `worst > -0.08`) |
| **Iter 12** *($\sigma = 0.16, 0.55$)* | **`-9.7233`** | **`-0.0007`** | `-0.0067` | **`7 / 3`** | **`-0.0353`** *(`B2/fairbanks_2`)* | **Giữ nguyên Zero-Init Identity (`"zero_init_identity": true`)** |

> [!NOTE]
> **Ý nghĩa đối với bài nộp Kaggle:** Vì điểm trung bình OOF ở `Iter 12` kém `Crown v4` một khoảng siêu nhỏ `-0.0007` (`~0.007%`), cơ chế bảo vệ `is_best` đã không ghi đè trọng số, giữ file [hierarchical_ppo_weights.json](experiment_logs/wave_smdp_options_v4/hierarchical_ppo_weights.json) ở trạng thái Zero-Init nguyên bản (`w_lin = 0, b_out = 0, w2 = 0`). Do đó bản nộp `0.00971` LB của nhóm **không hề bị suy giảm và không cần nộp lại**.

---

## 2. Chi Tiết Điểm Số & Hành Động Học Được Trên Từng Kịch Bản Ẩn (`Iter 12`)

Trích xuất từ [rl_val_details.csv](experiment_logs/wave_smdp_options_v4/rl_val_details.csv#L22-L31):

| Kịch bản ẩn (`Fold 1`, `2,016` bước) | Quy mô tòa | `Base Crown v4` | `SMDP RL (Iter 12)` | $\Delta R$ (`rl - base`) | Hành động TB `precond_h` | Hành động TB `tank_K` | Hành động TB `relax_u` | Kết quả |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `building_train_2/denver_8` | `85` phòng | `-9.24699` | **`-9.21753`** | **`+0.02946`** | `-0.1181 h` | `-2.145 K` | `0.0730` | **Thắng đậm nhất** |
| `building_train_5/phoenix_1` | `20` phòng | `-2.80252` | **`-2.79773`** | **`+0.00479`** | `-0.0133 h` | `-1.329 K` | `0.0639` | Thắng |
| `building_train_5/denver_3` | `20` phòng | `-6.85743` | **`-6.85486`** | **`+0.00258`** | `-0.0629 h` | `-1.581 K` | `0.0652` | Thắng |
| `building_train_5/atlanta_6` | `20` phòng | `-9.22974` | **`-9.22789`** | **`+0.00186`** | `+0.0749 h` | `+1.689 K` | `0.0633` | Thắng |
| `building_train_2/phoenix_6` | `85` phòng | `-15.47526` | **`-15.47371`** | **`+0.00155`** | `+0.1170 h` | `+0.504 K` | `0.0637` | Thắng |
| `building_train_5/singapore_4` | `20` phòng | `-10.20470` | **`-10.20352`** | **`+0.00118`** | `+0.1159 h` | `+1.480 K` | `0.0639` | Thắng |
| `building_train_2/singapore_1` | `85` phòng | `-8.65417` | **`-8.65407`** | **`+0.00010`** | `+0.0862 h` | `+1.832 K` | `0.0643` | Thắng nhẹ |
| `building_train_5/fairbanks_5` | `20` phòng | **`-2.83700`** | `-2.84174` | `-0.00475` | `-0.0483 h` | `+0.666 K` | `0.0610` | Thua nhẹ |
| `building_train_2/atlanta_3` | `85` phòng | **`-4.21185`** | `-4.22004` | `-0.00819` | `-0.0059 h` | `-0.146 K` | `0.0614` | Thua nhẹ |
| `building_train_2/fairbanks_2` | `85` phòng | **`-27.70650`** | `-27.74178` | **`-0.03528`** | `-0.1974 h` | `-1.981 K` | `0.0810` | **Kéo tụt TB chung** |

### Ba quy luật vật lý mạng RL đã tự khám phá ra:
1. **Ở khí hậu nóng / nhiệt đới (`phoenix_6`, `singapore_1`, `singapore_4`, `atlanta_6`):** Mạng học tăng nhẹ `precond_h` (`+0.08h → +0.12h`, tức làm mát sớm hơn 5–7 phút ở khung điện rẻ trước `06:00 AM`) kết hợp `relax_u ≈ 0.064` (co nhẹ biên làm mát bên trong vùng an toàn giờ hành chính), giúp **thắng tuyệt đối `4/4` kịch bản nóng/ẩm**!
2. **Ở khí hậu khô lạnh biên độ lớn (`denver_8`, `denver_3`, `phoenix_1`):** Mạng cắt giảm sưởi sớm dư thừa (`precond_h = -0.06h → -0.12h`) và hạ bồn nước `-1.3K → -2.1K`, giúp **thắng cả `3/3` kịch bản** (đặc biệt `denver_8` tăng `+0.0295`).
3. **Điểm nghẽn duy nhất nằm ở tòa bê tông 85 phòng Bắc Cực (`B2/fairbanks_2: -0.0353`):** Tại sao mạng lại quyết định **trì hoãn sưởi sáng `-0.197h` (`~12` phút)** trên kịch bản lạnh nhất giải đấu? Phần 3 & 4 dưới đây bóc tách chính xác căn nguyên toán học của hiện tượng này!

---

## 3. Ma Trận Phân Rã Bảo Toàn 2 Chiều (`10 Kịch Bản × 5 Pha SMDP` tại `Iter 12`)

Tổng hợp toàn bộ `194` sự kiện quyết định của `Iter 12` từ [rl_option_decisions_val.csv](experiment_logs/wave_smdp_options_v4/rl_option_decisions_val.csv) (nhờ tính chất bảo toàn vi phân của Paired Control Variate, tổng hàng ngang bằng khít `100%` $\Delta R$ cả tuần của từng kịch bản):

| Kịch bản (`Iter 12`) | `O1_PRECOND_DAY1` *(Sáng Thứ 2)* | `O1_PRECOND_LRN` *(Sáng Thứ 3–6)* | `O2_OCC_MORN` *(07:30–12:00)* | `O2_OCC_PEAK` *(12:00–18:15)* | `O3_EOD_COAST` *(45m cuối ngày)* | Tổng `O1 + O3` | **Tổng cả tuần (`SUM_ALL`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B2/atlanta_3` | `0.00000` | `-0.00497` | `-0.00320` | `+0.00008` | `-0.00010` | `-0.00507` | `-0.00819` |
| `B2/denver_8` | `0.00000` | **`+0.06718`** | **`-0.03456`** | `-0.00328` | `+0.00012` | `+0.06730` | **`+0.02946`** |
| `B2/fairbanks_2` | `+0.00026` | **`+0.08064`** | **`-0.10567`** | `-0.01088` | `+0.00036` | `+0.08126` | **`-0.03529`** |
| `B2/phoenix_6` | `0.00000` | `-0.00058` | `+0.00135` | `+0.00037` | `+0.00042` | `-0.00016` | `+0.00156` |
| `B2/singapore_1` | `0.00000` | `-0.00143` | `+0.00093` | `+0.00036` | `+0.00025` | `-0.00118` | `+0.00011` |
| `B5/atlanta_6` | `0.00000` | `+0.00031` | `+0.00012` | `+0.00120` | `+0.00023` | `+0.00054` | `+0.00186` |
| `B5/denver_3` | `0.00000` | **`+0.02114`** | **`-0.01477`** | `-0.00370` | `-0.00011` | `+0.02103` | `+0.00256` |
| `B5/fairbanks_5` | `0.00000` | `-0.00465` | `-0.00064` | `+0.00040` | `+0.00014` | `-0.00451` | `-0.00475` |
| `B5/phoenix_1` | `0.00000` | `+0.00609` | `-0.00140` | `-0.00001` | `+0.00011` | `+0.00620` | `+0.00479` |
| `B5/singapore_4` | `0.00000` | `-0.00073` | `+0.00097` | `+0.00067` | `+0.00027` | `-0.00046` | `+0.00118` |
| **TỔNG 10 KỊCH BẢN** | **`+0.00026`** | **`+0.16300`** | **`-0.15687`** | **`-0.01479`** | **`+0.00169`** | **`+0.16495`** | **`-0.00671`** |

---

## 4. Phát Hiện Sâu Nhất: Giải Mã Nghịch Lý "Vay Nợ Nhiệt Liên Pha" (`Inter-Option Thermal Debt`)

Nếu chỉ nhìn thoáng qua dòng tổng cộng của bảng trên (`O1_PRECOND_LRN = +0.1630`, `O2_OCC_MORN = -0.1569`), ta rất dễ kết luận nhầm rằng *"Pha `O1` học rất giỏi còn pha `O2` phá hỏng kết quả"*. **Nhưng khi đối chiếu chéo với tệp [rl_snapshot_decisions.csv](experiment_logs/wave_smdp_options_v4/rl_snapshot_decisions.csv#L12-L21) (phép thử phản thực tế cô lập từng pha từ đúng trạng thái vật lý gốc $\pi_0$), một bức tranh hoàn toàn khác lộ diện:**

### 4.1. Bằng chứng đối chứng giữa `Continuous Rollout` và `Isolated Snapshot X-Ray`

| Kịch bản & Pha (`Iter 12`) | Hành động của `O2_OCC_MORN` | $\Delta R$ trong **Snapshot Cô lập** *(xuất phát từ cùng trạng thái $\pi_0$ lúc `07:30`)* | $\Delta R$ trong **Rollout Liên tục** *(chạy nối đuôi sau `O1_PRECOND_LRN`)* | Độ lệch do **Di sản Nhiệt từ `O1`** |
|---|---|---:|---:|---:|
| `B2/fairbanks_2` — `O2_OCC_MORN` *(Ngày 2)* | `tank = -1.12K, rel = 0.111` | **`-0.00125`** *(gần như vô hại!)* | **`-0.03852`** *(với `dcmf = -0.00003`!)* | **`-0.03727` (`96.8%` khoản lỗ!)** |
| `B2/denver_8` — `O2_OCC_MORN` *(Ngày 2)* | `tank = -2.63K, rel = 0.101` | **`-0.00002`** *(bằng `0`!)* | **`-0.00961`** *(với `dcmf = -0.00010`!)* | **`-0.00959` (`99.8%` khoản lỗ!)** |

### 4.2. Cơ chế vật lý & lỗ hổng tín dụng `gamma_opt = 0.20` (`Reward-Hacking Loophole`)

```mermaid
sequenceDiagram
    participant O1 as Pha O1_PRECOND_LRN (01:55 -> 07:30 AM)
    participant Slab as Sàn bê tông (T_slow) & Bồn nước lúc 07:30
    participant O2 as Pha O2_OCC_MORN (07:30 -> 12:00 PM)
    O1->>Slab: Cắt ngắn sưởi sớm -0.26h (~16 phút)<br/>Tiết kiệm gas trước 07:30 -> Ghi nhận dr_O1 = +0.0533!
    Slab->>O2: Bàn giao sàn bê tông & bồn nước NGUỘI HƠN Base pi_0!
    O2->>O2: Bộ giải MPC cấp thấp buộc phải đốt bù gas/điện<br/>ở khung giá cao hơn (18c vs 16c) -> Gánh dr_O2 = -0.0385!
    Note over O1,O2: Tại sao O1 vẫn tưởng mình làm đúng?<br/>Vì gamma_opt = 0.20 chỉ tính 20% hóa đơn của O2 vào dG_O1:<br/>dG_O1 = +0.0533 + 0.20 * (-0.0385) = +0.0456 > 0!
```

1. **Lỗ hổng chiết khấu `gamma_opt = 0.20` ([hierarchical_residual_ppo.py#L1910, L1938](hierarchical_residual_ppo.py#L1910)):**
   - Trong `compute_telescoping_smdp_returns`, lợi tức huấn luyện của `O1` được tính bằng $\Delta G_{O_1} = \Delta r_{O_1} + \gamma_{\text{opt}} \Delta G_{O_2}$ với $\gamma_{\text{opt}} = \mathbf{0.20}$.
   - Khi `O1` trên `fairbanks_2` (Ngày 2–5) cắt bớt `13–16` phút sưởi sớm (`pre = -0.21h .. -0.26h`), nó tiết kiệm được tiền gas trước `07:30 AM` (`dr_O1 = +0.053` ở Ngày 2, `+0.018` ở Ngày 3), nhưng để lại khối sàn bê tông `slow_temperature` lạnh hơn bình thường vào lúc `07:30 AM`.
   - Ngay khi bước sang `07:30 AM`, bộ giải cấp thấp trong cửa sổ `O2_OCC_MORN` buộc phải đốt lò bù lại đúng lượng nhiệt thiếu đó (`dr_O2 = -0.039` ở Ngày 2, `-0.028` ở Ngày 3, `-0.018` ở Ngày 5 — chú ý `dcmf ≈ 0.000`, tức **100% khoản âm của `O2` là tiền năng lượng/carbon phải đốt bù cho sàn lạnh của `O1`**, lại bị tính ở biểu giá điện ngày `18¢/kWh` đắt hơn biểu giá đêm `16¢/kWh`!).
   - Tính tổng cả ngày trên `fairbanks_2`: Ngày 3 lỗ ròng `+0.0177 - 0.0279 = -0.0102`, Ngày 4 lỗ ròng `+0.0035 - 0.0133 = -0.0098`, Ngày 5 lỗ ròng `+0.0063 - 0.0184 = -0.0121`. Thế nhưng vì `gamma_opt = 0.20` xóa mất `80%` khoản phạt trả nợ buổi sáng, `O1` vẫn nhận tín hiệu dương giả tạo $\Delta G_{O_1} > 0$ và tiếp tục học thói quen "vay nợ nhiệt"!

2. **Tại sao `B2/denver_8` vẫn thắng ròng `+0.02946`? (Phát hiện thú vị về Ngày 5 vắng người!):**
   - Xem dòng nhật ký Ngày 5 của `denver_8` trong [rl_option_decisions_val.csv](experiment_logs/wave_smdp_options_v4/rl_option_decisions_val.csv):
     `day=5 O1_PRECOND_LRN t=1391..1656 pre=-0.206h | dr=+0.05396 dcmf=+0.00000`
   - Ngày 5 trên `denver_8` là một **ngày làm việc rỗng (không có nhân viên đến)**! Lúc `06:30 AM`, bộ phát hiện Poisson Vacancy cắt toàn bộ điều hòa về chế độ nghỉ `262 K` (`acct_end` kéo thẳng tới `1656` cuối ngày, không có `O2`/`O3`). Nhờ `O1` trì hoãn sưởi sáng `-0.206h` (`12.4` phút), tòa nhà tiết kiệm trọn vẹn **`+0.05396` điểm tiền gas đốt lò vô ích trước giờ phát hiện vắng người** mà không bao giờ phải trả nợ nhiệt buổi trưa!

3. **Tác động phụ thứ hai từ độ lệch `relax_prior = -3.0` trong `O2` & `O3`:**
   - Tại [hierarchical_residual_ppo.py#L1887](hierarchical_residual_ppo.py#L1887), `a_relax = sigmoid(-3.0 + mu_res[:, 1])`. Tại `mu_res = 0`, $\sigma(-3.0) = \mathbf{0.04743 > 0}$ tạo ra bước nhảy gián đoạn ngay khi tắt cờ `zero_init_identity`.
   - Tuy nhiên, bảng phân rã cho thấy hiệu ứng này **có lợi nhẹ ở miền nóng** (`phoenix_6: +0.0021`, `singapore_4: +0.0019`, `atlanta_6: +0.0016`, `singapore_1: +0.0015`) nhờ nới nhẹ trần làm lạnh và xả nhiệt cuối ngày (`O3_EOD_COAST` dương trên **`8/10` kịch bản**, tổng `+0.00169`), và chỉ gây hại nhẹ khoảng `-0.001` đến `-0.003` ở miền lạnh khi hạ `tank_bias_K` âm lúc sáng sớm.

---

## 5. Tổng Kết Bài Học & Đề Xuất Cụ Thể Cho Vòng Kế Tiếp (`SMDP Options v4.1`)

> [!TIP]
> **Đánh giá chung:** Kiến trúc `SMDP Options v4` (`f8abb39`) là một bước tiến rất lớn về mặt phương pháp luận: loại bỏ hoàn toàn nhiễu của mạng Critic bằng **Paired Control Variates**, giữ độ lệch cực nhỏ (`worst = -0.0353` thay vì `-1.68` như thời IQL cũ), thắng **`7/10` kịch bản trên 2 tòa ẩn**, và đặc biệt **hệ thống X-Ray bảo toàn tổng (`Telescoping + Snapshot`) đã soi sáng chính xác từng phần nghìn điểm thưởng**.

Nếu muốn nâng cấp lên **`SMDP Options v4.1`** để vượt sạch mốc `-9.7226` của `Crown v4` trên cả 10/10 kịch bản:

1. **Sửa bắt buộc #1 — Khép kín hạch toán nhiệt trong ngày (`gamma_opt: 0.20 → 1.00`):**
   - Trong [hierarchical_residual_ppo.py#L1910](hierarchical_residual_ppo.py#L1910), đặt `gamma_opt = 1.0` (không chiết khấu giữa các pha trong **cùng một ngày** `day_idx`). Khi đó $\Delta G_{O_1}$ bằng đúng tổng thu chi thực tế từ sáng tới tối của ngày hôm đó — nếu `O1` cắt sưởi sớm làm `O2` phải đốt bù đắt hơn, $\Delta G_{O_1}$ lập tức nhận dấu âm thật và tự động chấm dứt hành vi "vay nợ nhiệt" trên `fairbanks_2`!
2. **Sửa bắt buộc #2 — Khử bước nhảy gián đoạn của `sigmoid(relax_prior)` tại `mu_res = 0`:**
   - Thay `sigmoid(p + u)` bằng hàm chuẩn hóa gốc không: $\tilde{\sigma}(u) = \max\!\left(0, \frac{\sigma(p + u) - \sigma(p)}{1 - \sigma(p)}\right)$ (hoặc dùng `max(0, tanh(u))`), sao cho tại `u = 0` hành động bằng **`0.000000` liên tục tuyệt đối**, đồng thời khóa `tank_bias_K >= 0` trong `O2_OCC_MORN` khi `OAT < 10°C` để không bao giờ bóp nhiệt nước dưới mức Inverse-Coil của `Crown v4` vào buổi sáng mùa đông.
3. **Khai thác mỏ vàng thực sự vừa phát lộ trên `denver_8` Ngày 5 (`+0.0540`):**
   - Đưa đặc trưng `peak_work_occ` / quy mô tòa (`log1p(n_zones)`) vào `O1` để mạng phân biệt tòa ít người / khí hậu khô ấm với tòa 85 phòng Bắc Cực khi tinh chỉnh `precond_h`.
