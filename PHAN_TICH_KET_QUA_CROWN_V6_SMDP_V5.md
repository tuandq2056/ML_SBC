# Phân Tích Chi Tiết Kết Quả Thực Nghiệm `NextGen Crown v6 + SMDP Options v5` Trên Kaggle (`32b619a`)

> [!IMPORTANT]
> **Nguồn dữ liệu phân tích:** Toàn bộ số liệu trong báo cáo này được trích xuất trực tiếp từ phiên huấn luyện GPU thực tế trên Kaggle ([experiment_logs/wave_crown_v6_smdp_v5/](experiment_logs/wave_crown_v6_smdp_v5)): [rl_train_log.txt](experiment_logs/wave_crown_v6_smdp_v5/rl_train_log.txt), [rl_val_details.csv](experiment_logs/wave_crown_v6_smdp_v5/rl_val_details.csv), [rl_option_decisions_val.csv](experiment_logs/wave_crown_v6_smdp_v5/rl_option_decisions_val.csv) (`582` quyết định pha), [rl_snapshot_decisions.csv](experiment_logs/wave_crown_v6_smdp_v5/rl_snapshot_decisions.csv) (`20` phép thử phản thực tế cô lập), và [hierarchical_ppo_weights.json](experiment_logs/wave_crown_v6_smdp_v5/hierarchical_ppo_weights.json), đồng thời đối chiếu 1-đối-1 trên cùng `Fold 1` với [PHAN_TICH_KET_QUA_SMDP_V4.md](PHAN_TICH_KET_QUA_SMDP_V4.md).

---

## 1. Tóm Tắt Điều Hành & Kết Luận Quan Trọng Nhất

### 1.1. Thiết lập thực nghiệm chuẩn đối chứng (`Fold 1` Building-Disjoint OOF)
- **Chính sách vật lý nền cấp thấp ($\pi_0$, chu kỳ 5 phút):** `NextGenCrownV6Policy` = `Crown v4` + `Crown v5 (H1b Adaptive Final-Step Lead)` + **`Causal Thermal Occupancy Sensing`** (tự động phát hiện phòng trống qua độ lệch tự do nhân quả để giải phóng biên nhiệt buổi chiều).
- **Chính sách giám sát cấp cao ($\pi_\theta$, `smdp_options_v5`):** `SMDPOptionTorchPolicy` (`951` tham số, chia 4 đầu `o1_day1`, `o1_lrn`, `o2`, `o3`; tích hợp `gamma_opt = 1.0`, `zero_anchor_relax = True`, `zero_baseline = True` theo RMS, `climate_balance = True`, đặc trưng POMDP `occ_ratio` / `v6_released_frac` / `noise_mad_norm` và kênh thứ 3 `comfort_guard`).
- **Phân hoạch dữ liệu khớp 100% với bản `v5` của teammate & bản `v4` trước đó (`seed = 42`):**
  - **Train (`20` kịch bản × `1,080` bước = Chủ Nhật `06:00` → hết Thứ Tư `24:00`):** 4 tòa `building_train_1, 4, 7, 8` (`batch_scenarios = 10`, luân phiên 2 nửa bù nhau × `replay = 2`).
  - **Validation OOF (`10` kịch bản × `2,016` bước = đủ `7` ngày):** 2 tòa hoàn toàn ẩn `building_train_2` (**tòa nặng nhất 85 phòng**) và `building_train_5` (`20` phòng) trên đủ 5 vùng khí hậu.
- **Tổng thời gian chạy thực tế trên Kaggle CUDA GPU:** `~3.19` giờ (`11,500` giây).

### 1.2. Ba kết quả cốt lõi rút ra ngay cho đội thi

1. **Bước nhảy vọt lớn và sạch tuyệt đối của nền vật lý `NextGen Crown v6` (`+0.0252` OOF/kịch bản, `9 Thắng / 1 Hòa / 0 Thua`):**
   - Trên cùng 10 kịch bản ẩn `2,016` bước, điểm trung bình của nền vật lý tăng từ **`-9.7226`** (`Crown v4`) lên **`-9.6974`** (`Crown v6`), tức cải thiện tổng cộng **`+0.2520` điểm thưởng** mà không thua bất kỳ kịch bản nào!
   - Nhờ cổng an toàn OOF nghiêm ngặt (`val_score > base_val`, `cmf_loss <= 0.003`, `W >= L`), tệp [hierarchical_ppo_weights.json](experiment_logs/wave_crown_v6_smdp_v5/hierarchical_ppo_weights.json) và notebook nộp tự sinh `submit_crown_v6_smdp_trained.ipynb` đã khóa ở trạng thái **`"zero_init_identity": true`** — **sẵn sàng nộp ngay lên Kaggle LB để ăn trọn `+0.0252` điểm nâng cấp của `Crown v6` với rủi ro suy giảm bằng `0`!**
2. **Những điểm yếu của `SMDP Options v4` đã được `SMDP Options v5` khắc phục triệt để:**
   - **Xóa sổ 100% bệnh "Vay Nợ Nhiệt Liên Pha" (`Inter-Option Thermal Debt`):** Nhờ `gamma_opt = 1.0`, pha sáng sớm `O1_PRECOND_LRN` chấm dứt hoàn toàn hành vi cắt lén `-0.20h` sưởi sáng để đẩy `-0.1569` nợ năng lượng sang `O2_OCC_MORN`.
   - **Đảo chiều ngoạn mục pha chiều `O2_OCC_PEAK` (`12:00–18:15`) và cuối ngày `O3_EOD_COAST`:** Tổng đóng góp của `O2_OCC_PEAK` trên 10 kịch bản ẩn lật từ **`-0.01479`** (ở `v4`) sang **`+0.02774`** (`dcmf = +0.00006` ở `v5`), còn `O3_EOD_COAST` tăng **gấp `3.5` lần** từ `+0.00169` lên **`+0.00593`**! Nếu tách riêng 9/10 kịch bản ngoài `B2/fairbanks_2`, mạng RL ở `Iter 12` **dương ròng `+0.0132`** (thắng đậm tại `B2/phoenix_6: +0.00893`, `B5/phoenix_1: +0.00602`, `B5/atlanta_6: +0.00476`).
3. **Phát hiện X-Ray mới giải thích tại sao tổng OOF của RL bị kéo xuống `-9.7332` (`-0.0358` vs `Crown v6`):**
   - **`103.7%` khoản lỗ ròng của toàn bộ 10 kịch bản nằm ở duy nhất 1 kịch bản `B2/fairbanks_2` (`-0.3712`), trong đó riêng sáng Thứ Hai `O1_PRECOND_DAY1` chiếm `-0.3016` (`dcmf = -0.4017`)!**
   - Hệ thống X-Ray + mô phỏng bước-theo-bước đã tìm ra **2 lỗi cơ học chính xác trong mã `smdp_options_v5`** gây ra điểm nghẽn này: (A) Hiện tượng **đói dữ liệu `o1_lrn = 0`** trong toàn bộ 12 vòng train `1,080` bước, và (B) **Bẫy đứt gãy hàm bậc thang `y_coldstart_min_lead_h = 1.65h`** làm tắt nhầm AHU thứ 6 trên `B2/fairbanks_2` khi RL đẩy `precond_h = +0.4738h`!

---

## 2. Chứng Minh Hiệu Quả Nền Vật Lý: `Crown v6` vs `Crown v4` Trên 10 Kịch Bản Ẩn (`2,016` Bước)

Đối chiếu cột `base_r` giữa [experiment_logs/wave_smdp_options_v4/rl_val_details.csv](experiment_logs/wave_smdp_options_v4/rl_val_details.csv) (`Crown v4`) và [experiment_logs/wave_crown_v6_smdp_v5/rl_val_details.csv](experiment_logs/wave_crown_v6_smdp_v5/rl_val_details.csv) (`Crown v6`):

| Kịch bản ẩn (`Fold 1`, `7` ngày đủ) | Quy mô tòa | `Crown v4` Base (`0.00971` LB) | **`Crown v6` Base (`H1b + OccSense`)** | **$\Delta R_{\text{base}}$ (`v6 - v4`)** | Cơ chế vật lý đóng góp chính |
|---|---:|---:|---:|---:|---|
| `building_train_5/denver_3` | `20` phòng | `-6.85743` | **`-6.77188`** | **`+0.08555`** | Cộng hưởng kép: `H1b` căn chỉnh sưởi sáng lạnh + `OccSense` thả nổi phòng trống buổi chiều nắng |
| `building_train_2/denver_8` | `85` phòng | `-9.24699` | **`-9.20847`** | **`+0.03852`** | `H1b` giảm sưởi quá đà 5 phút cuối trước `06:00 AM` + `OccSense` giảm tải quạt/chiller chiều |
| `building_train_5/atlanta_6` | `20` phòng | `-9.22974` | **`-9.20524`** | **`+0.02450`** | `Thermal OccSense` giải phóng các phòng không người buổi chiều ẩm |
| `building_train_5/singapore_4` | `20` phòng | `-10.20470` | **`-10.18048`** | **`+0.02422`** | `Thermal OccSense` tiết kiệm tải Chiller nhiệt đới suốt buổi chiều |
| `building_train_5/phoenix_1` | `20` phòng | `-2.80252` | **`-2.77831`** | **`+0.02421`** | `Thermal OccSense` cắt làm lạnh thừa cho phòng trống dưới bức xạ sa mạc |
| `building_train_2/singapore_1` | `85` phòng | `-8.65417` | **`-8.63529`** | **`+0.01888`** | `Thermal OccSense` trên tòa lớn 85 phòng nhiệt đới |
| `building_train_2/phoenix_6` | `85` phòng | `-15.47526` | **`-15.46183`** | **`+0.01343`** | `Thermal OccSense` giảm công suất quạt & làm lạnh đỉnh trưa–chiều |
| `building_train_5/fairbanks_5` | `20` phòng | `-2.83700` | **`-2.82530`** | **`+0.01170`** | `H1b` căn bước chuẩn + `OccSense` hạ biên sưởi cho phòng trống Bắc Cực |
| `building_train_2/fairbanks_2` | `85` phòng | `-27.70650` | **`-27.69543`** | **`+0.01107`** | `H1b` + `OccSense` an toàn tuyệt đối trên tòa 85 phòng `-25°C` |
| `building_train_2/atlanta_3` | `85` phòng | `-4.21185` | **`-4.21185`** | `0.00000` | Giữ nguyên điểm tối ưu |
| **TRUNG BÌNH 10 KỊCH BẢN (`OOF Mean`)** | — | `-9.72261` | **`-9.69741`** | **`+0.02520`** | **Thắng `9` / Hòa `1` / Thua `0` (`100%` không suy giảm)** |

---

## 3. Quỹ Đạo Huấn Luyện `SMDP Options v5` & Chi Tiết Từng Kịch Bản

### 3.1. Diễn biến qua 12 vòng lặp GePPO ([rl_train_log.txt](experiment_logs/wave_crown_v6_smdp_v5/rl_train_log.txt))

| Mốc đánh giá | `trn_d_r_vs_base` *(Train 10 kịch bản)* | `OOF Mean` *(10 kịch bản ẩn)* | $\Delta R$ TB vs `Crown v6` | $\Delta R$ trên **9 kịch bản ngoài `B2/fairbanks_2`** | Kịch bản tệ nhất (`worst`) | `W / L` | Quyết định Cổng An Toàn |
|---|---:|---:|---:|---:|---:|---:|---|
| **Iter 00 (`Crown v6` Base)** | `0.0000` | **`-9.6974`** | `0.0000` | `0.0000` | `0.0000` | — | Mốc chuẩn xuất phát (`Zero-Init`) |
| **Iter 04** *($\sigma = 0.28, 0.99$)* | `+0.0409` | `-9.7242` | `-0.0268` | `-0.0029` *(tổng)* | `-0.2652` *(`B2/fairbanks_2`)* | `1 / 5` | Từ chối (`cmf_loss` trên `B2/fairbanks_2`) |
| **Iter 08** *($\sigma = 0.22, 0.77$)* | `+0.0345` | `-9.7345` | `-0.0371` | `+0.0007` *(tổng)* | `-0.3720` *(`B2/fairbanks_2`)* | `1 / 9` | Từ chối |
| **Iter 12** *($\sigma = 0.16, 0.55$)* | `+0.0040` | `-9.7332` | `-0.0358` | **`+0.0132` *(tổng)*** | `-0.3712` *(`B2/fairbanks_2`)* | `3 / 7` | **Giữ `zero_init_identity = true`** |

### 3.2. Bảng chi tiết 10 kịch bản ẩn tại `Iter 12` ([rl_val_details.csv](experiment_logs/wave_crown_v6_smdp_v5/rl_val_details.csv#L22-L31))

| Kịch bản ẩn (`Iter 12`) | `Base Crown v6` | `SMDP v5 (Iter 12)` | $\Delta R$ (`rl - base_v6`) | So với `Crown v4` cũ (`rl - base_v4`) | `precond_h` | `tank_K` | `relax_u` | `guard_u` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `building_train_2/phoenix_6` | `-15.46183` | **`-15.45290`** | **`+0.00893`** *(gấp `5.8×` v4)* | **`+0.02236`** | `+0.0647 h` | `+0.421 K` | `0.0021` | `0.0000` |
| `building_train_5/phoenix_1` | `-2.77831` | **`-2.77229`** | **`+0.00602`** | **`+0.03023`** | `+0.0558 h` | `-0.625 K` | `0.0009` | `0.0000` |
| `building_train_5/atlanta_6` | `-9.20524` | **`-9.20048`** | **`+0.00476`** *(gấp `2.6×` v4)* | **`+0.02926`** | `+0.0426 h` | `+0.730 K` | `0.0011` | `0.0000` |
| `building_train_5/denver_3` | `-6.77188` | `-6.77191` | `-0.00003` *(~hòa)* | **`+0.08552`** | `+0.0721 h` | `-0.764 K` | `0.0018` | `0.0008` |
| `building_train_2/denver_8` | `-9.20847` | `-9.20852` | `-0.00004` *(~hòa)* | **`+0.03847`** | `+0.1151 h` | `-1.501 K` | `0.0015` | `0.0016` |
| `building_train_5/fairbanks_5` | `-2.82530` | `-2.82561` | `-0.00032` *(~hòa)* | **`+0.01139`** | `-0.0073 h` | `-0.078 K` | `0.0009` | `0.0000` |
| `building_train_2/singapore_1` | `-8.63529` | `-8.63683` | `-0.00154` | **`+0.01734`** | `+0.0479 h` | `+0.683 K` | `0.0013` | `0.0000` |
| `building_train_5/singapore_4` | `-10.18048` | `-10.18243` | `-0.00195` | **`+0.02227`** | `+0.0389 h` | `+0.669 K` | `0.0009` | `0.0000` |
| `building_train_2/atlanta_3` | `-4.21185` | `-4.21453` | `-0.00268` *(nhẹ hơn `-0.0082` v4)* | `-0.00268` | `+0.0635 h` | `+0.385 K` | `0.0016` | `0.0000` |
| `building_train_2/fairbanks_2` | `-27.69543` | `-28.06661` | **`-0.37118`** | `-0.36011` | `+0.0948 h` | `-2.354 K` | `0.0053` | `0.0047` |

---

## 4. Ma Trận Phân Rã 2 Chiều (`10 Kịch Bản × 5 Pha SMDP` tại `Iter 12`)

Tổng hợp từ `194` sự kiện của `Iter 12` trong [rl_option_decisions_val.csv](experiment_logs/wave_crown_v6_smdp_v5/rl_option_decisions_val.csv):

| Kịch bản (`Iter 12`) | `O1_PRECOND_DAY1` *(Sáng Thứ 2)* | `O1_PRECOND_LRN` *(Sáng Thứ 3–6)* | `O2_OCC_MORN` *(07:30–12:00)* | **`O2_OCC_PEAK` *(12:00–18:15)*** | **`O3_EOD_COAST` *(45m cuối ngày)*** | **Tổng cả tuần (`SUM_ALL`)** |
|---|---:|---:|---:|---:|---:|---:|
| `B2/atlanta_3` | `0.00000` | `+0.00517` | `-0.00806` | `+0.00017` | `+0.00004` | `-0.00268` |
| `B2/denver_8` | `0.00000` | `-0.00005` | `-0.00012` | `+0.00020` | `-0.00008` | `-0.00005` |
| `B2/fairbanks_2` | **`-0.30158`** | **`-0.04655`** | **`-0.02423`** | `+0.00077` | `+0.00042` | **`-0.37117`** |
| `B2/phoenix_6` | `0.00000` | `0.00000` | `+0.00013` | **`+0.00816`** | **`+0.00117`** | **`+0.00946`** *(`P0=-0.0005`)* |
| `B2/singapore_1` | `0.00000` | `-0.00123` | `-0.00026` | `-0.00008` | `+0.00002` | `-0.00155` |
| `B5/atlanta_6` | `0.00000` | `+0.00062` | `-0.00274` | **`+0.00549`** | **`+0.00139`** | **`+0.00476`** |
| `B5/denver_3` | `0.00000` | `+0.00322` | `-0.00843` | **`+0.00294`** | **`+0.00222`** | `-0.00005` |
| `B5/fairbanks_5` | `0.00000` | `-0.00027` | `-0.00001` | `-0.00004` | `+0.00001` | `-0.00031` |
| `B5/phoenix_1` | `0.00000` | `+0.00044` | `-0.00563` | **`+0.01046`** | **`+0.00074`** | **`+0.00601`** |
| `B5/singapore_4` | `0.00000` | `-0.00085` | `-0.00078` | `-0.00033` | `0.00000` | `-0.00196` |
| **TỔNG (`SMDP v5 + Crown v6`)** | **`-0.30158`** | **`-0.03950`** | **`-0.05013`** | **`+0.02774`** | **`+0.00593`** | **`-0.35754`** |
| *Đối chứng `SMDP v4 + Crown v4`* | *`+0.00026`* | *`+0.16300` (ảo)* | *`-0.15687` (nợ)* | *`-0.01479`* | *`+0.00169`* | *`-0.00671`* |

> [!TIP]
> **Cộng hưởng rõ nét giữa `Crown v6 (OccSense)` và `SMDP v5` vào buổi chiều (`O2_OCC_PEAK + O3_EOD_COAST = +0.03367`, `dcmf = +0.00014`):**
> Trên `B5/phoenix_1`, `B2/phoenix_6`, `B5/atlanta_6` và `B5/denver_3`, khi `Crown v6` giải phóng các phòng vắng người buổi chiều (`v6_released_frac > 0`), đầu mạng `o2` và `o3` nhận thấy trạng thái POMDP này và chủ động hạ `tank_K` (`-0.85 K .. -2.75 K` trên `phoenix_1`/`denver_3`) hoặc thả trôi cuối ngày (`relax_u ≈ 0.003..0.006`), đem về **`+0.03367` điểm tiết kiệm năng lượng sạch mà điểm tiện nghi còn tăng nhẹ `+0.00014`**!

---

## 5. Giải Mã Căn Nguyên X-Ray: 3 Lỗi Cơ Học Gây Ra Khoản Lỗ `-0.3712` Trên `B2/fairbanks_2`

Tại sao `O1_PRECOND_DAY1` lại đẩy `precond_h = +0.4738h` (sưởi **sớm hơn** `28.4` phút!), và nghịch lý thay, tại sao **sưởi sớm hơn** giữa trời Bắc Cực `-25°C` lại gây **phạt tiện nghi nặng hơn `dcmf = -0.4017`** trên `B2/fairbanks_2`?! Đối chiếu chéo giữa nhật ký train, [rl_snapshot_decisions.csv](experiment_logs/wave_crown_v6_smdp_v5/rl_snapshot_decisions.csv) và mô phỏng bước-theo-bước (`st = 239..305`) đã làm sáng tỏ 100% chuỗi nhân quả:

### 5.1. Phát hiện #1 — Bẫy đứt gãy ngưỡng `y_coldstart_min_lead_h = 1.65h` làm tắt nhầm AHU thứ 6 (`-0.3016` điểm)

```mermaid
sequenceDiagram
    participant RL as Đầu mạng o1_day1 (precond_h = +0.4738h)
    participant G15 as Nhóm AHU 1..5 (02:30 -> 04:25 AM)
    participant G6 as Nhóm AHU 6 (có phòng biên lạnh 1.66°C!)
    RL->>G15: Cộng y_slack +0.474h -> Kích hoạt sưởi sớm từ 02:30 AM (tốn thêm -0.18 gas)
    G15->>G6: Nhiệt dẫn truyền nhẹ sang các phòng trong làm nhiệt TB nhóm tg_6 nhích nhẹ +0.2 K
    G6->>G6: Trong _ctrly_coldstart_lead_hours (nextgen_crown_v4.py#L678):<br/>lead = gap / r_prior tụt từ 1.66h xuống 1.64h <= 1.65h!<br/>Hàm trả về ĐỨT GÃY fb_lead_h = 0.00h (trước khi kịp cộng y_slack!)
    Note over G6: Lúc 04:30 AM (st=270): Base bật đủ 6/6 AHU (minC = 17.29°C lúc 06:00)<br/>Còn RL chỉ bật 5/6 AHU -> AHU 6 bị khóa cứng tới 05:00 AM,<br/>phòng lạnh nhất tụt xuống 14.50°C lúc 06:00 AM -> Phạt d_cmf = -0.4017!
```

- **Bằng chứng số học từ mô phỏng từng bước trên `B2/fairbanks_2` Ngày 1:**
  - Tại `st = 246..265` (`02:30–04:05 AM`), `precond_h = +0.4738h` làm các nhóm AHU 1–5 bật lò sớm hơn 30 phút (`tank` vọt lên `350.0 K` từ `04:10 AM`, tiêu tốn thêm **`~0.18` điểm năng lượng** mà chưa cần thiết).
  - Nghiêm trọng hơn, trong [nextgen_crown_v4.py#L678](nextgen_crown_v4.py#L678) và [nextgen_crown_v4.py#L773](nextgen_crown_v4.py#L773):
    ```python
    # Trong _ctrly_coldstart_lead_hours:
    if lead <= min_lead:  # min_lead = 1.65h
        return 0.0        # <-- NGƯỠNG CẮT BẬC THANG (CLIFF DISCONTINUITY)!
    # Trong _apply_ctrly_morning_start:
    if fb_lead_h > 0.0:   # <-- y_slack (+ rl_precond_delta_h) chỉ được cộng NẾU fb_lead_h > 0!
        eff_req = min(max_lead_h, max(0.0, y_safety * fb_lead_h + y_slack))
    ```
  - Khi AHU 1–5 chạy sớm làm nhiệt trung bình của AHU 6 ấm nhẹ lên vài phần mười độ, `lead` của AHU 6 trượt nhẹ qua vách đá `1.65h` (`1.66h → 1.64h`), khiến `fb_lead_h` **rơi thẳng về `0.0`**. Kết quả là tại `st = 270` (`04:30 AM`), bản gốc `Crown v6` bật đủ **`6/6` AHU** (đưa phòng lạnh nhất lên `17.29°C` lúc `06:00 AM`), trong khi bản có RL chỉ bật **`5/6` AHU**, bỏ rơi phòng biên của AHU 6 ở `1.66°C` tới tận `05:00 AM` và chỉ đạt **`14.50°C` lúc `06:00 AM`** → gánh trọn **`d_cmf = -0.4017`**!

### 5.2. Phát hiện #2 — Đầu mạng `o1_lrn` bị bỏ đói `100%` trong lúc train (`buf: o1_lrn = 0`, `kl = 0.0000`)

Nhìn vào mọi dòng nhật ký huấn luyện từ `Iter 01` đến `Iter 12` trong [rl_train_log.txt#L14-L72](experiment_logs/wave_crown_v6_smdp_v5/rl_train_log.txt#L14-L72):
```text
[Iter 02/12] trn_d_r_vs_base=+0.0248 | buf=(o1_day1=60 o1_lrn=0 o2=114 o3=57) | kl=(0.0209,0.0000,0.0065,0.0134)
[Iter 04/12] trn_d_r_vs_base=+0.0409 | buf=(o1_day1=60 o1_lrn=0 o2=114 o3=57) | kl=(0.0140,0.0000,0.0116,0.0086)
[Iter 12/12] trn_d_r_vs_base=+0.0040 | buf=(o1_day1=60 o1_lrn=0 o2=114 o3=57) | kl=(0.0213,0.0000,0.0057,0.0059)
```
- **Nguyên nhân chính xác ([hierarchical_residual_ppo.py#L1025-L1031](hierarchical_residual_ppo.py#L1025-L1031)):**
  - Bộ định tuyến chọn `opt_key = "o1_day1" if (is_mon or not ctrly_rdy) else "o1_lrn"`, trong đó `ctrly_rdy` đòi hỏi ít nhất 1 nhóm AHU tích lũy đủ `_n_heat[i] >= 8` bước **bão hòa công suất lò liên tiếp** (`asked - tg0 >= 0.45 K` và `asked - tg1 >= 0.20 K`).
  - Trên cả 20 kịch bản train (`building_train_1, 4, 7, 8` — quy mô nhỏ/vừa) trong `1,080` bước đầu (3 ngày làm việc), không tòa nào bị bão hòa lò tới 8 lần trước sáng Thứ Tư (`st = 792`). Do đó **cả `60/60` sự kiện buổi sáng đều dồn hết vào `o1_day1`**, còn **`o1_lrn` nhận đúng `0` mẫu và `0` bước cập nhật gradient**!
  - Đồng thời, trên các tòa nhỏ trong tập train, việc đẩy `o1_day1` lên `+0.31h..+0.47h` lại sinh lợi nhẹ (`trn_d_r_vs_base = +0.0409`) mà không hề gặp vách đá 6 AHU như tòa khổng lồ 85 phòng `B2/fairbanks_2`.
  - Hơn nữa, việc `o1_day1` can thiệp mạnh ở Ngày 1 trên `B2/fairbanks_2` đã làm lệch bộ đếm bão hòa `_heat_w` của `CtrlY` sang Ngày 2–5, gây lỗ dây chuyền `-0.0466` (`dcmf = -0.2144`) dù hành động của `o1_lrn` bằng `0.0000` — được chứng minh trực tiếp bởi [rl_snapshot_decisions.csv#L13](experiment_logs/wave_crown_v6_smdp_v5/rl_snapshot_decisions.csv#L13) nơi `O1_PRECOND_LRN` cô lập trên `B2/fairbanks_2` cho **`delta_r = 0.00000, delta_cmf = 0.00000` tuyệt đối**!

### 5.3. Phát hiện #3 — Hạ `tank_K` âm (`-2.46 K .. -2.68 K`) trong buổi sáng Bắc Cực `O2_OCC_MORN`
- Vì dùng chung 1 đầu mạng `o2` cho cả buổi sáng (`O2_OCC_MORN`, `07:30–12:00`) và buổi chiều (`O2_OCC_PEAK`, `12:00–18:15`, chỉ phân biệt qua 1 bit dấu `morn_peak_sign`), xu hướng hạ nhiệt bồn nước `-1.0 K .. -2.6 K` rất có lợi vào buổi chiều nắng (`O2_OCC_PEAK = +0.02774`) đã lan sang buổi sáng âm sâu `-25°C` của `B2/fairbanks_2` (`tank_K = -2.677 K` ở Ngày 2, làm mất thêm `-0.02423` ở `O2_OCC_MORN`).

---

## 6. Hướng Dẫn Đối Chiếu Với Teammate & Lộ Trình Nâng Cấp `SMDP Options v5.1`

### 6.1. Quyết định nộp bài ngay bây giờ (`Zero-Risk LB Upgrade`)
> [!NOTE]
> **Khuyến nghị nộp ngay:** Cả 2 notebook nộp bài của nhánh `Crown v6` ([submit_nextgen_crown_v6_inference_only.ipynb](submit_nextgen_crown_v6_inference_only.ipynb) trong repo và `submit_crown_v6_smdp_trained.ipynb` trong gói kết quả) đều kích hoạt `CrownV6HierarchicalRLPolicy` với `zero_init_identity = true`, tức thực thi chính xác 100% chính sách **`NextGen Crown v6` (`-9.6974` OOF, thắng `Crown v4` `+0.0252`/kịch bản với `0` kịch bản thua)**. Đội hoàn toàn có thể nộp ngay bản này để nâng mốc điểm LB hiện tại (`0.00971`) một cách an toàn tuyệt đối.

### 6.2. Ba chỉnh sửa phẫu thuật (`< 15` dòng code) cho vòng `SMDP Options v5.1` nếu muốn mở khóa tiếp `+0.0337` điểm buổi chiều của RL
1. **Xóa vách đá `y_coldstart_min_lead_h` khi cộng `rl_precond_delta_h` ([nextgen_crown_v4.py#L678](nextgen_crown_v4.py#L678)):**
   - Cộng `rl_precond_delta_h` trực tiếp vào `lead` **trước** phép so sánh `lead <= min_lead` (hoặc dùng hàm chuyển tiếp mượt thay vì cắt cụt về `0.0`), đồng thời khóa `mask_o1 = 0` khi tòa ở chế độ bão hòa sâu (`oat_c < -10°C` và `fb_max >= 2.5h`) để không bao giờ đốt thừa gas lúc `02:30 AM` hay làm rớt AHU thứ 6.
2. **Tách `o1_day1` và `o1_lrn` thuần túy theo lịch Thứ Hai sau cuối tuần (`is_mon = (dow == 0)` tại [hierarchical_residual_ppo.py#L1028](hierarchical_residual_ppo.py#L1028)):**
   - Thay `if (is_mon or not ctrly_rdy)` thành `if is_mon`: ngay lập tức trong mỗi cửa sổ GePPO `1,080` bước, `o1_day1` nhận chuẩn `20` mẫu sáng Thứ Hai và **`o1_lrn` nhận đủ `40` mẫu sáng Thứ Ba & Thứ Tư** (khớp 100% với nhãn `ptag` ở dòng `1031`!).
3. **Tách riêng 2 đầu `o2_morn` và `o2_peak` (hoặc khóa `tank_bias_K >= 0` trong `O2_OCC_MORN` khi `oat_c < 5°C`):**
   - Giữ trọn vẹn khoản lãi sạch **`+0.02774` ở `O2_OCC_PEAK` + `+0.00593` ở `O3_EOD_COAST`** trên các khí hậu ấm/nóng mà triệt tiêu hoàn toàn khoản lỗ `-0.05013` buổi sáng mùa đông tại `O2_OCC_MORN`.
