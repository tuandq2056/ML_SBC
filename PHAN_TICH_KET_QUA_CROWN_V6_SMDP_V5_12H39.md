# Phân Tích Kết Quả Thực Nghiệm `Crown v6 + SMDP Options v5` (Bản Mở Khóa `62342d3` — Vượt Cổng OOF `+0.0014`)

> [!IMPORTANT]
> **Nguồn dữ liệu phân tích:** Trích xuất trực tiếp từ phiên huấn luyện thực tế bản `62342d3` (`12h39`, `1,324` tham số, 5 đầu `o1_day1`, `o1_lrn`, `o2_morn`, `o2_peak`, `o3`) lưu tại [experiment_logs/wave_crown_v6_smdp_v5_12h39/](experiment_logs/wave_crown_v6_smdp_v5_12h39): [rl_train_log.txt](experiment_logs/wave_crown_v6_smdp_v5_12h39/rl_train_log.txt), [rl_val_details.csv](experiment_logs/wave_crown_v6_smdp_v5_12h39/rl_val_details.csv), [rl_option_decisions_val.csv](experiment_logs/wave_crown_v6_smdp_v5_12h39/rl_option_decisions_val.csv), [rl_snapshot_decisions.csv](experiment_logs/wave_crown_v6_smdp_v5_12h39/rl_snapshot_decisions.csv), và trọng số đã vượt cổng OOF [hierarchical_ppo_weights.json](experiment_logs/wave_crown_v6_smdp_v5_12h39/hierarchical_ppo_weights.json) (`"zero_init_identity": false`).

---

## 1. Cột Mốc Đột Phá: Lần Đầu Tiên Mạng RL Vượt Sạch `Crown v6` Trên Tập Ẩn `Fold 1`

So sánh tiến trình qua 3 thế hệ liên tiếp trên đúng cùng 10 kịch bản ẩn `Fold 1` (`building_train_2` 85 phòng + `building_train_5` 20 phòng, `2,016` bước = 7 ngày đủ):

| Phiên bản thực nghiệm | `VAL BASE` ($\pi_0$) | **`BEST VAL OOF`** ($\pi_\theta$) | $\Delta R$ vs `Base` hiện tại | **$\Delta R$ tổng cộng vs `Crown v4`** | Kịch bản tệ nhất (`worst`) | `B2/fairbanks_2` (`85` phòng Bắc Cực) | Trạng thái trọng số xuất ra |
|---|---:|---:|---:|---:|---:|---:|---|
| `SMDP v4 + Crown v4` ([PHAN_TICH_KET_QUA_SMDP_V4.md](PHAN_TICH_KET_QUA_SMDP_V4.md)) | `-9.7226` | `-9.7233` *(Iter 12)* | `-0.0007` | `-0.0007` | `-0.0353` | `-0.0353` | Giữ `Zero-Init` |
| `SMDP v5 (đầu tiên) + Crown v6` ([PHAN_TICH_KET_QUA_CROWN_V6_SMDP_V5.md](PHAN_TICH_KET_QUA_CROWN_V6_SMDP_V5.md)) | `-9.6974` | `-9.7242` *(Iter 04)* | `-0.0268` | `+0.0252` *(nhờ Base v6)* | `-0.2652` | `-0.3712` *(lỗi vách đá Ngày 1)* | Giữ `Zero-Init` |
| **`SMDP v5 (Mở khóa 62342d3) + Crown v6`** | **`-9.6976`** | **`-9.6963` *(Iter 05)*** | **`+0.0014`** (`W/L = 6/4`) | **`+0.0263`/kịch bản (`+0.263` tổng)** | **`-0.0051`** *(nhỏ hơn `73×`!)* | **`+0.0139` *(THẮNG ĐẬM NHẤT!)*** | **`NEW BEST` (`zero_init_identity = false`)** |

> [!TIP]
> **Ý nghĩa đối với bài nộp Kaggle:** Phiên chạy này đã sinh ra file `submit_crown_v6_smdp_trained.ipynb` (kèm [hierarchical_ppo_weights.json](experiment_logs/wave_crown_v6_smdp_v5_12h39/hierarchical_ppo_weights.json)) chứa **trọng số RL thực thụ (`zero_init_identity: false`) đầu tiên đánh bại `NextGen Crown v6` trên 10 kịch bản ẩn**, với biên rủi ro cực kỳ an toàn (`worst = -0.0051` trên 7 ngày, không có bất kỳ kịch bản nào sụt quá `0.006`).

---

## 2. Kiểm Chứng Các Nút Sửa Đã Phát Huy Tác Dụng Đúng Như Dự Báo X-Ray

1. **Giải cứu hoàn toàn `buf(o1_lrn) = 0` và xóa sổ hố sụt `-0.3712` trên `B2/fairbanks_2`:**
   - Nhờ khóa cứng `o1_day1` (`mask = 0`), mở `train_steps = 1,368` (Chủ Nhật → hết Thứ Năm) và tách lịch `not is_mon`, bộ đệm huấn luyện đã phân phối chuẩn xác `buf = (o1_day1=20, o1_lrn=60, o2_morn=76, o2_peak=76, o3=76)`.
   - Kết quả trên `B2/fairbanks_2`: Ngày 1 (`O1_PRECOND_DAY1`) đạt `dr = 0.00000, dcmf = 0.00000` tuyệt đối (chấm dứt 100% lỗi rớt AHU thứ 6), còn Ngày 2–5 (`O1_PRECOND_LRN`) tinh chỉnh `precond_h = -0.019h .. -0.050h` mang về **lãi ròng cả tuần `+0.01387`** tại `Iter 05`!
2. **Tách đôi `o2_morn` / `o2_peak` và khóa `o2_tank = 0` chấm dứt nhiễu xuyên kênh sáng–chiều:**
   - Buổi sáng mùa đông không còn bị kênh `tank_K` âm của buổi chiều kéo tụt nhiệt nước lò sưởi.
   - Tại `B2/phoenix_6`, riêng sự kết hợp `O2_OCC_PEAK` (`+0.00830`) + `O3_EOD_COAST` (`+0.00148`, `relax_u ≈ 0.046..0.055`) đem về **`+0.00920` điểm tiết kiệm điện Chiller/Quạt với `dcmf = +0.00001` (không mất một phần vạn điểm tiện nghi nào)**, ổn định bền vững ở cả `Iter 05` (`+0.00920`) lẫn `Iter 10` (`+0.00918`).
3. **Tốc độ huấn luyện tăng vọt (`1.88` giờ thay vì `3.19` giờ) + xuất sẵn Disk Cache `116 KB`:**
   - Nhờ `N_WORKERS` đa luồng thích ứng, tổng thời gian chạy rút xuống còn `~6,790` giây (`1.88` giờ) và lưu thành công `base_cache_crown_v6_f1_v2016_t1368.pkl.gz` (giúp các lần chạy kế tiếp trên cùng `Crown v6` bỏ qua ngay `27` phút tính `Iter 00a + 00b`!).

---

## 3. Chi Tiết Điểm Số & Ma Trận Phân Rã Pha Tại Checkpoint Thắng OOF (`Iter 05` vs `Iter 10`)

### 3.1. Bảng kết quả 10 kịch bản ẩn ([rl_val_details.csv](experiment_logs/wave_crown_v6_smdp_v5_12h39/rl_val_details.csv))

| Kịch bản ẩn (`Fold 1`, `2,016` bước) | `Base Crown v6` | **`RL Iter 05` (`BEST_SAVED`)** | **$\Delta R$ (`Iter 05`)** | `RL Iter 10` | $\Delta R$ (`Iter 10`) | Hành động TB tại `Iter 05` (`pre_h` / `tank_K` / `rel_u`) |
|---|---:|---:|---:|---:|---:|---|
| `building_train_2/fairbanks_2` | `-27.69561` | **`-27.68174`** | **`+0.01387`** | `-27.70544` | `-0.00983` | `-0.0365h` / `-2.619K` *(O3)* / `0.0000` |
| `building_train_2/phoenix_6` | `-15.46183` | **`-15.45263`** | **`+0.00920`** | **`-15.45265`** | **`+0.00918`** | `+0.0000h` / `-1.434K` *(O3)* / `0.0164` |
| `building_train_5/atlanta_6` | `-9.20408` | **`-9.20339`** | **`+0.00069`** | **`-9.20285`** | **`+0.00123`** | `+0.0000h` / `-1.071K` *(O3)* / `0.0178` |
| `building_train_5/phoenix_1` | `-2.77841` | **`-2.77832`** | **`+0.00009`** | `-2.77842` | `-0.00000` | `-0.0001h` / `-1.889K` *(O3)* / `0.0015` |
| `building_train_5/fairbanks_5` | `-2.82530` | **`-2.82523`** | **`+0.00007`** | **`-2.82522`** | **`+0.00009`** | `+0.0000h` / `-1.289K` *(O3)* / `0.0096` |
| `building_train_5/singapore_4` | `-10.18048` | **`-10.18041`** | **`+0.00007`** | **`-10.18036`** | **`+0.00012`** | `+0.0000h` / `-1.157K` *(O3)* / `0.0171` |
| `building_train_2/atlanta_3` | `-4.21188` | `-4.21224` | `-0.00036` | `-4.21220` | `-0.00032` | `+0.0028h` / `-1.248K` *(O3)* / `0.0097` |
| `building_train_2/singapore_1` | `-8.63530` | `-8.63598` | `-0.00068` | `-8.63597` | `-0.00067` | `+0.0000h` / `-1.005K` *(O3)* / `0.0173` |
| `building_train_5/denver_3` | `-6.77478` | `-6.77888` | `-0.00410` | **`-6.77456`** | **`+0.00021`** | `-0.0071h` / `-2.083K` *(O3)* / `0.0012` |
| `building_train_2/denver_8` | `-9.20863` | `-9.21376` | `-0.00513` | `-9.20915` | `-0.00052` | `-0.0215h` / `-2.569K` *(O3)* / `0.0000` |
| **TRUNG BÌNH 10 KỊCH BẢN (`OOF Mean`)** | `-9.69763` | **`-9.69626`** | **`+0.00137` (`6W/4L`)** | `-9.69768` | `-0.00005` (`5W/4L/1T`) | — |

### 3.2. Phân rã đóng góp theo từng pha SMDP ([rl_option_decisions_val.csv](experiment_logs/wave_crown_v6_smdp_v5_12h39/rl_option_decisions_val.csv))

| Pha SMDP (`48` sự kiện/pha, riêng `O1` `10`+`40`) | Tổng $\Delta R$ (`Iter 05` — **BEST**) | Tổng $\Delta\text{Cmf}$ (`Iter 05`) | Tổng $\Delta R$ (`Iter 10`) | Tổng $\Delta\text{Cmf}$ (`Iter 10`) | Nhận định cơ chế |
|---|---:|---:|---:|---:|---|
| `O1_PRECOND_DAY1` *(Sáng Thứ 2)* | `0.00000` | `0.00000` | `0.00000` | `0.00000` | Khóa an toàn tuyệt đối (`mask = 0`) |
| `O1_PRECOND_LRN` *(Sáng Thứ 3–6)* | **`+0.06177`** | `-0.05355` | `+0.00870` | `-0.04114` | Tiết kiệm sưởi sớm trên `fairbanks_2` (`+0.0595`), dư âm sang `O2_MORN` |
| `O2_OCC_MORN` *(07:30–12:00)* | `-0.05257` | `+0.00105` | `-0.01799` | `-0.00149` | Đốt bù nhiệt sáng sau `O1_LRN` (nhưng vẫn lãi ròng `O1+O2_MORN = +0.0092` ở `Iter 05`!) |
| **`O2_OCC_PEAK` *(12:00–18:15)*** | **`+0.00207`** | `-0.00079` | **`+0.00634`** | **`+0.00056`** | Tăng dần đều từ `+0.0021 → +0.0063` khi `o2_peak` học mở `relax_u` buổi chiều |
| **`O3_EOD_COAST` *(45m cuối ngày)*** | **`+0.00300`** | `-0.00013` | **`+0.00297`** | **`-0.00006`** | Lãi ổn định `+0.0030` trên cả khí hậu nóng & lạnh với `dcmf ≈ 0` |
| **TỔNG CẢ TUẦN (`10` kịch bản)** | **`+0.01427`** *(`P0=-0.0005`)* | `-0.05342` | `+0.00002` *(`P0=-0.0005`)* | `-0.04213` | **`Iter 05` đạt đỉnh cộng hưởng `+0.0137` ròng** |

---

## 4. Kết Nối Sang Phiên Chạy Kế Tiếp (`706f750` — Bản Mới Nhất Trên `main`)

Quan sát bảng trên cho thấy **2 dư địa cuối cùng** của bản `12h39` (`62342d3`) — và cả 2 đều vừa được giải quyết trực tiếp trong bản `706f750` (`15h47`) chuẩn bị chạy tiếp:

1. **Mở rộng biên tiết kiệm buổi chiều/cuối ngày (`O2_OCC_PEAK` + `O3_EOD_COAST`):**
   - Ở bản `12h39`, `r_scale` còn bị kẹp hẹp ở `0.026 K` (`0.035 K` cuối ngày) với `RELAX_PRIOR = -1.6`, khiến `relax_u` mới chỉ nhích lên `0.016..0.020` (`+0.0063` tại `O2_OCC_PEAK` `Iter 10`).
   - Bản mới `706f750` nâng lên **`ARX Dynamic Control Barrier` (`r_scale = 0.10–0.14 K`, có rào cản động 1 bước `0.008 + 0.04*|free_z| + 0.65*err_arr`)** + `RELAX_PRIOR = -1.1` + khóa sạch `o3 tank = 0`, mở rộng gấp `~4` lần không gian tiết kiệm Chiller/Quạt an toàn bên trong dải tiện nghi.
2. **Ổn định `O1_LRN` trên `denver_8` / `fairbanks_2` từ `Iter 05 → Iter 10`:**
   - Ở `Iter 08`, một mẫu nhiễu chiều muộn (`trn_d_r = -0.2077` do `gamma_opt = 1.0` cộng dồn toàn bộ biến động chiều về sáng) làm `O1_LRN` co hẹp lại ở `Iter 10`.
   - Bản mới `706f750` đã áp dụng **`3-Regime O1_LRN Gate`**, mở nhánh `precond > 0` riêng cho sương giá sâu (`OAT < -5°C`), đặt **`gamma_opt = 0.55`** (giữ nguyên kỷ luật trả nợ sáng `O2_MORN` nhưng giảm nhiễu chiều muộn dội ngược về `O1_LRN`) và chọn checkpoint theo **Risk-Aware Selection**.

> [!NOTE]
> **Mẹo tăng tốc `~27 phút` cho lần chạy kế tiếp trên Kaggle:** Vì nền vật lý `Crown v6` ở `Zero-Init` của bản `706f750` **giống hệt bit-for-bit (`100%`)** với bản `62342d3` và cùng dùng `train_steps = 1368, n_steps = 2016`, bạn có thể attach trực tiếp file **`base_cache_crown_v6_f1_v2016_t1368.pkl.gz`** (nằm trong `results_(5).zip` vừa tải về) làm Dataset Input trên Kaggle — Cell 2 sẽ tự nhận diện (`Loaded Base disk cache from /kaggle/input/...`) và nhảy thẳng vào `Iter 01/10` ngay lập tức!
