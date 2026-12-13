# Báo cáo Thực nghiệm Layer 2 (`RiskSensitiveMPC2NodePolicy`) trên Modal

Báo cáo tổng hợp 3 vòng kiểm chứng lớp mở rộng thứ 2 bọc ngoài baseline `TwoNodeDispatchPolicy` (Public LB `0.00931`, không sửa file gốc) trên cả `tier2_18` (`18x30d`) và `ood_v4` (`12x30d`). Không nộp Kaggle và không push git.

## 1. Kiến trúc và tệp mã nguồn

- Baseline đóng băng: `experiment_logs/exp_two_node_dispatch_20261212/code/two_node_dispatch.py`
- Lớp mở rộng Layer 2: `experiment_logs/exp_dual_track_20261212/code/two_node_mpc_layer2.py`
- Kiểm tra cục bộ 120 phòng: `experiment_logs/exp_dual_track_20261212/code/test_layer2_smoke.py` (`SMOKE_OK`, `D` đạt `mean=1.822 ms`, `p95=2.737 ms` so với `A_Base` `mean=4.390 ms`, `p95=6.256 ms`).
- Các file kết quả CSV Modal:
  - `experiment_logs/exp_dual_track_20261212/results/tier2_18_layer2_r2_modal.csv` (`72` dòng)
  - `experiment_logs/exp_dual_track_20261212/results/ood_v4_layer2_r2_modal.csv` (`48` dòng)
  - `experiment_logs/exp_dual_track_20261212/results/tier2_18_layer2_r3_modal.csv` (`216` dòng)
  - `experiment_logs/exp_dual_track_20261212/results/ood_v4_layer2_r3_modal.csv` (`144` dòng)

## 2. Diễn tiến 3 vòng thực nghiệm

1. **Vòng 1 (hủy sớm để tiết kiệm chi phí):**
   - `deep_tail = 2.0 K` ép `engaged = True` suốt ban đêm và cuối tuần khiến AHU/nồi hơi chạy 24/7 trên mọi tòa lạnh (`fairbanks_2` tụt từ `-84.53` xuống `-149.67`, `atlanta_8` từ `-49.05` xuống `-100.00`).
   - Đã hủy ngay để sửa cơ chế chỉ can thiệp trong cửa sổ chuẩn bị ca sáng (`wait <= effective_lead`) và giờ làm việc.

2. **Vòng 2 (`120` container Modal, đủ `tier2_18` và `ood_v4`):**
   - `R2_TailV2_Only` (`tail_deficit_k = 3.0 K`) cứu **`oodv4_df_s950/denver_1`** tăng **`+3.029` điểm** (`R: -66.145 -> -63.116`, `Cmf: -21.536 -> -8.968`, giảm `58.4%` lỗi comfort). Tuy nhiên ngưỡng `3.0 K` quá thấp nên kích hoạt nhầm trên các tòa lạnh khác (`tier2_18 dR = -5.317`, `ood_v4 dR = -3.220`).
   - `R2_MPC6_Only` (giữ cố định hành động qua 6 bước): `tier2_18 dR = -0.024` (`7W/0T/11L`), `ood_v4 dR = -0.234` (`0W/0T/12L`, `5.83 ms/step`).

3. **Vòng 3 (`360` container Modal, sweep ngưỡng đóng băng thuần vật lý + Spatial Spread + `M6_k6_tight`):**

| Biến thể | `tier2_18 dR` (`Cmf`, `ms`) | `ood_v4 dR` (`Cmf`, `ms`) | `denver_1` (`dR`, `Cmf`) | `fairbanks_2 dR` | `worst %` (`30` ca) | `atlanta_4` / `singapore_2` |
|---|---:|---:|---:|---:|---:|---:|
| `A_Base` (`0.00931`) | `+0.0000` (`-1.331`, `2.56`) | `+0.0000` (`-2.186`, `4.04`) | `+0.000` (`-21.54`) | `+0.000` | `+0.00%` | `5.42` / `5.69 ms` |
| `T_sp12_d12` | `-0.0351` (`-1.331`, `2.72`) | `-0.0374` (`-2.172`, `3.84`) | `+0.019` (`-21.35`) | `-0.573` | `-0.68%` (`fairbanks_2`) | `3.47` / `4.94 ms` |
| `T_d22` | `-0.0712` (`-1.233`, `2.57`) | `-0.0287` (`-2.012`, `4.38`) | `+0.284` (`-19.61`) | `-0.356` | `-0.61%` (`minneapolis_1`) | `4.86` / `4.81 ms` |
| `M6_k6_tight` | `+0.0047` (`-1.328`, `3.53`) | `-0.1217` (`-2.270`, `5.48`) | `+0.000` (`-21.54`) | `+0.000` | `-1.53%` (`minneapolis_3`) | `6.11` / `6.14 ms` |
| `T_d19` | `-0.1049` (`-1.150`, `2.68`) | `-0.0779` (`-1.856`, `3.97`) | `+0.785` (`-18.00`) | `-0.978` | `-1.56%` (`minneapolis_1`) | `4.80` / `3.48 ms` |
| `T_sp10_d10` | `-0.1020` (`-1.323`, `2.24`) | `-0.1690` (`-2.125`, `4.15`) | `-0.144` (`-20.81`) | `-1.653` | `-1.96%` (`fairbanks_2`) | `4.96` / `4.98 ms` |
| `T_d16` | `-0.2451` (`-1.023`, `2.57`) | `-0.1843` (`-1.646`, `4.24`) | `+1.900` (`-15.62`) | `-1.982` | `-3.83%` (`minneapolis_1`) | `4.96` / `4.65 ms` |
| `TM_d16_k6` | `-0.2441` (`-1.025`, `3.28`) | `-0.2901` (`-1.727`, `5.55`) | `+1.900` (`-15.62`) | `-1.982` | `-4.01%` (`minneapolis_1`) | `6.56` / `6.48 ms` |
| `T_sp8_d12` | `-0.2068` (`-1.403`, `2.60`) | `-0.4210` (`-2.108`, `4.39`) | `-0.811` (`-20.74`) | `-2.717` | `-3.61%` (`minneapolis_1`) | `4.84` / `4.65 ms` |
| `TM_sp8_k6` | `-0.2058` (`-1.406`, `3.31`) | `-0.5386` (`-2.189`, `5.78`) | `-0.808` (`-20.74`) | `-2.717` | `-3.91%` (`minneapolis_1`) | `7.77` / `4.33 ms` |
| `T_d13` | `-0.6956` (`-0.907`, `2.59`) | `-0.4221` (`-1.379`, `4.24`) | `+3.033` (`-12.89`) | `-3.913` | `-6.78%` (`minneapolis_1`) | `5.27` / `4.96 ms` |
| `T_d10` | `-1.8527` (`-0.798`, `2.67`) | `-1.1028` (`-1.123`, `4.15`) | `+3.018` (`-10.42`) | `-7.334` | `-10.99%` (`minneapolis_1`) | `5.58` / `4.55 ms` |

## 3. Phân tích & Kết luận Go/No-Go

**Kết luận: `NO-GO` đối với việc thay thế `TwoNodeDispatchPolicy` (`0.00931`) bằng `Tail Guard` hoặc `MPC6`.**

1. **Trade-off Pareto không có điểm cắt chung bằng ngưỡng vật lý đơn thuần:**
   - Khi hạ `tail_deficit_k` xuống `10..16 K`, lỗi comfort trên `oodv4_df_s950/denver_1` giảm rất mạnh (`-21.54 -> -10.42`, `+3.02` đến `+3.03` điểm), vượt xa yêu cầu giảm `25%`.
   - Tuy nhiên, cùng ngưỡng đó lại kích hoạt sưởi sớm trên các tòa lạnh bình thường (`fairbanks_2`, `minneapolis_1`, `fairbanks_8`), làm chạy toàn bộ AHU/nồi hơi trung tâm và `MIN_DAMPER=0.05` toàn tòa. Tổng chi phí gas đốt thừa lớn hơn lợi ích tại `denver_1`, khiến **cả `tier2_18` lẫn `ood_v4` đều âm** trên mọi mức ngưỡng `10..22 K` và mọi mức `Spatial Spread` (`8..12 K`).
2. **`MPC6` giữ cố định hành động qua 6 bước không tổng quát sang OOD:**
   - `M6_k6_tight` thắng nhẹ `+0.0047` trên `tier2_18` (`fb2 = +0.000`, `worst = -1.53%`), nhưng thua `-0.1217` trên `ood_v4` và đẩy latency lên `5.48 ms/step` (vượt `5.0 ms/step`).
3. **Phát hiện phụ tích cực về tốc độ (`fast_grid`):**
   - Lưới coarse-to-fine cho tòa `>= 95` phòng (`fast_grid_min_zones=95`) kéo thành công cả `atlanta_4` (`5.42 -> 3.47..4.96 ms`) và `singapore_2` (`5.69 -> 3.48..4.98 ms`) xuống **dưới `5.0 ms/step`**. Nếu cần đóng gói bản chạy nhanh hơn cho tòa lớn trên Kaggle mà không đổi logic điều khiển, có thể cân nhắc tách riêng `fast_grid` kiểm chứng parity sau.

Khuyến nghị hiện tại: **giữ nguyên baseline `TwoNodeDispatchPolicy` (`0.00931`) làm submission an toàn**.
