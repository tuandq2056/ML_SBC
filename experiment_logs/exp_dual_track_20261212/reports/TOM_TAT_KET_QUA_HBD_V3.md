# Tóm tắt kết quả Track A và Track B (so với Crown v6 mốc 0.00959)

Tài liệu này tổng hợp bằng chứng thực nghiệm đã chạy xong trên hai bộ đánh giá 30 ngày (`18x30d` trên tập train và `12x30d` trên tập OOD độc lập `ood_v4`), phục vụ quyết định chốt bài nộp trước 14:00 và viết báo cáo lúc 22:00 ngày 12/12/2026.

## 1. Kết luận trực tiếp: Đã đủ cơ sở chứng minh Track B vượt trội hoàn toàn

- **Ứng viên chọn chốt:** **`CleanHBDV2FinalPolicy`** (cấu hình `HBDV3_Robust_Fine`, đóng gói độc lập trong [clean_hbd_final.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/code/clean_hbd_final.py)), **không kế thừa `Crown`**, thuần NumPy (`0` PyTorch, `0` `sklearn`).
- **So sánh trực tiếp với `CrownV6` (0.00959 LB) và `CleanV3_Comp2` (0.00959 LB):**

| Mô hình | `18x30d` vs CrownV6 | Tỉ lệ thắng `18x30d` | Tổng 4 tuần `18x30d` | `ood_v4` (`12x30d`) vs CrownV6 | Tỉ lệ thắng `ood_v4` | Tốc độ trung bình |
|---|---:|---:|---|---:|---:|---|
| `CleanV3_Comp2` | `+0.20419` | `13/18` | Dương 4 tuần | `+0.29110` | `11/12` | `~5.0–7.8 ms/bước` |
| Track A (`CleanV4_S2_0600`) | `+0.35463` | `17/18` | Dương 4 tuần | `+0.31072` (`+0.0196` vs V3) | `7/12` vs V3 | `7.503 ms/bước` (vượt 5 ms) |
| **Track B (`HBDV3_Robust_Fine`)** | **`+1.20860`** | **`18/18` (100%)** | **`W1=+0.436, W2=+0.377, W3=+0.170, W4=+0.225`** | **`+0.76694`** (`+0.476` vs V3) | **`11/12`** | **`2.678 ms` (train) / `4.332 ms` (OOD)** |

## 2. Tại sao Track A bị chững và phải loại bỏ khỏi phương án nộp

Thử nghiệm đối chứng `ood_diag4` (`12/12` container trong `ood_diag4_track_a_modal.csv`) đã chứng minh rõ 3 giới hạn của Track A kế thừa `CrownV6`:
1. Khi bật bộ phân loại người rời phòng bằng mạng neural GPU (`enable_gpu_occ=True`), mô hình sụp điểm nặng trên tòa chưa từng thấy có dải tham số mặc định (`oodv4_df_s951/denver_4` mất `-10.86` đến `-15.25` điểm comfort; `singapore_2` cũng giảm từ `+0.403` xuống `+0.083`).
2. Ngay cả khi tắt `gpu_occ`, bản `CleanV4_S2_0600` trên tập `ood_v4` chỉ nhỉnh hơn `CleanV3_Comp2` đúng `+0.01961` điểm mỗi 30 ngày (`denver_4` thua `-0.3182`, `minneapolis_5` thua `-0.2602`).
3. Do gọi lại bộ tối ưu hóa kế thừa từ `CrownV6`, tốc độ trung bình của Track A trên các tòa OOD `74–139` phòng là `7.503 ms/bước` (có tòa lên `10.8 ms/bước`), vượt quá ngưỡng an toàn `5.0 ms/bước`.

## 3. Vì sao Track B bứt phá (và điểm cần lưu ý trung thực)

Track B (`CleanHBDV2FinalPolicy`) được viết mới hoàn toàn theo cân bằng nhiệt 2 nút (không khí và khối nhiệt sàn) với 4 cải tiến chính đã kiểm chứng từng bước:
1. Giải tích đóng lưới `(áp suất, nhiệt độ cấp SAT 14 mức, tỉ lệ hồi lưu)` theo chi phí điện, gas và carbon theo từng giờ thực tế của môi trường, đồng thời nhận diện hệ thống `ASHP` qua phản hồi nước cấp.
2. Sửa lỗi phình thời gian bật sưởi sớm (`lead_scale`) khi dùng giá trị lớn nhất toàn tòa: chuyển sang phân vị 90% (`q90`), khóa biên `[0.70, 2.00]` và hoãn cập nhật `lead_scale` qua sáng ngày nghỉ lễ (`_pending_late`). Nhờ vậy `fairbanks_2` (85 phòng) lật ngược từ `-1.104` lên **`+2.455`**, `fairbanks_1` tăng lên **`+5.845`**, và loại bỏ tụt giảm tuần 3, tuần 4.
3. Sửa thứ tự nhánh nung nóng nồi hơi trước khi vào ca sáng (`cold_pre` kiểm tra trước nhánh `heat_clock < 24`) và hạ nước chờ xuống `310.0 K` khi trời ấm (`warm_idle_water`).
4. Kết quả `ood_v4` (`12x30d`) cho thấy `HBDV3_Robust_Fine` thắng `11/12` kịch bản trước cả `CrownV6` lẫn `CleanV3_Comp2` (`minneapolis_1 +3.147`, `fairbanks_3 +2.092`, `minneapolis_8 +0.908`, `denver_4 +0.524`, `singapore_2 +0.511`, `atlanta_4 ASHP +0.236`). Điểm trừ duy nhất trên OOD là `oodv4_df_s950/denver_1` (`-3.543` vs V6, `-4.158` vs V3) do phân vị `q90` bỏ qua 10% phòng góc bị tụt sâu `-8.7°C` cuối tuần khi `lead_scale` giảm về `0.70`; do chỉnh ngưỡng `q90` có rủi ro kéo tụt lại `fairbanks_2` và không kịp chạy lại đủ `18x30d + ood_v4` trước 14:00, bản chốt giữ nguyên `HBDV3_Robust_Fine` đã kiểm chứng đầy đủ.
