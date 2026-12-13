# Tóm tắt kỹ thuật TwoNodeDispatchPolicy

Tài liệu này tóm tắt kiến trúc, các thành phần học trực tuyến, kết quả kiểm chứng 30 ngày và các giới hạn hiện tại của bộ điều khiển `TwoNodeDispatchPolicy` trong [two_node_dispatch.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/code/two_node_dispatch.py), đóng gói sạch thành 3 cell tại [submit_two_node_dispatch.ipynb](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/notebooks/submit_two_node_dispatch.ipynb).

## 1. Cấu trúc mã nguồn

Toàn bộ bài nộp chỉ có hai lớp độc lập (gồm `23` tham số trong `DEFAULTS`), chạy bằng Python chuẩn, NumPy và `scipy.ndimage` (có phương án dự phòng nếu thiếu SciPy), không nạp PyTorch hay scikit-learn.

- `TwoNodeDispatchPolicy` trong [two_node_dispatch.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/code/two_node_dispatch.py) chứa 21 phương thức chia theo năm nhiệm vụ: đọc metadata và diện tích phòng từ `zone_map`, giải mã cảm biến và mã hóa hành động, cập nhật mô hình nhiệt hai nút trực tuyến (`_step_model`, `_observe`), nhận diện phòng trống theo dấu hiệu nhiệt (`_sense`), và lập lịch kết hợp tối ưu lưới 3 chiều kèm vòng nước nóng (`_targets`, `_eval_dispatch`, `get_action`).
- `SubmissionPolicy(TwoNodeDispatchPolicy)` ở Cell 2 của [submit_two_node_dispatch.ipynb](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_dual_track_20261212/notebooks/submit_two_node_dispatch.ipynb) nối vào `SmartBuildingsInferenceServer` và trả về hành động an toàn (`_deterministic_fallback`) khi phát sinh lỗi hoặc giá trị `NaN`.

## 2. Cơ chế vật lý và học trực tuyến

Bộ điều khiển kết hợp bốn phần học trực tuyến ngay trên từng tòa nhà mới cùng một bộ tối ưu hóa giải tích đóng ở mỗi bước 5 phút:

1. Học tham số nhiệt từng phòng bằng bước cập nhật gradient chuẩn hóa trong `_observe()`: mô hình gồm nút không khí và nút khối nhiệt sàn `mass` (`mass_rate = 0.025`, `coupling = 11.5 * area`). Từ sai số dự báo 1 bước trễ (`applied[-2]`), bộ lọc cập nhật liên tục tải nền `load`, bước nhảy chế độ ngày/đêm `mode_step`, nhiễu cảm biến `noise` và độ lợi truyền nhiệt `gain`.
2. Nhận diện phòng đã trống người trong `_sense()`: dùng thay đổi tổng số người `num_occupants` và phần dư nhiệt đã trừ trung vị từng AHU để lọc mẫu sạch bằng thống kê `MAD`, tích lũy tối đa 400 mẫu và phát hiện đồng thời từ 1 đến 6 người rời đi. Phòng đã trống được mở rộng biên nhiệt tiết kiệm thêm `7.0 K` phía lạnh và `10.5 K` phía nóng.
3. Thích nghi giờ bật sưởi sớm trong `_targets()`: đo độ hụt nhiệt đầu ca 06:00 theo phân vị 90% (`q90`) để điều chỉnh `lead_scale` trong đoạn `[0.70, 2.00]` với thời gian dẫn tối đa `6.5` giờ. Nếu đầu ca chưa có người (`count == 0`, ví dụ ngày nghỉ lễ), cập nhật được hoãn qua `_pending_late`.
4. Phân loại nguồn nhiệt và tối ưu lưới 3 chiều trong `_eval_dispatch()` và `get_action()`: đánh giá đồng thời 9 mức áp suất tĩnh (`200..2000 Pa`), 14 mức nhiệt độ cấp SAT (`285..305 K`) và 4 mức hồi lưu (`0.70, 0.50, 0.25, 0.0`) theo tỉ số chi phí điện TOU và carbon từng giờ (`_exact_elec_to_gas_ratio`), tính cả công suất bơm nước nóng. Hệ thống tự phân biệt nồi hơi bình chứa và bơm nhiệt `ASHP` qua số phiếu phản hồi độ trễ nhiệt độ nước (`_tank_votes` so với `_ashp_votes`), nung trước nước cấp lên `349.5 K` trong sáng cực lạnh và hạ nước chờ xuống `310.0 K` khi trời ấm.

## 3. Kết quả kiểm chứng 30 ngày

Hành động đầu ra của `TwoNodeDispatchPolicy` khớp tuyệt đối `0.0` so với bản đã chạy kiểm chứng trên hai tập 30 ngày:

- Tập 18 kịch bản train (`18x30d`): vượt `CrownV6` trung bình `+1.20860` điểm mỗi 30 ngày, thắng `18/18` kịch bản (bỏ kịch bản cao nhất còn `+0.93589`), dương cả 4 tuần (`W1 = +0.436`, `W2 = +0.377`, `W3 = +0.170`, `W4 = +0.225`), vượt `CleanV3_Comp2` (`0.00959` LB) trung bình `+1.00441` (`17/18` thắng), tốc độ trung bình `2.678 ms/bước`.
- Tập 12 kịch bản OOD độc lập (`ood_v4`, 74 đến 139 phòng, có 4 tòa `DEFAULT_RANGES` và 2 cấu hình `ASHP`): vượt `CrownV6` trung bình `+0.76694` (`11/12` thắng, dương cả 4 tuần), vượt `CleanV3_Comp2` trung bình `+0.47583` (`11/12` thắng; tính riêng 11 kịch bản trừ `denver_1` đạt `+0.89711`), tốc độ trung bình `4.332 ms/bước`.

## 4. Hạn chế thực tế đã ghi nhận

- Kịch bản `oodv4_df_s950/denver_1` thua `-3.543` so với `CrownV6` và `-4.158` so với `CleanV3_Comp2` do tắt hẳn HVAC ngoài giờ (`engaged = False`) làm 10% phòng góc tụt sâu cuối tuần và phân vị `q90` bỏ qua nhóm phòng này. Thử nghiệm mở rộng đuôi `cliff_tail` trên 90 container Modal cải thiện rất ít trên `denver_1` (`+0.264`) nhưng làm tụt `fairbanks_3` (`-0.727`) và `fairbanks_2` (`-0.459`), nên giữ nguyên logic đã kiểm chứng.
- Hai tòa OOD kích thước lớn có thời gian chạy nhỉnh trên `5.0 ms/bước` trên 1 CPU Modal (`atlanta_4` là `5.643 ms`, `singapore_2` là `5.315 ms`), trong khi trung bình toàn tập OOD vẫn ở mức `4.332 ms/bước`.
