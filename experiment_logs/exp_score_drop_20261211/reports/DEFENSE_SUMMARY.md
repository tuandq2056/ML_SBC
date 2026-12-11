# Tóm tắt bảo vệ đồ án (`INT3405E 2`, bản `CleanV3_Comp2`)

## Câu 1: Đóng góp ML và World Model của nhóm nằm ở đâu, tại sao không dùng PyTorch lúc inference?

Hệ thống là mô hình vật lý hộp xám học online thuần NumPy (tốc độ dưới `3.9 ms/step`), gồm 2 phần:
1. Mô hình nhiệt `2R2C` ARX + RLS (`Thermal World Model`): học online tham số nhiệt riêng cho từng phòng trên tòa nhà lạ để dự đoán trước nhiệt độ $T_{t+1..t+k}$ ứng với từng phương án điều khiển AHU. Phiên bản căn đúng pha (`Lag-Aligned 2R2C`) giảm 3-step MAE trên 12/12 kịch bản (tới `-41.2%` trên `B8/fb8`).
2. Bộ lọc ước lượng phòng có người (`H1`): suy luận phòng nào đang có người hay đã trống dựa trên tổng số người toàn tòa và phần dư nhiệt `+70 W/người` sau khi căn đúng độ trễ 1 bước (`corr = 1.0`, `SNR = +30.01`, vượt F1 baseline trên 3/3 Fold).

Nhóm chủ động không dùng mạng neural hay PPO nặng lúc inference vì bản PPO `1,369` tham số trên 4 tòa train bị overfit $p \gg n$ (kẹt ở `0.00959-0.00960` LB). Bản hộp xám học online chỉ thêm 6 siêu tham số toàn cục nên tổng quát hóa sang được 6 tòa lạ có quy mô `53-125` phòng.

## Câu 2: Ba cải tiến chính của `CleanV3_Comp2` so với `CrownV6_Base_0RL` là gì?

1. Mở khóa nhận diện chiếm dụng nhiều người (`H1`, `h1_occ_min_samples=4`, `h1_multi_sep=2.2`): hạ số mẫu hiệu chuẩn tối thiểu từ 8 xuống 4 và cho phép ghi nhận bước nhiều người rời phòng (`moved >= 2`) khi đỉnh nhiệt tách rõ khỏi nhiễu nền, giải quyết lỗi `0%` recall trên tòa đông `B2/fb2` (`85` phòng).
2. Sửa nhiệt độ gió hồi lưu AHU theo lưu lượng gió (`H3`, chỉ bật khi `heat > 0`): thay phép tính bình quân theo diện tích (`zone_area`) bằng bình quân theo lưu lượng gió (`flow`) cho khớp phương trình trộn gió của simulator ở các bước có sưởi.
3. Sưởi sớm thích ứng theo nhiệt độ ngoài trời và sửa ngày thường (`H4`, `h4_lead_warm_h=0.15`, `h4_lead_cold_h=0.35`, `h4_coldstart_min_h=1.05`): thay `arrival_lead_hours = 0.5` cố định bằng nội suy tuyến tính theo `OAT` để cắt sưởi sớm thừa trước `06:00`, đồng thời sửa `is_weekday` cho ngày lễ trống người.

## Câu 3: Vì sao loại `H2_TankWater` và `H3b_MultiPressure`?

Cả hai đều bị loại sau vòng kiểm tra tách riêng từng yếu tố trên 8 kịch bản Canary và vòng chẩn đoán 4 kịch bản nóng:
- `H2_TankWater`: khi bỏ kịch bản thắng lớn nhất đi thì lợi trung bình bị âm (`-0.01769`), làm thua `B2/fb2` và `B8/fb8` (`-0.1007`).
- `H3b_MultiPressure`: làm thua `B7/phoenix_3` (`-0.0161`) và `B8/fb8` ở Pass 2 mà không tăng thêm điểm trên `B1/fb1`.

## Câu 4: Làm sao chứng minh không bị overfit vào tập train hay ăn may 1 kịch bản?

Bản chọn được kiểm tra tuần tự trên tổng cộng 60 kịch bản độc lập:
- 30 kịch bản 7 ngày (`Comp1`): thắng 24/30, cả 3/3 Fold và 6/6 tòa nhà đều dương.
- 18 kịch bản 30 ngày (`Comp2`, seeding `gateway`): lợi trung bình `+0.20419`, bỏ kịch bản thắng to nhất ra vẫn còn `+0.12827`, thắng 13/18, cả 3/3 Fold trên `+0.10`, cả 4/4 tuần đều dương (`+0.047 / +0.079 / +0.032 / +0.047`).
- 12 kịch bản OOD 30 ngày chạy 1 lần duy nhất (`6` tòa lạ `53-125` phòng + `2` kịch bản `ASHP`): lợi trung bình `+0.32619`, bỏ kịch bản to nhất còn `+0.22006`, thắng 9/12, 4/4 kịch bản tòa siêu lớn `DEFAULT_RANGES` đều dương (`+0.0830`), 2 bản `ASHP` ổn định (`-0.0004` đến `+0.1097`), cả 4/4 tuần đều dương.

## Câu 5: Giới hạn hiện tại của phương pháp là gì?

Cải thiện tập trung rõ ở khí hậu lạnh có sưởi (`+0.491` trên 18 kịch bản Lạnh, `+0.651` trên OOD Lạnh). Trên khí hậu nóng thuần làm mát, kết quả gần mức trung tính (`+0.00095` trên OOD Nóng, và `B1/phoenix_5` âm `-0.0965`).
