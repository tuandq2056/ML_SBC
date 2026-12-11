# Crown v7 · Thử nghiệm điều khiển HVAC thuần vật lý

**11/12/2026 · [Notebook và cách chạy](../../notebooks/crown_v7_physics/README.md) · [Nhật ký chung](../../EXPERIMENTS.md)**

Giữ **OccRelax6** làm ứng viên cho lần thử tiếp theo. Trên 30 kịch bản train, điểm giảm **0,02825%** so với Crown v6. Mức cải thiện tập trung ở tòa 7 và tòa 1. Chưa có điểm leaderboard cho OccRelax6 hay kết quả Combined. Đợt này không thay chính sách mặc định, không huấn luyện RL và không sử dụng bộ holdout.

## Câu hỏi và thiết kế

Có thể giảm năng lượng sưởi phòng đã trống mà vẫn giữ tiện nghi khi người dùng quay lại không? Hai thay đổi được tách riêng để đo tác động của thời điểm ngừng sưởi và thời điểm khởi động lại.

- **01 OccRelax6** giữ nguyên thuật toán suy ra người rời phòng của Crown v6. Khi bộ quan sát cho phép thả nhiệt ở một vùng, cận dưới đổi từ `max(standby_minimum, comfort_low - 3 K)` thành `max(standby_minimum, comfort_low - 6 K)`. Cận trên, điều kiện xác nhận và các vùng còn lại được giữ nguyên. Đây là ngưỡng cho phép, không phải lệnh làm lạnh thêm 3 K.
- **02 Weather + CtrlY** lấy ý tưởng phân chế độ thời tiết từ notebook công khai `alifeofavibecoder.ipynb` và giữ bộ dự báo CtrlY theo nhóm AHU của Crown. EMA nhiệt độ ngoài trời dùng α = 1/288 ở bước 5 phút, khởi tạo lạnh dưới −16 °C, chuyển sang lạnh dưới −18 °C và thoát trên −14 °C. Trong cửa sổ buổi sáng hợp lệ, nếu đang lạnh và nhiệt độ tức thời dưới −5 °C, cộng 10 phút vào `y_slack_hours`. Trần 3,5 giờ vẫn có hiệu lực nên thời điểm bật thực tế có thể không đổi.
- **03 Combined** dùng cả hai thay đổi. Khi có đủ dữ liệu, đo phần tương tác bằng `gain(03) - gain(01) - gain(02)`.

Mỗi phép so sánh chạy lại Crown v6 và ứng viên trên các tòa 1, 2, 4, 5, 7, 8, mỗi tòa có Atlanta, Denver, Fairbanks, Phoenix và Singapore. Mỗi lượt kéo dài 8.640 bước, tương đương 30 ngày. Bộ đánh giá dùng cùng seed theo tên kịch bản và từng bước cho Python, NumPy và bộ mô phỏng đối lưu. Chuẩn hóa occupancy ở 125. Điểm là trung bình đều của `abs(sum(reward) / 8640)` trên 30 kịch bản theo [quy tắc tính điểm](../../README.md#scoring). Gain bằng điểm v6 trừ điểm ứng viên. Hòa khi độ lệch không quá 1e-12.

## Kết quả 30 ngày

| Chính sách | Điểm ↓ | Gain | Thắng / Hòa / Thua | Dữ liệu |
| --- | ---: | ---: | ---: | --- |
| Crown v6 | 0.006662063594 | 0 | — | [Đối chứng](air_30d.csv) |
| **01 OccRelax6** | **0.006660181861** | **+0.000001881734** | **7 / 23 / 0** | [Điểm](report_occ6.json) · [Theo giai đoạn](phase_energy_occ6.csv) |
| 02 Weather + CtrlY | 0.006663289546 | −0.000001225952 | 0 / 27 / 3 | [Điểm](report_weather.json) · [Theo giai đoạn](phase_energy_weather.csv) |
| Exact Air | 0.006668920646 | −0.000006857051 | 13 / 1 / 16 | [Điểm](air_30d.csv) |
| Exact Air + Horizon | 0.006668632167 | −0.000006568572 | 14 / 1 / 15 | [Điểm](air_30d.csv) |

Điểm Crown v6 khớp chính xác ở từng kịch bản trong ba lượt 30 ngày. Có thể tái sử dụng đối chứng này để sàng lọc nếu giữ nguyên mã, bộ mô phỏng, cấu hình và seed. Các notebook lưu tại đây vẫn chạy ghép cặp như lúc thu số liệu.

### OccRelax6 cải thiện ở đâu?

| Kịch bản | Crown v6 | OccRelax6 | Gain × 10⁶ |
| --- | ---: | ---: | ---: |
| B7 / fairbanks_7 | 0.007120355 | 0.007095759 | +24.596 |
| B7 / atlanta_8 | 0.005758046 | 0.005743291 | +14.754 |
| B1 / fairbanks_1 | 0.042240900 | 0.042226811 | +14.089 |
| B4 / denver_2 | 0.004605268 | 0.004603993 | +1.275 |
| B8 / fairbanks_8 | 0.020524560 | 0.020523400 | +1.160 |
| B2 / denver_8 | 0.003555152 | 0.003554585 | +0.568 |
| B5 / denver_3 | 0.003314043 | 0.003314032 | +0.010 |

Tòa 7 đóng góp 69,7% tổng gain, tòa 1 đóng góp 25,0%. Hai kịch bản của tòa 7 tiết kiệm tổng cộng 110,56 kWh gas. Ở B1 / fairbanks_1, gas **tăng** 1,27 kWh nhưng thành phần tiện nghi tăng 0,234. Vì vậy, lý do thắng ở tòa 1 khác tòa 7. Mức phạt tiện nghi vẫn tăng nhẹ ở B8 / fairbanks_8 và B2 / denver_8 dù điểm tổng tốt hơn.

### Đánh đổi theo giai đoạn

Các giá trị sau là tổng của ứng viên trừ đối chứng trên cả 30 kịch bản. Reward và thành phần tiện nghi tăng là tốt. Chi phí, carbon và năng lượng giảm là tốt. Chỉ các cột ghi kWh là năng lượng vật lý.

| Chỉ số | OccRelax6 | Weather + CtrlY |
| --- | ---: | ---: |
| Δ reward standby | +0.401906 | −2.740747 |
| Δ reward pre_start | −0.346267 | +0.616580 |
| Δ reward occupied | +0.432106 | +1.806401 |
| **Δ reward tổng** | **+0.487745** | **−0.317767** |
| Δ comfort_regret (giá trị có dấu) | +0.223532 | +0.653675 |
| Δ energy_cost | −0.319212 | +0.895169 |
| Δ carbon | −1.448918 | +2.654687 |
| Δ gas (kWh) | −124.136 | +229.228 |
| Δ quạt (kWh) | +5.676 | −9.405 |

`occupied` theo `plan_mode`, `pre_start` theo `plan_soon` khi chưa occupied, còn lại là `standby`. Một phần sưởi sớm của CtrlY nằm trong standby. Số vùng được nới cộng dồn theo bước của bản 01 tăng từ 200.339 lên 201.587. Chỉ số này không xác nhận từng phòng thật sự trống.

**01** tiết kiệm gas khi occupied và standby, nhưng dùng thêm 92,83 kWh gas ở pre_start. Việc phòng nguội hơn dẫn tới tăng tải phục hồi là giả thuyết cần kiểm tra bằng nhiệt độ từng vùng trước giờ mở cửa. **02** chỉ thay đổi điểm ở ba kịch bản Fairbanks của tòa 1, 2 và 8, cả ba đều kém hơn. Loại cấu hình cộng cố định 10 phút. Chưa thể kết luận mọi cách dùng thông tin thời tiết đều kém.

## Những thử nghiệm trước đó

1. [Energy Flow](pilot_rewards.csv) thử tinh chỉnh áp suất thấp hơn khi làm lạnh cơ học. Sau 2.016 bước, tổng reward giữ nguyên ở B1 / phoenix_5 và tăng 0,017956 ở B8 / fairbanks_8. Đây chỉ là thử nghiệm hai kịch bản.
2. [Exact Air và Horizon sau 7 ngày](air_7d.csv) dùng khí hồi theo lưu lượng và giới hạn lưu lượng AHU. Horizon đưa thêm ứng viên qua kiểm tra tiện nghi vào MPC 5 bước. Điểm v6, Exact Air và Horizon lần lượt là 0.005956901533, 0.005954501181 và 0.005954561269. Nhóm ghi nhận LB 0.00960 cho bản chọn từ thử nghiệm 7 ngày. Điểm này không thuộc OccRelax6.
3. [Chạy 30 ngày](air_30d.csv) cho thứ hạng ngược lại. Bản 7 ngày có mã hai mức áp suất trong module v6, bản 30 ngày chuyển phần đó sang lớp mở rộng để giữ nguyên snapshot. Do cả thời lượng và cách đóng gói đều đổi, không thể gán toàn bộ chênh lệch cho thời lượng. Chỉ dùng đối chứng 30 ngày để so với 01 và 02.

## Bước tiếp theo

Đo 03 để tách tác động kết hợp. Sau đó so sánh 6 K với 9 K và 12 K, theo dõi riêng gas ở pre_start và tiện nghi đầu giờ. Nếu chi phí phục hồi tăng, thử giới hạn mức nới theo tốc độ mất nhiệt và tốc độ phục hồi ước lượng của từng nhóm AHU. Đây là đề xuất, chưa có số đo. Cần kiểm chứng trên các tòa chưa dùng để chọn tham số trước khi thay mặc định.
