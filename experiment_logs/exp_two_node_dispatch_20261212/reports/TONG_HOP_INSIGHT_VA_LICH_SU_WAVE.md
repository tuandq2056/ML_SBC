# Tổng hợp Insight `TwoNodeDispatchPolicy` & Xuyên suốt Các Wave Thực nghiệm

Tài liệu này gom lại 2 phần: (1) các phát hiện cốt lõi của bản **`TwoNodeDispatchPolicy` (`0.00931` LB)** qua phân tích Ablation 144 container, và (2) toàn bộ các bài học/insight đắt giá rút ra từ chuỗi thí nghiệm **Wave 0 -> Wave 10b -> NextGen -> Crown v4/v6 -> SMDP v4 -> World Model V3**.

---

## Phần 1: 4 Insight kỹ thuật cốt lõi của `TwoNodeDispatchPolicy` (`0.00931`)

1. **Áp suất tĩnh AHU là trạng thái chi phối lớn nhất (`-54.48` khi bỏ):**
   - Khi cố định áp suất quạt ở `2000 Pa` (`No_3DPressure`), điểm trung bình 30 ngày sụt tới **`-54.48151`** và thua cả **`18/18`** kịch bản (`fairbanks_1` tụt `-87.37`, ngay cả `phoenix_1` cũng tụt `-40.82`).
   - Lý do: áp suất quyết định đồng thời điện năng quạt và lưu lượng gió qua từng VAV damper. Quét đủ lưới 3 chiều `(9 áp suất × 14 SAT × 4 hồi lưu)` giúp bộ điều khiển luôn chọn được mức áp suất vừa đủ thay vì thổi thừa.

2. **Nút khối nhiệt thứ 2 (`mass`) giải bài toán "trí nhớ nhiệt" dù chỉ tối ưu 1 bước (`-9.65` khi bỏ):**
   - Bỏ nút kết cấu chậm (`mass_w_per_m2k = 0.0`) làm reward rơi **`-9.65071`** và `Mean_Cmf` vỡ từ **`-1.3308` xuống `-9.8797`**, thua **`18/18`** kịch bản.
   - Dù `TwoNodeDispatchPolicy` chỉ giải bài toán tối ưu 1 bước (5 phút), nút `mass` ($\tau \approx 3.33\text{ giờ}$) đóng vai trò bộ nhớ ngắn-trung hạn về lượng nhiệt tích trữ trong sàn/tường bê tông, giúp dự đoán sát tốc độ tụt/tăng nhiệt.

3. **Bẫy phân vị `q90` giữa trung bình toàn tòa và rủi ro đuôi phòng góc (`denver_1`):**
   - Trên `tier2_18`, dùng `q90` tốt hơn `max` (**`+0.15632`**, riêng `B2/fairbanks_2` cứu **`+1.7956`** vì không kéo cả tòa 85 phòng dậy quá sớm).
   - Tuy nhiên trên `ood_v4`, chính `q90` bỏ sót 10% phòng góc cách nhiệt kém ở `oodv4_df_s950/denver_1` (tụt xuống `-8.7°C` cuối tuần), gây lỗ **`-4.158`** so với `CleanV3_Comp2`. Phân vị toàn tòa không thay thế được một rào chắn riêng cho nhóm phòng góc cực đoan.

4. **Các heuristic nhỏ đã bão hòa (`+0.011` đến `+0.034`):**
   - Học nhóm `1..6` người (`+0.03384`), hạ nước `310 K` trời ấm (`+0.01257`), và phạt từng khúc `5 K` (`+0.01062`) đều dương ổn định nhưng biên độ nhỏ. Muốn vượt tiếp mốc `0.00931`, không nên tinh chỉnh các ngưỡng nhỏ nữa mà phải xử lý **rủi ro đuôi theo vùng (`corner_guard`)** và **nhìn trước đa bước theo giá TOU**.

---

## Phần 2: Insight lịch sử tổng hợp từ các Wave trước -> NextGen -> Crown -> SMDP -> World Model

> *Lưu ý phạm vi:* Các mục dưới đây là **bài học lịch sử (historical findings)** rút ra trên cấu hình và tập đánh giá của từng Wave tương ứng trong `EXPERIMENTS.md`, dùng để định hướng thiết kế, không phải phép đo trực tiếp trên `TwoNodeDispatchPolicy`.

### A. Nhóm Insight về Học máy & Offline RL (Wave 0 -> Wave 7b, Wave 10b, SMDP v4, `wm_lab/`)

1. **Không được dùng `symlog` nén reward & không dùng RL trần không rào chắn (`Legacy v1`):**
   - Nén reward bằng `symlog` làm phẳng hình phạt vi phạm comfort (từ gấp ~50-100x xuống chỉ còn ~5x), khiến agent chấp nhận hy sinh comfort để tiết kiệm vài phần trăm điện. Kết hợp với `TD3+BC` hỏi vào vùng hành động OOD làm `building_train_4` rớt `-81.3099`.

2. **Bỏ `LayerNorm` trong Actor & giữ `CAPS` + `Soft-Margin Shield 0.05` (`Wave 2b`):**
   - Kiểm chứng lý thuyết DAWN (2026): đặt `LayerNorm` trên mạng Actor trong Offline RL làm Fold 0 kẹt ở Identity (`+0.0001`), bỏ `LayerNorm` đẩy Full 4D lên **`+0.0077`**.
   - Tắt `CAPS` (làm mượt hành động) làm tụt điểm hơn `3x`.
   - Đường cong Pareto 4 điểm (`1e-6 -> 0.05 -> 0.15 -> inf`) chứng minh **Soft-Margin `0.05`** là đỉnh cân bằng giữa trung bình và rủi ro đuôi (giảm lỗ worst-case `8.7x` so với tắt Shield).

3. **Khử `99.58%` nhiễu thời tiết bằng Counterfactual Residual Reward `Δr` (`Wave 4`):**
   - Phần thưởng thô có độ lệch chuẩn lớn (`0.11070`) vì bị thời tiết chi phối. Lấy `Δr = r_n - r_anc` (trừ đi reward của Base dưới cùng thời tiết) kéo độ lệch chuẩn xuống `0.00720`, tăng `SNR` lên **`15.38x`** và làm Offline RL + Critic an toàn gấp **`5.8x`** so với Pure Behavior Cloning.

4. **Tránh lệch phân phối (`Co-adapt`) & không train lệch khí hậu (`Wave 5, 6b, 7a`):**
   - Dữ liệu replay phải thu trên chính quỹ đạo của policy hiện tại (`Co-adapt`, giúp `WaterOnly` đạt `17 thắng / 13 hòa / 0 thua`).
   - Thêm nhiều kịch bản lạnh ngoại lai (`CrossWeather48`) hoặc chỉnh `alpha_nn = 1.0` theo nhóm nhỏ (`pilot12`) đều gây lệch phân phối khi chạy closed-loop sang khí hậu ấm (`phoenix`, `singapore`).

5. **Nợ nhiệt liên pha (`Inter-Option Thermal Debt`, `SMDP Options v4`):**
   - Khi chia ngày thành 3 pha `O1 -> O2 -> O3` với chiết khấu `gamma_opt = 0.20` quá nhỏ, pha `O1` (sáng sớm) tự ý cắt ngắn sưởi để ăn tiền gas rẻ trước `07:30`, nhưng để lại sàn bê tông nguội khiến `O2` phải đốt bù ở khung giờ điện đắt hơn. Ngoài ra, `sigmoid(-3) = 0.0474 > 0` tạo bước nhảy lệch khỏi Base ngay khi mở gate.

6. **Chất lượng dữ liệu World Model (`wm_lab/` V2 -> V3):**
   - Bug lệch khóa `VAV_*` với `room_*` trong `zone_reward_infos` gây sai số cộng gộp `1.2470`, sau khi sửa giảm còn `1.19e-07`, và thêm `ep_last_state` đưa lỗi biên tập về `0.0°C`. Kết hợp phản thực tế `CRN` nâng `denver_3` lên `>2.2x` so với `DPC v2`.

### B. Nhóm Insight về Vật lý & Điều khiển (Snapshots -> NextGen -> Crown v4/v6)

1. **Giữ nước nóng `345 K` trong 72h cực kỳ lãng phí ở khí hậu ấm (`Snapshots`, `NextGen Base`):**
   - Bản gốc `WeekendWaterHoldPolicy` giữ lò hơi `345 K` suốt 72h sau lần sưởi cuối. Chỉ riêng việc chuyển sang **Free-Coasting `310 K`** (tắt đầu đốt khi hết tải sưởi, chỉ precharge trước ca sáng trời lạnh hoặc đóng băng sâu) đã giúp `NextGen Base` (`arm4/arm5`) kéo Public LB từ `0.00997` xuống **`0.00984`**.

2. **Không được gọt cận dưới nhiệt độ khi trời rét (`Cold-Floor Margin`, `Apex v2`):**
   - Giảm biên dưới `low - delta` ở `-25°C` (`Fairbanks`) làm mỏng đệm sưởi và gây âm điểm. Chỉ nới biên dưới khi `OAT >= 14°C`, còn trời lạnh chỉ nới biên trên `high + delta`.

3. **Bẫy xác suất đến trễ Poisson ở tòa nhà nhỏ (`Poisson Vacancy`, `Apex v2`):**
   - Với mô hình đến ngẫu nhiên $p_{\text{arrive}} = 1/36$ mỗi bước 5 phút, tòa nhỏ `B7` (`36` người) có xác suất ~`5%/ngày` chưa có ai đến lúc `06:15`. Nếu cắt ngày trống quá sớm sau `15 phút` trên tòa nhỏ sẽ tắt điều hòa nhầm (`-0.4920` trên `B7/phoenix_3`).

4. **Tách bước nhảy ngày/đêm & cảm nhận người rời phòng (`Crown v4` -> `Crown v6`):**
   - Tự học tốc độ nóng/nguội buổi sáng (`CtrlY`) và bỏ qua cập nhật lỗi ở đúng bước chuyển `mode` ngày/đêm giúp tránh nhiễu bộ lọc nhiệt; đồng thời suy đoán người rời phòng từ độ hụt `~70 W` thân nhiệt mở ra biên tiết kiệm ngay trong giờ làm việc mà không cần cảm biến từng phòng.
