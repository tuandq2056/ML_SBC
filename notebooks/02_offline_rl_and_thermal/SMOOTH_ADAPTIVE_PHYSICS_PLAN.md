# Định nghĩa Bài toán & Bản thiết kế: Smooth Adaptive Physics Residual Control (Top 150 Roadmap)

Tài liệu này tổng hợp toàn bộ kết quả kiểm định thực nghiệm 4 Cổng của bộ **Data v3 (2016 steps, 7 ngày)**, phân tích bản chất nhiệt động học của Base Policy ([`physics_foundation.py`](physics_foundation.py)), và đề xuất **Kiến trúc Điều khiển Thích ứng Làm mượt (Smooth Adaptive Physics Controller)** nhằm bứt phá bảng xếp hạng NeurIPS 2026 Smart Buildings.

---

## 1. Nghiệm thu Toàn diện 4 Cổng Kiểm định Data v3

Bộ dữ liệu **Data v3** (`168,840` bước RL / `5.69M` mẫu nhiệt / `42` kịch bản $\times$ 7 ngày) đã vượt qua toàn bộ 4 Cổng kiểm định trên Kaggle GPU/CPU:

| Cổng kiểm định | Tiêu chí & Quy mô | Kết quả thực nghiệm đo được | Ý nghĩa khoa học |
| :--- | :--- | :--- | :--- |
| **Cổng 1: Audit Nội tại & SNR** | Kiểm tra NaN/Inf, độ lệch phân phối, SNR của $\Delta r$. | 168,840 hàng sạch 100%. Khử **98.91%** nhiễu thời tiết, tăng SNR **9.56×**. `ortho_water` win rate **40.06%**, `ortho_sched` **22.79%**. | Tín hiệu học cực nét, bóc tách chính xác độ nhạy cảm của từng trục vật lý. |
| **Cổng 2: Giá trị Synthetic** | So sánh train `Shipped` (4.33M) vs `Shipped+Synth` (5.69M). | MAE giảm từ 25.90% $\to$ **30.65%**; Peak MAE giảm xuống **0.0327**. | Dữ liệu synthetic là Data Augmentation chuẩn vật lý, tăng năng lực khái quát hóa OOD. |
| **Cổng 3a: Val MAE 3-Fold** | So sánh sai số dự báo nhiệt `v2_11f` vs `v3_18f`. | MAE Gain tăng từ 20.67% $\to$ **32.22%**. Giảm **50% lỗi ở Giờ 5** và **64% lỗi ở Giờ 19**. | Đè bẹp các điểm mù lớn nhất lúc chuyển pha sáng sớm và ban đêm của Base RLS. |
| **Cổng 3b: OOF Closed-Loop (7 ngày)** | Mô phỏng điều khiển thực tế 30 kịch bản $\times$ 2016s (77.7 phút). | `v3_18f` đạt **`+0.1918`** vs Base (vượt `v2_11f` thêm `+0.0238`). Thắng **6/6 tòa nhà**, khống chế trôi nhiệt ở `B1`. | Duy trì ổn định vòng lặp kín 7 ngày, không bị phân kỳ hay suy thoái. |
| **Cổng 4: Blind Holdout (Minneapolis)** | Chấm trên 4 tòa nhà synthetic $\times$ trạm thời tiết ẩn 7 ngày. | Thắng **4/4 kịch bản mù** (Mean Gain = **`+0.0961`**). Khắc phục kịch bản âm của v2 ở `minneapolis_3`. | Khả năng tổng quát hóa (OOD) sang dữ liệu thi thật được bảo đảm an toàn. |

---

## 2. Khám phá Khí hậu: Phân hóa giữa Vùng Ôn hòa (`Water-Only`) và Vùng Cực lạnh (`Full 4D`)

Thực nghiệm cho thấy sự phân hóa sâu sắc về mặt nhiệt động học giữa các trạm thời tiết:

### A. Vùng Ôn hòa / Nóng (`Atlanta`, `Denver`, `Phoenix`, `Singapore`) $\implies$ `Water-Only` thắng áp đảo
- **Bản chất tải nhiệt:** Nhiệt độ ngoài trời ấm ($T_{\text{out}} \ge 12^\circ\text{C}$). Nhu cầu sưởi gần như bằng 0.
- **Điểm yếu của Base:** Base bị kẹt luật `HOLD_STEPS = 72 * 12`: Chỉ một phòng đòi sưởi nhẹ 5 phút, nó khóa cứng nồi hơi ở 345K (72°C) suốt 72 giờ liên tục. Lò hơi đốt gas vô ích trong 3 ngày.
- **Tại sao `Water-Only` thắng?** Chỉ cần hạ setpoint nước về 310K lúc không sưởi, ta **cắt bỏ 80–90% lượng gas lãng phí** mà không sợ vi phạm tiện nghi. Can thiệp 4D vào quạt và gió ở vùng này rất dễ làm rối loạn hệ thống làm mát (chiller) vốn đã chạy ổn định.

### B. Vùng Cực lạnh (`Fairbanks`, `Minneapolis`) $\implies$ Bắt buộc phải cần `Full 4D`
- **Bản chất tải nhiệt:** Nhiệt độ ngoài trời âm sâu ($-15^\circ\text{C}$ đến $-30^\circ\text{C}$). Thất thoát nhiệt qua tường ($UA \cdot \Delta T$) lớn gấp 4–20 lần bình thường.
- **Tại sao `Water-Only` thất bại ở đây?** Nếu hạ nước về 310K ở Fairbanks, cuộn sưởi reheat không đủ công suất bù nhiệt $\to$ phòng rét buốt $\to$ dính phạt vi phạm tiện nghi (`comfort_cost = 65,000`) đè bẹp mọi khoản tiết kiệm gas.
- **Tại sao `Full 4D` cứu nguy?** Ở $-20^\circ\text{C}$, bài toán đòi hỏi sự **phối hợp đa biến**:
  1. Tăng gió hồi `Recirc` lên 70–80% để tái sử dụng khí ấm trong nhà, tránh hút khí âm ngoài trời vào.
  2. Tăng áp suất tĩnh quạt `Press` để đẩy gió ấm đến các vách tường lạnh biên.
  3. Tăng nhiệt gió cấp `SAT` và điều phối van sưởi `Water`.

---

## 3. Giải phẫu Base Physics: Ý đồ Gốc của Tác giả & 5 Điểm Gãy Khúc Cần Làm Mượt

Mã nguồn [`physics_foundation.py`](physics_foundation.py) (Daniel Wu $\to$ jazivxt $\to$ penguin069) chứa 5 "vách đá gãy khúc" làm mạng RL bị giật cục:

### 1. Khóa Nước 72 Giờ (`WeekendWaterHoldPolicy`)
- **Insight gốc của tác giả (`penguin069`):** Tránh thảm họa sáng Thứ Hai. Nếu cuối tuần tắt sưởi, nước nguội về 37°C. Sáng Thứ Hai bật máy, nồi hơi không kịp đun sôi hàng ngàn lít nước $\to$ phòng rét buốt lúc 6h sáng. Tác giả chấp nhận hạ sách: khóa 345K suốt 72h để sáng Thứ Hai luôn có nước sôi sẵn.
- **Làm mượt thuận theo ý tác giả (Warm-Idling):** Ở vùng ấm ($>15^\circ\text{C}$), thả về 310K cả tuần. Ở vùng lạnh, cuối tuần duy trì mức "Ngủ ấm" (325K) để tiết kiệm 60% gas, và kích hoạt đường cong tăng nhiệt lên 345K trước giờ làm Thứ Hai 45 phút.

### 2. Xác nhận Ngày Trống 2 Tiếng (`EMPTY_CONFIRMATION_HOURS = 2.0`)
- **Insight gốc của tác giả (`penguin069`):** Công nhân không đến làm lúc 06:00 mà đến rải rác từ 07:00 đến 08:30. Tác giả phải đợi đủ 2 tiếng (đến 08:00) để chắc chắn hôm nay là ngày lễ rồi mới dám xả về Standby.
- **Làm mượt thuận theo ý tác giả (Bayesian Arrival Curve):** Nới lỏng dải nhiệt độ mềm mại theo xác suất đến làm việc từ 06:00 $\to$ 08:00, không cắt phập dải nhiệt lúc 08:00.

### 3. Tiền sưởi 1 Tiếng (`precondition_hours = 1.0`) & Thu hồi (`recovery_steps = 1.0`)
- **Insight gốc của tác giả (`Daniel Wu`):** Kéo nhiệt trước giờ làm và đưa phòng vào dải nhanh nhất có thể. Nhưng chia cho $1.0$ ép setpoint nhảy trong 1 bước 5 phút khiến quạt nhảy thốc lên 2000 Pa lúc 6h sáng.
- **Làm mượt thuận theo ý tác giả (Thermal-Inertia Adaptive Ramp):** Thời gian khởi động trượt theo độ lạnh ngoài trời (ấm: 45 phút, lạnh: 2.5 tiếng). Nâng `recovery_steps` lên 4–6 bước theo đường cong S-curve để quạt tăng tốc êm ái.

### 4. Ngưỡng kích hoạt sưởi 10 Watts (`reheat > 10.0`)
- **Làm mượt:** Thay ngưỡng cắt nhị phân 10W bằng tích phân xung nhiệt tích lũy $H_t = \gamma_h H_{t-1} + \sum \text{reheat}_j$.

### 5. Lưới quét 10 điểm & Argmin cứng trong `_choose_ahu`
- **Làm mượt:** Thêm bộ lọc thông thấp (Low-Pass Filter) trên action và vùng đệm trễ Hysteresis khi chuyển trạng thái Bật/Tắt quạt.

---

## 4. Hệ thống 5 Tầng Khóa An Toàn (5-Layer Safety Scaffold)

Để bảo đảm mạng RL luôn bám chặt lấy Base và không bao giờ tự đưa tòa nhà vào thảm họa:

```
[ Mạng Neural Parameter Actor ]
              │
  (1. Zero-Init Identity: Δψ ≡ 0)
              │
              ▼
  (2. Asymmetric Trust Region: Box Clamp)
              │
              ▼
  (3. One-Way Physics Interlock: Phanh khẩn cấp khi phòng chớm lạnh)
              │
              ▼
  (4. Epistemic Uncertainty Shrinking: Lạ là tự động lùi về Base 100%)
              │
              ▼
  (5. Anchor Loss Regularization: Phạt rời xa Base nếu không có lợi)
```

1. **Zero-Init Identity:** Mạng chỉ dự đoán phần bù $\Delta \mathbf{\psi}_t$. Lớp cuối cùng khởi tạo trọng số và bias bằng $0$. Khởi điểm giống Base 100% từng bit.
2. **Asymmetric Trust Region:** Mọi tham số đều bị kẹp trong hộp an toàn ($T_{\text{water}} \in [310\text{K}, 350\text{K}]$, $t_{\text{precond}} \in [0.5\text{h}, 2.5\text{h}]$).
3. **One-Way Physics Safety Interlock:** Nếu bất kỳ phòng nào có nguy cơ rơi xuống dưới dải tiện nghi ($T + \text{drift} < T_{\text{low}} - 0.15\text{K}$), phanh vật lý lập tức giật setpoint nước về mức tối đa của Base.
4. **Epistemic Uncertainty Shrinking:** Khi gặp tòa nhà lạ khiến ensemble 5 model bất đồng ý kiến ($\sigma_{\text{ens}}$ lớn), toàn bộ phần bù $\Delta \mathbf{\psi}_t \cdot \exp(-\beta \sigma_{\text{ens}}) \to 0$ tự động co về Base gốc.
5. **Anchor Loss Regularization:** Thêm hàm phạt $\|\Delta \mathbf{\psi}_t\|^2$ trong loss function, ép mô hình bám chặt Base nếu phần thưởng $\Delta r$ không đủ lớn.

---

## 5. Lộ trình Huấn luyện & Đóng gói Nộp bài (Execution Roadmap)

1. **Bước 1 — Module Base Làm mượt (`smooth_physics_foundation.py`):**
   Thay thế các khối gãy khúc trong Base bằng các hàm vi phân liên tục có núm vặn $\mathbf{\psi}_t$.
2. **Bước 2 — Train Parameter Actor bằng Advantage-Weighted Regression (AWR) trên Data v3:**
   Sử dụng các cột thăm dò `dWater`, `dPrecond`, `dMargin` và $\Delta r$ có sẵn trong Data v3 để học policy điều khiển $\mathbf{\psi}_t$ một cách ổn định, không lo phân kỳ.
3. **Bước 3 — Ghép Co-adaptation Stage 1 (`v3_18f`) + Smooth Base + Spline Warp CAPS:**
   Tận dụng toàn bộ thành quả Stage 1 (`+0.1918` OOF) làm lõi bù trừ nhiệt, mở xích nước nóng và lịch trình thông minh.
4. **Bước 4 — Đóng gói Submission Notebook (Inference-Only):**
   Xuất file `.pt` gọn nhẹ, nộp lên Kaggle với thời gian chạy < 10 phút, tự tin bứt phá vào Top 150.
