# Hướng Dẫn & Prompt Cho Gemini: Triển Khai Học Online Lúc Đang Test (Test-Time Adaptation)

Tài liệu này được chuẩn bị riêng để gửi cho trợ lý AI (Gemini) ở nhánh/tài khoản đồng hành. Tài liệu chỉ rõ các file cần đọc, cơ chế vật lý của bài toán, cách trích xuất dữ liệu tự giám sát trong lúc test, và prompt chi tiết để Gemini bắt tay vào code.

---

## 1. Danh Sách Các File Cần Đọc Trong Repo

Trước khi viết bất kỳ dòng code nào, Gemini cần đọc và nắm vững cấu trúc của các file sau trong repo:

1. **[`physics_foundation.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/physics_foundation.py):**
   - *Tại sao cần đọc:* Đây là bộ điều khiển Base gốc (`EmptyDayConsistentPolicy`, kế thừa từ `TransferPolicy`).
   - *Điểm mấu chốt:* Đọc kỹ hàm `self._learn(observed)` (dòng ~540) và thuật toán `bounded_rls`. Nhận diện cách Daniel Wu và penguin069 ước lượng trực tuyến vector dẫn nhiệt $\theta_t = [c_1, c_2, c_3, c_4]$ và sai số mô hình `self.model_error` sau mỗi bước mà không cần reward.
2. **[`thermal_residual_net.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/thermal_residual_net.py):**
   - *Tại sao cần đọc:* Chứa kiến trúc mạng `ThermalResidualResNet` (18 đặc trưng Universal v3) và chính sách kết hợp `ThermalAugmentedV3Policy`.
   - *Điểm mấu chốt:* Xem cách trích xuất vector đặc trưng $x_t \in \mathbb{R}^{18}$ từ `obs` trong `_extract_v3_features()` để tái sử dụng đúng chuẩn lúc test.
3. **[`smooth_physics_foundation.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/smooth_physics_foundation.py):**
   - *Tại sao cần đọc:* Chứa `SmoothEmptyDayConsistentPolicy` (5 vách đá gãy khúc của Base đã được làm mượt liên tục) và bộ bọc `SmoothClimateGatedPolicy` (chuyển pha Sigmoid theo nhiệt độ ngoài trời $10^\circ\text{C}$).
   - *Điểm mấu chốt:* Chính sách học online mới sẽ kế thừa hoặc bọc lấy lớp này để đảm bảo vừa mượt mà vừa an toàn vật lý.
4. **[`demo_smooth_controller.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/demo_smooth_controller.py):**
   - *Tại sao cần đọc:* Script mẫu kiểm thử vòng lặp rollout simulator 288 bước (1 ngày).
   - *Điểm mấu chốt:* Dùng file này để chạy xác minh ngay lập tức xem policy học online có bị lỗi runtime hay sụt giảm reward không.
5. **[`notebooks_meoluoi3/submit_run8_enriched_wave3_inference_only.ipynb`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/notebooks_meoluoi3/submit_run8_enriched_wave3_inference_only.ipynb):**
   - *Tại sao cần đọc:* Định dạng nộp bài chính thức của Kaggle thông qua `smart_buildings_inference_server.Policy`. Policy phải tuân thủ đúng signature của server này.

---

## 2. Bản Chất Bài Toán & Cơ Chế Trích Xuất Dữ Liệu Lúc Test

### Vấn Đề
Mô hình Residual RL hoặc Neural Net nếu chỉ huấn luyện Offline trên 6 tòa nhà huấn luyện sẽ gặp hiện tượng **Lệch phân phối (Distribution Shift / OOD)** khi gặp tòa nhà mới (Holdout blind buildings như Minneapolis) hoặc thời tiết dị thường.

### Giải Pháp: Học Tự Giám Sát Online (Test-Time Self-Supervised Adaptation)
Trong môi trường điều hòa không khí thông minh, chúng ta **KHÔNG CẦN CHỜ REWARD** để học:
1. Tại bước $t$: Policy nhận quan sát $\text{obs}_t$. Mạng neuron dự đoán sai số nhiệt độ $\hat{e}_{t+1}$ hoặc nhiệt độ phòng $\hat{T}_{t+1}$.
2. Sau khi gửi hành động $a_t$, tại bước $t+1$: Môi trường trả về $\text{obs}_{t+1}$.
3. Từ $\text{obs}_{t+1}$, ta đo được **chính xác 100% nhiệt độ thực tế của các phòng $T_{t+1}$**!
4. Đây chính là nhãn mặt đất (Ground Truth) $y_t = T_{t+1} - T_{\text{base}}$ tự sinh ra sau mỗi 5 phút!
5. Lưu $(x_t, y_t)$ vào một bộ nhớ đệm rolling buffer: `self._test_buffer = deque(maxlen=288)` (lưu trượt 24 tiếng gần nhất của chính tòa nhà đang test).
6. Tinh chỉnh online: Cứ mỗi $K$ bước (ví dụ mỗi $K=12$ bước = 1 tiếng), thực hiện 1 gradient step nhỏ ($\text{lr} = 10^{-5}$) hoặc cập nhật đầu chuyển đổi tuyến tính (Online Ridge/RLS Adapter) trên embedding của mạng.

### Giới Hạn Nghiêm Ngặt Về Thời Gian & An Toàn
- **Thời gian tính toán:** Toàn bộ quá trình test kéo dài 8640 bước (30 ngày). Thời gian thực thi trong `get_action(obs)` không được quá 5ms/bước để không bị timeout 9 tiếng trên Kaggle. Do đó: **Tuyệt đối không backprop toàn bộ mạng sâu; chỉ tinh chỉnh 1 lớp adapter nhỏ hoặc dùng Online RLS trên trích xuất đặc trưng.**
- **Chốt an toàn vật lý (Physical Scaffold):** Nếu sai số online MSE của mạng dự đoán lớn hơn Base RLS, tự động co $\alpha_{\text{nn}} \to 0$ để trả quyền điều khiển về cho Base; nếu nhiệt độ phòng rớt dưới dải tiện nghi, lập tức giật nhiệt độ nước nóng lên 345K.

---

## 3. PROMPT HOÀN CHỈNH ĐỂ COPY GỬI CHO GEMINI BÊN KIA

Bạn hãy copy toàn bộ khối văn bản dưới đây gửi cho Gemini:

```markdown
Chào Gemini, bạn là chuyên gia cấp cao về Reinforcement Learning & Điều Khiển Tối Ưu cho cuộc thi NeurIPS 2026 Smart Buildings.

HÃY ĐỌC CÁC FILE SAU TRONG REPOSITORY ĐỂ NẮM BỐI CẢNH:
- physics_foundation.py (Lõi Base Policy và cơ chế RLS online self._learn)
- thermal_residual_net.py (Mạng ThermalResidualResNet 18 đặc trưng Universal v3)
- smooth_physics_foundation.py (SmoothEmptyDayConsistentPolicy làm mượt 5 vách đá)
- demo_smooth_controller.py (Vòng lặp rollout mẫu 288 bước)
- notebooks_meoluoi3/submit_run8_enriched_wave3_inference_only.ipynb (Giao thức Kaggle inference server)

NHIỆM VỤ CỦA BẠN:
Xây dựng lớp điều khiển `OnlineAdaptiveThermalPolicy` có khả năng HỌC VÀ THÍCH ỨNG TRỰC TIẾP TRONG LÚC ĐANG TEST (Test-Time Online Adaptation) thông qua cơ chế tự giám sát phản hồi nhiệt độ thực tế.

YÊU CẦU KỸ THUẬT CHI TIẾT:
1. Cơ Chế Thu Thập Dữ Liệu Lúc Test (Self-Supervised Label Extraction):
   - Tại mỗi bước t, lưu lại đặc trưng đầu vào x_t và giá trị nhiệt độ quan sát hiện tại.
   - Khi bước t+1 đến, trích xuất nhiệt độ thực tế T_{t+1} từ obs_{t+1}.
   - Tính nhãn giám sát ground truth: y_t = T_{t+1} - T_{base, t+1} (hoặc sai số thực tế giữa mô hình vật lý và môi trường).
   - Đưa cặp (x_t, y_t) vào hàng đợi trượt `self._test_buffer = deque(maxlen=288)` (lưu 24 giờ dữ liệu gần nhất).

2. Thuật Toán Thích Ứng Online (Lightweight Online Adaptation):
   - Không được backprop toàn bộ mạng sâu (quá chậm, dễ catastrophic forgetting).
   - Thiết kế một Adapter nhẹ (Online Thermal Adapter) hoặc cập nhật Recursive Least Squares (RLS) / Ridge Regression trên lớp embedding cuối cùng của ThermalResidualResNet:
     w_online <- w_online - lr * grad (Loss_Huber(f(x), y))
   - Ngân sách thời gian: Mỗi bước tính toán trong `get_action(obs)` phải hoàn tất trong dưới 3ms trên CPU.
   - Chu kỳ cập nhật: Cứ sau mỗi 12 bước (1 giờ mô phỏng), lấy 1 mini-batch 16 mẫu từ test buffer để cập nhật adapter.

3. 5 Tầng Bảo Hiểm An Toàn Vật Lý (Safety Scaffold):
   - Tầng 1: Khởi tạo Adapter với trọng số 0 (Zero-Init Identity: lúc t=0 hoàn toàn tương đồng với Base đã qua tiền huấn luyện).
   - Tầng 2: Asymmetric Box Clamp: Giới hạn độ dời nhiệt độ dự đoán trong khoảng an toàn [-2.0K, +2.0K].
   - Tầng 3: One-Way Physics Safety Interlock: Nếu bất kỳ phòng nào rớt dưới dải tiện nghi (T_zone < T_low - 0.15K), lập tức bỏ qua can thiệp mạng và kích hoạt nước nóng 345K.
   - Tầng 4: Epistemic Shrinkage: Theo dõi sai số lăn MSE_online(t). Nếu sai số online vượt quá sai số của Base RLS, tự động triệt tiêu trọng số can thiệp alpha_nn -> 0.
   - Tầng 5: Smooth Gating: Tích hợp Smooth Sigmoid Climate Gating từ smooth_physics_foundation.py để tự động khóa 4D AHU về Water-Only khi trời ấm > 10°C.

4. Đầu Ra Cần Tạo:
   - Viết hoàn chỉnh mã nguồn file `online_adaptive_policy.py`.
   - Viết hàm kiểm thử trong `test_online_adaptation.py` chạy thử 288 bước trên kịch bản `smart_buildings/training_scenarios/building_train_8/atlanta_1`, in ra bảng so sánh chi tiết: Tổng Reward, Tốc độ chạy (ms/step), và Độ thu hẹp sai số nhiệt độ theo thời gian.
```

---

## 4. File Khung Mẫu Tham Khảo (Template)

Đã tạo sẵn file khung mẫu tham khảo [`online_adaptive_policy_template.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/online_adaptation_handoff/online_adaptive_policy_template.py) trong cùng thư mục này để Gemini bên kia có thể tham khảo trực tiếp cấu trúc lớp và cách gắn kết với `SmoothEmptyDayConsistentPolicy`.
