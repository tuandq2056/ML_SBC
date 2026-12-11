# Thiết kế kiến trúc: Branch A và Branch B (`<= 8` siêu tham số toàn cục)

## Hai thành phần mô hình chính (hộp xám, không dùng mạng neural)

1. Bộ lọc chiếm dụng Bayes đúng pha và tự thu hồi phòng (`CausalBayesianOccFilter`):
   - Sửa lỗi lệch pha `observation_delay=1`: căn đúng $\Delta T_{z,t} = T_{z,t+1} - T_{z,t}$ với `action_t` và $\Delta N_t = N_{t+1} - N_t$.
   - Bỏ nút thắt `moved == 1` và `occ_min_samples = 8` bằng phân bổ mềm theo Bayes bảo toàn tổng số người ($\sum_z \hat{n}_{z,t} = N_t$, hỗ trợ nhiều người rời phòng cùng lúc $m \ge 1$).
   - Tự thu hồi khi nhả nhầm: nếu một phòng đã nhả (`h >= 13:00`) xuất hiện phần dư nhiệt dương kéo dài $\text{EMA}(\tilde{q}_{z,t}/70) > \tau_{\text{rev}}$ hoặc tổng người buổi chiều tăng lên, hệ thống thu hồi ngay trạng thái nhả ($p_{z,t} \leftarrow \max(p_{z,t}, \rho_{\text{rev}})$).
   - Cơ sở toán học: bộ lọc Bayes tối thiểu hóa kỳ vọng log-loss dưới mô hình sinh nhân quả; phần dư nhiệt có kỳ vọng 0 nên phòng nhả nhầm sẽ kích hoạt ngưỡng $\tau_{\text{rev}}$; việc đặt lại $(1-\rho)^n$ giúp hồi phục nhanh.
   - Metric đánh giá ngoài mẫu độc lập: `OOF Zone Empty Precision / Recall / F1 / Brier` so với nhãn `zone_avg_occ == 0` trên cả 3/3 Fold của `oof_traj_7d.npz` (`code/eval_oof_ml_metrics.py`).

2. Mô hình nhiệt `2R2C` World Model đúng pha kết hợp điều phối theo `1/total_occ` và `K`-AHU:
   - Mô hình không gian trạng thái `2R2C` rời rạc căn đúng `action_t`, không dùng đặc trưng bức xạ mặt trời giả, bỏ vách gãy cold-start `1.65h`, và điều chỉnh trọng số comfort theo `1 / max(N_t, N_0)`.
   - Metric đánh giá ngoài mẫu độc lập: `OOF 1-step & multi-step T_{t+k} MAE` trên 3/3 Fold của `oof_traj_7d.npz`.

## Danh sách 8 siêu tham số thiết kế ban đầu (không tính biến trạng thái từng phòng `C_z, R_z, p_z`)

1. `alpha_occ`: độ sắc của phân phối hợp lý Bayes cho tín hiệu nhiệt `+70 W`.
2. `tau_rel`: ngưỡng xác suất phòng trống ($1 - p_z \ge \tau_{\text{rel}}$) để nhả phòng buổi chiều (`h >= 13:00`).
3. `tau_rev`: ngưỡng phần dư nhiệt (quy đổi theo số người) để thu hồi phòng nhả nhầm.
4. `eta_ema`: hệ số làm mượt EMA cho phần dư nhiệt và thích nghi online của `2R2C`.
5. `rho_rev`: mức đặt lại xác suất hậu nghiệm khi thu hồi.
6. `lambda_c`: hệ số điều chỉnh trọng số comfort theo `1 / max(N_t, N_0)` và `K`-AHU.
7. `occ_floor_n0`: ngưỡng sàn $N_0$ cho mẫu số người nhằm tránh bùng nổ cuối chiều.
8. `rel_margin_k`: biên nới dải nhiệt độ (K) cho phòng đã nhả.

## Hai nhánh thử nghiệm đối chứng

- Branch A (`code/branch_a_wm_occ_policy.py`): giữ nguyên thân điều khiển cấp thấp của `NextGenCrownV6Policy`, chỉ ghép thêm bộ thu hồi `+70 W`, hiệu chuẩn sớm `occ_min_samples=4` và chỉnh `comfort_cost` theo `1/total_occupancy` (bản thực tế dùng 7 siêu tham số toàn cục).
- Branch B (`code/branch_b_cleanslate_policy.py`): viết mới hoàn toàn bộ điều khiển 3 lớp (~450 dòng) gồm đọc quan sát đúng pha, mô hình nhiệt `2R2C` + lọc Bayes, và điều phối cân bằng nhiệt dạng đóng, không kế thừa `NextGenCrownV4/V5/V6` (đã bị loại ở Canary vì lỗi điều phối tải thấp).
