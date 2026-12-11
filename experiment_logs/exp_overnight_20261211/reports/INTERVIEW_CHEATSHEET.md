# Tóm tắt vấn đáp `INT3405E 2` (`exp_overnight_20261211`)

## Đóng góp chính (tóm tắt 30 giây)

Hệ thống (`code/branch_a_wm_occ_policy.py`) chỉ thêm 7 siêu tham số toàn cục lên trên nền vật lý `NextGenCrownV6Policy`, giữ nguyên 0 PyTorch, 0 pickle `sklearn`, tốc độ chạy `1.68-4.22 ms/step`. Phần World Model dùng ở đây là mô hình nhiệt hộp xám `2R2C` (dự đoán nhiệt độ phòng bước sau) kết hợp bộ lọc xác suất Bayes ước lượng phòng có người, học online bằng số học đơn giản. Ba kết quả chính của đợt chạy đêm:

1. Phát hiện thực chứng độ trễ cảm biến 1 bước (`corr(counts[2:], gt_sum[:-2]) = 1.0`): giải thích vì sao ghép `applied[-2] + prev - older` đạt `SNR = +30.01` (`94.9%` hit rate) còn `applied[-1]` chỉ đạt `-0.42`.
2. Kiểm định `Lag-Aligned 2R2C` World Model và bộ lọc chiếm dụng Bayes bảo toàn tổng (`code/eval_oof_ml_metrics.py`): giảm tới `-41%` 3-step MAE trên 12/12 kịch bản và vượt baseline F1 trên 3/3 Fold OOF.
3. Tự thu hồi buổi chiều (`+70 W` anomaly) kèm chuẩn hóa `comfort_cost` theo `1/max(N_t, N_0)` và `K`-AHU: tăng tổng comfort `+0.61204` trên 30 kịch bản `7d`, đồng thời giữ quyết định không nộp (`0/2` slot Kaggle) khi kiểm tra 30 ngày cho thấy bị tụt ở tuần 2-4.

## Chứng minh toán học rút gọn

1. Bộ lọc occupancy và tự thu hồi (`CausalBayesianOccFilter`):
   - Bộ lọc Bayes cập nhật phân phối chiếm dụng $P(O_{z,t} \mid \mathcal{F}_t)$ tối thiểu hóa kỳ vọng log-loss và bảo toàn tổng số người $\sum_z \hat{n}_{z,t} = N_t$.
   - Dưới mô hình nhiệt đúng pha `applied[-2]`, sai số dự báo $e_{z,t}$ có kỳ vọng $0$; khi một phòng đã nhả xuất hiện dư nhiệt $+70\text{ W}$ vượt $\tau_{\text{rev}}$, ngưỡng thu hồi kích hoạt có kiểm soát.
   - Phục hồi trạng thái đặt lại mật độ người tối thiểu $\rho_{\text{rev}}$ giúp triệt tiêu sai lệch tích lũy theo cấp số nhân.

2. Chuẩn hóa `1/total_occupancy` và `K`-AHU:
   - Trong `SetpointEnergyCarbonRegretFunction`, phạt năng suất chia cho $N_t = \texttt{total\_occupancy}$ (khuếch đại $34\times-170\times$ cuối chiều) và công suất hệ thống tỷ lệ với $K$ AHU.
   - Đặt $c_{\text{eff}}(t) = c_0 \cdot \text{clip}\!\left(\frac{K}{4}\left(\frac{N_{\text{ref}}}{\max(N_t, N_0)}\right)^{\gamma}, 0.55, 1.80\right)$ cân bằng chi phí comfort và năng lượng khi $N_t$ nhỏ mà vẫn chặn bùng nổ tại $N_t \to 0$.

## Danh sách 7 siêu tham số toàn cục

| # | Tên tham số | Giá trị | Ý nghĩa vật lý / ML |
|---:|---|---:|---|
| 1 | `occ_min_samples` | `4` | Số mẫu tối thiểu để hiệu chuẩn độ nhạy nhiệt 1 người (giảm từ `8` để bật nhanh hơn) |
| 2 | `alpha_occ` | `2.0` | Trọng số co cụm Bayes kéo ước lượng độ nhạy về chuẩn vật lý `70 W` |
| 3 | `tau_rev` | `0.45` | Ngưỡng phần dư `+70 W` kích hoạt tự thu hồi phòng nhả nhầm buổi chiều |
| 4 | `eta_ema` | `0.25` | Hệ số làm mượt EMA của phần dư nhiệt thu hồi |
| 5 | `rho_rev` | `1.0` | Số lượt rời phòng bị trừ lại khi thu hồi |
| 6 | `gamma_occ` | `0.25` | Số mũ điều chỉnh trọng số comfort theo `1/total_occupancy` |
| 7 | `occ_ref` (kèm sàn `occ_floor_n0=4.0`) | `30.0` | Mốc tham chiếu số người (số đếm sàn $N_0=4$ là hằng số ổn định số học) |

Các biến trạng thái cập nhật online theo từng phòng như `_occ_departures`, `_rev_ema`, `_occ_gain`, `_ca_mass` không tính là siêu tham số toàn cục.

## Câu hỏi phản biện thường gặp khi vấn đáp

1. Tại sao không dùng PPO/RL hay `1,369` tham số?
Mỗi Fold chỉ có 2 tòa (`n=2`), nên mô hình `1,369` tham số (`p >> n`) hoặc RL nới deadband liên tục rất dễ overfit từ `Fold 1` (`7d`) sang `30d` tòa lạ (`0.00959-0.00960` trên LB).

2. Tại sao `Branch B` (`code/branch_b_cleanslate_policy.py`) thua nặng (`-7548.85`)?
Thiết kế ban đầu của `CleanSlate` thiếu phối hợp lệnh rời rạc (`discrete_action`) và điều phối lưu lượng AHU ở tải thấp, dẫn đến vi phạm nhiệt độ rất lớn. Chạy thử trên Canary giúp phát hiện và loại bỏ sau 5 phút.

3. Tại sao `BranchA_Abl_noRev` thắng `8W/0L (+0.09169)` trên Canary nhưng không nộp luôn đêm đó?
Quy trình bắt buộc bản nộp phải qua `30x7d` (3/3 Fold), `18x30d` (ổn định tuần 3-4) và `12x30d` OOD. Khi `BranchA_Final_v1` rớt `30x7d` và tụt tuần 2-4 trên `B7/fb7`, nhóm giữ `0/2` slot Kaggle và chưa mở OOD thay vì nộp mù.

4. Cơ chế `NaN` fallback và tốc độ thực tế ra sao?
`SubmissionBranchAWMFinalPolicy` kiểm tra `assert np.all(np.isfinite(...))` và fallback tất định từ `self.action_spec` (bỏ `self.action_space.sample()` không tồn tại), đo thực tế `1.68-4.22 ms/step` (`< 5.0 ms/step`) qua `1,152` bước (Ngày 4) trên `B2/fb2` (`85` phòng).
