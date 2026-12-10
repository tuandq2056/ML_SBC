# Cheat-Sheet Vấn Đáp `INT3405E 2` — Smart Buildings (`exp_overnight_20261211`)

## 1. Tóm Tắt Đóng Góp Cốt Lõi (Nói Trong 30 Giây)
- **Không dùng 0-ML hack hay nhồi rule AI:** Toàn bộ hệ thống chỉ thêm **`7` siêu tham số toàn cục** trên nền vật lý đóng băng (`0` PyTorch, `0` pickle `sklearn`, `1.68–4.22 ms/step`).
- **3 đóng góp khoa học thực chất:**
  1. **Phát hiện thực chứng độ trễ cảm biến 1 bước (`corr(counts[2:], gt_sum[:-2]) = 1.0`):** Giải thích vì sao ghép `applied[-2] + prev - older` đạt **`SNR = +30.01` (`94.9%` hit rate)** còn `applied[-1]` chỉ đạt `-0.42`.
  2. **Mô hình thế giới `Lag-Aligned 2R2C` + Bộ lọc chiếm dụng Bayes bảo toàn tổng (`CausalBayesianOccFilter`):** Giảm tới **`-41%` 3-step MAE** trên `12/12` kịch bản và vượt baseline F1 trên **`3/3` Fold OOF**.
  3. **Tự thu hồi buổi chiều (`+70 W` anomaly) + Chuẩn hóa `comfort_cost` theo `1/max(N_t, N_0)` & `K`-AHU:** Tăng tổng comfort **`+0.61204`** trên 30 kịch bản `7d`, đồng thời kiểm định nghiêm ngặt bằng **5 Cổng Cứng** (dám dừng ở `0/2` slot Kaggle khi thấy suy giảm Tuần 2–4 trên `30d`).

---

## 2. Chứng Minh Toán Học Rút Gọn (`<= 3` Dòng / Trụ Cột)

1. **Bộ lọc Occupancy & Tự thu hồi (`CausalBayesianOccFilter`):**
   - Bộ lọc Bayes cập nhật phân phối chiếm dụng $P(O_{z,t} \mid \mathcal{F}_t)$ tối thiểu hóa kỳ vọng log-loss và bảo toàn tổng số người $\sum_z \hat{n}_{z,t} = N_t$.
   - Dưới mô hình nhiệt đúng pha `applied[-2]`, sai số dự báo $e_{z,t}$ có kỳ vọng $0$; khi một phòng đã nhả xuất hiện dư nhiệt $+70\text{ W}$ vượt $\tau_{\text{rev}}$, ngưỡng thu hồi kích hoạt có kiểm soát.
   - Phục hồi trạng thái đặt lại mật độ người tối thiểu $\rho_{\text{rev}}$ giúp triệt tiêu sai lệch tích lũy theo cấp số nhân.

2. **Chuẩn hóa `1/total_occupancy` & `K`-AHU (`Risk-Aware Dispatch`):**
   - Trong `SetpointEnergyCarbonRegretFunction`, phạt năng suất chia cho $N_t = \texttt{total\_occupancy}$ (khuếch đại $34\times\text{–}170\times$ cuối chiều) và công suất hệ thống tỷ lệ với $K$ AHU.
   - Đặt $c_{\text{eff}}(t) = c_0 \cdot \text{clip}\!\left(\frac{K}{4}\left(\frac{N_{\text{ref}}}{\max(N_t, N_0)}\right)^{\gamma}, 0.55, 1.80\right)$ cân bằng chi phí comfort và năng lượng khi $N_t$ nhỏ mà vẫn chặn bùng nổ tại $N_t \to 0$.

---

## 3. Kiểm Kê Đúng `7` Siêu Tham Số Toàn Cục (`<= 8–10`)

| # | Tên tham số | Giá trị | Ý nghĩa vật lý / ML |
|---:|---|---:|---|
| 1 | `occ_min_samples` | `4` | Số mẫu tối thiểu để hiệu chuẩn độ nhạy nhiệt 1 người (giảm từ `8` để mở khóa nhanh) |
| 2 | `alpha_occ` | `2.0` | Trọng số co cụm Bayes kéo ước lượng độ nhạy về chuẩn vật lý `70 W` |
| 3 | `tau_rev` | `0.45` | Ngưỡng phần dư `+70 W` kích hoạt tự thu hồi phòng nhả nhầm buổi chiều |
| 4 | `eta_ema` | `0.25` | Hệ số làm mượt EMA của phần dư nhiệt thu hồi |
| 5 | `rho_rev` | `1.0` | Số lượt rời phòng bị trừ lại khi thu hồi |
| 6 | `gamma_occ` | `0.25` | Số mũ điều chỉnh trọng số comfort theo `1/total_occupancy` |
| 7 | `occ_ref` (kèm sàn `occ_floor_n0=4.0`) | `30.0` | Mốc tham chiếu số người (số đếm sàn $N_0=4$ là hằng số ổn định số học) |

*(Biến trạng thái cập nhật online theo từng phòng như `_occ_departures`, `_rev_ema`, `_occ_gain`, `_ca_mass` không phải siêu tham số toàn cục).*

---

## 4. Câu Hỏi Phản Biện Thường Gặp Khi Vấn Đáp

1. **Tại sao không dùng PPO/RL hay `1,369` tham số?**
   - Mỗi Fold chỉ có `2` tòa (`n=2`), mô hình `1,369` tham số (`p >> n`) và RL nới deadband liên tục overfit từ `Fold 1` (`7d`) sang `30d` tòa lạ (`0.00959–0.00960` trên LB).
2. **Tại sao `Branch B` (`CleanSlate`) thua nặng (`-7548.85`)?**
   - Trong `CleanSlate`, thiết kế ban đầu thiếu phối hợp lệnh rời rạc (`discrete_action`) và điều phối lưu lượng AHU ở tải thấp, dẫn đến vi phạm nhiệt độ cực lớn. Thực nghiệm Canary giúp phát hiện và loại bỏ ngay sau 5 phút.
3. **Tại sao `BranchA_Abl_noRev` thắng `8W/0L (+0.09169)` trên Canary nhưng không nộp luôn đêm nay?**
   - Vì quy trình khoa học bắt buộc vượt đủ **Gate 1 (`30x7d` `3/3` Fold)**, **Gate 2 (`18x30d` chống outlier & ổn định Tuần 3–4)** và **Gate 3 (`12x30d` OOD)**. Khi `BranchA_Final_v1` rớt Gate 1 và tụt Tuần 2–4 trên `B7/fb7`, ta giữ nguyên `0/2` slot Kaggle và niêm phong OOD thay vì nộp mù.
4. **Cơ chế `NaN` fallback & tốc độ thực tế ra sao?**
   - `SubmissionBranchAWMFinalPolicy` dùng `assert np.all(np.isfinite(...))` + fallback tất định từ `self.action_spec` (bỏ `self.action_space.sample()` không tồn tại), đo thực tế `1.68–4.22 ms/step` (`< 5.0 ms/step`) qua `1,152` bước (Ngày 4) trên `B2/fb2` (`85` phòng).
