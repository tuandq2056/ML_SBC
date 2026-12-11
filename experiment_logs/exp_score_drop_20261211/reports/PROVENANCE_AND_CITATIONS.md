# Nguồn gốc mã nguồn và tham chiếu (`exp_score_drop_20261211`)

## Quy trình tách bạch tham khảo học thuật

Để đảm bảo tính nguyên bản theo yêu cầu môn học `INT3405E 2` ([Yeu_Cau_Va_Luu_Y_Thay.md](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/02_Thong_Tin_Cuoi_Ki/Yeu_Cau_Va_Luu_Y_Thay.md)):
1. Các notebook công khai trên Kaggle (`elreyleon/alifeofavibecoder`, `vietnguyen1004/smart-buildings-cpu-b-occupancy-explained`, `nmindui/smartbuildingbynmindui`, `efekarameseis/smart-buildings-rollout-oracle-headroom-audit`) chỉ được tải vào thư mục tạm `/tmp/public_ref/` trong WSL (nằm ngoài repo Git và ngoài `sbc_persist`) để đối chiếu nguyên lý vật lý trên 5 phân hệ.
2. Không sao chép mã nguồn, cấu trúc lớp, tên biến hay bảng hằng số của tác giả khác.
3. Thư mục `/tmp/public_ref/` đã bị xóa (`rm -rf /tmp/public_ref`, xác nhận `CLEAN_OK`) trước khi viết mã nguồn `clean_v3_hypotheses.py`.

## Phân tách mã nguồn gốc và phần viết mới

### Thành phần gốc giữ nguyên (0 dòng chỉnh sửa)
- `smart_buildings/`: bộ mô phỏng và evaluation server gốc của cuộc thi.
- `physics_foundation.py`, `nextgen_physics_base.py`, `nextgen_boost_policies.py`, `nextgen_apex_hybrid.py`, `nextgen_crown_v4.py`, `nextgen_crown_v5.py`, `nextgen_crown_v6.py`: lớp điều khiển nền của nhóm (`CrownV6_Base_0RL`), giữ nguyên 100%.

### Phần viết mới trong `experiment_logs/exp_score_drop_20261211/`
- [clean_v3_hypotheses.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_score_drop_20261211/code/clean_v3_hypotheses.py) (`CleanV3Policy`):
  1. `H1` (`enable_h1_multi_occ`): hiệu chuẩn ngưỡng chiếm dụng từ bước nhiều người rời phòng (`moved >= 2`) và ghi nhận khi đỉnh nhiệt tách rõ trên tòa lớn `B2/fb2` (`85` phòng), giữ nguyên pha trễ 1 bước `applied[-2] + prev - older` đã kiểm chứng (`corr = 1.0`, `SNR = +30.01`).
  2. `H3` (`enable_h3_flow_return`, bật khi `np.any(heat > 1e-6)`): tính gió hồi lưu AHU theo lưu lượng gió (`flow @ t / sum(flow)`) thay vì diện tích (`zone_area`) ở các bước có sưởi.
  3. `H4` (`enable_h4_adaptive_precond`): điều chỉnh liên tục `arrival_lead_hours` theo nhiệt độ ngoài trời `OAT`, hạ `y_coldstart_min_lead_h`, và sửa `is_weekday` theo ngày thực tế thay vì `plan_mode`.
- [score_runner.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_score_drop_20261211/code/score_runner.py), [run_ood_12x30d.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_score_drop_20261211/code/run_ood_12x30d.py), [build_and_verify_e2e_v3.py](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_score_drop_20261211/code/build_and_verify_e2e_v3.py): hạ tầng chạy tách yếu tố, 3-Fold, `18x30d`, `12x30d` OOD 1 lần, và kiểm thử E2E `nbclient` + Day-4 harness.

## Trích dẫn ý tưởng tham khảo

1. Trộn gió hồi lưu theo lưu lượng gió (`Airflow-Weighted Return Air Mixing`): tham khảo nguyên lý vật lý rằng simulator trộn khí hồi lưu theo lưu lượng gió từng vùng (`nmindui`, `vietnguyen1004`), sau đó tự viết phép tính 2 lượt `flow @ t / sum(flow)` và phát hiện thực nghiệm rằng chỉ nên bật khi có tải sưởi (`heat > 0`).
2. Phân rã chi phí và trần cơ hội (`Headroom Anatomy & 97%/3% Cost Split`): tham khảo cách phân rã chi phí Energy+Carbon so với Comfort (`efekarameseis`), tự đo lại độc lập trên 6 kịch bản của nhóm trong `discovery_metrics.json`.
3. Mô hình nhiệt hộp xám và ước lượng chiếm dụng đúng pha: phát triển tiếp từ lõi `2R2C ARX + RLS` của nhóm (`nextgen_physics_base.py`, `nextgen_crown_v6.py`) và kiểm chứng độ trễ `corr(counts[2:], gt_sum[:-2]) = 1.0`.
