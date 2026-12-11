# Nguồn gốc mã nguồn và tham chiếu (`exp_overnight_20261211`)

## Phân tách mã nguồn gốc và phần viết mới

### Thành phần gốc giữ nguyên (không chỉnh sửa)
- Bộ mô phỏng và đánh giá `smart_buildings/` (University of Washington / Google Smart Control).
- Các controller nền trong repo (`physics_foundation.py`, `nextgen_physics_base.py`, `nextgen_boost_policies.py`, `nextgen_apex_hybrid.py`, `nextgen_crown_v4.py`, `nextgen_crown_v5.py`, `nextgen_crown_v6.py`), chỉ dùng làm lớp cha đóng băng để đối chiếu với `CrownV6_Base_0RL`.

### Phần viết mới trong `experiment_logs/exp_overnight_20261211/`
- `code/eval_runner.py`, `code/build_ood_12x30d.py`, `code/prewarm_tier2_base.py`: hạ tầng chạy đánh giá theo hai chuẩn seeding (`gateway` và `crn_7d`), sinh bộ OOD `12x30d` cân bằng khí hậu có 2 kịch bản `AirSourceHeatPump`, giới hạn `workers <= 6` cho WSL2.
- `code/run_discovery_7d.py`, `code/eval_oof_ml_metrics.py`: đo trần cơ hội buổi chiều, chứng minh trễ cảm biến 1 bước (`corr = 1.0`), và chấm metric ML ngoài mẫu trên 3 Fold (`T_{t+k}` MAE của mô hình nhiệt `2R2C` World Model và F1/Brier chiếm dụng phòng).
- `code/branch_a_wm_occ_policy.py` (`BranchAWMFinalPolicy`): thêm tự thu hồi buổi chiều từ phần dư `+70 W` (`_rev_ema`, `tau_rev`), hiệu chuẩn sớm `occ_min_samples=4` với co cụm Bayes `alpha_occ`, đọc `num_occupants` an toàn int/float, và chuẩn hóa trọng số `comfort_cost` theo `1/max(N_t, N_0)` và `K`-AHU (7 siêu tham số toàn cục).
- `code/branch_b_cleanslate_policy.py`: bản thử nghiệm Clean-Slate 3 lớp viết từ đầu (đã loại ở vòng Canary).
- `code/build_and_verify_e2e.py` và `notebooks/submit_clean_v2_branch_a_final.ipynb`: đóng gói sạch bằng `%%writefile` (`0` PyTorch, `0` `import sklearn`, kiểm tra `sha256`, fallback `self.action_spec`) và chạy thử E2E.

## Tham khảo ý tưởng từ các notebook công khai (clean-room)

Không sao chép mã nguồn hay bảng hằng số (`-16 C`, `P >= 0.987`...) từ các notebook dưới đây, chỉ tham khảo nguyên lý kiến trúc rồi tự kiểm chứng trên simulator:

1. `asteriospanoras` (`Re-select or Learn? Reproduce the Paper's Numbers`): trình tự vận hành AHU/VAV và trim-and-respond theo ASHRAE Guideline 36.
2. `elreyleon` (`alifeofavibecoder`, `0.00946`): cách tách chế độ thời tiết và cân bằng nhiệt dạng đóng.
3. `nmindui` (`SmartBuildingbynmindui`, `0.00953`): cấu trúc tách 3 lớp gồm quan sát vùng, điều phối dạng đóng và nhận diện chiếm dụng.
4. `vietnguyen1004` (`Smart Buildings: cpu_b + occupancy, explained`, `0.00953`): cổng tin cậy chiếm dụng và phân tích lý do PPO/online-RLS nặng hay thất bại.
5. `efekarameseis` và `vaibhavmahore` (`Rollout-Oracle Headroom Audit` và `Reward Anatomy and a CPU Harness`): cách đo trần cơ hội Oracle và phân rã hàm phạt `0.6 / 0.2 / 0.2` theo `1/total_occupancy`.
