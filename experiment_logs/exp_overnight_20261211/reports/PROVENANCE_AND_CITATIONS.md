# Provenance & Citations (`exp_overnight_20261211`)

## 1. Phân Tách Mã Nguồn Gốc vs Đóng Góp Mới (Clean-Room 100%)

### A. Thành phần nền tảng giữ nguyên (KHÔNG chỉnh sửa)
- **Simulator & Evaluation Harness:** `smart_buildings/` (University of Washington / Google Smart Control, giữ nguyên 100%).
- **Baseline Controllers trong Repo:** `physics_foundation.py`, `nextgen_physics_base.py`, `nextgen_boost_policies.py`, `nextgen_apex_hybrid.py`, `nextgen_crown_v4.py`, `nextgen_crown_v5.py`, `nextgen_crown_v6.py` (giữ nguyên toàn bộ file gốc, chỉ dùng làm lớp nền đóng băng để đối chiếu `CrownV6_Base_0RL`).

### B. Đóng góp mới của nhóm trong `experiment_logs/exp_overnight_20261211/`
- `code/eval_runner.py`, `code/build_ood_12x30d.py`, `code/prewarm_tier2_base.py`: Hạ tầng đánh giá song chuẩn (`gateway` vs `crn_7d`), sinh bộ OOD `12x30d` cân bằng khí hậu có `2` `AirSourceHeatPump`, khóa RAM WSL2 (`workers <= 6`).
- `code/run_discovery_7d.py`, `code/eval_oof_ml_metrics.py`: Đo kiểm chứng Oracle buổi chiều, phát hiện trễ cảm biến 1 bước (`corr = 1.0`), và bộ chấm metric ML OOF độc lập (`3/3` Fold `T_{t+k}` MAE & Zone Occupancy F1/Brier).
- `code/branch_a_wm_occ_policy.py` (`BranchAWMFinalPolicy`): Đóng góp mới gồm tự thu hồi buổi chiều từ phần dư `+70 W` (`_rev_ema`, `tau_rev`), hiệu chuẩn sớm `occ_min_samples=4` với co cụm Bayes `alpha_occ`, xử lý `num_occupants` an toàn int/float, và chuẩn hóa trọng số `comfort_cost` theo `1/max(N_t, N_0)` & `K`-AHU (`7` siêu tham số toàn cục).
- `code/branch_b_cleanslate_policy.py`: Thử nghiệm Clean-Slate 3 lớp độc lập (đã loại tại Canary theo quy trình đấu loại thực nghiệm).
- `code/build_and_verify_e2e.py` & `notebooks/submit_clean_v2_branch_a_final.ipynb`: Đóng gói sạch `%%writefile` (`0` PyTorch, `0` `import sklearn`, `sha256`, `self.action_spec` fallback) và kiểm thử E2E Gate 4.

---

## 2. Nguồn Tham Khảo Ý Tưởng (Conceptual Clean-Room Citations)
*Tuyệt đối KHÔNG sao chép mã nguồn hay bảng hằng số (`-16 C`, `P >= 0.987`...) từ các notebook dưới đây; chỉ tham khảo nguyên lý kiến trúc và kiểm chứng độc lập trên simulator:*

1. **ASHRAE Guideline 36 & Paper Benchmark (`asteriospanoras`):** `Re-select or Learn? Reproduce the Paper's Numbers` — nguyên lý trình tự vận hành AHU/VAV và trim-and-respond.
2. **Closed-Form Heat-Balance Dispatch (`elreyleon`, `0.00946`):** `alifeofavibecoder` — nguyên lý tách chế độ thời tiết và cân bằng nhiệt dạng đóng.
3. **Clean 3-Layer Observer/Dispatch/Occupancy (`nmindui`, `0.00953`):** `SmartBuildingbynmindui` — cấu trúc phân tách quan sát vùng, điều phối dạng đóng và nhận diện chiếm dụng.
4. **Occupancy Confidence Gate & Negative Results (`vietnguyen1004`, `0.00953`):** `Smart Buildings: cpu_b + occupancy, explained` — nguyên lý cổng tin cậy chiếm dụng và đối chiếu thất bại của PPO/online-RLS nặng.
5. **Oracle Headroom & Reward Anatomy (`efekarameseis`, `vaibhavmahore`):** `Rollout-Oracle Headroom Audit` và `Reward Anatomy and a CPU Harness` — phương pháp đo trần cơ hội Oracle và phân rã hàm phạt `0.6 / 0.2 / 0.2` theo `1/total_occupancy`.
