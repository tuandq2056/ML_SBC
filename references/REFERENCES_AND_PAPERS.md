# Tài liệu Tham khảo & Các Bài báo Liên quan (`ML_SBC`)

Tài liệu này tổng hợp các bài báo nghiên cứu, bài giảng học thuật và các hướng phương pháp đã trực tiếp tham khảo trong quá trình phát triển và thực nghiệm cho bài toán **NeurIPS 2026 Smart Buildings**.

---

## 1. Tài liệu & Bài báo đính kèm trực tiếp trong `references/`

1. **Xue, W., Jia, N., & Zhao, M. (2025).** *Multi-agent deep reinforcement learning based HVAC control for multi-zone buildings considering zone-energy-allocation optimization.* **Energy & Buildings, 329, 115241.**
   - File: [`Xue_et_al_2025_MADRL_Zone_Energy_Allocation_HVAC.pdf`](Xue_et_al_2025_MADRL_Zone_Energy_Allocation_HVAC.pdf)
   - **Ý tưởng cốt lõi:** Phân bổ chi phí năng lượng của thiết bị trung tâm (heating/cooling unit) về từng phòng thông qua hệ số trọng số $\alpha_i$ ($\sum \alpha_i = 1$) trong hàm thưởng Multi-Agent (`GA-MADDPG`), giúp điều phối cân bằng giữa mục tiêu tiện nghi từng vùng (`PMV`) và mức tiêu thụ năng lượng chung, đồng thời chỉ ra rào cản lớn khi chuyển sang mô phỏng thực tế có truyền nhiệt đa phòng và occupancy biến thiên.

2. **Ta Viet Cuong (December 2026).** *Lecture 13: Adaptation and Data Scaling in RL* (Bài giảng môn Machine Learning / RL).
   - File: [`Lecture13_Adaptation_and_Data_Scaling_in_RL_TaVietCuong_2026.pdf`](Lecture13_Adaptation_and_Data_Scaling_in_RL_TaVietCuong_2026.pdf)
   - **4 trục lý thuyết & bài báo nền trích dẫn trong bài giảng:**
     - **Domain Adaptation RL:** *DARC* — Eysenbach et al. (ICLR 2021), *Off-Dynamics Reinforcement Learning: Training for Transfer with Domain Classifiers* (hiệu chỉnh thưởng theo tỷ lệ mật độ chuyển trạng thái khi động lực học giữa tòa nguồn/simulator và tòa đích lệch nhau); *Cross-Domain Imitation Learning via Optimal Transport* — Fickinger et al. (ICLR 2022).
     - **Behavior Cloning + RL:** *TD3+BC* — Fujimoto & Gu (NeurIPS 2021); *ValueDICE* — Kostrikov et al. (ICLR 2020); *Jump-Start RL* — Uchendu et al. (ICML 2023) (dùng guide policy ban đầu rồi mới chuyển dần sang RL, tránh phá vỡ chính sách an toàn lúc khởi động).
     - **Offline-to-Online RL:** *RLPD* — Ball, Smith, Kostrikov, Levine (ICML 2023) (lấy mẫu cân bằng `offline`/`online`, chuẩn hóa LayerNorm, update-to-data cao); *Policy Expansion* — Zhang, Xu, Yu (ICLR 2023) (giữ $\pi_{\text{off}}$ đóng băng song song $\pi_{\text{on}}$ để không tụt hiệu năng dưới mức an toàn).
     - **Learning with Imperfect World Models:** *MOPO* — Yu et al. (NeurIPS 2020) và *MOReL* — Kidambi et al. (NeurIPS 2020) (phạt bất định của ensemble World Model khi tưởng tượng ngoài phân phối); *VaGraM* — Voelcker et al. (ICLR 2022) (Decision-aware model learning — học mô hình động lực học có trọng số theo độ nhạy của hàm giá trị thay vì chỉ khớp trạng thái đồng đều).

---

## 2. Các bài báo & kỹ thuật áp dụng trong Giai đoạn Data (`v1/v2/v3`), Offline RL & World Model (`wm_lab/`)

1. **Độ phủ đa chính sách & Kích thích trực giao (`collect_data_v2.py`, `collect_data_v3.py`):**
   - `arXiv:2408.07986`: Thu thập dữ liệu Offline RL từ nhiều chính sách (`Anchor + Orthogonal Explore + PIDWaterReset`) và kích thích độc lập từng trục hành động để giữ `VIF ~ 1.00`.
2. **Nâng cấp Offline Safe RL (`EXPERIMENTS.md` Wave 2b, `unified_e2e_core.py`, `warp_resip.py`):**
   - **IQL-AWR** (Implicit Q-Learning + Advantage-Weighted Regression) và **CAPS** (Conditioning for Action Policy Smoothness) giữ mượt hành động theo thời gian và nhiễu cảm biến.
   - **RationalQuadraticSpline (`RationalQuadraticWarp1D`)**: Uốn đơn điệu giữ nguyên khởi tạo bằng Identity quanh Base vật lý.
   - **Galesloot (2026):** Soft-Margin Comfort Shield (`0.05` đạt điểm cân bằng tối ưu trên đường cong Pareto 4 điểm).
   - **DAWN (Ma et al., 2026):** Bỏ `LayerNorm` trên mạng Actor và giám sát `critic_sens`, `val_diff`.
   - **Dodeja:** Test-time Ensemble Variance Gating (`EPI_PENALTY = 0.50`) và mở trần kênh nước nóng.
   - **BOPTEST KPI Decomposition:** Tách riêng `Comfort Regret`, `Energy Cost` và `Carbon Emission` từng bước để kiểm chứng bước thăm dò không đánh đổi comfort.
3. **World Model, Differentiable MPC & Foundation Models cho HVAC (`wm_lab/`):**
   - *The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale* (bài toán khái quát hóa zero-shot/fast-adapt giữa nhiều tòa nhà khác kích thước, vật liệu và thời tiết).
   - **MB2C** (*Model-Based Deep RL for Multi-zone Building Control*): Học động lực học bằng ensemble nhiều mạng Neural và tối ưu chuỗi hành động dài qua MPPI.
   - **DPC** (*Differentiable Predictive Control*, Drgoňa et al.) & **Gnu-RL** (Chen, Cai, Bergés): Khởi tạo Policy bằng Imitation Learning trên bộ điều khiển nền an toàn, sau đó dùng chính World Model khả vi để lan truyền ngược tối ưu chuỗi hành động theo hàm mục tiêu vật lý.
   - **Physics-Informed GNNs / Decision-Focused Learning (DFL):** Biểu diễn truyền nhiệt liên phòng (cùng nhóm AHU / lân cận tường) và tối ưu dự báo đa bước cho bài toán điều khiển.

---

## 3. Tài liệu tham chiếu kỹ thuật của nhánh Cải tiến Base (`5bde726`)

Ghi nhận đầy đủ tại [`experiment_logs/exp_overnight_20261211/reports/PROVENANCE_AND_CITATIONS.md`](../experiment_logs/exp_overnight_20261211/reports/PROVENANCE_AND_CITATIONS.md) (ASHRAE Guideline 36, nguyên lý phân rã `1/total_occupancy` và kiểm chứng độc lập trên simulator).
