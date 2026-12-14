# Generalist Building HVAC Control Across Unseen Geometries and Climates: Analytical Grey-Box Adaptation vs. Offline RL, SMDP PPO, and Neural World Models

> **Trạng thái bản thảo:** Bản thảo chuẩn cấu trúc NeurIPS tổng hợp toàn bộ kết quả thực nghiệm đã kiểm chứng đến `2026-12-11` (`ML_SBC`), kèm đánh dấu rõ các ô `[Chờ kết quả Kaggle]` cho lượt thu thập Near-Optimal Dataset đang chạy song song.

---

## Abstract

Điều khiển hệ thống sưởi, thông gió và điều hòa không khí (**HVAC**) trên nhiều tòa nhà thương mại chưa từng thấy đòi hỏi đồng thời hai năng lực: khái quát hóa qua các cấu trúc hình học/vật liệu khác nhau ($K$ máy xử lý gió AHU, $V$ phòng VAV) và tối ưu đánh đổi giữa tiện nghi nhiệt ($0.6$), chi phí năng lượng ($0.2$) và phát thải carbon ($0.2$) trong bối cảnh quan sát thiếu phần (*POMDP*: ẩn vị trí người ngồi từng phòng và trễ cảm biến `1` bước). Trong nghiên cứu này trên bộ chuẩn **NeurIPS 2026 Smart Buildings** (`6` tòa nhà $\times$ `5` chế độ khí hậu = `30` kịch bản, chu kỳ đánh giá `30` ngày = `8,640` bước), chúng tôi trình bày đối chứng thực nghiệm có hệ thống giữa bốn hướng tiếp cận: **(i) Offline Safe RL & Data Scaling** (`Data v1–v3`, `IQL-AWR`, `RationalQuadraticWarp1D`), **(ii) Hierarchical Phase-Factored SMDP PPO** (`1,369` tham số), **(iii) Neural Per-Zone World Model & Differentiable Predictive Control (`DPC`)**, và **(iv) Grey-Box Physics Adaptation** (`2R2C ARX + Online 8-Feat RLS + 5-Step MPC + Causal OccSense`). Kết quả cho thấy bộ điều khiển thích nghi vật lý `NextGen Crown v6` đạt mốc kỷ lục thực tế của nhóm **`0.00958` Kaggle Public LB** (từ mốc `~0.010` ban đầu và `0.00971` của `Crown v4`), vượt qua tất cả các biến thể học tăng cường dư (`0.00958–0.00960`) và mạng neural điều khiển trực tiếp. Giải phẫu hộp trắng chỉ ra `97.1%–97.3%` phần phạt còn lại nằm ở Energy + Carbon, đồng thời đo kiểm chứng *Afternoon Oracle* ($\ge 13\text{:}00$) chứng minh vẫn còn dư địa `+0.188` đến `+0.860`/kịch bản (trong 5 ngày) tại bài toán nhận diện phòng trống buổi chiều. Cuối cùng, chúng tôi hiệu chuẩn quy trình sinh tập dữ liệu **tiệm cận tối ưu** theo Wang et al. (`arXiv:2408.07986v1`) khắc phục hiện tượng sập quỹ đạo và bùng nổ mẫu số ban đêm, nâng tỷ lệ quỹ đạo vào vùng *sweet-spot* $\delta_\tau \in [0.03, 0.35]$ từ `0.0%` / `4.8%` lên **`83.3%`** (`0.0%` sụp đổ) để làm nền cho các thí nghiệm Offline RL có kiểm soát tiếp theo.

---

## 1. Introduction & Problem Formulation

Hệ thống HVAC thương mại là một trong những nguồn tiêu thụ năng lượng lớn nhất trong đô thị. Khác với các bài toán HVAC truyền thống huấn luyện và kiểm thử trên **cùng một tòa nhà cố định** (như *MixedUse* hoặc *DataCenter* trong Wang et al., 2024; hay *TRNSYS 3-zone* trong Xue et al., 2025), bài toán **NeurIPS 2026 Smart Buildings** yêu cầu một chính sách duy nhất (*zero-shot generalist policy*) vận hành trên các tòa nhà chưa từng thấy có kích thước, số tầng, số lượng AHU ($K \in [3, 9]$), số phòng ($V \in [30, 85]$) và thông số vật liệu vỏ tòa nhà biến thiên mạnh (`exterior_cv_conductivity` từ `0.182` đến `0.5479`, `exterior_cv_density` từ `414.8` đến `1967.2`).

### 1.1. Ràng buộc vật lý và cấu trúc POMDP
- **Không gian hành động lai (Hybrid Action):** Tại mỗi bước $\Delta t = 5$ phút, bộ điều khiển xuất `discrete_action` $\in \{0, 1\}^{K+1}$ (bật/tắt $K$ AHU và bơm nước nóng tổng) và `continuous_action` $\in [-1, 1]^{3K + 2 + 2V}$ (setpoint nhiệt độ cấp `[285, 305 K]`, áp suất tĩnh, tuần hoàn gió AHU; setpoint nước nóng `[310, 350 K]`, chênh áp bơm; độ mở van gió `damper` và van sưởi `reheat` từng phòng).
- **Bất đối xứng thiết bị & sàn thông gió:** AHU **chỉ có khả năng làm lạnh** với $T_{\text{sup}} = \min(T_{\text{mixed}}, T_{\text{setpoint}})$ (khi gió ngoài trời $<-6.8^\circ\text{C}$, setpoint làm lạnh AHU trở nên trơ); toàn bộ nhiệt sưởi đến từ cuộn `reheat` dùng nước nóng; van gió bị khóa sàn $\ge 10\%$ và tuần hoàn $\le 70\%$.
- **Hàm thưởng bất đối xứng & ẩn trạng thái chiếm dụng:**
  $$R_t = 0.6 \cdot r_{\text{cmf}, t} - 0.2 \cdot c_{\text{energy}, t} - 0.2 \cdot c_{\text{carbon}, t} \le 0$$
  Mất mát tiện nghi được chuẩn hóa theo tổng số người thực tế $N_t$, nhưng $r_{\text{cmf}, t}$ chỉ tính trên các phòng thực sự có người ngồi (`average_occupancy`), trong khi vector quan sát `obs` chỉ cung cấp tổng số người toàn tòa nhà `num_occupants`. Lệch ngoài dải comfort bị phạt tuyến tính `20%` năng suất cho mỗi `1 K` trong vùng $5\text{ K}$ đầu và tăng bậc hai khi vượt `5 K`. Ngoài ra, hệ thống có độ trễ quan sát 1 bước (`corr(counts[2:], gt_sum[:-2]) = 1.0`).

---

## 2. Related Work

- **Offline RL & Chất lượng dữ liệu cho HVAC:** Wang et al. (`arXiv:2408.07986v1`, 2024) chứng minh trên một tòa nhà cố định rằng thuật toán Offline RL (`CQL`) cần dữ liệu **cận tối ưu** có phân phối regret ratio $\delta_\tau > 0$ thích hợp thay vì 100% dữ liệu chuyên gia ($\delta_\tau \approx 0$), đồng thời mô hình hóa lịch sử quan sát $20\text{–}30$ bước giúp giảm mạnh vi phạm nhiệt độ. Tuy nhiên, bài báo cho thấy `TD3+BC` ($L_2$ BC regularization) kém tương thích hơn `CQL` trong HVAC và chưa xử lý bài toán chuyển giao sang tòa nhà lạ.
- **Điều khiển HVAC đa vùng & Phân bổ năng lượng:** Xue et al. (*Energy & Buildings 329*, 2025) dùng `GA-MADDPG` tối ưu hệ số phân bổ chi phí thiết bị trung tâm $\alpha_i$ giữa các phòng, nêu bật khó khăn mở rộng khi tách riêng bài toán sưởi/làm mát và bỏ qua biến động phòng trống.
- **Adaptation & Imperfect World Models (Lecture 13 — Ta Viet Cuong, 2026):** Tổng hợp các cơ chế chuyển miền (*DARC* — Eysenbach et al., ICLR 2021), kết hợp *BC + RL* (*TD3+BC* — Fujimoto & Gu, NeurIPS 2021; *Jump-Start RL* — Uchendu et al., ICML 2023), *Offline-to-Online* (*RLPD* — Ball et al., ICML 2023; *Policy Expansion* — Zhang et al., ICLR 2023) và học với mô hình thế giới không hoàn hảo (*MOPO* — Yu et al., NeurIPS 2020; *MOReL* — Kidambi et al., NeurIPS 2020; *VaGraM* — Voelcker et al., ICLR 2022).
- **Model-Based RL & Differentiable Control cho tòa nhà:** `MB2C` sử dụng ensemble mạng neural kết hợp lấy mẫu quỹ đạo *MPPI*; `DPC` (Drgoňa et al.) và `Gnu-RL` (Chen et al.) khởi tạo policy bằng bắt chước bộ điều khiển an toàn rồi lan truyền ngược qua mô hình động lực học khả vi.
- **Safe Offline RL nâng cao:** Soft-Margin Comfort Shield (Galesloot, 2026), bỏ `LayerNorm` trên Actor (`DAWN`, Ma et al., 2026), Ensemble Uncertainty Gating (`Dodeja`), `IQL-AWR`, `CAPS`, và `RationalQuadraticWarp1D`.

---

## 3. Methodology & Experimental Evolution

Để tránh rò rỉ dữ liệu tòa nhà (*Zero Building Leakage*), toàn bộ đánh giá tuân theo phân hoạch **Material-Balanced 3-Fold** (`Fold 0: [B1, B7]`, `Fold 1: [B2, B5]`, `Fold 2: [B4, B8]`), sử dụng **Common Random Numbers (CRN)** khi so sánh A/B và tách riêng kiểm thử ngắn hạn (`864` / `2,016` bước = 3 / 7 ngày) với kiểm thử dài hạn chuẩn thi đấu (`8,640` bước = 30 ngày).

### 3.1. Bốn nhánh phương pháp đã xây dựng và kiểm chứng
1. **Nhánh 1 — Offline Safe RL trên nền cũ (`Data v1–v3`, `Wave 0–10b`):** Học `ThermalResidualResNet` (`_free_drift` 11D/17D) ghép `RationalQuadraticWarp1D` + `IQL-AWR` + `CAPS` + `Soft-Margin Shield (0.05)` + phản thực tế $\Delta r = r_n - r_{\text{anc}}$ (khử `98.91%–99.58%` nhiễu thời tiết). Mở rộng lên `Data v3` gồm `18` tòa (`42` kịch bản, `168,840` dòng, `VIF ~ 1.00`).
2. **Nhánh 2 — Điều khiển thích nghi vật lý giải tích (`NextGen Arm 5 -> Crown v4 -> Crown v6 Base`):** Bỏ trọng số neural ở bộ giải chính để chuyển sang mô hình nhiệt `2R2C ARX`, `8-Feature Online RLS`, `CtrlY` học tốc độ gia nhiệt theo từng AHU, `5-Step Shielded MPC`, `Free-Coast 310 K`, và `Thermal OccSense` (cảm biến nhiệt nhân quả phát hiện phòng trống buổi chiều trong `NextGenCrownV6Policy`).
3. **Nhánh 3 — Hierarchical Phase-Factored RL (`SMDP Options v4/v5`):** Đóng gói theo pha (`o1_lrn`, `o2_morn/peak`, `o3_eod`, `1,369` tham số NumPy), kết hợp `CRN`, đối chứng nhánh `Gauss-Hermite 7 điểm`, và cổng an toàn `Zero-Comfort-Debt Gate`.
4. **Nhánh 4 — PyTorch World Model + `Gnu-RL Imitation + DPC` (`wm_lab/`) & Cải tiến trên Base (`exp_overnight_20261211`):**
   - Trong `wm_lab/`: chuẩn hóa tòa nhà biến thiên kích thước về ma trận phòng cố định `(V, 19)` và hành động `(V, 8)` (kèm truyền nhiệt nhóm AHU/tòa và tương tác `cool_drive`, `heat_drive`), train `ZoneWorldModel` trên GPU với curriculum đa bước `H = 4 -> 8 -> 12` (`60` phút), rồi pre-train `PerZoneAHUPolicyNet` theo `Crown v6` (`Gnu-RL Imitation`) và fine-tune qua đạo hàm World Model (`DPC`).
   - Trong nhánh cải tiến Base (`5bde726`): căn đúng độ trễ `applied[-2]`, đo *Afternoon Oracle*, xây bộ lọc Bayes bảo toàn tổng $\sum_z \hat{n}_{z,t} = N_t$ (`_causal_occ_empty_probs`), và thử nghiệm thu hồi `+70 W` (`BranchA_Final_v1`).

---

## 4. Empirical Results & Failure Analysis

### 4.1. Bảng tiến độ toàn dự án

| Phiên bản | Phương pháp chính | Đánh giá Local (OOF / CRN) | Kaggle Public LB | Kết luận |
|---|---|---|---:|---|
| `EmptyDayConsistentPolicy` | Vật lý Wave 0 | `864s = -5.0692` (`30` scens) | `~0.01000` | Mốc khởi đầu |
| `Wave 1 / Wave 3` | `ThermalResNet` + `IQL-Warp` | `864s = -4.9062` / `-4.8954` | **`0.00997`** | Thắng Base cũ `6/6` tòa |
| `NextGen arm5` + `RL v3` | `2R2C ARX` + `35D Param-IQL` (`Data v3`) | `2016s = -12.2830` / `-12.2673` | **`0.00984`** | Lỗi phân phối & gain nhỏ |
| `NextGen Crown v4` | `+ CtrlY + 8-Feat RLS + 5-MPC` | `2016s = -12.0703` / `30d = -70.0733` | **`0.00971`** | Bước nhảy lớn thứ hai |
| **`NextGen Crown v6 Base`** | **`+ Thermal OccSense` (`0` RL)** | Fold 1 `2016s = -9.6974` (`+0.0252` vs `v4`) | **`0.00958`** *(Anchor nhóm)* | **Mốc ổn định cao nhất của nhóm** |
| `Crown v6 + SMDP v5 / ModeStep` | PPO theo pha / đóng băng `model_error` | Fold 1 `-9.6949`; `30` scens `+0.00977` | `0.00958` → **`0.00960`** | Overfit `Fold 1` / outlier `B1` |
| `Per-AHU DeepFreeze` (`285f552`) | Bù sáng sớm `OAT < -10°C` | `B2/fb2 +0.2253` vs **`B1/fb1 -0.1315`** | *(Gate giữ Zero-Init)* | Đánh đổi giữa 2 tòa lạnh |
| `BranchB_CleanSlate_v1` (`5bde726`) | Viết mới hoàn toàn bằng NumPy | Canary `8x7d = -7548.85` (`0/8`) | — | Loại ngay do thiếu điều phối tải thấp |
| `BranchA_Final_v1` (`5bde726`) | `occ_min_samples=4 + tau_rev=0.45 + gamma_occ` | Canary `+0.01499`; `30x7d +0.00005`; `3x30d -0.19240` | *(FAIL Gate 1, 0-submit)* | Thu hồi `tau_rev=0.45` gãy Tuần 2–4 |
| `BranchA_Abl_noRev` (`5bde726`) | Tắt thu hồi (`tau_rev=999.0`) | Canary `8x7d = +0.09169` (`8W/0L`) | — | Nền tảng dẫn tới `CleanV3_Comp2` |
| `Crown v7 OccRelax6` (`4589337`) | Nới standby trống `3 K -> 6 K` (`0` RL) | `30x30d: 0.00666206 -> 0.00666018` (`7W/23T/0L`) | *(Chưa submit)* | Tiết kiệm `-124.1 kWh` gas (chủ yếu `B7, B1`) |
| **`CleanV3_Comp2`** (`c992780`) | `H1 moved>=2 + H3 flow-return + H4 precond` (`0` RL) | **`18x30d +0.20419` (`13/5`), `12x30d OOD +0.32619` (`9/3`)** | *(Ước tính `-0.0000236` LB)* | Vượt chuẩn trên cả `2` tòa `ASHP` lạ; còn yếu ở nóng |

*(Tham chiếu công khai trong tài liệu nhóm: `nmindui` / `vietnguyen1004` = `0.00953`, `elreyleon` = `0.00946`.)*

### 4.2. Kết quả World Model (`wm_lab/`) và đối chứng trên tòa unseen (`Fold 1: B2, B5`)
- **Độ chính xác dự báo của `ZoneWorldModel` (`fold1_v2_wm.pt`):** Trên 2 tòa nhà hoàn toàn chưa thấy (`1,416,960` mẫu phòng), sai số dự báo 1 bước (`5 phút`) đạt `MAE = 0.1137°C` (`R² = 0.322` trong dải vận hành mượt của `Crown`), sai số rollout vòng kín **12 bước (`60 phút`)** giảm từ `0.8615°C` (Epoch 1) xuống **`0.1958°C` (`RMSE = 0.3885°C`)**, và nhánh Energy+CO2 *DeepSets* đạt **`R² = 0.960`**.
- **Kết quả điều khiển thực chiến (`600` bước CRN trên simulator thật):**
  - `phoenix_6` (`B2`): `PIDWaterReset = -41.592`, `DPC_Imit_Only = -25.793`, `DPC_FineTuned = -41.857`, **`Crown_v6_Base = -4.030`**.
  - `fairbanks_2` (`B2`): `PIDWaterReset = -86.608`, `DPC_Imit_Only = -409.440`, `DPC_FineTuned = -399.641`, **`Crown_v6_Base = -12.204`**.
  - `denver_3` (`B5`): `PIDWaterReset = -10.731`, `DPC_Imit_Only = -39.880`, `DPC_FineTuned = -35.589`, **`Crown_v6_Base = -2.161`**.
- **Giải thích khoa học (Negative Result):** Dù `PerZoneAHUPolicyNet` bắt chước `Crown` đạt `ContMAE = 0.0468` và độ chính xác bật/tắt AHU `98.4%` trên tập Val, sai số `0.114°C` của mạng Neural tĩnh vẫn lớn hơn ~`10×` so với mô hình vật lý thích nghi online `Lag-Aligned 2R2C` (`0.004–0.011°C` MAE trong `oof_ml_metrics.json`), và phép `mean-pool` trên tòa `85` phòng làm mờ tín hiệu của vài phòng góc đóng băng khiến bơm không bật ở `fairbanks_2`.

### 4.3. Kết quả kiểm toán & kiểm chứng tập dữ liệu Near-Optimal V3 (`arXiv:2408.07986v1`)

| Tập dữ liệu | Chính sách tham chiếu $r_{\text{opt}}$ | Mean $\delta_\tau$ | Vùng chuẩn `[-0.05, 0.35]` | Sụp đổ (`>0.50`) | Nhận xét & Kiểm chứng học |
|---|---|---:|---:|---:|---|
| **`Data v3`** (`42` eps explore) | `EmptyDay` (`~0.010`) | `+0.0119` | `4.8%` (`[0.03..0.15]`) | `0.0%` | Quá sát Anchor; `32.9%` block `1h` ban đêm nổ mẫu số |
| **`wm_lab v2`** (`20` eps explore) | `Crown v6` (`0.00958`) | `+1.3612` | `0.0%` | `100.0%` | Bơm nhiễu mọi bước làm sập; `cmf_err=0.8126`, `next_t_err=6.48°C` |
| **Pilot-6 đầu (`disc=0.08, hold=3`)** | `Crown v6` (`0.00958`) | `+0.1939` | `83.3%` | `12.5%` | `3` ca lật bơm gây sụp; phát hiện lỗi khóa `VAV_*` vs `room_*` |
| **`Near-Optimal V3 Pilot-6` (`27D/9D, OU rho=0.80, disc=0.025, hold=2`)** | `Crown v6` (`0.00958`) | **`+0.0795`** | **`100.0%`** | **`0.0%`** | `cmf_err=1.19e-7`, `next_t_err=0.0`; `H=24` Critic `Pearson 0.8763` (vs `H=1` `0.7980`); `denver_3 AWR -15.763` |
| **Full 3-Fold 7 ngày (`150` eps, Kaggle)** | `Crown v6` (`0.00958`) | `[TBD]` | `[TBD]` | `[TBD]` | Đồng bộ tại [`run_near_optimal_kaggle.ipynb`](wm_lab/run_near_optimal_kaggle.ipynb) (`steps=2016`) |

---

## 5. Discussion: Khoảng trống thật & Hướng hoàn thiện

1. **Giải phẫu vị trí mất điểm (`audit.py` + `discovery_metrics.json`):** `97.1%–97.3%` phần lỗ của `Crown v6 Base` là Energy+Carbon (`2.7%–2.9%` Comfort). Ở vùng nóng (`phoenix_6`), nhiệt độ trung bình giờ làm đã bám trần `23.74°C / 23.9°C`, không còn biên nới comfort vào phòng có người. Mỏ vàng thật nằm ở **nhận diện phòng trống buổi chiều ($\ge 13\text{:}00$)** (`Afternoon Oracle +0.188..+0.860`/5 ngày, nơi `CleanV3_Comp2` vừa ghi nhận `+0.20419` trên `18x30d` và `+0.32619` trên `12x30d OOD`).
2. **Bài học cho Offline RL trong HVAC (`validate_dataset_v3.py`):** Dùng `TD(0)` thô trên chu kỳ ngày–đêm làm trọng số AWR lệch `90x` nghiêng về ban đêm (`OFF`); cần lợi thế phản thực tế cùng bước `CRN`, `max+mean pooling`, cửa sổ lịch sử $H=24$, và đủ cả `5` khí hậu trong mọi Fold huấn luyện.
3. **Bước chạy tiếp theo:** Chạy [`wm_lab/run_near_optimal_kaggle.ipynb`](wm_lab/run_near_optimal_kaggle.ipynb) bản V3 (`2,016` bước, ~25 phút CPU) để thu trọn bộ `near_opt_v3_all30_s2016.npz` phục vụ huấn luyện và đối chứng 3-Fold hoàn chỉnh cho toàn nhóm.

---

## References

1. Wang, J., Li, L., Liu, Q., & Yang, Y. (2024). *Experimental evaluation of offline reinforcement learning for HVAC control in buildings.* `arXiv:2408.07986v1`.
2. Xue, W., Jia, N., & Zhao, M. (2025). *Multi-agent deep reinforcement learning based HVAC control for multi-zone buildings considering zone-energy-allocation optimization.* Energy & Buildings, 329, 115241.
3. Ta Viet Cuong (2026). *Lecture 13: Adaptation and Data Scaling in RL* (Eysenbach et al. ICLR 2021 `DARC`; Fujimoto & Gu NeurIPS 2021 `TD3+BC`; Ball et al. ICML 2023 `RLPD`; Zhang et al. ICLR 2023 `Policy Expansion`; Yu et al. NeurIPS 2020 `MOPO`; Kidambi et al. NeurIPS 2020 `MOReL`; Voelcker et al. ICLR 2022 `VaGraM`).
4. Chen, B., Cai, Z., & Bergés, M. *Gnu-RL: A Precocial Reinforcement Learning Solution for Building HVAC Control Using a Differentiable MPC Policy*; Drgoňa et al. *Differentiable Predictive Control (`DPC`)*.
5. `exp_overnight_20261211` Provenance & Citations ([`PROVENANCE_AND_CITATIONS.md`](experiment_logs/exp_overnight_20261211/reports/PROVENANCE_AND_CITATIONS.md)).
