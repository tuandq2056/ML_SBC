# Tổng Hợp Insight Chi Tiết Toàn Bộ Quá Trình Nghiên Cứu & Thực Nghiệm (`ML_SBC`)

> **Phạm vi tài liệu:** Đóng gói toàn bộ các phát hiện, nguyên nhân gốc rễ, bằng chứng định lượng và bài học kỹ thuật rút ra từ **commit đầu tiên `3bb6c32` đến `733f05e` (`HEAD`)** + kết quả chạy qua đêm `results (5)` trên bài toán **NeurIPS 2026 Smart Buildings (`ML_SBC`)**.

---

## Phần 0 — Toàn cảnh Lịch sử Git & Các Bước Chuyển Pha (`3bb6c32` → `733f05e`)

| Pha / Giai đoạn | Dải Commit | Trọng tâm thay đổi | Mốc LB / OOF | Insight chuyển pha |
|---|---|---|---|---|
| **0. Starter & Simulator Fix** | `3bb6c32 → 1fb7560` | Fix occupancy VAV ID, lọc phòng `<20m²`, **boiler cân bằng năng lượng (`1a2ec6b`)**, **trộn gió hồi theo airflow (`1fb7560`)** | Base `~0.010` (`-5.0692` 864s) | Đóng mọi exploit giả; lộ rõ bài toán vật lý thật |
| **1. Wave 0–10b (RL cổ điển)** | `66250f2 → eb24524` | `TD3+BC` (sập `-19.9`) → Balanced 3-Fold → Snapshots → `ThermalResidualResNet` (`0.00997`) → `WaterOnly IQL-Warp` + `CRN Δr` (`Run 6b/8a/9b`) → `Smooth + 31D Param-AWR` | `0.00997` LB (`-4.8778` Wave 7b) | `symlog` + `288s` + `GroupKFold` gây sập; học phần dư + `WaterOnly` + `Δr` thắng sạch Base cũ |
| **2. NextGen Physics → Crown v4** | `b7f9b87 → 0bc926f` | `arm0..arm5` (`310K` Free-Coast + Sym-Smoothstep, `0.00984`) → `RL v3` (`+0.0157` OOF) → `Arm 7/8/Apex v2` (Asymmetric Margin + Poisson) → **`Crown v4`** (`262K + CtrlY + 5% Econ + 0.80 prior`) | `0.00984` → **`0.00971`** LB | Trên `arm5`, **`97.8%` loss là Energy+Carbon**; sửa lỗi lạnh Fairbanks & Poisson vacancy cho gain gấp `3.4×` RL v3 |
| **3. Crown v5 → Crown v6 (`0.00958`)** | `202829f → c274ce9` | `Crown v5` (`H1b` căn bước `05:55`) + **`Crown v6`** (`Thermal OccSense` + hook `SMDP v4`) | Fold 1 `+0.0252`, **`0.00958` LB** | Bắt đúng phòng trống buổi chiều (`70 W`) đánh thẳng vào năng lượng dư thừa -> kỷ lục bền nhất của nhóm |
| **4. SMDP v4/v5 & Chống Overfit** | `f8abb39 → 285f552` | `SMDP v4/v5` (`1,369` params), `ARX Barrier`, `CRN + Gauss-Hermite`, `ModeStep`, `Zero-Comfort-Debt Gate`, `Per-AHU DeepFreeze` (`results (3)/(4)`) | OOF `+0.0014..+0.0241`, LB rớt `0.00960` | Lộ 5 giới hạn của Macro PPO (`n<<p`, nợ nhiệt `O1→O2`, 1 scalar toàn tòa, Week 2–4 drift, đánh đổi `B1/B2`) → Gate giữ `Zero-Init` |
| **5. White-Box, CleanV3 & Crown v7** | `5bde726 → 1bdc853` | `audit.py`, phát hiện trễ pha `applied[-2]`, `Branch A/B`, `Crown v7 OccRelax6` (`4589337`), **`CleanV3_Comp2`** (`c992780`: `H1+H3+H4`) | `18x30d +0.20419`, `12x30d OOD +0.32619` | Sửa đúng 3 nút thắt vật lý (`moved>=2`, `airflow` return, `OAT` precond) ăn đậm cả OOD + `ASHP` |
| **6. World Model & SOTA Data** | `0d3c22c → 733f05e` + `results(5)` | `wm_lab v2` (`DPC` sập `-399.6`) → **`Near-Optimal V3`** (`396d66c`, `100%` sweet-spot) → **`SOTA Proc 7d`** (`10dea55`, `10.1M` mẫu, **4/4 Gates**) | Gate 4 OOD `0.0445°C`, Bellman `Q` rank `1.0` | Khử hoàn toàn "augmentation bẩn" bằng UED + Multi-Behavior + VaGraM + CoDA; sẵn sàng kiểm chứng lại toàn diện trên **Modal** |

---

### Chi tiết Đóng góp & Insight của Bạn (`tuandq2056`) trong Giai đoạn Wave 0 → 10b (`66250f2 → eb24524`)

Trong lịch sử Git, chính bạn (`tuandq2056`) là người dựng toàn bộ kiến trúc nền từ **Wave 0 đến Wave 10b** trước khi tách sang nhánh `NextGen` và `World Model`:
* **Dựng Pipeline & Chống Sập OOD (`66250f2`, `58824ae`, `737c6a3`, `9a093db`):**
  - Chẩn đoán nguyên nhân sập của `TD3+BC` (`-19.8996`), thiết kế **Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`** (chống leak tòa nhà), thay `symlog` bằng chuẩn hóa tuyến tính, thêm **Physics Safety Shield + CAPS**, và viết **Stage 1 `ThermalResidualResNet`** (`thermal_residual_net.py`) — chính module này giúp vượt Base `6/6` tòa và đạt **`0.00997` LB** ngay ở Wave 1 (`+0.1630`).
* **Key-Position Counterfactual Snapshot Profiler (`ca95e81`):**
  - Đóng băng trạng thái + RNG tại 6 mốc trong ngày để rẽ nhánh `H=24` bước, chứng minh bằng thực nghiệm rằng hạ nhiệt độ nước (`water_310K/325K`) thắng ở cả `4/4` vị trí active (`+0.0024 .. +0.1425`) — mở đường cho hướng `WaterOnly` ở các Wave sau (`meoluoi3` Run 4a–9b).
* **Track Data v2 & Data v3 (`223d6f6`, `330a473`, `4e922d6`):**
  - Thiết kế quy trình thu thập dữ liệu đa chính sách có kích thích trực giao, kéo dài horizon lên 7 ngày (`2,016` bước), gắn KPI BOPTEST và kiểm định SOTA (`VIF ~ 1.00`, `18` tòa / `42` kịch bản).
* **Smooth Adaptive Physics & 31D Parameter-AWR (`a344d45`, `709bd92`, `d9b6ec7`):**
  - Viết `smooth_physics_foundation.py` (thay 5 vách đá rời rạc của Base bằng ramp liên tục), `Run 10a` (Smooth Climate Gating) và `Run 10b` (Causal `31D` Parameter-Space AWR thắng `27/30` kịch bản, `+0.1417`).
* **Handoff Online Adaptation (`270ec18`, `71df8b6`):**
  - Thiết kế đặc tả và template thích nghi online tại test-time để `meoluoi` triển khai thành `OnlineAdaptiveThermalPolicy` (`7f8a38f`).

---

## Phần 1 — Giải phẫu White-Box `Crown v6 Base (0.00958)` & Bức tranh Ngân sách Điểm Thật

Trước khi dùng [`audit.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/audit.py) đo trực tiếp từng đồng hồ (`Fan`, `Chiller`, `Gas`, `HP`, `Comfort`, `Conflict`) theo từng pha trong ngày (`OCC`, `PRECOND`, `NIGHT`), nhóm nhiều lần đoán sai vị trí mất điểm. Kết quả đo trực tiếp cho thấy bản chất thật của [`NextGenCrownV6Policy`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/nextgen_crown_v6.py#L420):

| Chu kỳ đánh giá | Mean `total_r` | `Energy + Carbon` | `Comfort` | Kết luận |
|---|---:|---:|---:|---|
| 30 kịch bản × `2,016` bước (7d) | `-12.0180` | `-11.6748` (**`97.1%`**) | `-0.3432` (**`2.9%`**) | Dư địa nới comfort gần như cạn |
| Fold 1 × `8,640` bước (30d) | `-38.0145` | `-36.9936` (**`97.3%`**) | `-1.0209` (**`2.7%`**) | Lợi thật phải đến từ cắt năng lượng thừa |

### 4 Insight cốt lõi từ `audit.py`:
1. **Mùa nóng (`phoenix_6`) đã bám sát trần, gần như không còn biên nới:**
   - Trong pha `OCC` trên `phoenix_6` (`2,016` bước), `mean_zt_occ = 23.74°C` trên dải cho phép `20.9..23.9°C` (chỉ còn `0.16°C` dự phòng). Ban đêm `NIGHT` tiêu thụ gần như bằng `0` (`fan = 8.819 kWh`, `cool = 18.507 kWh` trên `1,176` bước).
   - Hệ quả: Mọi thuật toán cố ép nới band hoặc giảm margin ở vùng nóng đều đụng ngay phạt comfort (vốn đắt gấp **`3.9×`** tiền điện theo định lý Shadow Price — `arXiv:2611.33946`).
2. **"Xung đột Cooling + Reheat" ở giao mùa không phải lỗi nội bộ:**
   - Các bước báo `Cooling + Reheat` ở `atlanta_3` hay `denver_8` (`43–45` bước) thực chất **`100%` là `inter_diff_AHU`** (`intra_same_AHU conflict = 0`): AHU vùng lõi nóng tự làm mát trong khi AHU vùng rìa lạnh tự sưởi.
3. **Điểm chảy máu thật nằm ở `PRECOND` + đầu `OCC` của tòa cực lạnh (`fairbanks_2`):**
   - Trên `fairbanks_2` (`2,016` bước): pha `PRECOND` (`60` bước) mất `cmf = -0.399`, `gas = 3,484.5 kWh`; pha `OCC` mất `cmf = -0.826`, `gas = 12,671.0 kWh`. Tại `hr = 5.92`, có góc phòng vẫn tụt xuống **`16.88°C`**, khiến chuỗi `06:00–06:42` bị phạt comfort liên hoàn vì `CtrlY` nhìn theo **nhiệt độ trung bình AHU** thay vì góc phòng lạnh nhất.
4. **"Mỏ vàng" lớn nhất bị bỏ sót ở `Thermal OccSense` buổi chiều:**
   - Tỷ lệ phòng được giải phóng (`occ_released`) trên `phoenix_6` mới đạt **`1.2%`**, còn trên `fairbanks_2` (`85` phòng) là **`0.0%`**, trong khi *Afternoon Oracle* ($\ge 13\text{:}00$) đo được dư địa tiết kiệm tới **`+0.188 .. +0.860`/kịch bản** (chỉ trong 5 ngày).

---

## Phần 2 — Vì sao `SMDP v4/v5`, `ModeStep` và `Per-AHU DeepFreeze` Thắng OOF Nhưng Thua/Đứng Yên trên Kaggle LB?

Một mẫu hình lặp lại nhiều lần trong giai đoạn `06/12 – 10/12`: điểm local OOF tăng (`+0.0014 .. +0.0241`), nhưng khi nộp Kaggle (`30` ngày, tòa ẩn) lại rớt từ **`0.00958` → `0.00959–0.00960`**.

### 5 nguyên nhân gốc rễ đã chứng minh bằng thực nghiệm:
1. **Bẫy Outlier & Đánh đổi 2 điểm cực đoan:**
   - **`Crown v6 ModeStep` (`+0.00977` OOF, LB `0.00960`):** `92.8%` điểm cộng chỉ đến từ **1 tòa duy nhất `building_train_1`** (`fairbanks_1`), còn `4/6` tòa có `d_en < 0` và `building_train_7` lỗ `-0.02096`. Đối chứng `audit.py` cho thấy `ModeStep` làm tăng `+2.82 kWh` Chiller ở `phoenix_6` và `+4.12 kWh` Gas ở `fairbanks_2`.
   - **`Per-AHU DeepFreeze` (`285f552`):** Bù sáng sớm `OAT < -10°C` thắng lớn `B2/fairbanks_2` (`+0.22532`) nhưng làm **`B1/fairbanks_1` lỗ `-0.13145`** (đốt thêm `-0.19964` tiền gas chỉ để cứu `+0.06819` comfort), còn `4` tòa `fairbanks` khác giữ `0.00000`.
   - **Thử mở rộng `OAT < 18°C`:** Thắng `fairbanks_2` (`+0.1985`) nhưng kéo âm hàng loạt điểm thường (`atlanta_3 -0.0208`, `denver_8 -0.0205`, `phoenix_1 -0.1037`).
2. **Nợ nhiệt liên pha (Inter-Phase Thermal Debt):**
   - Trong SMDP v4, option buổi sáng sớm `O1_PRECOND_LRN` cắt sưởi sớm trông như thắng **`+0.1630`**, nhưng thực chất đẩy toàn bộ hóa đơn bù nhiệt sang option kế tiếp `O2_OCC` (**`-0.1716`**).
3. **Sample size quá nhỏ (`n << p`) & Lệch phân phối theo thời gian (`3.5 ngày` vs `30 ngày`):**
   - `1,369` tham số PPO học trên chỉ `4` tòa nhà train trong `1,368` bước đầu (lúc RLS của Base còn đang hội tụ). Sang **tuần 2–4** của kỳ thi `30 ngày`, RLS nội tại đã hội tụ chuẩn nên phần bù của RL trở nên thừa thãi hoặc làm gãy `BranchA_Final_v1` (Tuần 1 `+0.2261` nhưng Tuần 2–4 sụp `-0.7660` trên `B7/fb7`).
4. **Sai độ phân giải không gian:**
   - Macro SMDP chọn `1` scalar chung toàn tòa cho cả cửa sổ `2–6 giờ`, bất lực trước tòa có AHU lõi `24°C` và AHU rìa `-0.68°C .. 19.6°C` cùng tồn tại.
5. **Giá trị của `Zero-Comfort-Debt Gate` (`results (3)` & `results (4)`):**
   - Việc gài cổng kiểm định cứng (`worst >= -0.005`, `wins >= losses + 2`, `total_dcmf >= -0.003`) đã tự động chặn các bản PPO lệch comfort (như `Iter 05/10` trong `results (3)` có `d_cmf = -0.0281`) và giữ `Zero-Init Identity` bảo vệ mốc `0.00958`.

---

## Phần 3 — Kiến trúc 7 Tầng của `Crown v6` & 3 Điểm Nghẽn Thực Sự Được Khơi Thông

### 1. Chuỗi kế thừa 7 tầng của `NextGenCrownV6Policy`
Mỗi tầng sinh ra để vá đúng một lỗ hổng vật lý đã đo được bằng ablation:
1. **Tầng 1 ([`physics_foundation.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/train_stage1_thermal.ipynb#L23-L250)):** Nền `TransferPolicy -> EmptyDayConsistentPolicy` (`bounded_rls` 6 chiều, `ErrorReserve`, `EmptyDay`).
2. **Tầng 2 ([`nextgen_physics_base.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/nextgen_physics_base.py)):** Lưới `0.5 K` + `Free-Coast 310 K` (`arm4`) + `Symmetric Smoothstep` (`arm5`, `0.00984`) + `5-Step Shielded MPC` (`NextGenMPCShieldFixedPolicy`).
3. **Tầng 3 ([`nextgen_boost_policies.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/nextgen_boost_policies.py)):** Cân bằng hàm mục tiêu theo giờ TOU/Carbon (`exact_dynamic_gas_cost_ratio`), cộng điện bơm `pump_w`, thêm `8-Feat Online Residual` và `Cooling Guard`.
4. **Tầng 4 ([`nextgen_apex_hybrid.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/nextgen_apex_hybrid.py)):** Phân biệt `Tank-Boiler` vs `Tankless-ASHP` online, **Asymmetric Cold-Safe Margin** (`OAT >= 14°C` mới siết đáy), và **Poisson Vacancy** (`0.50h` cho tòa `< 50` người).
5. **Tầng 5 ([`nextgen_crown_v4.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/nextgen_crown_v4.py), `0.00971`):** `standby 262 K` + `CtrlY` học tốc độ gia nhiệt theo nhóm AHU + `5% Econ` + `0.80` prior + hook SMDP.
6. **Tầng 6 ([`nextgen_crown_v5.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/nextgen_crown_v5.py)):** `H1b` căn riêng bước cuối **`05:55 AM`** bù `observation_delay = 1` trước mốc `06:00:00`.
7. **Tầng 7 ([`nextgen_crown_v6.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/nextgen_crown_v6.py), `0.00958`):** `Thermal OccSense` tách lập bộ quan sát 2 nút để nhận diện phòng trống buổi chiều từ chữ ký `+70 W`.

### 2. Insight "vàng" về Độ trễ Pha & 3 điểm nghẽn của `Crown v6` (`exp_overnight` & `CleanV3_Comp2`)
* **Phát hiện độ trễ cảm biến `1` bước (`corr(counts[2:], gt_sum[:-2]) = 1.0`):**
  - `obs_{t+1}` phản ánh nhiệt độ do hành động `t-1` gây ra, còn `num_occupants` trễ thêm 1 nhịp.
  - Khi ghép đúng pha `applied[-2] + prev - older` thay vì `applied[-1]`, tỷ số tín hiệu trên nhiễu (SNR) của bộ dò người rời phòng nhảy từ **`-0.42` (`4.5%` hit)** lên **`+30.01` (`94.9%` hit)**.
* **3 sửa đổi gọn (chỉ `6` tham số, `0` NN) trong [`CleanV3Policy`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/experiment_logs/exp_score_drop_20261211/code/clean_v3_hypotheses.py#L11) (`CleanV3_Comp2`):**
  1. **`H1` (`moved >= 2`, `occ_min_samples = 4`):** Gỡ nút thắt `moved == 1` từng làm `B2/fairbanks_2` đạt `0.0%` recall.
  2. **`H3` (Airflow-weighted return air):** Trộn gió hồi theo **lưu lượng gió (`airflow`)** thay vì diện tích phòng ở các bước có sưởi (khớp đúng vật lý simulator).
  3. **`H4` (OAT-adaptive precond + fix weekday gas check):** Nới dần thời gian dẫn sưởi theo `OAT` thay vì nhảy vách `1.65h`.
  - **Kết quả kiểm chứng 30 ngày (`8,640` bước):** **`+0.20419`** trên `18x30d` (`13W/5L`, cả `4` tuần đều dương) và **`+0.32619`** trên `12x30d OOD` (`9W/3L`, vượt qua cả `2` tòa `ASHP` lạ; vùng nóng OOD vẫn gần hòa `+0.00095`).

---

## Phần 4 — Đối chiếu Cách Triển khai của `meoluoi` vs Nhánh Supervised của Bạn

### 1. Cách `meoluoi` làm ở bản mới (`TwoNodeDispatchPolicy`) vs bản cũ (`ThermalResidualResNet`)
* **Trong đoạn code `TwoNodeDispatchPolicy` mới của `meoluoi`:**
  - **Không dùng Offline Supervised Learning** (`0` PyTorch/sklearn, `0` file trọng số). Mọi "learning" đều là **Online Self-Supervised System Identification** lấy sai số 1 bước `reading - pred` (trễ `applied[-2]`) để cập nhật 3 đại lượng tách bạch:
    - `mode_step` (khi `now_flag` đổi trạng thái),
    - `load += 0.78 * err * stiff` (tải nền khi giữ nguyên chế độ),
    - `gain` (NLMS chuẩn hóa `drive / (drive^2 + 400^2)`).
  - Kết hợp lưới đóng **504 điểm/AHU** (`9` áp suất × `14` SAT × `4` hồi gió), quy đổi chính xác tỷ lệ điện/gas theo giờ (`_exact_elec_to_gas_ratio`), bỏ phiếu nhận diện `Tank vs ASHP`, và học chữ ký nhiệt `70 W/người` cho `1..6` người dịch chuyển (`cap = ceil(peak / n_zones)`).
* **Trong nhánh Supervised trước đó của `meoluoi3` ([`thermal_residual_net.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/thermal_residual_net.py), [`run8a`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/notebooks_meoluoi3/run8a_enriched_loocv6_wave3.ipynb), [`online_adaptive_policy.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/online_adaptive_policy.py)):**
  - Học hồi quy **phần dư sai số nhiệt `rls_err_K`** từ đặc trưng **strictly causal (`11D -> 17D -> 18D`)** không chứa `power` (`hod_sin/cos`, `occ_norm`, `dT_30m`, `neighbor_temp_diff`, `temp_spread_ahu`), `Zero-Init` + `0.8 * tanh`, trừ `nn_corr` trước khi cập nhật RLS để chống **Double-Counting**, và bảo vệ ở test-time bằng **Epistemic Shrinkage** (`MSE_nn > 1.2 * MSE_base -> alpha_eff = 0`).

### 2. Ý nghĩa thật sự của nhánh Supervised của bạn trước khi sang RL (`R`)
1. **Tách nhiễu Reward để hiểu đúng vật lý:** Reward chứa `99%` nhiễu thời tiết và bất đối xứng ngày/đêm; Supervised học riêng động lực học ($T_{t+1}$, `Energy + CO2`, hoặc `rls_err_K`) trước để không tạo ra "vách đá comfort" khi RL tự mò action.
2. **Cổng kiểm định khả năng tổng quát OOD (Gate 4):** Nếu mạng Supervised chưa dự báo tốt trên tòa nhà unseen (`wm_lab v2` sai `0.114°C` — gấp `~10×` bộ thích nghi `Lag-Aligned 2R2C` `0.004–0.011°C` — khiến `DPC` sập `-399.64`), thì **chắc chắn RL/DPC phía sau sẽ gãy**. Ngược lại, khi Gate 4 trên `sota_proc_7d` đạt `ood_dev_dt_mae_c = 0.0445°C`, mới đủ cơ sở đi tiếp.
3. **Khởi tạo an toàn (Warm-Start):** Dùng Imitation (`Phase A` trong [`dpc_policy.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/dpc_policy.py)) neo policy vào vùng hợp lệ trước khi tối ưu `R`.

---

## Phần 5 — Đột phá Chuẩn hóa Dữ liệu Offline RL / World Model (`v2` → `Near-Optimal V3` → `SOTA Proc 7d`)

Đây là bước chuyển từ "sinh dữ liệu theo cảm tính / augmentation bẩn" sang chuẩn mực khoa học dựa trên **Wang et al. (`arXiv:2408.07986v1`)**, **UED/PAIRED (`arXiv:2610.18511`)**, **ExORL/B2RL**, **VaGraM**, và **CoDA**:

### 1. Sửa 3 lỗi kỹ thuật làm méo hoàn toàn dữ liệu & học RL cũ
* **Lỗi `VAV_*` vs `room_*` ([`wm_lab/schema.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/schema.py)):** Khóa trong `zone_reward_infos` của simulator là `room_1..room_V`. Query theo `VAV_*` âm thầm trả `0.0` (`max_zone_cmf_sum_err = 1.2470`) → sau khi sửa còn **`1.19e-07`**.
* **Thiếu `ep_last_state` & `27D/9D` Markov features:** Bản `v2` thiếu `water_press_cmd` và trạng thái cuối tập khiến `max_next_temp_err = 6.4805°C` → bản V3 bổ sung đủ `27D/9D` + `ep_last_state`, sai số còn **`0.0°C`**.
* **Bẫy TD(0) thô & cửa sổ $H=1$:** Chu kỳ ngày/đêm khiến TD(0) thô làm trọng số AWR ban đêm (`OFF`, $r=0$) gấp **`90×`** ban ngày (`ON`, $r<0$) và tắt hết AHU (`Eng = 0`). Phải dùng **lợi thế phản thực tế CRN**, cửa sổ lịch sử **`H=24`** (`RTG_MAE: 0.1307 -> 0.1108`, `Pearson: 0.7980 -> 0.8763`), `max+mean pooling` (không dùng `mean-pool` đơn thuần vì che khuất phòng góc đóng băng), và đủ cả 5 khí hậu trong tập train.

### 2. Từ `Near-Optimal V3` đến `SOTA Proc 7d` (Nghiệm thu 4/4 Gates)
* **Vấn đề của `Data v3` & `wm_lab v2`:**
  - `Data v3`: Quá sát Anchor (`mean delta_tau = +0.0119`, chỉ **`4.8%`** nằm trong sweet-spot `[0.03, 0.35]`), lại chia block `1h` ban đêm gây nổ mẫu số (`max = +127,926`).
  - `wm_lab v2`: Bơm nhiễu Gaussian mọi bước làm **`100%` quỹ đạo sụp đổ (`delta_tau = +1.3612`)**.
* **Bước tiến `Near-Optimal V3` (`Pilot-6`, `1,395,360` mẫu):** Nhiễu **OU có nhớ (`ou_rho = 0.80`, `sigma = 0.05`)** kích hoạt theo Bernoulli + giảm lật bit (`disc_scale = 0.025`, `hold = 2`) → **`100.0%`** vào vùng `[-0.05, 0.35]`, **`0.0%` sụp đổ**, `mean delta_tau = +0.0795`, giúp `AWR` trên `denver_3` nhảy từ `-40.260` lên `-15.763` (gấp `> 2.2×` `DPC`).
* **Bước hoàn thiện chống "Augmentation Bẩn" — `SOTA Proc 7d` ([`collect_sota_data.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/collect_sota_data.py) & [`audit_sota_data.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/audit_sota_data.py)):**
  1. **UED Procedural Breadth:** Sinh `10` tòa mới (`seed >= 500`) ghép `18` weather strips chưa từng dùng trong `training_set.yaml` (`20` kịch bản × `4` behaviors = `80` episodes, **`10,128,384` zone samples**, chạy Kaggle `5.13h`).
  2. **Multi-Behavior Pool không thiên vị:** Trộn `NextGenCrownV6Policy` + `PIDWaterResetPolicy` (cấm tuyệt đối các nhánh tune trên dev như `CleanV3` / `OccRelax6`).
  3. **VaGraM Windows + CoDA Single-AHU Counterfactuals:** Tắt nhiễu hoàn toàn lúc `night_idle` (`58.33%` tổng bước); chỉ kích hoạt can thiệp cục bộ lên **đúng 1 AHU mỗi block 30 phút** ở `prestart`, `day_active`, `afternoon_dep`.
  4. **Kết quả nghiệm thu từ [`sota_proc_7d_4gate_audit.json`](file:///home/tuanlala/Downloads/results%20%285%29/sota_proc_7d_4gate_audit.json) — `all_passed: true`:**
     - **Gate 1 (Integrity):** `finite = true`, `max_zone_cmf_sum_err = 4.77e-07`, `max_next_temp_err = 0.0`.
     - **Gate 2 (CoDA & VIF):** `vif_max = 1.585`, `vif_mean = 1.365`; phản tác dụng đích rõ (`coda_target_act_diff = 0.0877 > nontarget 0.0640`, `coda_target_dt_diff = 0.1653°C`); `mean_delta_tau = 0.0245`, **`pct_near_opt = 100.0%`**, **`pct_better_than_own = 15.0%`**, **`pct_collapsed = 0.0%`**.
     - **Gate 3 (Zero Leakage):** `building_overlap_with_dev = []`, `weather_overlap_with_dev = []`, `train_tuned_behaviors = []`.
     - **Gate 4 (Pure OOD trên tập dev chưa từng thấy):** `ood_dev_dt_mae_c = 0.0445°C`, `ood_dev_eng_mae = 0.00598`, **`bellman_q_rank_acc_anchor_gt_noisy = 1.0`**.

---

## Phần 6 — Hạ tầng Kiểm chứng Lại trên Modal & Việc Cần Làm Tiếp

* **Chiến lược dựng Container trên Modal:** Dùng `debian_slim(python_version="3.12")` khớp pin của [`pyproject.toml`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/pyproject.toml#L6-L37) (`numpy==2.0.2`, `numba==0.60.0`), giữ image gọn nhẹ (~115 MB code + `smart_buildings/`) và tách `sota_proc_7d.npz` (`1.5G`) ra `modal.Volume`. Dùng `.map()` bung song song 30 container CPU (ép `OMP_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1` để giữ parity CRN) để chạy toàn bộ `audit.py` + `30 ngày` trong vài phút, và dùng GPU container cho `sota_proc_7d`.
* *(Nhánh phụ `suongvideo` Colab đã bắt xong bệnh: `inspect_report.py` trên `origin/main` vẫn query cả `deleted`, V3 timeout sau khi S1 đã commit khiến video còn S1 nhưng thiếu V3/J8a, và bản sửa `configs/models.colab.yaml` ở máy local chưa push lên GitHub.)*
