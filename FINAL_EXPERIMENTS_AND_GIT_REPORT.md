# Báo Cáo Tổng Hợp Toàn Bộ Lịch Sử Git & Thực Nghiệm (`ML_SBC`: `3bb6c32` → `285f552`)

> **Phạm vi báo cáo:** Tổng hợp đầy đủ **`92` commits** trên nhánh `main` từ `2026-10-13` đến `2026-12-10` (cộng kết quả chạy Kaggle `~/Downloads/results (3)` và phiên giải phẫu White-Box `audit.py`), đóng thành 1 tài liệu duy nhất để đối chiếu toàn bộ các giả thuyết, thay đổi thuật toán, kết quả OOF/30-day/Kaggle LB và bài học Machine Learning rút ra.

---

## 1. Bảng Tiến Hóa Kaggle Public Leaderboard & Các Mốc Kiến Trúc Chính

> **Lưu ý thang điểm Kaggle LB:** Chỉ số càng **NHỎ** càng tốt (regret/MAE trung bình trên các tòa nhà ẩn trong chu kỳ test `30` ngày = `8,640` bước).

| Thời gian | Mốc / Phiên bản | Bản chất phương pháp | OOF / Local Benchmark | Kaggle LB | Kết luận thực tế |
|---|---|---|---|---:|---|
| `11-26` | **Baseline (`EmptyDayConsistentPolicy`)** | Vật lý gốc ([physics_foundation.py](physics_foundation.py)) | `864s = -5.0692` (`30` scens) | `~0.01000` | Mốc chuẩn ban đầu |
| `11-27` | **Wave 1 (`ThermalResidualResNet`)** | Stage 1 MLP dư nhiệt (`alpha_nn=0.5`, `3-Fold`) | `864s = -4.9062` (`+0.1630`) | **`0.00997`** | Vượt Base `6/6` tòa |
| `11-27` | **Wave 2b (`Run 4a` `meoluoi3`)** | Stage 2 `ChannelAwareSplineWarp` + Shield + DAWN | `864s = -5.0615` (`+0.0077`) | `0.00998` | Spline > Linear, Water-only an toàn |
| `11-28` | **Wave 3 (`Run 6b`)** | Stage 1 + Stage 2 (`MRO parity = 0`) | `864s = -4.8954` (`+0.1738`) | **`0.00997`** | Ngang đỉnh `0.00997` |
| `11-29` | **Wave 7b (`wateronly_tau60`)** | `17D` Stage 1 + WaterOnly `tau=0.6` + `30d` eval | `864s = -4.8778` (`+0.1914`) | — | Thắng `6/6` tòa `8640s` |
| `11-29` | **Wave 10b (`Smooth + Param-AWR`)** | Smooth Base + `31D` causal Param-AWR | `2016s = -12.6006` (`+0.1417`) | — | Thắng `27/30`, lộ lỗi ramp `Singapore` |
| `11-30` | **NextGen Base (`arm5`)** | `2R2C` ARX + Free-Coast `310K` + Sym-Precool (`0` NN) | `2016s = -12.2830` / `30d = -72.0519` | **`0.00984`** | Bước nhảy lớn thuần vật lý (`-0.00013`) |
| `12-01` | **NextGen + RL v3 (`Param-IQL`)** | `arm5` + `35D` Param-IQL (`alpha=0.70`) | `2016s = -12.2673` (`+0.0157` vs `arm5`) | **`0.00984`** | Zero-regression, thay đổi quá nhỏ cho LB |
| `12-01` | **NextGen Apex v2 (`apex_base_clean`)** | Asymmetric Smooth Margin + Poisson Vacancy `15m/30m` | `2016s = -12.2322` / `30d = -71.9737` | — | Cứu `B7/phoenix_3` (`+0.4565` trên 30d) |
| `12-02` | **NextGen Crown v4 (`0bc926f`)** | `262K` standby + `CtrlY` RLS + `theta[:,5]` `0.80` + MPC | `2016s = -12.0703` / `30d = -70.0733` | **`0.00971`** | Bước nhảy lớn thứ 2 (`-0.00013`) |
| `12-05` | **NextGen Crown v5 (`202829f`)** | `Crown v4` + `H1b` căn bước `05:55` (`OAT < 8°C`) | — | — | Tiền đề cho `Crown v6` |
| `12-06` | **`NextGen Crown v6 Base` (`c274ce9`)** | `Crown v5` + **`Thermal OccSense`** (`0` RL) | Fold 1 `2016s = -9.6974` (`+0.0252` vs `v4`) | **`0.00958`** | **KỶ LỤC CAO NHẤT TOÀN DỰ ÁN** |
| `12-07..09` | **`Crown v6 + SMDP v5` (các bản RL)** | `o1_lrn`, `o2_morn/peak`, `o3` (`efb3d53`, `706f750`, v5 PPO) | Fold 1 `-9.6963` đến `-9.6949` | `0.00958` → **`0.00960`** | Overfit OOF/comfort -> **thua nặng Base** |
| `12-09` | **`Crown v6 ModeStep` (`98cf847`)** | `0` RL, đóng băng `model_error` lúc đổi ca `06/19h` | `30` scens `+0.00977` (`18W/12L`) | **`0.00960`** | Thắng nhờ 1 outlier `B1`, rớt LB |
| `12-08..10` | **`010ac57` / `3ed1574` (`results (3)`)** | Online Calibration + Zero-Comfort-Debt Gate (`worst >= -0.005`) | `Stage1_CF`: `010ac57 +0.0007` (`7W/2L`) / `results(3) +0.0001` (`worst=-0.0087`) | — | Cổng tự bảo vệ giữ `Zero-Init` (`0.00958`) |
| `12-10` | **`285f552` (`results (4)` & 6-tòa `fairbanks`)** | Đồng bộ `Per-AHU DeepFreeze` vào worker + khóa `O2/O3` sát tường | Fold 1 `Stage1_CF = +0.0241` (`1W/0L`); nhưng 6 tòa `fairbanks`: `B2 +0.2253` vs **`B1 -0.1315`** (`W/L = 1/1`) | — | Bác bỏ mở rộng `DeepFreeze` (`Zero-Init` thắng) |

---

## 2. Biên Niên Sử Chi Tiết Toàn Bộ Thay Đổi & Thí Nghiệm Theo 6 Giai Đoạn

### Giai đoạn 1: Starter Kit & Sửa Lỗi Simulator Nền (`3bb6c32` → `1fb7560`, `2026-10-13` → `11-16`)
- `3bb6c32`, `23a4560`: Starter kit NeurIPS 2026 Smart Buildings.
- `9567419` / `95cea5b`: Sửa `simulation_tracker` truy vấn occupancy bằng đúng VAV ID.
- `a01e18c`: Floor generator bỏ qua seed có phòng `< 20 m²`.
- `1a2ec6b`: Bình nước nóng cân bằng năng lượng (`Energy-balanced hot-water tank`, chặn các exploit bật/tắt `350K ↔ 310K` giả).
- `1fb7560`: Trộn gió hồi (`return air`) theo lưu lượng gió (`airflow`) thay vì diện tích sàn.

---

### Giai đoạn 2: Pipeline Offline RL Cổ Điển — Wave 0 đến Wave 10b (`66250f2` → `eb24524`, `11-26` → `11-29`)
Giai đoạn này xây dựng trên nền `EmptyDayConsistentPolicy` (`physics_foundation.py`, Mean `864` bước = `-5.0692`, `2016` bước = `-12.7423`), chia dữ liệu theo **Material-Balanced 3-Fold** (`[1,7] | [2,5] | [4,8]`):

- **Legacy v1:** `TD3+BC` tất định với `symlog` + không có Safety Shield -> sập nặng OOD (`-19.8996`, Fold 3 `building_train_4` rớt `-81.3099`), bị loại bỏ.
- **Wave 0 (`bc624f8`, `9a093db`, `223d6f6`):** Thu thập `51,480` RL samples và `1,392,130` mẫu nhiệt độ zone (`collect_and_profile.ipynb`), chốt bộ chia 3-Fold cân bằng vật liệu (`ext_cond`, `ext_dens`).
- **Snapshots (`ca95e81`, `663305d`):** Thử rẽ nhánh `H=24` bước tại 6 vị trí trong ngày -> hạ nhiệt độ nước (`water_310K` / `325K`) thắng `+0.0024 .. +0.1425` ở cả `4/4` vị trí active.
- **Wave 1 (`58824ae`, `663305d`):** Stage 1 `ThermalResidualResNet` học phần dư `_free_drift` (`alpha_nn=0.5`) -> đạt **`-4.9062` (`+0.1630` vs Base)**, thắng `6/6` tòa, nộp Kaggle LB đạt **`0.00997`** (Rank #308 tại thời điểm đó).
- **Wave 2 (`737c6a3`, `663305d`):** Stage 2 Stochastic `IQL-AWR` + `CAPS` + `Safety Shield` (`WATER_ONLY=False`) -> `-5.0699` (`-0.0007`), warp AHU không thắng nổi Base.
- **Wave 2b (`3639b0d`, `91ed796` — 8 runs Ablation của `meoluoi`):** Thử `WATER_ONLY`, `No Shield`, `No CAPS`, **3-Paper Upgrade (`Soft-Margin 0.05/0.15` + Dodeja + DAWN)**, `Linear vs Spline`. Kết luận `Spline > Linear`, `Run 4a` đạt `-5.0615` (`+0.0077`) và **`LB = 0.00998`**.
- **Wave 3 (`91ed796`, `bfb9b76`):** Kết hợp Stage 1 (`ThermalResidualResNet`) + Stage 2 (`Run 4a`) thành `Run 6b` (kiểm tra `MRO diff = 0.00000000`) -> **`-4.8954` (`+0.1738` vs Base, `+0.0108` vs Stage 1)**, nộp Kaggle LB **`0.00997`**.
- **Wave 4 (`bfb9b76` — `Run 7a`):** Thay thưởng thô bằng **Counterfactual `Δr`** (khử `99.58%` nhiễu thời tiết, `SNR` tăng `15.38x`) + phạt bất đối xứng `2x`, an toàn gấp `5.8x` Pure BC (`worst = -0.0042` vs `-0.0241`).
- **Wave 5 (`bfb9b76` — `Run 7b`):** Co-adapt Stage-1 replay + `Δr` trên `1,728` bước (`6` ngày) -> `-4.9080` (`WaterOnly` đạt `17W/13T/0L`, thắng Stage 1 trên `6/6` tòa).
- **Wave 6a & 6b (`801fcb4` — `Run 8a`, `Run 8b`):** Nâng Stage 1 lên `17D` (`2,016` steps) + `ChannelAwareSplineWarp` + Demand Shield (`LOOCV-6`) đạt **`-4.8782` (`+0.1910`)**; chạy 3-seed kiểm chứng (`-4.8834 ± 0.0005`), và thử `EPI=0` ablation (làm giảm gain `16.6%`).
- **Wave 7a & 7b (`6e3574a` — `Run 9a`, `Run 9b`):**
  - `Run 9a`: `alpha_nn=1.0` chọn qua `pilot12` bị thiên vị `fairbanks/atlanta` -> làm `18` kịch bản còn lại tụt `-0.0393` (bài học sớm về bias khi chọn hyperparam).
  - `Run 9b`: `wateronly_tau60` đạt **`-4.8778` (`+0.1914`, `17W/13T/0L`)** và thắng `6/6` tòa ở đánh giá `8,640` bước (`30` ngày). Bác bỏ `climate_4d` (`-0.0107`).
- **Wave 10b (`4e922d6`..`eb24524` — `Smooth Base + Param-AWR`, `2026-11-29`):** Viết `smooth_physics_foundation.py` (Fast-Attack/Smooth-Decay water) + `Causal 31D ParameterActorNet` (`Zero-Init Identity`). Đạt `2016s = -12.6006` (`+0.1417` vs Old Base, thắng `Smooth Base` `27/30` kịch bản), nhưng làm `Singapore` giảm `-0.1125` do rút ngắn thời gian pre-cool quá sớm; đồng thời tách `OnlineAdaptiveThermalPolicy` (`7f8a38f`).

---

### Giai đoạn 3: Bước Nhảy Thuần Vật Lý — NextGen Arm 5 → Apex v2 → Crown v4 (`b7f9b87` → `0bc926f`, `11-30` → `12-02`)
Giai đoạn chuyển từ vá lỗi trên `EmptyDayConsistentPolicy` sang xây bộ điều khiển giải tích vật lý từ đầu (`0` NN weights, `Boiler energy_balance=True`):

- **NextGen Physics Base (`b7f9b87`, `2c8ad2f` — `nextgen_physics_base.py`):**
  - Thử nghiệm 6 arm trên `30` kịch bản (`2016s`) và `6` tòa (`8640s`):
    - `arm0` (`EmptyDay`): `2016s = -12.7423` | `30d = -73.9547`
    - `arm3` (`2R2C ARX + Smoothstep`): `2016s = -12.3484` | `30d = -72.3388`
    - `arm4` (`Zero-Burner 310K Free-Coast`): `2016s = -12.2920` | `30d = -72.0713`
    - **`arm5` (`+ Symmetric Smoothstep Pre-Cool`):** `2016s = -12.2830` (`+0.4593` vs Old Base, thắng `27/30` vs `arm3`), `30d = -72.0519` (`6/6` thắng `arm3`), nộp Kaggle LB **`0.00984`**.
- **NextGen + RL v3 (`a807bc4`..`5e404d7` — `nextgen_rl_v3.py`):**
  - `arm6_full_if_else` (`598edb7`): thua `24/30` (`-0.0138` vs `arm5`) do tăng chi phí chiller buổi trưa -> bị loại.
  - `arm5_param_iql_v3` (`35D` trên `[precond, margin, water_headroom]`): `2016s = -12.2673` (`+0.0157` vs `arm5`, `17W/13L`, giảm `8.3%` comfort regret), nộp Kaggle LB **`0.00984`** (tín hiệu `7.8e-6/step` không đủ đổi chữ số thứ 5 trên LB).
  - `arm5_ahu_iql_v3` (`AHU-Twin-IQL Reranker`, `lambda_q=150W`): `864s = -4.7091` (`+0.0196` vs `arm5`), thắng `21/30` kịch bản và `5/6` tòa, nhưng bị kéo sập bởi 1 kịch bản cực hạn `B1/fairbanks_1 (-1.6875)` do thiếu cap reheat ở `-25°C`.
- **Arm 7 / Arm 8 / Arm 9 / Apex v2 (`101b325`..`26b4fb2` — `nextgen_apex_hybrid.py`):**
  - Sàng lọc 14 ứng viên (`canary_14candidates_6scen_2016s.csv`): loại `arm7c_tou_precool (-0.0583)`, `arm8a/8b_mpc (-0.0206/-0.0242)`, `arm5_ahu_iql_shielded (-0.3108)`.
  - Phá vỡ 2 lỗi ẩn trong `apex_base_clean`: (1) **Asymmetric Cold-Safe Smooth Margin** (chỉ nới `low` khi `OAT >= 14°C`, lật `Fairbanks` từ `-0.0146` lên `+0.1158`), và (2) **Poisson Occupancy-Gated Vacancy** (`0.25h` cho tòa `>= 50` người/phòng, `0.50h` cho tòa nhỏ như `B7` để tránh tắt nhầm lúc `06:15`, thu hồi `+0.4565` ở `B7/phoenix_3`).
  - Kết quả `apex_base_clean`: `2016s = -12.2322` (`+0.0508` vs `arm5`, `23W/7L`, thắng `5/5` khí hậu), `30d = -71.9737` (`+0.4694` Sum6 vs `arm5`).
- **NextGen Crown v4 (`0bc926f` — `nextgen_crown_v4.py`):**
  - Ablation có kiểm soát trên `8` đại diện -> `30` kịch bản -> `30` ngày:
    - Giữ lại: `[C2]` `drift_clip_K = 8.0` (`+0.0617`), `[C1]` `standby 262K` + `CtrlY` RLS (`3.5h`) + `C_tot` fallback + Deep-Freeze Precharge + `[C4a]` Econ `5%` (`+0.1661`), `[C5]` `theta[:,5]` `0.80` prior (hồi `+0.3086` ở `fairbanks_1`), `8-Feat RLS`, `5-Step Shielded MPC`, và `[C4c]` Desert Pre-Cool (`T > hi+2.5K, rec=2.0`).
    - **Loại bỏ:** `[C3]` `Size-Aware Margin` (thua `phoenix/singapore`) và `[C4b]` `_relax_band` (làm `denver_2 -0.0088`).
  - Kết quả **`nextgen_crown_v4`**: `2016s = -12.0703` (`+0.2128` vs `arm5`, `+0.1620` vs `Apex v2`, thắng `27/30` vs `arm5`, giảm `24.9%` comfort regret), `30d = -70.0733` (`+11.4025` Sum6 vs `Apex v2`), nộp Kaggle LB đạt **`0.00971`**. Tối ưu tốc độ xuống `6.70 ms/step` trên tòa 85 phòng.

---

### Giai đoạn 4: Crown v5 (`H1b`), Crown v6 (`Thermal OccSense`) & SMDP Options v4 (`faefc29` → `c274ce9`, `12-03` → `12-06`)
- **Snapshot X-Ray & RL v3 (`faefc29`, `0476bcf`, `e430651`):** Xây dựng bộ phân tích 8 pha và chẩn đoán phản thực tế cô lập 6 mốc trong ngày.
- **SMDP Options v4 trên Crown v4 (`f8abb39`, `0dbf2ec`, `b6a6855`):**
  - Gom chu kỳ 5 phút thành 4 option/ngày (`539` tham số, `gamma_opt = 0.20`, `12` iters trên Kaggle GPU).
  - Fold 1 OOF (`Iter 12`): `-9.7233` vs Base `-9.7226` (`-0.0007`, `7W/3L`, `worst = -0.0353` -> giữ `Zero-Init`).
  - **Phát hiện X-Ray quan trọng:** `O1_PRECOND_LRN` thắng **`+0.1630`**, `O3_EOD` thắng `+0.0017`, nhưng `O2_OCC` lỗ **`-0.1716`** do **Nợ nhiệt liên pha (`gamma_opt = 0.20`)** (`O1` cắt sưởi sớm đẩy hóa đơn bù nhiệt sang `O2_MORN`) và bước nhảy `sigmoid(-3) = 0.0474 > 0` ở `Zero-Init`.
- **Crown v5 (`202829f` — `nextgen_crown_v5.py`):** Thêm `H1b` (`final_step_lead_n=1, final_step_oat_c=8.0`) căn chỉnh bước cuối `05:55` trước mốc chấm `06:00` (cùng các công tắc `H1`, `H2a`, `H2b`, `H3`, `H4` mặc định `OFF`).
- **Crown v6 (`c274ce9` — `nextgen_crown_v6.py`):** Thêm **`Causal Thermal Occupancy Sensing` (`Thermal OccSense`)** phát hiện phòng đã trống người buổi chiều qua độ lệch nhiệt nhân quả để giải phóng tải điều hòa, cùng `enable_v6_multi_pressure=False` và sau này thêm `enable_v6_mode_step_drift=False`.
  - **Kết quả Fold 1 OOF:** Từ `-9.7226` (`Crown v4`) nhảy vọt lên **`-9.6974` (`+0.0252`/kịch bản, `9 Thắng / 1 Hòa / 0 Thua`)**.
  - **Kết quả Kaggle LB:** Đạt **`0.00958`** — cải thiện **`-0.00018`** so với `Crown v4` (`0.00971`) và trở thành **mốc tốt nhất toàn dự án**.

---

### Giai đoạn 5: Chuỗi Tiến Hóa SMDP v5 trên Crown v6 & Chiến Dịch Chống Overfit (`20405ba` → `98cf847`, `12-06` → `12-09`)
Mục tiêu giai đoạn này là dạy `SMDP Options v5` vượt lên trên `Crown v6 (0.00958)`:

1. **SMDP v5 đầu tiên (`20405ba`, `32b619a`, `7f210dd`):**
   - Tích hợp `gamma_opt = 1.0`, `zero_anchor_relax = True`, `zero_baseline = True` theo RMS, `climate_balance`, feature POMDP, kênh `comfort_guard`.
   - OOF Fold 1 rớt `-9.7242` (`-0.0268`) do **100% lỗi dồn vào `B2/fairbanks_2` (`-0.3712`)** vì `buf(o1_lrn) = 0` và đứt gãy ngưỡng `y_coldstart_min_lead_h = 1.65h` tắt nhầm AHU thứ 6 (còn lại `9/10` kịch bản dương ròng `+0.0132`).
2. **Mở khóa `4fabf98` → `62342d3` (`12h39`, `1774495`):**
   - Khóa `o1_day1` (`mask=0`), mở `train_steps=1368`, tách `o2_morn`/`o2_peak`, khóa `o2_tank=0` và `o3 guard_ok=0`.
   - **`Iter 05` lần đầu thắng `Crown v6` trên Fold 1:** `-9.6963` vs `-9.6976` (**`+0.0014`**, `6W/4L`, `fairbanks_2 +0.0139`, `phoenix_6 +0.0092`, `worst = -0.0051`), nhưng `Iter 10` trôi về `-0.00005` và tổng `d_cmf = -0.05342`.
3. **3-Regime `O1_LRN` + `ARX Dynamic Control Barrier` (`706f750`, `7d1446a`):**
   - Mở rộng `r_scale_hi` lên `0.10–0.14 K`, `r_scale_lo` lên `0.08–0.12 K`, thêm `drift_guard` ARX 1 bước.
   - **Lập đỉnh OOF Fold 1 ở `Iter 10`:** **`-9.6949` vs `-9.6974` (`+0.0025`, `8W/2L`, `worst = -0.00083`)**.
   - Tuy nhiên audit lại cho thấy `d_cmf = -0.01059` (`O3` riêng `-0.01582`), `O2_OCC_PEAK` đứng `0.0000` ở `48/48` sự kiện.
4. **3-Pillar CRN + Stage-1 Multi-Arm Counterfactual + Reference-Anchored GePPO (`efb3d53`, `e9a889d`):**
   - Đồng bộ hạt giống `CRN` triệt tiêu nhiễu đối lưu (`0.000000`), thêm Stage-1 7-pt Gauss-Hermite + KL anchor về `ref_model`.
   - OOF Fold 1 (`Iter 10`): `-9.6942` vs Base CRN `-9.6956` (**`+0.0014`**, `7W/3L`, `worst = -0.0013`), `Iter 05` là `-0.0006` (`6W/4L`).
5. **Thực tế Kaggle LB của các bản SMDP v5 (`efb3d53`, `706f750`, `v5 PPO`):**
   - Mặc dù OOF Fold 1 thắng `+0.0014 .. +0.0025`, khi nộp lên Kaggle tập test (`30` ngày, tòa nhà ẩn):
     - Bản đầu `v6 + SMDP`: **`0.00958`**
     - `efb3d53` (`meoluoi3`): **`0.00959`**
     - `Crown v5 PPO` (`TuanDinhVN`): **`0.00959`**
     - `smdp_trained` (`Phong NguyenD`): **`0.00960`**
   - **Tất cả đều thua nặng `Crown v6 Base (0.00958)`** và tụt dần khi `relax_u` mở rộng.
6. **Chiến dịch chống Overfit (`180a2ab`, `3a47bc7`, `010ac57`, `29cc4d7`, `a71f024`, `98cf847`):**
   - `180a2ab`: Thêm per-AHU headroom calm shield `[0.25, 1.0]`, thay 4 feature chết (`tank_sign`, `ahu_tg_spread`, `zt_occ_std_norm`, `reheat_conflict_norm`), siết `O3` `16°C`.
   - `3a47bc7` + `010ac57`: Thêm **Test-Time Online Safe Self-Calibration** (`opt_trust`, `ahu_trust` tự giảm/khóa về `0.0` khi vi phạm comfort), siết Stage-1 phạt comfort `4.0x`, thêm **Zero-Comfort-Debt Gate** (`worst_d >= -0.005`, `wins >= losses + 2`, `total_dcmf >= -0.003`), và sửa lỗi `KeyError: 'mixed'` (kèm regression test).
   - **Kết quả chạy `010ac57` trên Fold 1 (`29cc4d7`):** `Stage1_CF` thắng sạch (`-9.6949` vs `-9.6956`, **`+0.0007`, `d_cmf = +0.0010`, `7W/2L`, `worst = -0.0005`**), còn Stage-2 PPO (`Iter 05: -0.0017`, `Iter 10: -0.0036`, `d_cmf = -0.0282`) bị cổng chặn tự động.
   - **Mode 1 (`a71f024` — 30 ngày `8,640s` trên Fold 1):** `010ac57_Stage1CF_cap1.00` đạt **`+0.00359`** (`7W/3L`, `sum_dCmf = -0.00752`, `W4+ = +0.00187`), bác bỏ khóa trần cứng `0.45` (`+0.00041`, `5W/5L`).
   - **Mode 2 (`98cf847` — `Stage1_CF` đủ 3 Fold, tắt PPO):** Trung bình `30` kịch bản `-12.0094` vs `-12.0180` (**`+0.0086`, `d_cmf = +0.2403` dương cả 3/3 Fold**, `17W/11L/2T`), gồm `Fold 0 (+0.0258)`, `Fold 1 (+0.0007)`, `Fold 2 (-0.0007)`.
   - **Mode 3 (`98cf847` — Thuần vật lý `Crown v6`, `30` kịch bản):**
     - `crown_v6_modestep` (`enable_v6_mode_step_drift=True`): `mean_dR = +0.00977` (`18W/12L`, `Fold 0 +0.02511`, `Fold 1 +0.00132`, `Fold 2 +0.00288`), bác bỏ `mp2` (`7W/23L`) và `full_both` (`11W/19L`).
     - **Nộp Kaggle LB thực tế (`Submit Crown v6 ModeStep`, `0` RL):** đạt **`0.00960`** — tiếp tục thua `Crown v6 Base (0.00958)`.

---

### Giai đoạn 6: Giải Phẫu White-Box (`audit.py`), Kiểm Chứng `results (3)` & Hoàn Thiện `285f552` (`2026-12-09` → `12-10`)
Để thoát khỏi vòng lặp tối ưu "hộp đen", chúng ta đã giải phẫu trực tiếp cả dữ liệu CSV 30 kịch bản lẫn chạy đối chứng từng đồng hồ `Fan / Chiller / Gas / Comfort / Reheat Conflict` trên từng pha (`OCC`, `PRECOND`, `NIGHT`):

1. **Giải mã bảng ngân sách điểm thật của `Crown v6 Base (0.00958)`:**
   - Trên 30 kịch bản (`2016s`): Mean `total_r = -12.0180`, trong đó **`Energy + Carbon = -11.6748` (`97.1%`)**, chỉ có **`Comfort = -0.3432` (`2.9%`)**.
   - Trên 30 ngày (`8640s`, Fold 1): Mean `total_r = -38.0145`, trong đó **`Energy + Carbon = -36.9936` (`97.3%`)**, **`Comfort = -1.0209` (`2.7%`)**.
   - **Bản chất `Crown v6 Base` ở các pha (qua `audit.py`):**
     - Mùa nóng (`phoenix_6`, `singapore_1`): `NIGHT = 0.0 kWh`, `intra_same_AHU conflict = 0`, `OCC` giữ sát trần (`mean_zt_occ = 23.74°C / 23.90°C`, chỉ dư `0.16°C`), `OccSense` thả `1.2%` trên `phoenix_6` và `0.0%` trên `fairbanks_2`.
     - Giao mùa (`atlanta_3`, `denver_8`): `43–45` bước `Cooling + Reheat` thực chất **100% là `inter_diff_AHU`** (`intra_same_AHU = 0` — AHU lõi nóng tự làm lạnh, AHU rìa lạnh tự sưởi, không đánh nhau nội bộ).
2. **Giải mã vì sao `Crown v6 ModeStep` (`+0.00977` OOF) lại rớt về `0.00960` trên Kaggle LB:**
   - Phân rã `exp3_physics_results.csv`: **`92.8%` điểm cộng (`+0.27204 / +0.29302`) chỉ đến từ 1 tòa duy nhất `building_train_1` (`fairbanks_1`)**, còn `4/6` tòa có `d_en < 0` và `building_train_7` lỗ `-0.02096`.
   - Đối chứng `audit.py` (`2,016` bước): `ModeStep` làm **tăng `+2.82 kWh` Chiller lúc `OCC` ở `phoenix_6`** (`-14.211 -> -14.220`) và **tăng `+4.12 kWh` gas lúc `OCC` ở `fairbanks_2`** (`-19.723 -> -19.729`).
3. **Phát hiện lỗ hổng thật & thử nghiệm `Per-AHU Preconditioning`:**
   - Trong [`_apply_ctrly_morning_start`](nextgen_crown_v4.py#L659-L775), `CtrlY` kích hoạt theo nhiệt độ **trung bình nhóm (`_gmean`)**, nên AHU có góc phòng tụt sâu xuống `-3.35°C / -0.68°C` (ở `fairbanks_2`) vẫn bị tắt tới tận `hr = 5.00`, khiến `05:55–06:25` mất comfort liên hoàn (`cmf = -0.399` ở `PRECOND` + `-0.826` ở `OCC`).
   - Thử nghiệm mở rộng sang vùng ôn hòa (`OAT < 18°C`, `lead_n = 2`): **lệch điểm thường** — tuy `fairbanks_2` tăng `+0.1985`, nhưng `atlanta_3 (-0.0208)`, `denver_8 (-0.0205)`, `phoenix_1 (-0.1037)` đều âm vì tiền gas tốn thêm (`+15.6 .. +45.5 kWh`) đắt hơn tiền comfort cứu được.
   - Thử nghiệm **Strict Deep-Freeze Per-AHU** (chỉ kích hoạt khi `OAT < -10°C` và `tmin < 8°C` + cập nhật online `_ahu_lead_bias_h[i]` từ thiếu nhiệt `06:00`):
     - Giữ **`+0.0000` lệch tuyệt đối** trên cả 5 điểm thường/nóng (`atlanta_3`, `denver_8`, `singapore_1`, `phoenix_1`, `phoenix_6`).
     - Tăng **`+0.1993`** (`cmf = +0.5189`, `en = -0.3196`) trên `fairbanks_2` (`600` bước).
4. **Kiểm tra phiên Kaggle `3ed1574` (`~/Downloads/results (3)`, `Dec 10 02:59`) & bản vá `285f552`:**
   - `results (3)` đạt `Stage1_CF = +0.0001` (`7W/3L`, `worst = -0.0087` ở `phoenix_6`), `Iter 05 = -0.0021` (`d_cmf = -0.0281`), `Iter 10 = -0.0015` (`d_cmf = -0.0231`) -> cổng `Zero-Comfort-Debt` giữ `zero_init_identity: True` (`Base 0.00958`).
   - Phát hiện bug trong `3ed1574`: `_smdp_rollout_worker` / `_smdp_cf_oracle_worker` vẫn tạo `NextGenCrownV6Policy` nên chưa kích hoạt `Per-AHU DeepFreeze` khi train/val, và `O3_EOD` (`rel=0.52`) vẫn đẩy `phoenix_6` lệch nhánh `-0.0087`.
   - Commit **`285f552`** đã đồng bộ `_build_policy_for_worker`, chặn `o1_lrn` trễ dưới `0°C`, và siết `O2 >= 0.24 K`, `O3 >= 0.18 K` (`rel <= 0.35`, `o3_trust = 0.45`), pass `7/7` test pytest (`17.04s`).
5. **Kiểm chứng `285f552` trên Kaggle (`~/Downloads/results (4)`) & Đối chứng đủ `6` tòa `fairbanks` (`2,016` bước):**
   - Trong `results (4)` trên Fold 1: `Stage1_CF` đạt `-9.6718` vs Base `-9.6958` (**`+0.0241`**, `d_cmf = +0.6705`, `W/L = 1/0`, `worst = +0.0000`, gồm `B2/fairbanks_2 = +0.24052` và `9/10` kịch bản còn lại giữ nguyên `0.0000`). Stage-2 PPO (`Iter 05 = +0.0208`, `Iter 10 = +0.0216`) tiếp tục làm giảm so với `Stage1_CF`; cổng `wins >= losses + 2` giữ `zero_init_identity: True`.
   - Kiểm tra chéo `Per-AHU DeepFreeze` qua **cả `6` tòa `fairbanks` (`2,016` bước = 7 ngày, CRN)**:
     - `building_train_2/fairbanks_2`: **`+0.22532`** (`dCmf = +0.66912`, `dEn = -0.44381`)
     - `building_train_1/fairbanks_1`: **`-0.13145`** (`dCmf = +0.06819`, `dEn = -0.19964` — đốt thêm gas đắt hơn phần comfort cứu được!)
     - `B4/fairbanks_4`, `B5/fairbanks_5`, `B7/fairbanks_7`, `B8/fairbanks_8`: **`+0.00000`**
     - Tổng `6` tòa: `MEAN_dR = +0.01564`, `W/L = 1/1`, `worst = -0.13145`. Kết quả xác nhận `Per-AHU DeepFreeze` cũng lặp lại mẫu hình đánh đổi `B2` lấy `B1` giống `ModeStep`, nên việc cổng an toàn giữ `Zero-Init` (`Crown v6 Base = 0.00958`) là quyết định đúng đắn nhất.

---

## 3. Kết Luận Học Thuật: Vì Sao SMDP PPO Kiểu Này Không Phù Hợp Để Vượt `Crown v6 Base (0.00958)`?

1. **Sample Size quá nhỏ (`n << p`):** `1,369` tham số chỉ học trên `4` tòa nhà train (`60–76` option/iter) -> Variance cao, dễ học thuộc hình học 4 tòa train (qua `log_n_zones`, `log_c_tot`, `prev_day_occ_peak`).
2. **Hàm thưởng bất đối xứng cực đoan:** Dư địa nới band bên trong `Crown v6` chỉ còn `0.16–0.18°C` (`+0.0007` ở 7 ngày / `+0.0036` ở 30 ngày ≈ `0.007%–0.009%`), trong khi trượt nhẹ ra ngoài band bị phạt comfort gấp hàng chục nghìn lần tiền điện 1 bước -> kỳ vọng RL dễ bị nổ ngược ở tòa lạ (`0.00958 -> 0.00960`).
3. **Sai độ phân giải không gian & thời gian:** SMDP chọn 1 scalar chung toàn tòa cho cả cửa sổ `2–6 giờ`, trong khi cùng một tòa (`fairbanks_2`, `denver_8`, `atlanta_3`) cùng lúc có AHU lõi `24°C` và AHU rìa `-0.68°C..19.6°C`.
4. **Phân phối lệch theo độ dài chuỗi (`3.5 ngày` vs `30 ngày`):** RL học trên `1,368` bước đầu lúc bộ RLS nội tại (`_learn`, `CtrlY`) đang hội tụ; sang tuần 2–4 của đề thi `30 ngày`, RLS đã hội tụ chuẩn nên phần bù của RL trở nên thừa hoặc quá tay.
5. **Nhiễu rẽ nhánh rời rạc ở tầng dưới:** Dịch chuyển nhiệt cực nhỏ ở cuối ngày hôm trước có thể làm `_choose_ahu` (`argmin` lưới rời rạc) rẽ nhánh ở ngày hôm sau (`-0.0083` ở `d5` của `phoenix_6`), làm tín hiệu tín dụng dài hạn cho PPO bị nhiễu nặng.

### Hướng đi hợp bản chất Machine Learning hơn (nếu tiếp tục phát triển)
- Thay **Macro SMDP nới band** bằng **Online System Identification / Calibration theo từng AHU (`Per-AHU`)** (như cơ chế `Per-AHU DeepFreeze`) để sửa sai số ước lượng thực tế mà không chạm vào các điểm thường đã tối ưu.
- Hoặc bài toán **Supervised / Online Occupancy & Load Estimation per-Zone** đánh thẳng vào **`97% Energy + Carbon`** (nơi `Crown v6` từng nhảy từ `0.00971 → 0.00958`) thay vì đi ép tiếp vào `0.16°C` biên comfort.
