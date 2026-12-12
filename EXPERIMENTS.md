# ML_SBC: Nhật ký Thực nghiệm & Quyết định Hướng đi (Experiment Log)

File này lưu lịch sử từng đợt chạy (Wave) trên Kaggle, so sánh trực tiếp với mốc **Base 864-step Mean (`-5.0692`)**, và ghi rõ kết luận để cả nhóm cùng theo dõi và chốt hướng tiếp theo.

Chi tiết lý thuyết, kiến trúc và quy trình push file xem tại [`WORKFLOW.md`](WORKFLOW.md).

---

## Bảng Tổng hợp Các Mốc & Đợt Chạy

| Wave | Mô tả & Phương án | Notebook / Code | Validation Split | Mean 864-step (OOF / Eval) | Chênh lệch vs Base | Kaggle LB | Trạng thái & Quyết định |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline** | `EmptyDayConsistentPolicy` (Vật lý gốc) | `physics_foundation.py` | Full 30 scenarios | `-5.0692` | `+0.0000` | `~0.010` | Mốc chuẩn bắt buộc phải vượt |
| **Legacy v1** | Deterministic `TD3+BC` + `symlog` + `Q1` (không Shield) | `train_and_evaluate.ipynb` (cũ) | 5-Fold `GroupKFold` | `-19.8996` | `-14.8304` | - | **Đã loại bỏ:** Fold 3 `building_train_4` rớt `-81.3099` do OOD & `symlog` |
| **Wave 0** | Thu thập 864 steps + Building Profiler + Balanced 3-Fold | `collect_and_profile.ipynb` | Balanced 3-Fold | `-5.0692` | `0.0000` | - | **Hoàn tất:** Đã chốt 3-Fold, lưu `experiment_logs/wave_0_profile/` |
| **Snapshots** | 6 Vị trí bản lề x Quyết định vật lý (Rẽ nhánh `H=24` bước) | `profile_key_snapshots.ipynb` | Exact Snapshot Branching | `water_310K` mạnh nhất | `+0.0024` đến `+0.1425` | - | **Hoàn tất:** Giảm nhiệt nước (`water_310K`/`325K`) thắng ở cả 4/4 vị trí active; lưu `experiment_logs/snapshots/` |
| **Wave 1** | **Stage 1:** `ThermalResidualResNet` (`_free_drift`, `alpha_nn=0.5`) | `train_stage1_thermal.ipynb` | Balanced 3-Fold | **`-4.9062`** | **`+0.1630`** | **`0.00997`** *(Rank #308)* | **Đạt mốc vượt Base ở 6/6 tòa:** Đã submit LB & dùng `ThermalAugmentedPolicy` làm Base cho Wave 3 |
| **Wave 2** | **Stage 2:** Stochastic `IQL-AWR` + `CAPS` + `Safety Shield` (`WATER_ONLY=False`) | `train_and_evaluate.ipynb` | Balanced 3-Fold | `-5.0699` | `-0.0007` | *(Chưa submit)* | **AHU warp không vượt Base:** Fold 0,2 giữ Identity (`0.0000`), Fold 1 `-0.0020` -> thử Wave 2b `TARGET_WATER_ONLY=True` |
| **Wave 2b** | **meoluoi3 Ablation (8 runs):** `WATER_ONLY`, `No Shield`, `No CAPS`, **3-Paper Upgrade (`Soft-Margin 0.05 / 0.15` + Dodeja + DAWN)**, `Linear vs Spline` | Kaggle GPU T4 (`meoluoi3`) | Wave 0 3-Fold (`[1,4]\|[2,7]\|[5,8]`) | **`-5.0615`** *(Best Safe)* / **`-5.0511`** *(No Shield)* | **`+0.0077`** / **`+0.0181`** | **`0.00998`** *(`Run 4a`)* | **Hoàn tất 8-run Ablation:** `Spline > Linear`, khép kín Pareto 4 điểm (`1e-6 -> 0.05 -> 0.15 -> inf`), xác nhận DAWN (`critic_sens`, `val_diff`) & CAPS |
| **Wave 3** | **Stage 1 (`ThermalResidualResNet`) + Stage 2 (`run4a` 3-Paper Upgrade, MRO Parity `0.00000000`)** | `run6b_wave3_stage1_plus_stage2.ipynb` (`meoluoi3`) | Wave 0 3-Fold (`[1,4]\|[2,7]\|[5,8]`) | **`-4.8954`** | **`+0.1738`** *(+0.0108 vs S1)* | **`0.00997`** *(`Run 6b`)* | **Kỷ lục mới toàn team (thắng Base 6/6 tòa):** `MRO diff=0.00000000`, LB ngang đỉnh `0.00997` (Stage 2 thêm `+0.0108/864 = 1.25e-5/step`) |
| **Wave 4** | **Reward Insights & BC Baseline (`Run 7a`):** Counterfactual `Δr`, Asymmetric `2x`, Pure BC Spline | `run7a_overnight_reward_insights.ipynb` (`meoluoi3`) | Wave 0 3-Fold (`[1,4]\|[2,7]\|[5,8]`) | **`-5.0640`** *(`Δr`)* / `-5.0638` *(BC)* | **`+0.0053`** *(worst `-0.0042`)* | - | **Khử `99.58%` nhiễu thời tiết (`SNR 15.38x`):** `Δr` an toàn gấp `5.8x` Pure BC (`-0.0042` vs `-0.0241`, BC thua `18/30` kịch bản) |
| **Wave 5** | **Co-Adapted Wave 3 (`Run 7b`):** Stage-1 Replay + `Δr` (`Full4D` vs `WaterOnly`) + **6-Day Eval (`1728` steps)** | `run7b_overnight_true_wave3_coadapt.ipynb` (`meoluoi3`) | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.9080`** *(`Full4D`)* / `-4.9090` *(`Water`)* | **`+0.1613`** *(`+0.0013` vs S1)* | - | **Monotonic & 6-Day Durable:** `WaterOnly` thắng `17/30` hòa `13/30` thua **`0/30`**; dài hạn `1728` steps thắng S1 ở **cả `6/6` tòa** |
| **Wave 6a** | **Enriched v2 `LOOCV-6` + Unpinned Water Spline (`Run 8a`):** `17D` S1 (`2016` steps) + `ChannelAwareSplineWarp` + Demand Shield | `run8a_enriched_loocv6_wave3.ipynb` (`meoluoi3`) | 6-Fold LOOCV (`5/6` bldgs/fold) | **`-4.8782`** *(`WaterOnly`)* / `-4.8811` *(`Full4D`)* | **`+0.1910`** *(**`+0.0093`** vs S1 `-4.8876`)* | *(Sẵn sàng submit)* | **Kỷ lục mới toàn team:** `17D` S1 đạt `-4.8876`, Stage 2 `WaterOnly` tăng **35.7x** `Run 7b`, thắng **`17/30` hòa `13/30` thua `0/30`**, 7 ngày tăng `+0.0128/864st` |
| **Wave 6b** | **Cross-Weather + BOPTEST Reward + 3-Seed Significance (`Run 8b`):** `48` kịch bản (có `minneapolis`) + `3 Seeds` + `EPI=0` Ablation | `run8b_enriched_crossweather_boptest_reward.ipynb` (`meoluoi3`) | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.8834 ± 0.0005`** *(3 Seeds)* | **`+0.1858 ± 0.0005`** *(`+0.0040` vs S1)* | - | **NeurIPS 3-Seed & Ablations:** `17D Orig30` (`-4.8874`) > `CW48` (`-4.8970`); `45.66%` bước tiết kiệm 0 lỗ comfort; tắt `EPI` giảm gain `16.6%` & tăng lỗ đuôi `39.1%` |
| **Wave 7a** | **`LOOCV-6` Alpha Sweep + 5-Day RL (`Run 9a`):** `alpha_nn=1.0` (`pilot12`) + `1440` steps replay (`129,060` trans.) + `tau=0.7/0.8` | `run9a_loocv6_alpha_sweep_5day_rl.ipynb` (`meoluoi3`) | 6-Fold LOOCV (`5/6` bldgs/fold) | **`-4.8948`** *(`tau80`)* / `-4.8948` *(`tau70`)* | **`+0.1744`** *(`+0.0087` vs S1 `-4.9035`)* | - | **Không dùng submit:** `pilot12` thiên vị `fairbanks/atlanta` -> chọn `alpha=1.0` làm 18 kịch bản còn lại tụt `-0.0393`; Stage 2 vẫn giữ `17/13/0` |
| **Wave 7b** | **Tau Sweep + Climate-Gated 4D + 30-Day Eval (`Run 9b`):** `tau=0.6/0.7/0.8` WaterOnly + `OAT<=10°C` 4D + **`8,640`-step 30-Day Eval** | `run9b_climate_gated_and_30day_eval.ipynb` (`meoluoi3`) | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.8778`** *(`wateronly_tau60`)* | **`+0.1914`** *(**`+0.0096`** vs S1 `-4.8874`)* | *(Winner mới - Sẵn sàng submit)* | **Kỷ lục mới toàn team:** `17/13/0` (`0` thua), bác bỏ `climate_4d` (`8/19/3`, `-0.0107`), thắng **6/6 tòa** trên `8,640` bước (30 ngày, `0.005347`) |
| **Wave 10b** | **Smooth Base + Causal `31D` Parameter-Space AWR (`Run 10b`, Data v3):** Fast-Attack/Smooth-Decay Water + Comfort-Guarded `4D` Param-AWR (`2016` steps) | `run_smooth_base_parameter_awr_v3.ipynb` | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.9389`** *(864s)* / **`-12.6006`** *(2016s)* | **`+0.1303`** *(864s)* / **`+0.1417`** *(2016s vs `-12.7423`)* | - | **Param-AWR thắng Smooth Base `27/30` kịch bản:** Thắng `5/6` tòa (`Fairbanks +0.6512`, `B8 +0.4480`, `B2 +0.4339`); phát hiện `Singapore -0.1125` do ramp làm mát sớm |
| **NextGen Base** | **6-Arm Analytical Physics Base (`arm0..arm5`, Zero NN / Zero Exploit):** `2R2C` ARX + `91`-pt Econ + Inverse-Coil Water + **Energy-Balanced Free-Coast (`arm4`)** + **Symmetric Smoothstep Pre-Cool (`arm5`)** | `nextgen_physics_base.py` / `submit_nextgen_base_inference_only.ipynb` | Full 30 Scen (`2016s`) + 6 Scen (`8640s` 30-Day) | **`-4.7286`** *(864s)* / **`-12.2830`** *(2016s)* | **`+0.3406`** *(864s)* / **`+0.4593`** *(2016s)* / **`+1.9028`** *(30d)* | **`0.00984`** *(`arm5` — Kỷ lục LB mới!)* | **Đã xác nhận Public LB `0.00984` (`-0.00013` MAE so với `0.00997`):** Thắng lõi `0.00982` (`arm3`) trên **`27/30` kịch bản (7d)** và **`6/6` tòa nhà ở chu kỳ 30 ngày (`8640s`, `Est. LB MAE = 0.008339`)** |
| **NextGen + RL v3** | **Arm 5 (`0.00984`) + Domain-Aligned `35D` Parameter-Space IQL-AWR (`Data v3`, `tau=0.72`):** Expectile `V(s)` + Coordinate-Aligned `[precond, margin, water_headroom]` (`alpha=0.70`) | `nextgen_rl_v3.py` / `submit_nextgen_rl_v3_selfcontained.ipynb` | Material-Balanced 3-Fold OOF (`30` Scen x `2016s`) | **`-4.7235`** *(864s)* / **`-12.2673`** *(2016s)* | **`+0.3457`** *(864s)* / **`+0.4750`** *(2016s, **`+0.0157` vs Arm 5**)* | **`0.00984`** *(Giữ vững đỉnh LB)* | **Zero-regression trên LB (`7.8e-6`/bước < `1e-5` làm tròn LB):** Thắng `Arm 5` `17/30` kịch bản, giảm `comfort_regret` `-8.3%` (`-0.4502 -> -0.4130`), bác bỏ `arm6_full_if_else` (`-0.0138`) |
| **NextGen Apex v2** | **Poisson-Safe Apex (`apex_base_clean`, Pure NumPy, Zero `.pt`):** Online Self-Supervised `8-feat` RLS (`boost3`) + Cold-Safe Tank Free-Discharge + Asymmetric Smooth Margin `[0.032K, 0.080K]` + TOU/Pump Obj + `2R2C` Cooling Guard + **Poisson Occupancy-Gated Vacancy (`>=50` occ -> `15m`, `<50` -> `30m`)** | `nextgen_apex_hybrid.py` / `submit_nextgen_apex_inference_only.ipynb` | Full `30` Scen (`2016s`) + Official `30-Day` (`8640s` x `6` Bldgs) | **`-4.7059`** *(864s)* / **`-12.2322`** *(2016s)* | **`+0.3633`** *(864s)* / **`+0.5101`** *(2016s, **`+0.0508` vs Arm 5**)* / **`+0.0782`** *(30d vs Arm 5, Sum6 **`+0.4694`**)* | *(Sẵn sàng submit!)* | **Kỷ lục mới toàn diện (gấp `3.4x` gain RL v3):** Thắng `23/30` kịch bản & **`5/5` khí hậu** (7d), thắng **`5/6` tòa nhà ở chu kỳ 30 ngày (`-71.9737`, hạ `Est. LB MAE` `0.008339 -> 0.008330`)** |
| **NextGen Crown v4** | **Unified Crown v4 (`nextgen_crown_v4` + Pure-NumPy Hierarchical PPO `< 100 KB`, `0 torch`, `0 wu_weights`):** Lõi `Apex v3` (`310 K` Free-Coast + `2R2C ARX` + `8-Feat RLS` + `5-Step Shielded MPC` + `Tank vs ASHP` + `Poisson Vacancy`) + **`[C2]` `-8.0 K` drift** + **`[C1]` `262 K` + True-Sat `CtrlY` RLS (`3.5h`) + $C_{\text{tot}}$ Day 1-2 Fallback + Deep-Freeze Precharge** + **`[C4a/c]` 5% Econ + Desert Pre-Cool (`T > hi+2.5K`)** + **`[C5]` `0.80` `theta[:,5]` prior** | `nextgen_crown_v4.py` / `submit_nextgen_crown_v4_inference_only.ipynb` | `8` Rep (`2016s`) + Full `30` (`2016s`) + Official `30-Day` (`8640s` x `6` Bldgs) | **`-12.0703`** *(Full 30 x `2016s`)* / **`-22.1704`** *(8 Rep vs `ZeroNN -22.1768`)* | **`+0.6720`** *(30s vs Base, **`+0.2128` vs Arm 5**, **`+0.1620` vs Apex v2**)* / **`+1.9004`** *(30d vs Apex v2, Sum6 **`+11.4025`**!)* | **`0.00971`** *(Kỷ lục LB mới!)* | **KỶ LỤC MỚI TOÀN DIỆN (VƯỢT CẢ `ApexCrownZeroNN`):** Thắng `Arm 5` **`27/30`**, **`5/5` khí hậu**, **`6/6` tòa**; hạ 30-Day Mean **`-71.9737 -> -70.0733` (`Est. 30d MAE 0.008330 -> 0.008110`)**, giảm `comfort_regret` `-24.9%`! |
| **SMDP Options v4** | **Phase-Factored Semi-MDP (`smdp_options_v4`, `539` params, `< 5 KB` JSON) trên `Crown v4` (`0.00971`):** Paired Control-Variate GePPO (`12` iters x `1080s`) + Telescoping Option X-Ray (`O1_PRECOND`, `O2_OCC`, `O3_EOD`) | `hierarchical_residual_ppo.py` / `run_hierarchical_ppo_kaggle.ipynb` (`f8abb39`) | Fold 1 Unseen Bldgs (`B2, B5`: `10` Scen x `2016s`) | **`-9.7233`** *(Iter 12)* vs `-9.7226` *(Crown v4)* | `-0.0007` *(W/L `7/3`, worst `-0.0353` -> Gate giữ Zero-Init)* | *(Không thay đổi Submit)* | **Chẩn đoán X-Ray cực giá trị:** **`O1_PRECOND_LRN` thắng lớn `+0.1630`** (`B2/denver_8 +0.0295`, `B2/fairbanks_2` snap `+0.0336`) + `O3_EOD +0.0017`, nhưng bị **`O2_OCC` (`-0.1716` do bias `sigmoid(-3)=0.0474 > 0`)** triệt tiêu -> Khóa `O2 = 0` (`O1+O3` only) ở v4.1! |

---

## CleanV3 × Crown · ablation H1, H3, H4 và kiểm chứng Full6

Trên 30 kịch bản × 8.640 bước, 07 H3+H4 đạt **0.0066471258** và 01 Full6 đạt **0.0066480194**. So trực tiếp, 07 thắng 11 và thua 19. Public LB do nhóm ghi nhận là **0.00957** cho cả 01 và 07, **0.00959** cho 04. Ở lượt 7 ngày cùng seed, 09 kém Full6 0.14013%, còn 10 hòa 30/30. Điểm 30 ngày của 09/10 đang chờ thực nghiệm. [Notebook và quy trình chạy](notebooks/crown_meo_30d/README.md) · [Số liệu 30 ngày](experiment_logs/wave_crown_meo/30d/comparison/ranking.csv) · [Số liệu 7 ngày](experiment_logs/wave_crown_meo/7d/report_7d.json).

## Crown v7 thuần vật lý · 11/12/2026

[Phương pháp, kết quả và giới hạn](experiment_logs/wave_crown_v7_physics/README.md) · [Notebook và mã nguồn](notebooks/crown_v7_physics/README.md)

Điểm dưới đây là trung bình trị tuyệt đối của reward trung bình mỗi bước trên 30 kịch bản train × 8.640 bước. Điểm thấp hơn tốt hơn. Bảng này dùng thang điểm khác với bảng 864 bước phía trên.

| Chính sách | Điểm 30 ngày | Thắng / Hòa / Thua so với v6 | Quyết định |
| --- | ---: | ---: | --- |
| Crown v6 đã ghim | 0.006662063594 | — | Đối chứng khớp cả 3 lần chạy 30 ngày |
| 01 OccRelax6 | **0.006660181861** | 7 / 23 / 0 | Giữ làm ứng viên cho nhánh vật lý, chưa có điểm LB |
| 02 Weather + CtrlY | 0.006663289546 | 0 / 27 / 3 | Loại mức cộng cố định 10 phút |
| 03 Combined | — | — | Đã tạo notebook, chưa có kết quả |

Đợt này giữ nguyên Crown v6 và các nhánh RL của nhóm. Bản 01 nới cận dưới thêm 3 K ở vùng được suy ra đã trống. Tòa 7 đóng góp 69,7% mức cải thiện. Cần kiểm tra mức độ khái quát trước khi thay chính sách mặc định.

---

## World Model (`wm_lab/`) & Tập Dữ liệu Tiệm cận Tối ưu V3 · 11/12/2026

[Báo cáo đầy đủ cho nhóm (`wm_lab/REPORT_DATA_V3_AND_WM.md`)](wm_lab/REPORT_DATA_V3_AND_WM.md) · [Notebook thu thập Kaggle CPU](wm_lab/run_near_optimal_kaggle.ipynb)

- **Kiểm toán `Data v3` & `v2` theo `arXiv:2408.07986v1`:** `Data v3` (`42` eps explore) chỉ có `4.8%` quỹ đạo vào sweet-spot `[0.03, 0.35]` (`mean = +0.0119`, `32.9%` block `1h` ban đêm nổ mẫu số), còn `wm_lab v2` (`fold1_v2_train`) sụp đổ `100.0%` (`mean = +1.3612`), dẫn tới `DPC_FineTuned` thua sâu trên Fold 1 (`phoenix_6 -41.857`, `fairbanks_2 -399.641`, `denver_3 -35.589` vs `Crown_v6_Base -4.030 / -12.204 / -2.161`).
- **Bộ dữ liệu `Near-Optimal V3` (`27D` state, `9D` action, `ep_last_state`, `z_cmf_regret`, `OU rho=0.80`, `sigma=0.05`, `disc_scale=0.025`, `hold=2`, nhánh `OccRelax6`):**
  - Sửa bug khóa `VAV_*` vs `room_*` trong `zone_reward_infos` đưa sai số cộng gộp tiện nghi từng phòng từ `1.2470` xuống **`1.19e-07`**, và thêm `ep_last_state` giảm lỗi biên tập `6.4805°C -> 0.0°C`.
  - Trên **Pilot-6 V3** (`30` eps $\times$ `864` bước, `1,395,360` mẫu zone): **`100.0%` vào vùng `[-0.05, 0.35]`**, **`0.0%` sụp đổ**, `mean delta_tau = +0.0795`.
  - **Kiểm chứng học trên Fold 1 unseen (`validate_dataset_v3.py`):** `27D/9D` giảm `eng_MAE` (`0.02965 -> 0.02446`) và `dt_MAE` (`0.0635°C -> 0.0511°C`); Value Critic `H=24` thắng `H=1` (`RTG_MAE: 0.1307 -> 0.1108`, `Pearson: 0.7980 -> 0.8763`); chuyển AWR từ `TD(0)` thô (lệch `90x` ngày/đêm) sang phản thực tế `CRN` nâng `denver_3` lên **`-15.763`** (`>2.2x` so với `DPC v2`) và xác nhận cần chạy đủ 30 kịch bản trên Kaggle ([`run_near_optimal_kaggle.ipynb`](wm_lab/run_near_optimal_kaggle.ipynb)) để mọi Fold đủ cả 5 khí hậu.

---

## Chi tiết từng Đợt (Điền theo mẫu sau mỗi lần chạy Kaggle)

### Wave 0: CPU Data Collection & Building Trend Profiling (`collect_and_profile.ipynb`)
- **Trạng thái:** Hoàn tất (`51,480` RL samples; `1,392,130` Zone thermal samples; Base Mean `-5.0692`).
- **Thư mục log:** `experiment_logs/wave_0_profile/` (`base_scores_empty_day_s864_n30.json`, `balanced_3fold_empty_day_s864_n30.json`, `building_trends_profile.png`)
- **Phân hoạch 3-Fold ban đầu của Wave 0** (Max Standardized Deviation = `1.374`):
  - `Fold 0 = ["building_train_1", "building_train_4"]` (`val_base = -5.039`, `tr_base = -5.084`)
  - `Fold 1 = ["building_train_2", "building_train_7"]` (`val_base = -5.672`, `tr_base = -4.768`)
  - `Fold 2 = ["building_train_5", "building_train_8"]` (`val_base = -4.497`, `tr_base = -5.355`)
- **Cập nhật chuẩn hóa 3-Fold cân bằng thêm vật liệu (`ext_cond`, `ext_dens`) & `rls` cho các Wave tiếp theo** (`balanced_3fold_empty_day_s864_n30.json`, Max Deviation = `1.322`, Base spread giảm từ `1.175` xuống `0.283`):
  - `Fold 0 = ["building_train_1", "building_train_7"]` (`val_base = -5.252`, `ext_dens = 1191.0`, `cond = 0.380`)
  - `Fold 1 = ["building_train_2", "building_train_5"]` (`val_base = -4.970`, `ext_dens = 882.4`, `cond = 0.321` — dùng làm Fast 1-Split Holdout `Train=1,4,7,8 / Test=2,5`)
  - `Fold 2 = ["building_train_4", "building_train_8"]` (`val_base = -4.986`, `ext_dens = 806.9`, `cond = 0.226`)
- **Bảng `th_summary` (Sai số RLS):**
  - `building_train_1` (`168,090`): MAE `0.0146` K, RMSE `0.0852` K, `>0.3K`: `0.58%`
  - `building_train_2` (`366,350`): MAE `0.0245` K, RMSE `0.1791` K, `>0.3K`: `1.22%`
  - `building_train_4` (`232,740`): MAE `0.0120` K, RMSE `0.0756` K, `>0.3K`: `0.36%`
  - `building_train_5` (`340,490`): MAE `0.0116` K, RMSE `0.0475` K, `>0.3K`: `0.29%`
  - `building_train_7` (`155,160`): MAE `0.0147` K, RMSE `0.0780` K, `>0.3K`: `0.64%`
  - `building_train_8` (`129,300`): MAE `0.0248` K, RMSE `0.1590` K, `>0.3K`: `1.23%`
- **Nhận xét từ `building_trends_profile.png`:**
  - `corr_water` dương nhất quán ở cả 6 tòa (`+0.025` đến `+0.219`, mạnh nhất ở `building_train_8` `+0.219`, `building_train_5` `+0.124`, `building_train_7` `+0.095`) và `corr_recirc` dương nhẹ ở cả 6 tòa (`+0.030` đến `+0.104`), trong khi `corr_press` âm nhẹ (`-0.019` đến `-0.138`) và `corr_sat` phân hóa theo tòa (`-0.060` đến `+0.106`).
  - Sai số RLS tập trung cao hơn ở `building_train_2` và `building_train_8` (~`1.22–1.23%` bước lệch `>0.3K`), là hai tòa nặng nhất và có dư địa cho Stage 1 / Stage 2.

---

### Snapshots: Key-Position Counterfactual Snapshot Profiler (`2026-11-27`)
- **Môi trường chạy:** Kaggle CPU (`SCENARIOS_PER_BLDG = 2`, `12` kịch bản, `STEPS_SCAN = 864`, `HORIZON = 24`; fix lỗi `SuperLU` deepcopy trong `key_snapshot_profiler.py`).
- **File đính kèm:** `experiment_logs/snapshots/` (`key_snapshots_matrix.csv`, `key_snapshots_summary.csv`, `key_snapshots_detail.csv`, `key_snapshots_heatmap.png`)
- **Kết quả nổi bật (Mean 2h Gain vs Base):**
  - `POS_1_MORNING_WARMUP` (`n=12`): `water_310K` **`+0.0464`** (win `33.3%`), `water_325K` `+0.0318` (`33.3%`), `press_-25%` `+0.0122` (win `58.3%`); `recirc_eco` `-0.0633`, `sat_-2K` `-0.0461`.
  - `POS_2_PEAK_COOLING` (`n=11`): `water_310K` / `water_325K` **`+0.0041`** (win `27.3%`), `press_-25%` `+0.0000` (`9.1%`); `press_+25%` `-0.0373`, `recirc_eco` `-0.0253`.
  - `POS_3_MILD_SHOULDER` (`n=4`): `water_310K` **`+0.1425`** (win **`100.0%`**), `water_325K` `+0.0933` (`100.0%`), `sat_+2K` `+0.0003` (`25.0%`); `recirc_eco` `-0.1053`, `sat_-2K` `-0.0608`.
  - `POS_5_EMPTY_DAY_START` (`n=1`): tất cả arm vật lý đều `0.0000`.
  - `POS_6_WEEKEND_WATER_HOLD` (`n=4`): `water_310K` / `water_325K` **`+0.0024`** (win **`100.0%`**), các arm AHU `0.0000`.
- **Kết luận:** Giảm nhiệt nước nóng (`water_310K`/`325K`) là quyết định thắng rõ rệt nhất nhờ tiết kiệm energy & carbon, trong khi hạ áp suất nhẹ (`press_-25%`) chỉ có lợi ở `POS_1_MORNING_WARMUP`.

---

### Wave 1: Stage 1 Physics-Informed Thermal Residual Net (`2026-11-27`)
- **Môi trường chạy:** Kaggle GPU (`train_stage1_thermal.ipynb`)
- **Cấu hình chính:** `EPOCHS = 20`, `BATCH_SIZE = 2048`, `LR = 1e-3`, `best_alpha = 0.5` (`stage1_config.json`)
- **File đính kèm:** `experiment_logs/wave_1_thermal/` (`oof_stage1_thermal.csv`, `stage1_thermal_curves.png`, `stage1_config.json`)
- **Kết quả chi tiết (3-Fold OOF, 864 steps, 30/30 kịch bản):**
  - Fold 0 (`["building_train_1", "building_train_7"]`): Base `-5.2525` -> ThermalNN `-5.2096` (**Diff `+0.0429`**) — `B1: +0.0395`, `B7: +0.0462`
  - Fold 1 (`["building_train_2", "building_train_5"]`): Base `-4.9695` -> ThermalNN `-4.8118` (**Diff `+0.1578`**) — `B2: +0.2762`, `B5: +0.0394`
  - Fold 2 (`["building_train_4", "building_train_8"]`): Base `-4.9857` -> ThermalNN `-4.6974` (**Diff `+0.2883`**) — `B4: +0.1178`, `B8: +0.4588`
  - **OOF Mean:** Base `-5.0692` -> ThermalNN **`-4.9062`** (**Diff `+0.1630`**)
- **Phân tích:** Cả `6/6` tòa nhà unseen đều tăng điểm rõ rệt; hai tòa nặng nhất và sai số RLS cao nhất (`building_train_8` `+0.4588` và `building_train_2` `+0.2762`) hưởng lợi mạnh nhất khi bổ sung `hod_sin/cos` + `occ_norm` vào `_free_drift`.
- **Đề xuất:** Submit Stage 1 (`ThermalAugmentedPolicy`) lên Kaggle LB, và thử nghiệm dùng `ThermalAugmentedPolicy` làm Base cho Stage 2 / Wave 3.

---

### Wave 2: Stage 2 Stochastic IQL-AWR + CAPS + Safety Shield (`2026-11-27`)
- **Môi trường chạy:** Local RTX 4060 (`train_and_evaluate.ipynb`)
- **Cấu hình chính:** `BASE_MODE='empty_day'`, `COMFORT_SHIELD=True`, `TARGET_WATER_ONLY=False`, `TRAIN_ITERS=3000`, `BATCH_SIZE=256`, `IQL_TAU=0.70`, `BETA_AWR=3.0`, `EPI_PENALTY=0.50`
- **File đính kèm:** `experiment_logs/wave_2_iql_warp/` (`oof_stage2_iql_warp.csv`, `oof_stage2_iql_warp.png`, `stage2_iql_curves.png`, `stage2_config.json`)
- **Kết quả chi tiết (3-Fold OOF, 864 steps, 30/30 kịch bản):**
  - Fold 0 (`["building_train_1", "building_train_7"]`): Base `-5.2525` -> Warp-IQL `-5.2525` (`Diff +0.0000`, `shield_rate = 0.00%`, `BestTrainedPilotDiff = -0.0011`)
  - Fold 1 (`["building_train_2", "building_train_5"]`): Base `-4.9695` -> Warp-IQL `-4.9716` (`Diff -0.0020`, `shield_rate = 4.32%`, `BestTrainedPilotDiff = +0.0022`) — `B2: -0.0033`, `B5: -0.0008`
  - Fold 2 (`["building_train_4", "building_train_8"]`): Base `-4.9857` -> Warp-IQL `-4.9857` (`Diff +0.0000`, `shield_rate = 0.00%`, `BestTrainedPilotDiff = -0.0039`)
  - **OOF Mean:** Base `-5.0692` -> Warp-IQL `-5.0699` (**Diff `-0.0007`**)
  - **Mean 4D ResiP Gate `[SAT, Press, Recirc, Water]`:** `[0.0541, 0.0790, 0.0751, 0.0781]`
- **Phân tích:** Cơ chế `SavedSafeDiff` đã giữ Identity an toàn ở Fold 0 và Fold 2 khi `BestTrainedPilotDiff <= 0`; Fold 1 tăng nhẹ trên 1 kịch bản pilot nhưng giảm `-0.0020` trên full 10 kịch bản. Khớp với kết quả `Snapshots`, bộ giải AHU vật lý `x_base[:3]` đã gần tối ưu cục bộ, dư địa chính nằm ở `water_target`.
- **Đề xuất Wave tiếp theo:** Bật **`TARGET_WATER_ONLY = True`** (Wave 2b) hoặc ghép chồng **`ThermalAugmentedPolicy` + `TARGET_WATER_ONLY = True`** (Wave 3) và chạy lại `profile_key_snapshots.ipynb` với checkpoint Stage 1/2.

---

### Wave 2b: meoluoi3 Ablation — Residual RL Combination, Safety Shield & 3-Paper Upgrades (`2026-11-27`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU Tesla T4 (`SEED = 42`, `BASE_MODE = 'empty_day'`, `STEPS_EVAL = 864`, 30/30 kịch bản).
- **Lưu ý phân hoạch:** Toàn bộ 8 phiên chạy trên **Wave 0 3-Fold (`[1,4] | [2,7] | [5,8]`)** (cùng cache `warp_replay_empty_day_s864_n30.npz`, mốc Base `-5.0692`) để đảm bảo so sánh công bằng 100% giữa các ablation.
- **Thư mục log:** `experiment_logs/wave_2b_meoluoi3_ablation/` (`33` file nhẹ `.csv`, `.json`, `.png`, tổng ~`1.65 MB`).
- **Bảng kết quả 8 phiên Ablation (30 kịch bản, 864 steps):**

| Phiên (`folder`) | Toán tử / Cấu hình chính | OOF Mean | Diff vs Base | Worst Scenario | Shield Rate | Nhận xét chính |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `run5b_linear_residual` | **Linear (`a_base + Δa`)** + Soft-Shield `0.05` + Actor LN | `-5.0735` | **`-0.0043`** | `-0.0415` | `0.02%` | **Tệ nhất:** Cộng tuyến tính kém ổn định, hỏng Fold 2 (`B8 -0.0247`) |
| `run5a_softshield_actorLN` | Spline Warp + Soft-Shield `0.05` + **CÓ Actor LN** | `-5.0692` | `+0.0001` | `-0.0210` | `0.90%` | Kiểm chứng DAWN (2026): giữ Actor LN làm Fold 0 kẹt Identity |
| `run4b_3papers_water_only` | Spline Warp (3 Papers) + **`WATER_ONLY=True`** | `-5.0685` | `+0.0007` | **`0.0000`** | `0.00%` | **0/30 kịch bản âm**, thắng cả `6/6` tòa nhà |
| `run6a_pareto015` | Spline Warp (Full 3 Papers) + **Soft-Shield `0.15`** + Water Reach-Avoid + **DAWN Diagnostics** | `-5.0651` | `+0.0041` | `-0.0206` | `0.41%` | Khép kín Pareto (`1e-6 -> 0.05 -> 0.15 -> inf`): `0.15` lỏng quá (`B4/denver_2: -0.0206`), khẳng định `0.05` là đỉnh tối ưu; `critic_sens=0.68-1.22`, `val_diff=+0.0061..+0.0112` |
| `run2_water_only` | Spline Warp + Shield cứng + **`WATER_ONLY=True`** | `-5.0643` | **`+0.0050`** | `-0.0044` | `0.00%` | Chỉnh chọn lọc nước nóng an toàn (`B8/fairbanks_8: +0.1002`) |
| `run3b_fork` | Spline Warp + No Shield + **tắt CAPS (`0.0`)** | `-5.0639` | `+0.0053` | `-0.0158`* | `0.00%` | Tắt CAPS làm tụt điểm >3x so với `run3_no_shield` -> CAPS bắt buộc |
| `run4a_3papers_full4d` *(Best Safe)* | **Spline Warp + Soft-Shield `0.05` + gỡ trần Water (Dodeja) + BỎ Actor LN (DAWN) + Multi-Weather Pilot** | **`-5.0615`** | **`+0.0077`** | **`-0.0097`** | `0.73%` | **Cân bằng Safety-Optimality tốt nhất:** giảm lỗ worst-case **8.7x** so với `run3`, đảo ngược `B1/fairbanks_1` từ `-0.0843 -> +0.0524` (**Kaggle LB: `0.00998`**) |
| `run3_no_shield` *(Max Mean)* | Spline Warp + **`COMFORT_SHIELD=False`** + CAPS | **`-5.0511`** | **`+0.0181`** | **`-0.0843`** | `0.00%` | Cao nhất (`B2/fairbanks_2: +0.6163`) nhưng rủi ro đuôi cao 8.7x |

- **Kết luận & Đề xuất Wave 3:**
  1. **Spline Warp vượt trội Cộng tuyến tính** (`+0.0077` / `+0.0001` vs `-0.0043`).
  2. **Đường cong Pareto 4 điểm (Galesloot 2026):** `1e-6` (`-0.0016`) -> **`0.05` (`+0.0077`, worst `-0.0097`)** -> `0.15` (`+0.0041`, worst `-0.0206`) -> `inf` (`+0.0181`, worst `-0.0843`). Khẳng định **`0.05` là interior optimum** thực sự!
  3. **DAWN (Ma et al., 2026):** Bỏ `LayerNorm` trên Actor đẩy Full 4D từ `+0.0001` lên **`+0.0077`**; log `dawn_diagnostics.json` (`run6a`) xác nhận `critic_sens` ổn định (`0.68–1.22`) và `val_diff` dương bị chặn (`+0.0061..+0.0112`) xuyên suốt cả 3 fold.

---

### Wave 3: Stage 1 Thermal + Stage 2 Brea_D 3-Paper Combination (`2026-11-28`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU Tesla T4 (`run6b_wave3_stage1_plus_stage2.ipynb`, `SEED = 42`, `STEPS_EVAL = 864`, 30/30 kịch bản).
- **Cấu hình chính:** Ghép trực tiếp **Stage 1 (`ThermalResidualResNet`, `alpha_nn = 0.5`, 20 epochs/fold)** làm Base cho **Stage 2 (`run4a`: Soft-Margin Shield `0.05` + Dodeja Unclamped Water & Test-time Ensemble Variance Gating + DAWN bỏ Actor LN + Multi-Weather Pilot)** sau khi vá lỗi MRO `_cur_ctx`/`_prev_ctx` trong `WarpResiPMixin`.
- **File đính kèm:** `experiment_logs/wave_3_stage1_plus_stage2/` (`oof_stage2_iql_warp.csv`, `oof_stage2_iql_warp.png`, `stage2_iql_curves.png`, `stage2_config.json`).
- **Kiểm định toán học (Wave 3 MRO Zero-Diff Sanity):** `S1 = -0.474906 | S1+IdWarp = -0.474906 | diff = 0.00000000` (khớp tuyệt đối 100%).
- **Kết quả chi tiết (3-Fold OOF, Wave 0 split `[1,4]|[2,7]|[5,8]`, 30/30 kịch bản):**
  - Fold 0 (`["building_train_1", "building_train_4"]`): Base `-5.0390` -> S1+S2 **`-4.9637`** (`Diff +0.0753`, `B1: +0.0438`, `B4: +0.1067`)
  - Fold 1 (`["building_train_2", "building_train_7"]`): Base `-5.6720` -> S1+S2 **`-5.4756`** (`Diff +0.1964`, `B2: +0.3288`, `B7: +0.0640`; Safe Fallback giữ nguyên S1 không tụt điểm)
  - Fold 2 (`["building_train_5", "building_train_8"]`): Base `-4.4967` -> S1+S2 **`-4.2470`** (`Diff +0.2497`, `B5: +0.0430`, `B8: +0.4565`)
  - **OOF Mean:** Base `-5.0692` -> S1+S2 **`-4.8954`** (**Diff `+0.1738` vs Base**, vượt Stage 1 đơn lẻ `-4.9062` thêm **`+0.0108`**!)
  - **Kịch bản nổi bật:** `B8/fairbanks_8 (+1.3819)`, `B2/fairbanks_2 (+1.1600)`, `B8/phoenix_4 (+0.5423)`, `B4/denver_2 (+0.5142)`; `shield_rate = 0.11%`; thắng Base ở **cả 6/6 tòa nhà**.
- **Phân tích & Hướng tiếp theo:**
  - Cơ chế **Safe Identity Fallback** hoạt động chính xác ở Fold 1 khi tập replay Stage 2 cũ (`EmptyDay`) có *Offline Distribution Shift* so với quỹ đạo Stage 1.
  - **Kết quả Kaggle Public LB chính thức:** **`submit_run4a_inference_only` (V4) = `0.00998`** (Stage 2 độc lập trên Base gốc), **`submit_run6b_wave3_inference_only` (V1) = `0.00997`** (ngang đỉnh Stage 1 `0.00997` và được Kaggle Auto-select; lý do hiển thị cùng `0.00997` là do thang LB chia cho `8640` bước — mức `+0.0108/864 = 1.25e-5/step` nằm ở chữ số thập phân thứ 5–6).

---

### Wave 4: Reward Shaping Insights & Pure BC Comparison (`run7a_overnight_reward_insights.ipynb`, `2026-11-28`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`4.50h` wall-clock, `SEED = 42`, `BASE_MODE = 'empty_day'`, Wave 0 3-Fold `[1,4]|[2,7]|[5,8]`, 30/30 kịch bản, `864` steps).
- **Thư mục log:** `experiment_logs/wave_4_reward_insights/` (`12` file nhẹ `72.5 KB`: `overnight_7a_reward_ablation_summary.csv`, `reward_variance_diagnostics.json`, `overnight_7a_reward_comparison.png`, `exp1/2/3`).
- **Chẩn đoán phương sai hàm thưởng (`reward_variance_diagnostics.json`):**
  - Raw N-step return `std = 0.11070` -> Counterfactual Residual Reward (`Δr = r_n - r_anc`) `std = 0.00720` (**khử `99.58%` phương sai thời tiết ngoại sinh, tăng Amplitude SNR `15.38×`**).
  - `69.40%` mẫu thăm dò quanh Base có `Δr < 0` (`p05 = -0.00906` sâu gấp đôi `p95 = +0.00488`), khẳng định Base nằm sát vách đá bất đối xứng.
- **Bảng kết quả 3 thí nghiệm (`overnight_7a_reward_ablation_summary.csv`):**
  - `exp1_counterfactual_delta_reward` (`Δr = r_n - r_anc` + RMS-Normalized AWR): OOF **`-5.0640`** (`Diff +0.0053`, **worst `-0.0042`**, `shield_rate = 0.74%`, `DAWN val_diff = +0.036..+0.084`). **An toàn nhất trong các bản Full-4D** (giảm lỗ đuôi `2.3×` so với `Run 4a` `-0.0097` và `5.8×` so với Pure BC).
  - `exp2_asymmetric_comfort_tail_reward` (`2.0×` phạt đuôi âm + `tau = 0.75`): OOF `-5.0675` (`Diff +0.0017`, worst `-0.0059`, win `11/30`). Vì hàm regret gốc đã phạt bậc 2 và `69.4%` mẫu âm, phạt thêm `2.0×` gây **Over-conservatism**.
  - `exp3_pure_behavior_cloning_warp` (Pure BC, không Reward/Critic, phục vụ Mốc `11/12`): OOF `-5.0638` (`Diff +0.0054`, **worst `-0.0241`**, chỉ thắng `3/30` và **thua `18/30` kịch bản**). Chứng minh **Offline RL + Critic (`exp1`/`run4a`) vượt trội Pure BC về độ an toàn và tính nhất quán**.

---

### Wave 5: Co-Adapted Wave 3 (Stage-1 Replay + `Δr` + 6-Day Long-Horizon Eval, `2026-11-28`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`run7b_overnight_true_wave3_coadapt.ipynb`, `4.33h` wall-clock, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`).
- **Thư mục log:** `experiment_logs/wave_5_coadapt_wave3/` (`8` file nhẹ `12.4 KB`: `overnight_7b_wave3_summary.csv`, `long_horizon_multiweek_eval.csv`, `stage1_coadapt_oof_scores.json`, `w3_coadapt_*`).
- **Kết quả Co-Adapted 3-Fold (`864` steps, 30/30 kịch bản, mốc Base `-5.0692` -> Stage 1 `-4.9093` = `+0.1599`):**
  - `w3_coadapt_deltarew_full4d`: OOF **`-4.9080`** (`+0.1613` vs Base, **`+0.0013` vs Stage 1**, `shield_rate = 0.64%`, thắng Stage 1 `12/30`).
  - `w3_coadapt_deltarew_wateronly`: OOF **`-4.9090`** (`+0.1602` vs Base, `+0.0003` vs Stage 1, **`shield_rate = 0.00%`**) — đạt **Monotonic Improvement tuyệt đối: `17 thắng / 13 hòa / 0 thua`** (`worst_vs_stage1 = 0.000000`, dương ở cả `3/3` Fold).
- **Kiểm chứng dài hạn `1728` steps (6 ngày liên tục trên 6 tòa nhà, `long_horizon_multiweek_eval.csv`):**
  - Quy đổi `/864 steps`: Base `-13.3872` -> Stage 1 `-13.1066` (`+0.2806`) -> Wave 3 **`-13.1024`** (**`+0.2848` vs Base**, **`+0.0042` vs Stage 1**, không bị drift ở `0/6` tòa: `B2/fairbanks_2 +0.0135`, `B1/fairbanks_1 +0.0073`, `B7/fairbanks_7 +0.0026`, `B5/phoenix_1 +0.0017`).

---

### Wave 6a: Enriched v2 `LOOCV-6` + Unpinned Water Spline (`run8a_enriched_loocv6_wave3.ipynb`, `2026-11-28`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`4.12h` wall-clock, `6-Fold LOOCV`, `30/30` kịch bản).
- **Thư mục log:** `experiment_logs/wave_6a_enriched_loocv6/` (`13` file nhẹ `25.0 KB`: `run8a_enriched_loocv6_summary.csv`, `stage1_17d_loocv6_metrics.csv`, `run8a_7day_2016_eval.csv`, `oof_stage2_iql_warp.csv`, `v2_7day_boptest_audit.csv`, ...).
- **Nâng cấp cốt lõi:**
  1. **Enrichment v2 + 7-Day (`2016` steps) + `6-Fold LOOCV`:** `3,252,610` mẫu nhiệt `17D` -> Stage 1 giảm MAE `22.96%–41.66%` trên cả `6/6` tòa ẩn, đạt OOF **`-4.887551`** (`+0.181672` vs Base, vượt Stage 1 11D 3-Fold `-4.906247` thêm `+0.0187`).
  2. **Gỡ 3 nút thắt Stage 2 (`ChannelAwareSplineWarp` + Demand Water Shield + Active-Fold Ensemble):** Mở biên kênh nước (`bound=1.65, max_d=6.50`, hạ được `345 K -> 310 K`) và thu `77,220` transitions Multi-Policy (`Anchor + Ortho + PIDWaterReset`).
- **Kết quả 30 kịch bản OOF (`864` steps):**
  - `loocv6_v2_unpinned_wateronly` *(Winner)*: OOF **`-4.878238`** (**`+0.190984` vs Base**, **`+0.009313` vs 17D Stage 1** — tăng **`35.7x`** so với `Run 7b Water-Only`!), **`17` thắng / `13` hòa / `0` thua** (`worst_vs_stage1 = 0.000000`, `shield_rate = 0.00%`), dương ở **cả `6/6` tòa** (`B1: +0.0226`, `B8: +0.0152`, `B7: +0.0072`, `B4: +0.0066`, `B5: +0.0030`, `B2: +0.0012`).
  - `loocv6_v2_unpinned_full4d`: OOF `-4.881112` (`+0.188110` vs Base, `+0.006439` vs S1, nhưng `phoenix` bị lỗ `-0.0392`).
- **Kiểm chứng đủ 7 ngày (`2016` steps, `run8a_7day_2016_eval.csv`):**
  - Quy đổi `/864 steps`: Base `-11.7395` -> Stage 1 `-11.4522` (`+0.2873`) -> Wave 3 **`-11.4394`** (**`+0.3001` vs Base**, **`+0.0128` vs Stage 1**, dương ở **cả `6/6` tòa**).

---

### Wave 6b: Cross-Weather Enrichment + BOPTEST Reward + 3-Seed NeurIPS Significance (`run8b_enriched_crossweather_boptest_reward.ipynb`, `2026-11-28`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`6.79h` wall-clock, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, `48` kịch bản train gồm `+18` kịch bản có `minneapolis_1..6`).
- **Thư mục log:** `experiment_logs/wave_6b_crossweather_boptest/` (`17` file nhẹ `29.7 KB`: `cross_weather_stage1_ablation.csv`, `boptest_reward_decomposition_diagnostics.json`, `run8b_all_experiments_summary.csv`, `neurips_3seed_significance_table.csv`, ...).
- **Kết quả & Insight chính:**
  1. **Enrichment (`17D`) > Cross-Weather (`48` kịch bản):** `17D Orig30` đạt `-4.887383` (`+0.181839` vs Base), trong khi `17D CrossWeather48` đạt `-4.896999` (`+0.172223`) do thêm nhiều kịch bản lạnh làm lệch phân phối khí hậu khi chạy closed-loop.
  2. **Phân rã BOPTEST (`123,552` transitions):** **`45.66%`** bước thăm dò tiết kiệm chi phí năng lượng mà **không tăng vi phạm comfort (`ΔComfort <= 0`)**; `std(ΔCarbon) = 0.0768` cao gấp `2.57x` `std(ΔEnergy) = 0.0299`.
  3. **Bảng 3-Seed NeurIPS (`Seeds 42, 123, 2026`, `boptest_guarded`):** OOF **`-4.883407 ± 0.000532`** (`+0.185815 ± 0.000532` vs Base, **`+0.003975 ± 0.000532`** vs S1 — dương cả `3/3` seed).
  4. **Ablation `EPI_PENALTY` (`Seed 42`):** Tắt phạt bất định (`0.50 -> 0.00`) làm giảm gain trên S1 **`16.6%`** (`+0.003400 -> +0.002836`) và tăng lỗ kịch bản tệ nhất **`39.1%`** (`-0.011863 -> -0.016496`).

---

### Wave 7a: LOOCV-6 Alpha Sweep + 5-Day RL (`run9a_loocv6_alpha_sweep_5day_rl.ipynb`, `2026-11-29`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`6.35h` wall-clock, `6-Fold LOOCV`, `30/30` kịch bản).
- **Thư mục log:** `experiment_logs/wave_7a_loocv6_alpha_sweep/` (`run9a_summary.csv`, `run9a_stage1_17d_alpha_sweep.csv`, `oof_stage2_iql_warp.csv`, `stage1_config.json`, `stage2_config.json`, ...).
- **Kết quả & Chẩn đoán:**
  1. **Alpha Sweep (`pilot12`):** Trên 12 kịch bản mẫu (`6 fairbanks + 6 atlanta`), `alpha_nn = 1.00` đạt `-5.934168` (`+0.019078` so với `0.50`), nhưng trên **18 kịch bản còn lại lại tụt `-0.039308`** (`phoenix -0.0659`, `denver -0.0311`, `atlanta -0.0224`, `singapore -0.0209`). Do đó Stage 1 30 kịch bản rớt từ `-4.887551` xuống **`-4.903504`**.
  2. **5-Day RL (`129,060` transitions, `3500` iters):** `loocv6_5day_water_tau80` đạt **`-4.894794`** (`+0.174428` vs Base, `+0.008710` vs S1, **`17/13/0`**), `loocv6_5day_water_tau70` đạt `-4.894795` (`17/13/0`). Không dùng để submit vì nền Stage 1 `alpha=1.0` bị lệch khí hậu.

---

### Wave 7b: Tau Sweep + Climate-Gated 4D + Official 30-Day Eval (`run9b_climate_gated_and_30day_eval.ipynb`, `2026-11-29`)
- **Người chạy / Môi trường:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`4.68h` wall-clock, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, `alpha_nn=0.50`).
- **Thư mục log:** `experiment_logs/wave_7b_climate_gated_30day/` (`run9b_tau_and_climate_summary.csv`, `run9b_official_30day_8640_eval.csv`, `oof_stage2_iql_warp.csv`, `stage1_config.json`, `stage2_config.json`, ...).
- **Kết quả & Insight chính:**
  1. **Tau Sweep (Water-Only):** **`wateronly_tau60`** (`tau=0.6, beta=2.0`) đạt **`-4.877814`** (**`+0.191408`** vs Base, **`+0.009569`** vs S1 `-4.887383`, **`17/13/0`**, `worst = 0.0000`) — **Kỷ lục OOF mới toàn team** (vượt `Run 8a` `-4.878238` nhờ Stage 2 `+0.000236`, Stage 1 `+0.000168`, `tau=0.6` `+0.000020`). `tau=0.70` (`-4.877834`) và `tau=0.80` (`-4.877842`) gần như bất biến (`24/30` kịch bản trùng khít).
  2. **Bác bỏ `climate_adaptive_4d` (`OAT <= 10°C`):** Đạt `-4.879646` (`8/19/3`, `worst = -0.010690` ở `B8/fairbanks_8`, Fold 1 fallback về Identity `0.0`).
  3. **Kiểm chứng 30 ngày (`8,640` bước x `6` tòa nhà, `run9b_official_30day_8640_eval.csv`):** `wateronly_tau60` **thắng 6/6 tòa** trước cả Base lẫn Stage 1 (Mean Total: Base `-46.6767` -> S1 `-46.2859` -> **W3 `-46.1964`**, `lb_mae = 0.005347`). Stage 2 nâng tỷ trọng đóng góp từ `6.9%` (3 ngày) lên **`18.6%`** (30 ngày), cứu ngược `B1/atlanta_2` (`+0.2224` vs S1).

---

### Wave 10b: Smooth Base Physics & Causal 31D Parameter-Space AWR (`run_smooth_base_parameter_awr_v3.ipynb`, `2026-11-29`)
- **Người chạy / Môi trường:** `dphong` — Kaggle GPU (`SEED = 42`, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, Dataset `data_v3`, `30/30` kịch bản x `2016` steps = 7 ngày).
- **Thư mục log:** `experiment_logs/wave_10b_smooth_base_param_awr/` (`oof_run10b_summary.csv`, `run10b_smooth_base_results.csv`, `run10b_submission_metadata.json`, `run10b_smooth_base_report.png`).
- **Sửa lỗi & Kiến trúc chính (`smooth_physics_foundation.py`):**
  1. Khử cập nhật kép RLS (`_learned_step`), tách kiểm tra phanh an toàn không tác dụng phụ (`_raw_comfort_low_high`), giữ `recovery_steps = 1.0` trong giờ làm việc và chuyển tiếp standby mượt 30 phút sau `empty_confirm_hours`.
  2. Thay khóa nước nóng 72h cứng bằng **Fast-Attack / Smooth-Decay theo khí hậu** (bơm tức thời `345K` khi có tải sưởi/interlock, giữ ấm 72h ở khí hậu đóng băng và hạ mượt về `310K` sau 1h rảnh ở trời ấm).
  3. **Causal `31D` `ParameterActorNet` (`Zero-Init Identity`):** Dự đoán độ lệch chuẩn hóa `[-1, 1]^4` cho `[precondition_hours, empty_confirm_hours, comfort_margin, water_target]` với mặt nạ kích thích từng trục (`axis_mask`) và rào chắn tiện nghi (`R_cmf`).
- **Kết quả chi tiết OOF 30 kịch bản (`2016` steps / quy chiếu `864` steps):**
  - `Base (EmptyDayConsistentPolicy)`: `864s = -5.0692` | `2016s = -12.7423`
  - `Smooth Base (Physics Only, 0 NN params)`: `864s = -4.9580` (**`+0.1112`**) | `2016s = -12.6407` (**`+0.1016`**, `comfort_regret = -0.7189`)
  - **`Smooth Base + Param-AWR (OOF)` *(Winner Run 10b)***: `864s = -4.9389` (**`+0.1303` vs Base**) | `2016s = -12.6006` (**`+0.1417` vs Base**, **`+0.0401` vs Smooth Base**, **thắng Smooth Base trên `27/30` kịch bản**, giảm phạt comfort xuống **`-0.6640`** và cải thiện worst-case từ `-0.2051 -> -0.1615`).
  - `Stage 1 (v3_18f) + Smooth + Param-AWR` *(chưa co-adapt)*: `864s = -5.0129` | `2016s = -12.6632` (`+0.0791` vs Base).
- **Phân tích theo Tòa nhà & Khí hậu (`2016s` Gain của `Smooth + Param-AWR` vs Base):**
  - **Thắng `5/6` tòa nhà:** `B8 (+0.4480)`, `B2 (+0.4339)`, `B4 (+0.0273)`, `B7 (+0.0150)`, `B1 (+0.0056)`; chỉ giảm nhẹ ở `B5 (-0.0796)`. Kịch bản thắng lớn nhất: `B8/fairbanks_8 (+1.8209)`, `B2/fairbanks_2 (+1.7670)`, `B8/phoenix_4 (+0.6131)`, `B2/denver_8 (+0.5511)`, `B4/denver_2 (+0.4060)`, `B1/fairbanks_1 (+0.2841)`.
  - **Phân hóa khí hậu & Insight nghiên cứu quan trọng:** Thắng rất mạnh ở khí hậu lạnh/chuyển mùa (`Fairbanks +0.6512`, `Denver +0.1380`, `Phoenix +0.0635`), nhưng giảm nhẹ ở nhiệt đới `Singapore (-0.1125)` do công thức `base_precond = clip(1.25 - OAT/16, 0.85, 2.35)` rút ngắn thời gian **làm mát sớm (pre-cooling)** lúc `OAT = 30°C` xuống `0.85h` kèm `recovery_steps = 2.0`. Ngoài ra, ghép thẳng Stage 1 (train trên quỹ đạo `EmptyDay` cứng) vào `Smooth Base` mà không co-adapt replay làm lệch nhẹ điểm đặt sáng sớm.

---

### NextGen Base: 6-Arm Analytical Physics Ablation & 30-Day Energy-Balanced Validation (`nextgen_physics_base.py`, `2026-11-30`)
- **Người chạy / Môi trường:** `dphong` — Local AMD Ryzen 9 8945HS (`12` CPU workers, CPython `3.12.16`, `numpy 2.0.2`, `numba 0.60.0`, `Boiler energy_balance=True`, `0` tham số NN, loại bỏ 100% exploit xung `350K <-> 310K`).
- **Thư mục log:** `experiment_logs/wave_nextgen_base_ablation/` (`nextgen_ablation_summary.csv`, `nextgen_30scenarios_2016s.csv`, `nextgen_30day_8640s.csv`, `best_nextgen_config.json`, `nextgen_base_ablation_report.png`).
- **Kết quả Stage 1 — Full 30 Kịch bản x `2,016` steps (7 ngày) & quy chiếu `864` steps:**
  - `arm0_old_base` (`EmptyDayConsistentPolicy`): `864s = -5.0692` | `2016s = -12.7423` | `Tank = 338.54 K`
  - `arm1_air_econ_vac` (`0.5K` SAT + 7-pt Economizer + `0.04K` margin + `0.5h` vacancy): `864s = -5.0342` (`+0.0350`) | `2016s = -12.6652` (`+0.0771`, thắng `21/30`)
  - `arm2_hyd_water_pump` (Inverse-VAV coil water `320K` floor + `1.001x` `float32` pump reset): `864s = -5.0340` (`+0.0353`) | `2016s = -12.6619` (`+0.0804`, thắng `22/30`)
  - `arm3_arx2_smooth_ref` (`2R2C` ARX observer + `ForecastHeatGuard` + `Smoothstep` heating — lõi sạch `0.00982`): `864s = -4.7638` (`+0.3054`) | `2016s = -12.3484` (`+0.3939`, `Tank = 335.42 K`)
  - **`arm4_nextgen_eb_coast` *(Đề xuất Mới A — Zero-Burner `310K` Free-Coasting + `30 K/h` Cold-Morning Precharge)***: `864s = -4.7345` (**`+0.3347`**) | `2016s = -12.2920` (**`+0.4504` vs Old Base**, **`+0.0565` vs `arm3`**, hạ `Tank` xuống **`326.27 K`** & giảm `Carbon` `27.816 -> 27.486`).
  - **`arm5_nextgen_sym_precool` *(Đề xuất Mới B — Winner toàn diện: Arm 4 + Symmetric Smoothstep Pre-Cooling)***: `864s = -4.7286` (**`+0.3406` vs Old Base**, cao gấp `1.78x` kỷ lục RL `Wave 7b` `+0.1914`) | `2016s = -12.2830` (**`+0.4593` vs Old Base**, **`+0.0654` vs `arm3`**, **thắng `26/30` vs Old Base & `27/30` vs `arm3`**, đạt `Comfort Regret` tốt nhất bằng `-0.4502` và đứng số 1 trên cả **`6/6` tòa nhà & `5/5` vùng khí hậu**).
- **Kết quả Stage 2 — Kiểm chứng Chu kỳ Thi Thật 30 Ngày (`8,640` steps x 6 Tòa nhà x 5 Khí hậu):**
  - `arm0_old_base`: Mean Total = `-73.9547` (`Est. LB MAE = 0.008560`, `Tank = 334.85 K`)
  - `arm3_arx2_smooth_ref` (`0.00982` Core): Mean Total = `-72.3388` (`+1.6159` vs Old Base, `Est. LB MAE = 0.008373`, `Tank = 335.38 K`)
  - `arm4_nextgen_eb_coast`: Mean Total = `-72.0713` (`+1.8834` vs Old Base, **`+0.2675` vs `arm3`**, `Est. LB MAE = 0.008342`, `Tank = 319.24 K`)
  - **`arm5_nextgen_sym_precool` *(Winner Submit)***: Mean Total = **`-72.0519`** (**`+1.9028` vs Old Base**, **`+0.2869` vs `arm3`**, **`Est. LB MAE = 0.008339`**) — **thắng tuyệt đối `arm3` trên cả `6/6` tòa nhà ở chu kỳ 30 ngày (`0` hòa, `0` thua):** `B8/fairbanks_8 (+0.7742)`, `B2/fairbanks_2 (+0.4471)`, `B1/atlanta_2 (+0.2836)`, `B4/denver_2 (+0.1254)`, `B5/singapore_4 (+0.0568)`, `B7/phoenix_3 (+0.0345)`.

---

### NextGen + RL v3: Domain-Aligned Dual Offline RL Tournament on `Data v3` (`run_nextgen_rl_v3_train_eval.ipynb`, `2026-12-01`)
- **Người chạy / Môi trường:** `dphong` — Kaggle GPU (`SEED = 42`, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, 4 shards `data-v3`, `30/30` kịch bản x `2,016` steps OOF).
- **Thư mục log:** `experiment_logs/wave_nextgen_rl_v3/` (`oof_nextgen_rl_v3_summary.csv`, `nextgen_rl_v3_30scenarios_2016s.csv`, `nextgen_rl_v3_metadata.json`, `nextgen_rl_v3_report.png`).
- **Bảng đối đầu OOF 30 kịch bản (`2,016` steps / `864` steps) so với mốc `arm5_nextgen_sym_precool` (`0.00984` LB):**
  - `arm5_nextgen_sym_precool` *(Anchor `0.00984` LB)*: `864s = -4.7286` | `2016s = -12.2830` | `comfort = -0.4502` | `Tank = 326.27 K`
  - `arm6_full_if_else` *(Analytical patches)*: `864s = -4.7338` | `2016s = -12.2969` (**`-0.0138` vs Arm 5**, thua `24/30` do tăng chi phí chiller buổi trưa ở `Phoenix/Singapore/Atlanta`)
  - **`arm5_param_iql_v3` *(Winner tự động chọn trong Bundle Submit, `alpha_param = 0.70, lambda_q = 0.0`)***: `864s = -4.7235` (**`+0.3457` vs Old Base**) | `2016s = -12.2673` (**`+0.4750` vs Old Base**, **`+0.0157` vs Arm 5**, **thắng `17/30` kịch bản**, `worst = -0.1105`, giảm phạt comfort `-8.3%` xuống **`-0.4130`**, giữ nguyên `Tank = 326.26 K`).
  - `arm5_ahu_iql_v3` *(`AHU-Twin-IQL Reranker`, `lambda_q = 150 W`)*: `864s = -4.7091` (**`+0.0196` vs Arm 5!**) | `2016s = -12.2945` (`-0.0115` vs Arm 5, nhưng **thắng `21/30` kịch bản (`70%`) và thắng `5/6` tòa nhà** `B2 +0.1814`, `B7 +0.0468`, `B8 +0.0463`, `B4 +0.0188`, `B5 +0.0047`; chỉ bị kéo tụt bởi duy nhất 1 kịch bản cực hạn `B1/fairbanks_1 -1.6875` do `lambda_q = 150 W` chưa có cặp giới hạn tăng công suất gas `reheat` ở `-25°C`).
- **Insight nghiên cứu then chốt cho bước tiếp theo:**
  1. Cả 3 Fold của `Param-IQL-AWR` hội tụ đồng nhất (`||delta_W|| ~ 0.25–0.31`, `delta_b > 0` trên cả 3 trục), tăng mạnh nhất ở `B2/fairbanks_2 (+0.5111)`, `B8/fairbanks_8 (+0.1213)`, `B7/denver_5 (+0.0504)`, `B8/denver_6 (+0.0495)`.
  2. Nhánh `AHU-Twin-IQL` có tiềm năng rất lớn (`+0.0463`/kịch bản trên 29/30 kịch bản, `864s = -4.7091`, `comfort = -0.3643` giảm `19.1%`!) nếu bổ sung **1-Step Plant Energy/Reheat Trust-Region** (`d_gas <= 20 W` khi `OAT < 2°C`) để khóa riêng outlier `B1/fairbanks_1`.

---

### NextGen Apex v2: 14-Candidate Canary Screen -> 30-Scenario (`2016s`) + Official 30-Day (`8640s`) Championship (`nextgen_apex_hybrid.py`, `2026-12-01`)
- **Người chạy / Môi trường:** `dphong` — Local AMD Ryzen 9 8945HS (`12` CPU workers, exact official SuperLU simulator, `30/30` kịch bản x `2,016` steps + `6/6` tòa nhà x `8,640` steps 30 ngày).
- **Thư mục log:**
  - `experiment_logs/wave_nextgen_rl_v3/canary_14candidates_6scen_2016s.csv` (vòng sàng lọc 14 ứng viên vật lý + MPC + Shielded RL)
  - `experiment_logs/wave_nextgen_apex/` (`apex_summary_2016s.csv`, `apex_30scenarios_2016s.csv`, `apex_30day_8640s.csv`, `apex_final_30day_8640s.csv`, `apex_final_winner.json`)
- **Phát hiện cốt lõi từ sàng lọc 14 ứng viên & sửa 2 lỗi vật lý ẩn:**
  1. Loại bỏ `arm7c_tou_precool (-0.0583)`, `arm8a/8b_mpc (-0.0206/-0.0242)`, `arm5_ahu_iql_shielded (-0.3108)`.
  2. **Sửa lỗi Cold-Floor Margin Shaving trong `boost2`/`boost4`:** `boost4_ultra_hybrid` (`-12.2642`) bị âm `-0.0146` trên vùng khí hậu lạnh `Fairbanks` (`-0.0901` trên `B2/fairbanks_2`) do `low - delta` gọt mỏng đệm sưởi `0.04K -> 0.032K` ở `-25°C` và hạ nhiệt precharge sang `344K`. Trong `NextGenCleanApexBasePolicy`, chúng ta giữ nguyên precharge `345K` và áp dụng **Asymmetric Cold-Safe Smooth Margin** (`new_high = high + delta`, `new_low = low - delta` chỉ khi `OAT >= 14°C`), biến `Fairbanks` từ `-0.0146` thành **`+0.1158` đến `+0.1581`**!
  3. **Sửa lỗi Xác suất Đến trễ Poisson trên chu kỳ 30 ngày (`8,640s`):** Mô hình `RandomizedArrivalDepartureOccupancy` có $p_{\text{arrive}} = 1/36$ mỗi bước 5 phút. Với `EMPTY_CONFIRMATION_HOURS = 0.25` (3 bước = 15m), tòa nhỏ `B7` (`36` người) có xác suất $(35/36)^{108} = 5.0\%$/ngày đi làm chưa có ai đến lúc `06:15` (`68%`/tháng -> gây tắt điều hòa nhầm `-0.4920` trên `B7/phoenix_3`). Quy tắc **Poisson Occupancy-Gated Vacancy** (`0.25h` khi `peak_occ >= 50` hoặc `n_zones >= 50`, ngược lại giữ `0.50h`) thu hồi ngay **`+0.4565`** trên `B7/phoenix_3` mà vẫn giữ trọn **`+0.2170`** tiết kiệm ngày lễ Veterans Day trên `B8/fairbanks_8` (`peak_occ = 60`)!
- **Kết quả Stage 1 — Full 30 Kịch bản x `2,016` steps (7 ngày):**
  - `arm5_nextgen_sym_precool` *(`0.00984` LB)*: `864s = -4.7286` | `2016s = -12.2830` | `comfort = -0.4502` | `energy = 32.5791` | `carbon = 27.4856`
  - `arm5_param_iql_v3` *(`0.00984` LB)*: `864s = -4.7235` | `2016s = -12.2673` (`+0.0157` vs Arm 5, thắng `17/30`)
  - `boost4_ultra_hybrid`: `864s = -4.7220` | `2016s = -12.2642` (`+0.0189` vs Arm 5, thua `-0.0146` ở `Fairbanks`)
  - **`apex_base_clean` (`NextGenCleanApexBasePolicy`, Winner Submit):** `864s = -4.7059` | **`2016s = -12.2322`** (**`+0.5101` vs Old Base**, **`+0.0508` vs Arm 5**, **thắng `23/30` kịch bản**, **thắng tuyệt đối cả `5/5` vùng khí hậu**: `Fairbanks +0.1158`, `Phoenix +0.0441`, `Singapore +0.0386`, `Denver +0.0346`, `Atlanta +0.0210`; cải thiện đồng thời cả 3 thành phần `comfort -0.3938`, `energy 32.5485`, `carbon 27.4313`!).
  - `apex_norew_clean` (`NextGenCleanApexNoRewBasePolicy`): `864s = -4.6797` | **`2016s = -12.2295`** (**`+0.5128` vs Old Base**, **`+0.0535` vs Arm 5**, thắng `22/30`).
- **Kết quả Stage 2 — Official 30-Day (`8,640` steps) Validation (Poisson-Safe Apex v2):**
  - `arm0_old_base`: Mean 30d = `-73.9547` (`Est. LB MAE = 0.008560`)
  - `arm3_arx2_smooth_ref` (`0.00982` Core): Mean 30d = `-72.3388` (`Est. LB MAE = 0.008373`)
  - `arm5_nextgen_sym_precool` (`0.00984` LB): Mean 30d = `-72.0519` (`Est. LB MAE = 0.008339`)
  - `apex_norew_clean`: Mean 30d = **`-71.9751`** (**`+0.0769`/tòa**, Sum6 **`+0.4612`** vs Arm 5, `Est. LB MAE = 0.008330`)
  - **`apex_base_clean` *(Grand 30-Day Champion — Default trong `submit_nextgen_apex_inference_only.ipynb`)***: Mean 30d = **`-71.9737`** (**`+1.9810` vs Old Base**, **`+0.3651` vs `arm3`**, **`+0.0782`/tòa (`Sum6 = +0.4694`) vs `Arm 5`**, hạ **`Est. LB MAE = 0.008330`**): `B8/fairbanks_8 (+0.2170)`, `B2/fairbanks_2 (+0.1943)`, `B5/singapore_4 (+0.0559)`, `B4/denver_2 (+0.0201)`, `B1/atlanta_2 (+0.0175)`, `B7/phoenix_3 (-0.0355)`.

---

### NextGen Crown v4: Audited Synthesis Ablation, Full 30-Scenario & Official 30-Day Championship (`nextgen_crown_v4.py`, `2026-12-02`)
- **Người chạy / Môi trường:** Local AMD Ryzen 9 8945HS (`Boiler(energy_balance=True)` exact SuperLU simulator, `0` billing exploit, `0` `wu_weights.py`, `0` `Data v3`, `0` `water - 0.5 K` / `330 K` hold, `0 torch` khi inference).
- **Thư mục log:** `experiment_logs/wave_crown_v4/` (`r1_step1_c2_c1.csv`, `r1_batch2a_c1_c3.csv`, `r1_clean_vs_g80.csv`, `r1_boost_ab.csv`, `r1_winner_verified.csv`, `r2_full30_2016s.csv`, `r2_day30_8640s.csv`).
- **Vòng 1 — Ablation Đối chứng 8 Kịch bản Đại diện (`pthichdoithu.md` x `2,016` steps):**
  - `arm5` (`0.00984` LB): `-22.8423`
  - `apex_base_clean` (`Apex v2`): `-22.7369`
  - `apex_v3_mpc_clean` *(Anchor)*: `-22.4077` (`+0.3292` vs Apex v2)
  - `+ [C2] drift_clip_K = 8.0` (`crown_v4_c2`): **`-22.3461`** (**`+0.0617`**, `fairbanks_1 +0.2489 -> -77.3776`, `fairbanks_2 +0.2414 -> -28.8440`, `denver_2 +0.0036`, `0` regression)
  - `+ [C1] standby=262K + True-Sat CtrlY RLS + C_tot Fallback + Deep-Freeze Precharge + [C4a] Econ 5%` (`v4_clean`): **`-22.2417`** (**`+0.1661` vs Anchor**, `fairbanks_2 +0.8077 -> -28.0363`, `denver_2 +0.0040 -> -6.1625`, `fairbanks_1 = -77.3841`)
  - **Các cơ chế bị LOẠI BỎ qua ablation (theo quy tắc không giảm điểm `atlanta_2 / denver_2 / singapore_4 / fairbanks_2`):**
    - `[C3]` `Size-Aware Margin (p=0.50/0.35)`: giảm điểm ở `phoenix_3` (`-0.0043`), `phoenix_4` (`-0.0029`), `singapore_4` (`-0.0069`) khi chồng lên `Smooth Margin [0.032, 0.080]` -> **LOẠI BỎ**.
    - `[C4b]` `_relax_band`: giảm điểm ở `denver_2` (`-0.0088`, comfort `-0.5455 -> -0.5842`) -> **LOẠI BỎ**.
    - `[C5]` `0.75/0.80` post-RLS slash tại `dp >= 15 bar`: gây lệch pha RLS (`-0.58` trên `fairbanks_1`); thay bằng **`theta[:, 5]`-only `0.80` prior đồng nhất** (giữ envelope `theta[:, :2]` ở `0.75`, không slash hậu RLS) -> thu hồi **`+0.3086`** trên `fairbanks_1` và giữ trọn lợi thế `phoenix_4 (+0.045)`, `denver_2 (+0.019)`, `atlanta_2 (+0.006)`, `fairbanks_8 (+0.015)`.
    - `Online 8-Feat RLS` (`Boost 3`) ON vs OFF: **GIỮ ON** (`+0.0052` trên `denver_2`, `+0.0002` trên `phoenix_4`).
    - `5-Step Shielded MPC` ON vs OFF: **GIỮ ON** (`+0.2482` trên `fairbanks_1`, giảm 57% comfort regret).
  - **`nextgen_crown_v4` *(Winner Vòng 1 — + Desert Pre-Cool Gentle Ramp `T > hi + 2.5 K`, `rec = 2.0`)***: **`-22.1704`** (**`+0.6719` vs `Arm 5`**, **`+0.5665` vs `apex_base_clean`**, **`+0.2374` vs `apex_v3_mpc_clean` (thắng `8/8`)**, **ĐÁNH BẠI `ApexCrownZeroNN (-22.1768)` với `+0.0064`**, thắng `5/8` kịch bản: `atlanta_2 -1.3437 (+0.1201)`, `denver_2 -6.1435 (+0.1047)`, `fairbanks_1 -77.3783 (+0.0681)`, `phoenix_4 -17.6071 (+0.0584)`, `singapore_4 -10.2047 (+0.0365)`!).
- **Vòng 2a — Full 30 Kịch bản x `2,016` steps (`r2_full30_2016s.csv`):**
  - `arm0_old_base`: `-12.7423` | `arm5`: `-12.2830` (`cmf -0.4502`, `eng 32.579`, `crb 27.486`) | `apex_base_clean`: `-12.2322` (`cmf -0.3938`, `eng 32.549`, `crb 27.431`)
  - **`nextgen_crown_v4`**: **`-12.0703`** (`MAE = 0.005987`, **`+0.6720` vs Old Base**, **`+0.2128` vs `Arm 5`**, **`+0.1620` vs `apex_base_clean`**) — cải thiện đồng thời cả 3 thành phần (**`cmf = -0.3379` (-24.9% vs Arm 5), `eng = 32.324`, `crb = 27.014`**); thắng `Arm 5` **`27/30`** (`5/5` khí hậu, **`6/6` tòa nhà**), thắng `apex_base_clean` **`21/30`** (**`6/6` tòa nhà**: `B1 +0.5921`, `B2 +0.1537`, `B8 +0.1409`, `B5 +0.0453`, `B4 +0.0306`, `B7 +0.0092`).
- **Vòng 2b — Official 30-Day (`8,640` steps x `6` Tòa nhà, `r2_day30_8640s.csv`):**
  - `arm0_old_base`: `-73.9547` (`Est. MAE 0.008560`) | `arm5`: `-72.0519` (`Est. MAE 0.008339`, Public LB `0.00984`) | `apex_base_clean`: `-71.9737` (`Est. MAE 0.008330`)
  - **`nextgen_crown_v4` *(Grand 30-Day Champion — Default trong `submit_nextgen_crown_v4_inference_only.ipynb`)***: **`-70.0733`** (**`+3.8814` vs Old Base**, **`+1.9786`/tòa (`Sum6 = +11.8720`) vs `Arm 5`**, **`+1.9004`/tòa (`Sum6 = +11.4025`) vs `apex_base_clean`**, hạ **`Est. 30d MAE = 0.008110`** -> quy chiếu vững **`0.0095x` LB**!):
    - `B8/fairbanks_8`: `-184.4136 -> -177.4440` (**`+6.9696`**, `cmf -5.315 -> -2.785`)
    - `B2/fairbanks_2`: `-91.1948 -> -87.0215` (**`+4.1733`**, `cmf -5.828 -> -2.490`)
    - `B5/singapore_4`: `-45.7276 -> -45.5625` (**`+0.1651`**, `cmf -1.017 -> -0.899`)
    - `B7/phoenix_3`: `-46.9622 -> -46.8931` (**`+0.0691`**, `cmf -0.688 -> -0.653`)
    - `B1/atlanta_2`: `-23.1989 -> -23.1484` (**`+0.0505`**, `cmf -0.526 -> -0.522`)
    - `B4/denver_2`: `-40.3449 -> -40.3700` (`-0.0251`, `cmf -0.981 -> -0.918`)
- **Tầng ML/RL, An toàn Ngày Lễ & Tốc độ 1-Thread CPU:** Cập nhật `hierarchical_residual_ppo.py` (`CrownV4HierarchicalRLPolicy`, `base_policy='crown_v4'`, pure NumPy `97 KB < 100 KB`, Zero-Init Identity, Hard Comfort Shield, smoke-tested end-to-end 1-iter PPO + reload) + `run_hierarchical_ppo_kaggle.ipynb` (`gpu=True, internet=True, batch_scenarios=10`) + `submit_nextgen_crown_v4_inference_only.ipynb` (`gpu=False, internet=False, 0 torch`, `SmartBuildingsInferenceServer`). Bổ sung ngắt ngày lễ giữa tuần (`comfort_mode_soon == False` tại `05:00-06:00`), loại bỏ `copy.deepcopy(history)` + vector hóa `_group_temperature` / `_ctrly_learn` / fast-path OFF -> hạ latency 1-thread `OMP_NUM_THREADS=1` xuống **`6.70 ms/step` trên tòa nặng nhất 85 phòng (`B2/fairbanks_2`, `-37.5%`)** và **`3.91 ms/step` trên 30 phòng (`B8/fairbanks_8`)** (re-verified 8 Rep: `-22.1705`, vẫn thắng `ApexCrownZeroNN -22.1768` `+0.0063`).

---

### SMDP Options v4: Kaggle GPU Paired Control-Variate GePPO & Telescoping Option X-Ray (`f8abb39`, `2026-12-04`)
- **Người chạy / Môi trường:** `dphong` — Kaggle GPU (`run_hierarchical_ppo_kaggle.ipynb`, commit `f8abb39`, `base_policy='crown_v4'`, `params=539`, `n_iters=12`, `train_steps=1080`, `batch_scenarios=10`, `replay=2`, `lr=2.5e-3`, Split `building_fold(f1)` unseen `building_train_2` + `building_train_5`).
- **Thư mục log:** `experiment_logs/wave_smdp_options_v4/` (`rl_train_log.txt`, `rl_val_details.csv`, `rl_option_decisions_val.csv`, `rl_snapshot_decisions.csv`, `hierarchical_ppo_weights.json`).
- **Kết quả OOF 10 Kịch bản Unseen (`building_train_2` + `building_train_5` x `2,016` steps):**
  - **Base `nextgen_crown_v4` (`0.00971` LB):** `val_mean_2016 = -9.7226`
  - **`Iter 04`:** `val_mean = -9.7401` (`gain = -0.0175`, **thắng `9/10` kịch bản**, `worst = -0.2103` tại `B2/fairbanks_2` do `O1_PRECOND_DAY1 = -0.1992` chưa hội tụ)
  - **`Iter 08`:** `val_mean = -9.7243` (`gain = -0.0017`, thắng `7/10`, `worst = -0.0309`)
  - **`Iter 12` *(Cuối cùng)*:** `val_mean = -9.7233` (`gain = -0.0007`, **thắng `7/10` kịch bản**: `B2/denver_8 +0.0295`, `B5/phoenix_1 +0.0048`, `B5/denver_3 +0.0026`, `B5/atlanta_6 +0.0019`, `B2/phoenix_6 +0.0016`, `B5/singapore_4 +0.0012`, `B2/singapore_1 +0.0001`; `worst = -0.0353` tại `B2/fairbanks_2`).
  - **Trạng thái Checkpoint:** Do `val_mean (-9.7233) < base_val (-9.7226)`, cơ chế an toàn `is_best` đã **giữ nguyên Zero-Init Identity (`"zero_init_identity": true`)** trong `hierarchical_ppo_weights.json` -> **KHÔNG thay đổi notebook submit hiện tại (`0.00971` LB)**.
- **Phát hiện đột phá từ bảng phân rã Telescoping SMDP Option Diagnostics (`Iter 12`, tổng trên 10 kịch bản unseen):**
  - `O1_PRECOND_DAY1` (`10` options): `sum_dr = +0.0003` (`sum_dcmf = +0.0031`, hội tụ sạch từ `-0.1992` ở Iter 4 về dương!)
  - **`O1_PRECOND_LRN` (`40` options, Ngày 2–5): `sum_dr = +0.1630`** (`pre = -0.061h`; Snapshot X-Ray trên `B2/fairbanks_2` đạt **`+0.0336`**, `B2/denver_8` đạt **`+0.0056`**!)
  - `O3_EOD_COAST` (`48` options): `sum_dr = +0.0017`
  - **`O2_OCC_MORN` (`48` options): `sum_dr = -0.1568`** (`tank = -1.93K`, `rel = 0.073`) & **`O2_OCC_PEAK`: `sum_dr = -0.0148`** (`tank = -1.86K`, `rel = 0.059`) -> Tổng `O2` làm mất **`-0.1716`**, triệt tiêu đúng toàn bộ **`+0.1650`** thành quả của `O1 + O3` (`+0.1650 - 0.1716 = -0.0066` -> `-0.0007`/kịch bản)!
- **Nguyên nhân gốc rễ & Hướng sửa chính xác cho `SMDP Options v4.1` (Chi tiết xem [`PHAN_TICH_KET_QUA_SMDP_V4.md`](PHAN_TICH_KET_QUA_SMDP_V4.md)):**
  1. **Nợ nhiệt liên pha (`Inter-Option Thermal Debt` do `gamma_opt = 0.20` tại `hierarchical_residual_ppo.py#L1910`):** Đối chiếu `rl_option_decisions_val.csv` với `rl_snapshot_decisions.csv` chứng minh bản thân `O2_OCC_MORN` khi chạy cô lập từ trạng thái gốc $\pi_0$ chỉ lệch `-0.00125` trên `B2/fairbanks_2` (`-0.00002` trên `denver_8`). `96.8%` khoản âm `-0.1568` của `O2_OCC_MORN` là hóa đơn năng lượng đốt bù cho sàn bê tông nguội do `O1_PRECOND_LRN` cắt ngắn sưởi sớm `-0.22h..-0.26h` trước `07:30 AM` (bỏ túi `100%` tiền gas tiết kiệm trước `07:30`, nhưng chỉ bị tính `20%` hóa đơn trả nợ nhiệt sau `07:30` ở khung điện đắt hơn `18¢ vs 16¢`!). Ngược lại, vào Ngày 5 vắng người đột xuất trên `denver_8` (`t=1391..1656`, không có `O2`), `O1` ăn sạch **`+0.05396`**!
  2. **Bước nhảy `relax_prior = -3.0` (`sigmoid(-3) = 0.0474 > 0` tại `mu_res = 0`, dòng `1887`):** Tạo độ lệch khỏi Base ngay khi tắt `zero_init_identity` và hạ `tank_bias_K` buổi sáng mùa đông.
  3. **Đề xuất v4.1:** Đặt `gamma_opt = 1.0` giữa các pha trong cùng ngày (`day_idx`) để khép kín hạch toán nhiệt cả ngày + chuẩn hóa gốc không $\tilde{\sigma}(u) = \max(0, (\sigma(p+u)-\sigma(p))/(1-\sigma(p)))$ + khóa `tank_bias_K >= 0` trong `O2_OCC_MORN` khi `OAT < 10°C`.

---

### Mẫu điền cho Wave mới (Copy block này khi push đợt mới)

```markdown
### Wave X: <Tên thí nghiệm> (<Ngày YYYY-MM-DD>)
- **Người chạy / Commit:** `<git commit hash>`
- **Cấu hình chính:** `BASE_MODE=...`, `alpha_nn=...` hoặc `TARGET_WATER_ONLY=...`, `COMFORT_SHIELD=...`
- **File đính kèm:** `experiment_logs/wave_X_.../` (`*.csv`, `*.json`, `*.png`)
- **Kết quả chi tiết (3-Fold OOF, 864 steps):**
  - Fold 0 (`[...]`) : Base `...` -> Model `...` (Diff `...`)
  - Fold 1 (`[...]`) : Base `...` -> Model `...` (Diff `...`)
  - Fold 2 (`[...]`) : Base `...` -> Model `...` (Diff `...`)
  - **OOF Mean:** Base `-5.0692` -> Model `...` (**Diff `...`**)
  - Chỉ số phụ: `nn_mae` (Stage 1) hoặc `shield_rate` & `Mean 4D Gate` (Stage 2), `Kaggle LB = ...` (nếu có)
- **Phân tích nguyên nhân:** <Tại sao tăng / tại sao giảm ở fold nào?>
- **Đề xuất hướng cho Wave tiếp theo:** <Giữ nguyên / giảm alpha_nn / bật TARGET_WATER_ONLY / ghép Stage 1 + Stage 2>
```
