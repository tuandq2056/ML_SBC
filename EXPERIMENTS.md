# ML_SBC: Nhat ky Thuc nghiem & Quyet dinh Huong di (Experiment Log)

File nay luu lich su tung dot chay (Wave) tren Kaggle, so sanh truc tiep voi moc **Base 864-step Mean (`-5.0692`)**, va ghi ro ket luan de ca nhom cung theo doi va chot huong tiep theo.

Chi tiet ly thuyet, kien truc va quy trinh push file xem tai [`WORKFLOW.md`](WORKFLOW.md).

---

## Bang Tong hop Cac Moc & Dot Chay

| Wave | Mo ta & Phuong an | Notebook / Code | Validation Split | Mean 864-step (OOF / Eval) | Chenh lech vs Base | Kaggle LB | Trang thai & Quyet dinh |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline** | `EmptyDayConsistentPolicy` (Vat ly goc) | `physics_foundation.py` | Full 30 scenarios | `-5.0692` | `+0.0000` | `~0.010` | Moc chuan bat buoc phai vuot |
| **Legacy v1** | Deterministic `TD3+BC` + `symlog` + `Q1` (khong Shield) | `train_and_evaluate.ipynb` (cu) | 5-Fold `GroupKFold` | `-19.8996` | `-14.8304` | - | **Da loai bo:** Fold 3 `building_train_4` rot `-81.3099` do OOD & `symlog` |
| **Wave 0** | Thu thap 864 steps + Building Profiler + Balanced 3-Fold | `collect_and_profile.ipynb` | Balanced 3-Fold | `-5.0692` | `0.0000` | - | **Hoan tat:** Da chot 3-Fold, luu `experiment_logs/wave_0_profile/` |
| **Snapshots** | 6 Vi tri ban le x Quyet dinh vat ly (Re nhanh `H=24` buoc) | `profile_key_snapshots.ipynb` | Exact Snapshot Branching | `water_310K` manh nhat | `+0.0024` den `+0.1425` | - | **Hoan tat:** Giam nhiet nuoc (`water_310K`/`325K`) thang o ca 4/4 vi tri active; luu `experiment_logs/snapshots/` |
| **Wave 1** | **Stage 1:** `ThermalResidualResNet` (`_free_drift`, `alpha_nn=0.5`) | `train_stage1_thermal.ipynb` | Balanced 3-Fold | **`-4.9062`** | **`+0.1630`** | **`0.00997`** *(Rank #308)* | **Dat moc vuot Base o 6/6 toa:** Da submit LB & dung `ThermalAugmentedPolicy` lam Base cho Wave 3 |
| **Wave 2** | **Stage 2:** Stochastic `IQL-AWR` + `CAPS` + `Safety Shield` (`WATER_ONLY=False`) | `train_and_evaluate.ipynb` | Balanced 3-Fold | `-5.0699` | `-0.0007` | *(Chua submit)* | **AHU warp khong vuot Base:** Fold 0,2 giu Identity (`0.0000`), Fold 1 `-0.0020` -> thu Wave 2b `TARGET_WATER_ONLY=True` |
| **Wave 2b** | **meoluoi3 Ablation (8 runs):** `WATER_ONLY`, `No Shield`, `No CAPS`, **3-Paper Upgrade (`Soft-Margin 0.05 / 0.15` + Dodeja + DAWN)**, `Linear vs Spline` | Kaggle GPU T4 (`meoluoi3`) | Wave 0 3-Fold (`[1,4]\|[2,7]\|[5,8]`) | **`-5.0615`** *(Best Safe)* / **`-5.0511`** *(No Shield)* | **`+0.0077`** / **`+0.0181`** | **`0.00998`** *(`Run 4a`)* | **Hoan tat 8-run Ablation:** `Spline > Linear`, khep kin Pareto 4 diem (`1e-6 -> 0.05 -> 0.15 -> inf`), xac nhan DAWN (`critic_sens`, `val_diff`) & CAPS |
| **Wave 3** | **Stage 1 (`ThermalResidualResNet`) + Stage 2 (`run4a` 3-Paper Upgrade, MRO Parity `0.00000000`)** | `run6b_wave3_stage1_plus_stage2.ipynb` (`meoluoi3`) | Wave 0 3-Fold (`[1,4]\|[2,7]\|[5,8]`) | **`-4.8954`** | **`+0.1738`** *(+0.0108 vs S1)* | **`0.00997`** *(`Run 6b`)* | **Ky luc moi toan team (thang Base 6/6 toa):** `MRO diff=0.00000000`, LB ngang dinh `0.00997` (Stage 2 them `+0.0108/864 = 1.25e-5/step`) |
| **Wave 4** | **Reward Insights & BC Baseline (`Run 7a`):** Counterfactual `Δr`, Asymmetric `2x`, Pure BC Spline | `run7a_overnight_reward_insights.ipynb` (`meoluoi3`) | Wave 0 3-Fold (`[1,4]\|[2,7]\|[5,8]`) | **`-5.0640`** *(`Δr`)* / `-5.0638` *(BC)* | **`+0.0053`** *(worst `-0.0042`)* | - | **Khu `99.58%` nhieu thoi tiet (`SNR 15.38x`):** `Δr` an toan gap `5.8x` Pure BC (`-0.0042` vs `-0.0241`, BC thua `18/30` kich ban) |
| **Wave 5** | **Co-Adapted Wave 3 (`Run 7b`):** Stage-1 Replay + `Δr` (`Full4D` vs `WaterOnly`) + **6-Day Eval (`1728` steps)** | `run7b_overnight_true_wave3_coadapt.ipynb` (`meoluoi3`) | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.9080`** *(`Full4D`)* / `-4.9090` *(`Water`)* | **`+0.1613`** *(`+0.0013` vs S1)* | - | **Monotonic & 6-Day Durable:** `WaterOnly` thang `17/30` hoa `13/30` thua **`0/30`**; dai han `1728` steps thang S1 o **ca `6/6` toa** |
| **Wave 6a** | **Enriched v2 `LOOCV-6` + Unpinned Water Spline (`Run 8a`):** `17D` S1 (`2016` steps) + `ChannelAwareSplineWarp` + Demand Shield | `run8a_enriched_loocv6_wave3.ipynb` (`meoluoi3`) | 6-Fold LOOCV (`5/6` bldgs/fold) | **`-4.8782`** *(`WaterOnly`)* / `-4.8811` *(`Full4D`)* | **`+0.1910`** *(**`+0.0093`** vs S1 `-4.8876`)* | *(San sang submit)* | **Ky luc moi toan team:** `17D` S1 dat `-4.8876`, Stage 2 `WaterOnly` tang **35.7x** `Run 7b`, thang **`17/30` hoa `13/30` thua `0/30`**, 7 ngay tang `+0.0128/864st` |
| **Wave 6b** | **Cross-Weather + BOPTEST Reward + 3-Seed Significance (`Run 8b`):** `48` kich ban (co `minneapolis`) + `3 Seeds` + `EPI=0` Ablation | `run8b_enriched_crossweather_boptest_reward.ipynb` (`meoluoi3`) | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.8834 ± 0.0005`** *(3 Seeds)* | **`+0.1858 ± 0.0005`** *(`+0.0040` vs S1)* | - | **NeurIPS 3-Seed & Ablations:** `17D Orig30` (`-4.8874`) > `CW48` (`-4.8970`); `45.66%` buoc tiet kiem 0 lo comfort; tat `EPI` giam gain `16.6%` & tang lo duoi `39.1%` |
| **Wave 7a** | **`LOOCV-6` Alpha Sweep + 5-Day RL (`Run 9a`):** `alpha_nn=1.0` (`pilot12`) + `1440` steps replay (`129,060` trans.) + `tau=0.7/0.8` | `run9a_loocv6_alpha_sweep_5day_rl.ipynb` (`meoluoi3`) | 6-Fold LOOCV (`5/6` bldgs/fold) | **`-4.8948`** *(`tau80`)* / `-4.8948` *(`tau70`)* | **`+0.1744`** *(`+0.0087` vs S1 `-4.9035`)* | - | **Khong dung submit:** `pilot12` thien vi `fairbanks/atlanta` -> chon `alpha=1.0` lam 18 kich ban con lai tut `-0.0393`; Stage 2 van giu `17/13/0` |
| **Wave 7b** | **Tau Sweep + Climate-Gated 4D + 30-Day Eval (`Run 9b`):** `tau=0.6/0.7/0.8` WaterOnly + `OAT<=10°C` 4D + **`8,640`-step 30-Day Eval** | `run9b_climate_gated_and_30day_eval.ipynb` (`meoluoi3`) | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.8778`** *(`wateronly_tau60`)* | **`+0.1914`** *(**`+0.0096`** vs S1 `-4.8874`)* | *(Winner moi - San sang submit)* | **Ky luc moi toan team:** `17/13/0` (`0` thua), bac bo `climate_4d` (`8/19/3`, `-0.0107`), thang **6/6 toa** tren `8,640` buoc (30 ngay, `0.005347`) |
| **Wave 10b** | **Smooth Base + Causal `31D` Parameter-Space AWR (`Run 10b`, Data v3):** Fast-Attack/Smooth-Decay Water + Comfort-Guarded `4D` Param-AWR (`2016` steps) | `run_smooth_base_parameter_awr_v3.ipynb` | Material-Balanced 3-Fold (`[1,7]\|[2,5]\|[4,8]`) | **`-4.9389`** *(864s)* / **`-12.6006`** *(2016s)* | **`+0.1303`** *(864s)* / **`+0.1417`** *(2016s vs `-12.7423`)* | - | **Param-AWR thang Smooth Base `27/30` kich ban:** Thang `5/6` toa (`Fairbanks +0.6512`, `B8 +0.4480`, `B2 +0.4339`); phat hien `Singapore -0.1125` do ramp lam mat som |
| **NextGen Base** | **6-Arm Analytical Physics Base (`arm0..arm5`, Zero NN / Zero Exploit):** `2R2C` ARX + `91`-pt Econ + Inverse-Coil Water + **Energy-Balanced Free-Coast (`arm4`)** + **Symmetric Smoothstep Pre-Cool (`arm5`)** | `nextgen_physics_base.py` / `submit_nextgen_base_inference_only.ipynb` | Full 30 Scen (`2016s`) + 6 Scen (`8640s` 30-Day) | **`-4.7286`** *(864s)* / **`-12.2830`** *(2016s)* | **`+0.3406`** *(864s)* / **`+0.4593`** *(2016s)* / **`+1.9028`** *(30d)* | **`0.00984`** *(`arm5` — Ky luc LB moi!)* | **Da xac nhan Public LB `0.00984` (`-0.00013` MAE so voi `0.00997`):** Thang loi `0.00982` (`arm3`) tren **`27/30` kich ban (7d)** va **`6/6` toa nha o chu ky 30 ngay (`8640s`, `Est. LB MAE = 0.008339`)** |
| **NextGen + RL v3** | **Arm 5 (`0.00984`) + Domain-Aligned `35D` Parameter-Space IQL-AWR (`Data v3`, `tau=0.72`):** Expectile `V(s)` + Coordinate-Aligned `[precond, margin, water_headroom]` (`alpha=0.70`) | `nextgen_rl_v3.py` / `submit_nextgen_rl_v3_selfcontained.ipynb` | Material-Balanced 3-Fold OOF (`30` Scen x `2016s`) | **`-4.7235`** *(864s)* / **`-12.2673`** *(2016s)* | **`+0.3457`** *(864s)* / **`+0.4750`** *(2016s, **`+0.0157` vs Arm 5**)* | **`0.00984`** *(Giu vung dinh LB)* | **Zero-regression tren LB (`7.8e-6`/buoc < `1e-5` lam tron LB):** Thang `Arm 5` `17/30` kich ban, giam `comfort_regret` `-8.3%` (`-0.4502 -> -0.4130`), bac bo `arm6_full_if_else` (`-0.0138`) |
| **NextGen Apex v2** | **Poisson-Safe Apex (`apex_base_clean`, Pure NumPy, Zero `.pt`):** Online Self-Supervised `8-feat` RLS (`boost3`) + Cold-Safe Tank Free-Discharge + Asymmetric Smooth Margin `[0.032K, 0.080K]` + TOU/Pump Obj + `2R2C` Cooling Guard + **Poisson Occupancy-Gated Vacancy (`>=50` occ -> `15m`, `<50` -> `30m`)** | `nextgen_apex_hybrid.py` / `submit_nextgen_apex_inference_only.ipynb` | Full `30` Scen (`2016s`) + Official `30-Day` (`8640s` x `6` Bldgs) | **`-4.7059`** *(864s)* / **`-12.2322`** *(2016s)* | **`+0.3633`** *(864s)* / **`+0.5101`** *(2016s, **`+0.0508` vs Arm 5**)* / **`+0.0782`** *(30d vs Arm 5, Sum6 **`+0.4694`**)* | *(San sang submit!)* | **Ky luc moi toan dien (gap `3.4x` gain RL v3):** Thang `23/30` kich ban & **`5/5` khi hau** (7d), thang **`5/6` toa nha o chu ky 30 ngay (`-71.9737`, ha `Est. LB MAE` `0.008339 -> 0.008330`)** |
| **NextGen Crown v4** | **Unified Crown v4 (`nextgen_crown_v4` + Pure-NumPy Hierarchical PPO `< 100 KB`, `0 torch`, `0 wu_weights`):** Loi `Apex v3` (`310 K` Free-Coast + `2R2C ARX` + `8-Feat RLS` + `5-Step Shielded MPC` + `Tank vs ASHP` + `Poisson Vacancy`) + **`[C2]` `-8.0 K` drift** + **`[C1]` `262 K` + True-Sat `CtrlY` RLS (`3.5h`) + $C_{\text{tot}}$ Day 1-2 Fallback + Deep-Freeze Precharge** + **`[C4a/c]` 5% Econ + Desert Pre-Cool (`T > hi+2.5K`)** + **`[C5]` `0.80` `theta[:,5]` prior** | `nextgen_crown_v4.py` / `submit_nextgen_crown_v4_inference_only.ipynb` | `8` Rep (`2016s`) + Full `30` (`2016s`) + Official `30-Day` (`8640s` x `6` Bldgs) | **`-12.0703`** *(Full 30 x `2016s`)* / **`-22.1704`** *(8 Rep vs `ZeroNN -22.1768`)* | **`+0.6720`** *(30s vs Base, **`+0.2128` vs Arm 5**, **`+0.1620` vs Apex v2**)* / **`+1.9004`** *(30d vs Apex v2, Sum6 **`+11.4025`**!)* | **`0.00971`** *(Ky luc LB moi!)* | **KY LUC MOI TOAN DIEN (VUOT CA `ApexCrownZeroNN`):** Thang `Arm 5` **`27/30`**, **`5/5` khi hau**, **`6/6` toa**; ha 30-Day Mean **`-71.9737 -> -70.0733` (`Est. 30d MAE 0.008330 -> 0.008110`)**, giam `comfort_regret` `-24.9%`! |
| **SMDP Options v4** | **Phase-Factored Semi-MDP (`smdp_options_v4`, `539` params, `< 5 KB` JSON) tren `Crown v4` (`0.00971`):** Paired Control-Variate GePPO (`12` iters x `1080s`) + Telescoping Option X-Ray (`O1_PRECOND`, `O2_OCC`, `O3_EOD`) | `hierarchical_residual_ppo.py` / `run_hierarchical_ppo_kaggle.ipynb` (`f8abb39`) | Fold 1 Unseen Bldgs (`B2, B5`: `10` Scen x `2016s`) | **`-9.7233`** *(Iter 12)* vs `-9.7226` *(Crown v4)* | `-0.0007` *(W/L `7/3`, worst `-0.0353` -> Gate giu Zero-Init)* | *(Khong thay doi Submit)* | **Chan doan X-Ray cuc gia tri:** **`O1_PRECOND_LRN` thang lon `+0.1630`** (`B2/denver_8 +0.0295`, `B2/fairbanks_2` snap `+0.0336`) + `O3_EOD +0.0017`, nhung bi **`O2_OCC` (`-0.1716` do bias `sigmoid(-3)=0.0474 > 0`)** triet tieu -> Khoa `O2 = 0` (`O1+O3` only) o v4.1! |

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

## Chi tiet tung Dot (Dien theo mau sau moi lan chay Kaggle)

### Wave 0: CPU Data Collection & Building Trend Profiling (`collect_and_profile.ipynb`)
- **Trang thai:** Hoan tat (`51,480` RL samples; `1,392,130` Zone thermal samples; Base Mean `-5.0692`).
- **Thu muc log:** `experiment_logs/wave_0_profile/` (`base_scores_empty_day_s864_n30.json`, `balanced_3fold_empty_day_s864_n30.json`, `building_trends_profile.png`)
- **Phan hoach 3-Fold ban dau cua Wave 0** (Max Standardized Deviation = `1.374`):
  - `Fold 0 = ["building_train_1", "building_train_4"]` (`val_base = -5.039`, `tr_base = -5.084`)
  - `Fold 1 = ["building_train_2", "building_train_7"]` (`val_base = -5.672`, `tr_base = -4.768`)
  - `Fold 2 = ["building_train_5", "building_train_8"]` (`val_base = -4.497`, `tr_base = -5.355`)
- **Cap nhat chuan hoa 3-Fold can bang them vat lieu (`ext_cond`, `ext_dens`) & `rls` cho cac Wave tiep theo** (`balanced_3fold_empty_day_s864_n30.json`, Max Deviation = `1.322`, Base spread giam tu `1.175` xuong `0.283`):
  - `Fold 0 = ["building_train_1", "building_train_7"]` (`val_base = -5.252`, `ext_dens = 1191.0`, `cond = 0.380`)
  - `Fold 1 = ["building_train_2", "building_train_5"]` (`val_base = -4.970`, `ext_dens = 882.4`, `cond = 0.321` — dung lam Fast 1-Split Holdout `Train=1,4,7,8 / Test=2,5`)
  - `Fold 2 = ["building_train_4", "building_train_8"]` (`val_base = -4.986`, `ext_dens = 806.9`, `cond = 0.226`)
- **Bang `th_summary` (Sai so RLS):**
  - `building_train_1` (`168,090`): MAE `0.0146` K, RMSE `0.0852` K, `>0.3K`: `0.58%`
  - `building_train_2` (`366,350`): MAE `0.0245` K, RMSE `0.1791` K, `>0.3K`: `1.22%`
  - `building_train_4` (`232,740`): MAE `0.0120` K, RMSE `0.0756` K, `>0.3K`: `0.36%`
  - `building_train_5` (`340,490`): MAE `0.0116` K, RMSE `0.0475` K, `>0.3K`: `0.29%`
  - `building_train_7` (`155,160`): MAE `0.0147` K, RMSE `0.0780` K, `>0.3K`: `0.64%`
  - `building_train_8` (`129,300`): MAE `0.0248` K, RMSE `0.1590` K, `>0.3K`: `1.23%`
- **Nhan xet tu `building_trends_profile.png`:**
  - `corr_water` duong nhat quan o ca 6 toa (`+0.025` den `+0.219`, manh nhat o `building_train_8` `+0.219`, `building_train_5` `+0.124`, `building_train_7` `+0.095`) va `corr_recirc` duong nhe o ca 6 toa (`+0.030` den `+0.104`), trong khi `corr_press` am nhe (`-0.019` den `-0.138`) va `corr_sat` phan hoa theo toa (`-0.060` den `+0.106`).
  - Sai so RLS tap trung cao hon o `building_train_2` va `building_train_8` (~`1.22–1.23%` buoc lech `>0.3K`), la hai toa nang nhat va co du dia cho Stage 1 / Stage 2.

---

### Snapshots: Key-Position Counterfactual Snapshot Profiler (`2026-11-27`)
- **Moi truong chay:** Kaggle CPU (`SCENARIOS_PER_BLDG = 2`, `12` kich ban, `STEPS_SCAN = 864`, `HORIZON = 24`; fix loi `SuperLU` deepcopy trong `key_snapshot_profiler.py`).
- **File dinh kem:** `experiment_logs/snapshots/` (`key_snapshots_matrix.csv`, `key_snapshots_summary.csv`, `key_snapshots_detail.csv`, `key_snapshots_heatmap.png`)
- **Ket qua noi bat (Mean 2h Gain vs Base):**
  - `POS_1_MORNING_WARMUP` (`n=12`): `water_310K` **`+0.0464`** (win `33.3%`), `water_325K` `+0.0318` (`33.3%`), `press_-25%` `+0.0122` (win `58.3%`); `recirc_eco` `-0.0633`, `sat_-2K` `-0.0461`.
  - `POS_2_PEAK_COOLING` (`n=11`): `water_310K` / `water_325K` **`+0.0041`** (win `27.3%`), `press_-25%` `+0.0000` (`9.1%`); `press_+25%` `-0.0373`, `recirc_eco` `-0.0253`.
  - `POS_3_MILD_SHOULDER` (`n=4`): `water_310K` **`+0.1425`** (win **`100.0%`**), `water_325K` `+0.0933` (`100.0%`), `sat_+2K` `+0.0003` (`25.0%`); `recirc_eco` `-0.1053`, `sat_-2K` `-0.0608`.
  - `POS_5_EMPTY_DAY_START` (`n=1`): tat ca arm vat ly deu `0.0000`.
  - `POS_6_WEEKEND_WATER_HOLD` (`n=4`): `water_310K` / `water_325K` **`+0.0024`** (win **`100.0%`**), cac arm AHU `0.0000`.
- **Ket luan:** Giam nhiet nuoc nong (`water_310K`/`325K`) la quyet dinh thang ro ret nhat nho tiet kiem energy & carbon, trong khi ha ap suat nhe (`press_-25%`) chi co loi o `POS_1_MORNING_WARMUP`.

---

### Wave 1: Stage 1 Physics-Informed Thermal Residual Net (`2026-11-27`)
- **Moi truong chay:** Kaggle GPU (`train_stage1_thermal.ipynb`)
- **Cau hinh chinh:** `EPOCHS = 20`, `BATCH_SIZE = 2048`, `LR = 1e-3`, `best_alpha = 0.5` (`stage1_config.json`)
- **File dinh kem:** `experiment_logs/wave_1_thermal/` (`oof_stage1_thermal.csv`, `stage1_thermal_curves.png`, `stage1_config.json`)
- **Ket qua chi tiet (3-Fold OOF, 864 steps, 30/30 kich ban):**
  - Fold 0 (`["building_train_1", "building_train_7"]`): Base `-5.2525` -> ThermalNN `-5.2096` (**Diff `+0.0429`**) — `B1: +0.0395`, `B7: +0.0462`
  - Fold 1 (`["building_train_2", "building_train_5"]`): Base `-4.9695` -> ThermalNN `-4.8118` (**Diff `+0.1578`**) — `B2: +0.2762`, `B5: +0.0394`
  - Fold 2 (`["building_train_4", "building_train_8"]`): Base `-4.9857` -> ThermalNN `-4.6974` (**Diff `+0.2883`**) — `B4: +0.1178`, `B8: +0.4588`
  - **OOF Mean:** Base `-5.0692` -> ThermalNN **`-4.9062`** (**Diff `+0.1630`**)
- **Phan tich:** Ca `6/6` toa nha unseen deu tang diem ro ret; hai toa nang nhat va sai so RLS cao nhat (`building_train_8` `+0.4588` va `building_train_2` `+0.2762`) huong loi manh nhat khi bo sung `hod_sin/cos` + `occ_norm` vao `_free_drift`.
- **De xuat:** Submit Stage 1 (`ThermalAugmentedPolicy`) len Kaggle LB, va thu nghiem dung `ThermalAugmentedPolicy` lam Base cho Stage 2 / Wave 3.

---

### Wave 2: Stage 2 Stochastic IQL-AWR + CAPS + Safety Shield (`2026-11-27`)
- **Moi truong chay:** Local RTX 4060 (`train_and_evaluate.ipynb`)
- **Cau hinh chinh:** `BASE_MODE='empty_day'`, `COMFORT_SHIELD=True`, `TARGET_WATER_ONLY=False`, `TRAIN_ITERS=3000`, `BATCH_SIZE=256`, `IQL_TAU=0.70`, `BETA_AWR=3.0`, `EPI_PENALTY=0.50`
- **File dinh kem:** `experiment_logs/wave_2_iql_warp/` (`oof_stage2_iql_warp.csv`, `oof_stage2_iql_warp.png`, `stage2_iql_curves.png`, `stage2_config.json`)
- **Ket qua chi tiet (3-Fold OOF, 864 steps, 30/30 kich ban):**
  - Fold 0 (`["building_train_1", "building_train_7"]`): Base `-5.2525` -> Warp-IQL `-5.2525` (`Diff +0.0000`, `shield_rate = 0.00%`, `BestTrainedPilotDiff = -0.0011`)
  - Fold 1 (`["building_train_2", "building_train_5"]`): Base `-4.9695` -> Warp-IQL `-4.9716` (`Diff -0.0020`, `shield_rate = 4.32%`, `BestTrainedPilotDiff = +0.0022`) — `B2: -0.0033`, `B5: -0.0008`
  - Fold 2 (`["building_train_4", "building_train_8"]`): Base `-4.9857` -> Warp-IQL `-4.9857` (`Diff +0.0000`, `shield_rate = 0.00%`, `BestTrainedPilotDiff = -0.0039`)
  - **OOF Mean:** Base `-5.0692` -> Warp-IQL `-5.0699` (**Diff `-0.0007`**)
  - **Mean 4D ResiP Gate `[SAT, Press, Recirc, Water]`:** `[0.0541, 0.0790, 0.0751, 0.0781]`
- **Phan tich:** Cơ che `SavedSafeDiff` da giu Identity an toan o Fold 0 va Fold 2 khi `BestTrainedPilotDiff <= 0`; Fold 1 tang nhe tren 1 kich ban pilot nhung giam `-0.0020` tren full 10 kich ban. Khop voi ket qua `Snapshots`, bo giai AHU vat ly `x_base[:3]` da gan toi uu cuc bo, du dia chinh nam o `water_target`.
- **De xuat Wave tiep theo:** Bat **`TARGET_WATER_ONLY = True`** (Wave 2b) hoac ghep chong **`ThermalAugmentedPolicy` + `TARGET_WATER_ONLY = True`** (Wave 3) va chay lai `profile_key_snapshots.ipynb` voi checkpoint Stage 1/2.

---

### Wave 2b: meoluoi3 Ablation — Residual RL Combination, Safety Shield & 3-Paper Upgrades (`2026-11-27`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU Tesla T4 (`SEED = 42`, `BASE_MODE = 'empty_day'`, `STEPS_EVAL = 864`, 30/30 kich ban).
- **Luu y phan hoach:** Toan bo 8 phien chay tren **Wave 0 3-Fold (`[1,4] | [2,7] | [5,8]`)** (cung cache `warp_replay_empty_day_s864_n30.npz`, moc Base `-5.0692`) de dam bao so sanh cong bang 100% giua cac ablation.
- **Thu muc log:** `experiment_logs/wave_2b_meoluoi3_ablation/` (`33` file nhe `.csv`, `.json`, `.png`, tong ~`1.65 MB`).
- **Bang ket qua 8 phien Ablation (30 kich ban, 864 steps):**

| Phien (`folder`) | Toan tu / Cau hinh chinh | OOF Mean | Diff vs Base | Worst Scenario | Shield Rate | Nhan xet chinh |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `run5b_linear_residual` | **Linear (`a_base + Δa`)** + Soft-Shield `0.05` + Actor LN | `-5.0735` | **`-0.0043`** | `-0.0415` | `0.02%` | **Te nhat:** Cong tuyen tinh kem on dinh, hong Fold 2 (`B8 -0.0247`) |
| `run5a_softshield_actorLN` | Spline Warp + Soft-Shield `0.05` + **CO Actor LN** | `-5.0692` | `+0.0001` | `-0.0210` | `0.90%` | Kiem chung DAWN (2026): giu Actor LN lam Fold 0 ket Identity |
| `run4b_3papers_water_only` | Spline Warp (3 Papers) + **`WATER_ONLY=True`** | `-5.0685` | `+0.0007` | **`0.0000`** | `0.00%` | **0/30 kich ban am**, thang ca `6/6` toa nha |
| `run6a_pareto015` | Spline Warp (Full 3 Papers) + **Soft-Shield `0.15`** + Water Reach-Avoid + **DAWN Diagnostics** | `-5.0651` | `+0.0041` | `-0.0206` | `0.41%` | Khep kin Pareto (`1e-6 -> 0.05 -> 0.15 -> inf`): `0.15` long qua (`B4/denver_2: -0.0206`), khang dinh `0.05` la dinh toi uu; `critic_sens=0.68-1.22`, `val_diff=+0.0061..+0.0112` |
| `run2_water_only` | Spline Warp + Shield cung + **`WATER_ONLY=True`** | `-5.0643` | **`+0.0050`** | `-0.0044` | `0.00%` | Chinh chon loc nuoc nong an toan (`B8/fairbanks_8: +0.1002`) |
| `run3b_fork` | Spline Warp + No Shield + **tat CAPS (`0.0`)** | `-5.0639` | `+0.0053` | `-0.0158`* | `0.00%` | Tat CAPS lam tut diem >3x so voi `run3_no_shield` -> CAPS bat buoc |
| `run4a_3papers_full4d` *(Best Safe)* | **Spline Warp + Soft-Shield `0.05` + go tran Water (Dodeja) + BO Actor LN (DAWN) + Multi-Weather Pilot** | **`-5.0615`** | **`+0.0077`** | **`-0.0097`** | `0.73%` | **Can bang Safety-Optimality tot nhat:** giam lo worst-case **8.7x** so voi `run3`, dao nguoc `B1/fairbanks_1` tu `-0.0843 -> +0.0524` (**Kaggle LB: `0.00998`**) |
| `run3_no_shield` *(Max Mean)* | Spline Warp + **`COMFORT_SHIELD=False`** + CAPS | **`-5.0511`** | **`+0.0181`** | **`-0.0843`** | `0.00%` | Cao nhat (`B2/fairbanks_2: +0.6163`) nhung rui ro duoi cao 8.7x |

- **Ket luan & De xuat Wave 3:**
  1. **Spline Warp vuot troi Cong tuyen tinh** (`+0.0077` / `+0.0001` vs `-0.0043`).
  2. **Duong cong Pareto 4 diem (Galesloot 2026):** `1e-6` (`-0.0016`) -> **`0.05` (`+0.0077`, worst `-0.0097`)** -> `0.15` (`+0.0041`, worst `-0.0206`) -> `inf` (`+0.0181`, worst `-0.0843`). Khang dinh **`0.05` la interior optimum** thuc su!
  3. **DAWN (Ma et al., 2026):** Bo `LayerNorm` tren Actor day Full 4D tu `+0.0001` len **`+0.0077`**; log `dawn_diagnostics.json` (`run6a`) xac nhan `critic_sens` on dinh (`0.68–1.22`) va `val_diff` duong bi chan (`+0.0061..+0.0112`) xuyen suot ca 3 fold.

---

### Wave 3: Stage 1 Thermal + Stage 2 Brea_D 3-Paper Combination (`2026-11-28`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU Tesla T4 (`run6b_wave3_stage1_plus_stage2.ipynb`, `SEED = 42`, `STEPS_EVAL = 864`, 30/30 kich ban).
- **Cau hinh chinh:** Ghep truc tiep **Stage 1 (`ThermalResidualResNet`, `alpha_nn = 0.5`, 20 epochs/fold)** lam Base cho **Stage 2 (`run4a`: Soft-Margin Shield `0.05` + Dodeja Unclamped Water & Test-time Ensemble Variance Gating + DAWN bo Actor LN + Multi-Weather Pilot)** sau khi va loi MRO `_cur_ctx`/`_prev_ctx` trong `WarpResiPMixin`.
- **File dinh kem:** `experiment_logs/wave_3_stage1_plus_stage2/` (`oof_stage2_iql_warp.csv`, `oof_stage2_iql_warp.png`, `stage2_iql_curves.png`, `stage2_config.json`).
- **Kiem dinh toan hoc (Wave 3 MRO Zero-Diff Sanity):** `S1 = -0.474906 | S1+IdWarp = -0.474906 | diff = 0.00000000` (khop tuyet doi 100%).
- **Ket qua chi tiet (3-Fold OOF, Wave 0 split `[1,4]|[2,7]|[5,8]`, 30/30 kich ban):**
  - Fold 0 (`["building_train_1", "building_train_4"]`): Base `-5.0390` -> S1+S2 **`-4.9637`** (`Diff +0.0753`, `B1: +0.0438`, `B4: +0.1067`)
  - Fold 1 (`["building_train_2", "building_train_7"]`): Base `-5.6720` -> S1+S2 **`-5.4756`** (`Diff +0.1964`, `B2: +0.3288`, `B7: +0.0640`; Safe Fallback giu nguyen S1 khong tut diem)
  - Fold 2 (`["building_train_5", "building_train_8"]`): Base `-4.4967` -> S1+S2 **`-4.2470`** (`Diff +0.2497`, `B5: +0.0430`, `B8: +0.4565`)
  - **OOF Mean:** Base `-5.0692` -> S1+S2 **`-4.8954`** (**Diff `+0.1738` vs Base**, vuot Stage 1 don le `-4.9062` them **`+0.0108`**!)
  - **Kich ban noi bat:** `B8/fairbanks_8 (+1.3819)`, `B2/fairbanks_2 (+1.1600)`, `B8/phoenix_4 (+0.5423)`, `B4/denver_2 (+0.5142)`; `shield_rate = 0.11%`; thang Base o **ca 6/6 toa nha**.
- **Phan tich & Huong tiep theo:**
  - Co che **Safe Identity Fallback** hoat dong chinh xac o Fold 1 khi tap replay Stage 2 cu (`EmptyDay`) co *Offline Distribution Shift* so voi quy dao Stage 1.
  - **Ket qua Kaggle Public LB chinh thuc:** **`submit_run4a_inference_only` (V4) = `0.00998`** (Stage 2 doc lap tren Base goc), **`submit_run6b_wave3_inference_only` (V1) = `0.00997`** (ngang dinh Stage 1 `0.00997` va duoc Kaggle Auto-select; ly do hien thi cung `0.00997` la do thang LB chia cho `8640` buoc — muc `+0.0108/864 = 1.25e-5/step` nam o chu so thap phan thu 5–6).

---

### Wave 4: Reward Shaping Insights & Pure BC Comparison (`run7a_overnight_reward_insights.ipynb`, `2026-11-28`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`4.50h` wall-clock, `SEED = 42`, `BASE_MODE = 'empty_day'`, Wave 0 3-Fold `[1,4]|[2,7]|[5,8]`, 30/30 kich ban, `864` steps).
- **Thu muc log:** `experiment_logs/wave_4_reward_insights/` (`12` file nhe `72.5 KB`: `overnight_7a_reward_ablation_summary.csv`, `reward_variance_diagnostics.json`, `overnight_7a_reward_comparison.png`, `exp1/2/3`).
- **Chan doan phuong sai ham thuong (`reward_variance_diagnostics.json`):**
  - Raw N-step return `std = 0.11070` -> Counterfactual Residual Reward (`Δr = r_n - r_anc`) `std = 0.00720` (**khu `99.58%` phuong sai thoi tiet ngoai sinh, tang Amplitude SNR `15.38×`**).
  - `69.40%` mau tham do quanh Base co `Δr < 0` (`p05 = -0.00906` sau gap doi `p95 = +0.00488`), khang dinh Base nam sat vach da bat doi xung.
- **Bang ket qua 3 thi nghiem (`overnight_7a_reward_ablation_summary.csv`):**
  - `exp1_counterfactual_delta_reward` (`Δr = r_n - r_anc` + RMS-Normalized AWR): OOF **`-5.0640`** (`Diff +0.0053`, **worst `-0.0042`**, `shield_rate = 0.74%`, `DAWN val_diff = +0.036..+0.084`). **An toan nhat trong cac ban Full-4D** (giam lo duoi `2.3×` so voi `Run 4a` `-0.0097` va `5.8×` so voi Pure BC).
  - `exp2_asymmetric_comfort_tail_reward` (`2.0×` phat duoi am + `tau = 0.75`): OOF `-5.0675` (`Diff +0.0017`, worst `-0.0059`, win `11/30`). Vi ham regret goc da phat bac 2 va `69.4%` mau am, phat them `2.0×` gay **Over-conservatism**.
  - `exp3_pure_behavior_cloning_warp` (Pure BC, khong Reward/Critic, phuc vu Moc `11/12`): OOF `-5.0638` (`Diff +0.0054`, **worst `-0.0241`**, chi thang `3/30` va **thua `18/30` kich ban**). Chung minh **Offline RL + Critic (`exp1`/`run4a`) vuot troi Pure BC ve do an toan va tinh nhat quan**.

---

### Wave 5: Co-Adapted Wave 3 (Stage-1 Replay + `Δr` + 6-Day Long-Horizon Eval, `2026-11-28`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`run7b_overnight_true_wave3_coadapt.ipynb`, `4.33h` wall-clock, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`).
- **Thu muc log:** `experiment_logs/wave_5_coadapt_wave3/` (`8` file nhe `12.4 KB`: `overnight_7b_wave3_summary.csv`, `long_horizon_multiweek_eval.csv`, `stage1_coadapt_oof_scores.json`, `w3_coadapt_*`).
- **Ket qua Co-Adapted 3-Fold (`864` steps, 30/30 kich ban, moc Base `-5.0692` -> Stage 1 `-4.9093` = `+0.1599`):**
  - `w3_coadapt_deltarew_full4d`: OOF **`-4.9080`** (`+0.1613` vs Base, **`+0.0013` vs Stage 1**, `shield_rate = 0.64%`, thắng Stage 1 `12/30`).
  - `w3_coadapt_deltarew_wateronly`: OOF **`-4.9090`** (`+0.1602` vs Base, `+0.0003` vs Stage 1, **`shield_rate = 0.00%`**) — dat **Monotonic Improvement tuyet doi: `17 thang / 13 hoa / 0 thua`** (`worst_vs_stage1 = 0.000000`, duong o ca `3/3` Fold).
- **Kiem chung dai han `1728` steps (6 ngay lien tuc tren 6 toa nha, `long_horizon_multiweek_eval.csv`):**
  - Quy doi `/864 steps`: Base `-13.3872` -> Stage 1 `-13.1066` (`+0.2806`) -> Wave 3 **`-13.1024`** (**`+0.2848` vs Base**, **`+0.0042` vs Stage 1**, khong bi drift o `0/6` toa: `B2/fairbanks_2 +0.0135`, `B1/fairbanks_1 +0.0073`, `B7/fairbanks_7 +0.0026`, `B5/phoenix_1 +0.0017`).

---

### Wave 6a: Enriched v2 `LOOCV-6` + Unpinned Water Spline (`run8a_enriched_loocv6_wave3.ipynb`, `2026-11-28`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`4.12h` wall-clock, `6-Fold LOOCV`, `30/30` kich ban).
- **Thu muc log:** `experiment_logs/wave_6a_enriched_loocv6/` (`13` file nhe `25.0 KB`: `run8a_enriched_loocv6_summary.csv`, `stage1_17d_loocv6_metrics.csv`, `run8a_7day_2016_eval.csv`, `oof_stage2_iql_warp.csv`, `v2_7day_boptest_audit.csv`, ...).
- **Nang cap cot loi:**
  1. **Enrichment v2 + 7-Day (`2016` steps) + `6-Fold LOOCV`:** `3,252,610` mau nhiet `17D` -> Stage 1 giam MAE `22.96%–41.66%` tren ca `6/6` toa an, dat OOF **`-4.887551`** (`+0.181672` vs Base, vuot Stage 1 11D 3-Fold `-4.906247` them `+0.0187`).
  2. **Go 3 nut that Stage 2 (`ChannelAwareSplineWarp` + Demand Water Shield + Active-Fold Ensemble):** Mo bien kenh nuoc (`bound=1.65, max_d=6.50`, ha duoc `345 K -> 310 K`) va thu `77,220` transitions Multi-Policy (`Anchor + Ortho + PIDWaterReset`).
- **Ket qua 30 kich ban OOF (`864` steps):**
  - `loocv6_v2_unpinned_wateronly` *(Winner)*: OOF **`-4.878238`** (**`+0.190984` vs Base**, **`+0.009313` vs 17D Stage 1** — tang **`35.7x`** so voi `Run 7b Water-Only`!), **`17` thang / `13` hoa / `0` thua** (`worst_vs_stage1 = 0.000000`, `shield_rate = 0.00%`), duong o **ca `6/6` toa** (`B1: +0.0226`, `B8: +0.0152`, `B7: +0.0072`, `B4: +0.0066`, `B5: +0.0030`, `B2: +0.0012`).
  - `loocv6_v2_unpinned_full4d`: OOF `-4.881112` (`+0.188110` vs Base, `+0.006439` vs S1, nhung `phoenix` bi lo `-0.0392`).
- **Kiem chung du 7 ngay (`2016` steps, `run8a_7day_2016_eval.csv`):**
  - Quy doi `/864 steps`: Base `-11.7395` -> Stage 1 `-11.4522` (`+0.2873`) -> Wave 3 **`-11.4394`** (**`+0.3001` vs Base**, **`+0.0128` vs Stage 1**, duong o **ca `6/6` toa**).

---

### Wave 6b: Cross-Weather Enrichment + BOPTEST Reward + 3-Seed NeurIPS Significance (`run8b_enriched_crossweather_boptest_reward.ipynb`, `2026-11-28`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`6.79h` wall-clock, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, `48` kich ban train gom `+18` kich ban co `minneapolis_1..6`).
- **Thu muc log:** `experiment_logs/wave_6b_crossweather_boptest/` (`17` file nhe `29.7 KB`: `cross_weather_stage1_ablation.csv`, `boptest_reward_decomposition_diagnostics.json`, `run8b_all_experiments_summary.csv`, `neurips_3seed_significance_table.csv`, ...).
- **Ket qua & Insight chinh:**
  1. **Enrichment (`17D`) > Cross-Weather (`48` kich ban):** `17D Orig30` dat `-4.887383` (`+0.181839` vs Base), trong khi `17D CrossWeather48` dat `-4.896999` (`+0.172223`) do them nhieu kich ban lanh lam lech phan phoi khi hau khi chay closed-loop.
  2. **Phan ra BOPTEST (`123,552` transitions):** **`45.66%`** buoc tham do tiet kiem chi phi nang luong ma **khong tang vi pham comfort (`ΔComfort <= 0`)**; `std(ΔCarbon) = 0.0768` cao gap `2.57x` `std(ΔEnergy) = 0.0299`.
  3. **Bang 3-Seed NeurIPS (`Seeds 42, 123, 2026`, `boptest_guarded`):** OOF **`-4.883407 ± 0.000532`** (`+0.185815 ± 0.000532` vs Base, **`+0.003975 ± 0.000532`** vs S1 — duong ca `3/3` seed).
  4. **Ablation `EPI_PENALTY` (`Seed 42`):** Tat phạt bat dinh (`0.50 -> 0.00`) lam giam gain tren S1 **`16.6%`** (`+0.003400 -> +0.002836`) va tang lo kich ban te nhat **`39.1%`** (`-0.011863 -> -0.016496`).

---

### Wave 7a: LOOCV-6 Alpha Sweep + 5-Day RL (`run9a_loocv6_alpha_sweep_5day_rl.ipynb`, `2026-11-29`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`6.35h` wall-clock, `6-Fold LOOCV`, `30/30` kich ban).
- **Thu muc log:** `experiment_logs/wave_7a_loocv6_alpha_sweep/` (`run9a_summary.csv`, `run9a_stage1_17d_alpha_sweep.csv`, `oof_stage2_iql_warp.csv`, `stage1_config.json`, `stage2_config.json`, ...).
- **Ket qua & Chan doan:**
  1. **Alpha Sweep (`pilot12`):** Tren 12 kich ban mau (`6 fairbanks + 6 atlanta`), `alpha_nn = 1.00` dat `-5.934168` (`+0.019078` so voi `0.50`), nhung tren **18 kich ban con lai lai tut `-0.039308`** (`phoenix -0.0659`, `denver -0.0311`, `atlanta -0.0224`, `singapore -0.0209`). Do do Stage 1 30 kich ban rot tu `-4.887551` xuong **`-4.903504`**.
  2. **5-Day RL (`129,060` transitions, `3500` iters):** `loocv6_5day_water_tau80` dat **`-4.894794`** (`+0.174428` vs Base, `+0.008710` vs S1, **`17/13/0`**), `loocv6_5day_water_tau70` dat `-4.894795` (`17/13/0`). Khong dung de submit vi nen Stage 1 `alpha=1.0` bi lech khi hau.

---

### Wave 7b: Tau Sweep + Climate-Gated 4D + Official 30-Day Eval (`run9b_climate_gated_and_30day_eval.ipynb`, `2026-11-29`)
- **Nguoi chay / Moi truong:** `meoluoi3` (`@brea_d`) — Kaggle GPU T4 x2 (`4.68h` wall-clock, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, `alpha_nn=0.50`).
- **Thu muc log:** `experiment_logs/wave_7b_climate_gated_30day/` (`run9b_tau_and_climate_summary.csv`, `run9b_official_30day_8640_eval.csv`, `oof_stage2_iql_warp.csv`, `stage1_config.json`, `stage2_config.json`, ...).
- **Ket qua & Insight chinh:**
  1. **Tau Sweep (Water-Only):** **`wateronly_tau60`** (`tau=0.6, beta=2.0`) dat **`-4.877814`** (**`+0.191408`** vs Base, **`+0.009569`** vs S1 `-4.887383`, **`17/13/0`**, `worst = 0.0000`) — **Ky luc OOF moi toan team** (vuot `Run 8a` `-4.878238` nho Stage 2 `+0.000236`, Stage 1 `+0.000168`, `tau=0.6` `+0.000020`). `tau=0.70` (`-4.877834`) va `tau=0.80` (`-4.877842`) gan nhu bat bien (`24/30` kich ban trung khit).
  2. **Bac bo `climate_adaptive_4d` (`OAT <= 10°C`):** Dat `-4.879646` (`8/19/3`, `worst = -0.010690` o `B8/fairbanks_8`, Fold 1 fallback ve Identity `0.0`).
  3. **Kiem chung 30 ngay (`8,640` buoc x `6` toa nha, `run9b_official_30day_8640_eval.csv`):** `wateronly_tau60` **thang 6/6 toa** truoc ca Base lan Stage 1 (Mean Total: Base `-46.6767` -> S1 `-46.2859` -> **W3 `-46.1964`**, `lb_mae = 0.005347`). Stage 2 nang ty trong dong gop tu `6.9%` (3 ngay) len **`18.6%`** (30 ngay), cuu nguoc `B1/atlanta_2` (`+0.2224` vs S1).

---

### Wave 10b: Smooth Base Physics & Causal 31D Parameter-Space AWR (`run_smooth_base_parameter_awr_v3.ipynb`, `2026-11-29`)
- **Nguoi chay / Moi truong:** `dphong` — Kaggle GPU (`SEED = 42`, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, Dataset `data_v3`, `30/30` kich ban x `2016` steps = 7 ngay).
- **Thu muc log:** `experiment_logs/wave_10b_smooth_base_param_awr/` (`oof_run10b_summary.csv`, `run10b_smooth_base_results.csv`, `run10b_submission_metadata.json`, `run10b_smooth_base_report.png`).
- **Sua loi & Kien truc chinh (`smooth_physics_foundation.py`):**
  1. Khu cap nhat kep RLS (`_learned_step`), tach kiem tra phanh an toan khong tac dung phu (`_raw_comfort_low_high`), giu `recovery_steps = 1.0` trong gio lam viec va chuyen tiep standby muot 30 phut sau `empty_confirm_hours`.
  2. Thay khoa nuoc nong 72h cung bang **Fast-Attack / Smooth-Decay theo khi hau** (bom tuc thoi `345K` khi co tai suoi/interlock, giu am 72h o khi hau dong bang va ha muot ve `310K` sau 1h ranh o troi am).
  3. **Causal `31D` `ParameterActorNet` (`Zero-Init Identity`):** Du doan do lech chuan hoa `[-1, 1]^4` cho `[precondition_hours, empty_confirm_hours, comfort_margin, water_target]` voi mat na kich thich tung truc (`axis_mask`) va rao chan tien nghi (`R_cmf`).
- **Ket qua chi tiet OOF 30 kich ban (`2016` steps / quy chieu `864` steps):**
  - `Base (EmptyDayConsistentPolicy)`: `864s = -5.0692` | `2016s = -12.7423`
  - `Smooth Base (Physics Only, 0 NN params)`: `864s = -4.9580` (**`+0.1112`**) | `2016s = -12.6407` (**`+0.1016`**, `comfort_regret = -0.7189`)
  - **`Smooth Base + Param-AWR (OOF)` *(Winner Run 10b)***: `864s = -4.9389` (**`+0.1303` vs Base**) | `2016s = -12.6006` (**`+0.1417` vs Base**, **`+0.0401` vs Smooth Base**, **thang Smooth Base tren `27/30` kich ban**, giam phat comfort xuong **`-0.6640`** va cai thien worst-case tu `-0.2051 -> -0.1615`).
  - `Stage 1 (v3_18f) + Smooth + Param-AWR` *(chua co-adapt)*: `864s = -5.0129` | `2016s = -12.6632` (`+0.0791` vs Base).
- **Phan tich theo Toa nha & Khi hau (`2016s` Gain cua `Smooth + Param-AWR` vs Base):**
  - **Thang `5/6` toa nha:** `B8 (+0.4480)`, `B2 (+0.4339)`, `B4 (+0.0273)`, `B7 (+0.0150)`, `B1 (+0.0056)`; chi giam nhe o `B5 (-0.0796)`. Kich ban thang lon nhat: `B8/fairbanks_8 (+1.8209)`, `B2/fairbanks_2 (+1.7670)`, `B8/phoenix_4 (+0.6131)`, `B2/denver_8 (+0.5511)`, `B4/denver_2 (+0.4060)`, `B1/fairbanks_1 (+0.2841)`.
  - **Phan hoa khi hau & Insight nghien cuu quan trong:** Thang rat manh o khi hau lanh/chuyen mua (`Fairbanks +0.6512`, `Denver +0.1380`, `Phoenix +0.0635`), nhung giam nhe o nhiet doi `Singapore (-0.1125)` do cong thuc `base_precond = clip(1.25 - OAT/16, 0.85, 2.35)` rut ngan thoi gian **lam mat som (pre-cooling)** luc `OAT = 30°C` xuong `0.85h` kem `recovery_steps = 2.0`. Ngoai ra, ghep thang Stage 1 (train tren quy dao `EmptyDay` cung) vao `Smooth Base` ma khong co-adapt replay lam lech nhe diem dat sang som.

---

### NextGen Base: 6-Arm Analytical Physics Ablation & 30-Day Energy-Balanced Validation (`nextgen_physics_base.py`, `2026-11-30`)
- **Nguoi chay / Moi truong:** `dphong` — Local AMD Ryzen 9 8945HS (`12` CPU workers, CPython `3.12.16`, `numpy 2.0.2`, `numba 0.60.0`, `Boiler energy_balance=True`, `0` tham so NN, loai bo 100% exploit xung `350K <-> 310K`).
- **Thu muc log:** `experiment_logs/wave_nextgen_base_ablation/` (`nextgen_ablation_summary.csv`, `nextgen_30scenarios_2016s.csv`, `nextgen_30day_8640s.csv`, `best_nextgen_config.json`, `nextgen_base_ablation_report.png`).
- **Ket qua Stage 1 — Full 30 Kich ban x `2,016` steps (7 ngay) & quy chieu `864` steps:**
  - `arm0_old_base` (`EmptyDayConsistentPolicy`): `864s = -5.0692` | `2016s = -12.7423` | `Tank = 338.54 K`
  - `arm1_air_econ_vac` (`0.5K` SAT + 7-pt Economizer + `0.04K` margin + `0.5h` vacancy): `864s = -5.0342` (`+0.0350`) | `2016s = -12.6652` (`+0.0771`, thang `21/30`)
  - `arm2_hyd_water_pump` (Inverse-VAV coil water `320K` floor + `1.001x` `float32` pump reset): `864s = -5.0340` (`+0.0353`) | `2016s = -12.6619` (`+0.0804`, thang `22/30`)
  - `arm3_arx2_smooth_ref` (`2R2C` ARX observer + `ForecastHeatGuard` + `Smoothstep` heating — loi sach `0.00982`): `864s = -4.7638` (`+0.3054`) | `2016s = -12.3484` (`+0.3939`, `Tank = 335.42 K`)
  - **`arm4_nextgen_eb_coast` *(De xuat Moi A — Zero-Burner `310K` Free-Coasting + `30 K/h` Cold-Morning Precharge)***: `864s = -4.7345` (**`+0.3347`**) | `2016s = -12.2920` (**`+0.4504` vs Old Base**, **`+0.0565` vs `arm3`**, ha `Tank` xuong **`326.27 K`** & giam `Carbon` `27.816 -> 27.486`).
  - **`arm5_nextgen_sym_precool` *(De xuat Moi B — Winner toan dien: Arm 4 + Symmetric Smoothstep Pre-Cooling)***: `864s = -4.7286` (**`+0.3406` vs Old Base**, cao gap `1.78x` ky luc RL `Wave 7b` `+0.1914`) | `2016s = -12.2830` (**`+0.4593` vs Old Base**, **`+0.0654` vs `arm3`**, **thang `26/30` vs Old Base & `27/30` vs `arm3`**, dat `Comfort Regret` tot nhat bang `-0.4502` va dung so 1 tren ca **`6/6` toa nha & `5/5` vung khi hau**).
- **Ket qua Stage 2 — Kiem chung Chu ky Thi That 30 Ngay (`8,640` steps x 6 Toa nha x 5 Khi hau):**
  - `arm0_old_base`: Mean Total = `-73.9547` (`Est. LB MAE = 0.008560`, `Tank = 334.85 K`)
  - `arm3_arx2_smooth_ref` (`0.00982` Core): Mean Total = `-72.3388` (`+1.6159` vs Old Base, `Est. LB MAE = 0.008373`, `Tank = 335.38 K`)
  - `arm4_nextgen_eb_coast`: Mean Total = `-72.0713` (`+1.8834` vs Old Base, **`+0.2675` vs `arm3`**, `Est. LB MAE = 0.008342`, `Tank = 319.24 K`)
  - **`arm5_nextgen_sym_precool` *(Winner Submit)***: Mean Total = **`-72.0519`** (**`+1.9028` vs Old Base**, **`+0.2869` vs `arm3`**, **`Est. LB MAE = 0.008339`**) — **thang tuyet doi `arm3` tren ca `6/6` toa nha o chu ky 30 ngay (`0` hoa, `0` thua):** `B8/fairbanks_8 (+0.7742)`, `B2/fairbanks_2 (+0.4471)`, `B1/atlanta_2 (+0.2836)`, `B4/denver_2 (+0.1254)`, `B5/singapore_4 (+0.0568)`, `B7/phoenix_3 (+0.0345)`.

---

### NextGen + RL v3: Domain-Aligned Dual Offline RL Tournament on `Data v3` (`run_nextgen_rl_v3_train_eval.ipynb`, `2026-12-01`)
- **Nguoi chay / Moi truong:** `dphong` — Kaggle GPU (`SEED = 42`, Material-Balanced 3-Fold `[1,7]|[2,5]|[4,8]`, 4 shards `data-v3`, `30/30` kich ban x `2,016` steps OOF).
- **Thu muc log:** `experiment_logs/wave_nextgen_rl_v3/` (`oof_nextgen_rl_v3_summary.csv`, `nextgen_rl_v3_30scenarios_2016s.csv`, `nextgen_rl_v3_metadata.json`, `nextgen_rl_v3_report.png`).
- **Bang doi dau OOF 30 kich ban (`2,016` steps / `864` steps) so voi moc `arm5_nextgen_sym_precool` (`0.00984` LB):**
  - `arm5_nextgen_sym_precool` *(Anchor `0.00984` LB)*: `864s = -4.7286` | `2016s = -12.2830` | `comfort = -0.4502` | `Tank = 326.27 K`
  - `arm6_full_if_else` *(Analytical patches)*: `864s = -4.7338` | `2016s = -12.2969` (**`-0.0138` vs Arm 5**, thua `24/30` do tang chi phi chiller buoi trua o `Phoenix/Singapore/Atlanta`)
  - **`arm5_param_iql_v3` *(Winner tu dong chon trong Bundle Submit, `alpha_param = 0.70, lambda_q = 0.0`)***: `864s = -4.7235` (**`+0.3457` vs Old Base**) | `2016s = -12.2673` (**`+0.4750` vs Old Base**, **`+0.0157` vs Arm 5**, **thang `17/30` kich ban**, `worst = -0.1105`, giam phat comfort `-8.3%` xuong **`-0.4130`**, giu nguyen `Tank = 326.26 K`).
  - `arm5_ahu_iql_v3` *(`AHU-Twin-IQL Reranker`, `lambda_q = 150 W`)*: `864s = -4.7091` (**`+0.0196` vs Arm 5!**) | `2016s = -12.2945` (`-0.0115` vs Arm 5, nhung **thang `21/30` kich ban (`70%`) va thang `5/6` toa nha** `B2 +0.1814`, `B7 +0.0468`, `B8 +0.0463`, `B4 +0.0188`, `B5 +0.0047`; chi bi keo tut boi duy nhat 1 kich ban cuc han `B1/fairbanks_1 -1.6875` do `lambda_q = 150 W` chua co cap gioi han tang cong suat gas `reheat` o `-25°C`).
- **Insight nghien cuu then chot cho buoc tiep theo:**
  1. Ca 3 Fold cua `Param-IQL-AWR` hoi tu dong nhat (`||delta_W|| ~ 0.25–0.31`, `delta_b > 0` tren ca 3 truc), tang manh nhat o `B2/fairbanks_2 (+0.5111)`, `B8/fairbanks_8 (+0.1213)`, `B7/denver_5 (+0.0504)`, `B8/denver_6 (+0.0495)`.
  2. Nhanh `AHU-Twin-IQL` co tiem nang rat lon (`+0.0463`/kich ban tren 29/30 kich ban, `864s = -4.7091`, `comfort = -0.3643` giam `19.1%`!) neu bo sung **1-Step Plant Energy/Reheat Trust-Region** (`d_gas <= 20 W` khi `OAT < 2°C`) de khoa rieng outlier `B1/fairbanks_1`.

---

### NextGen Apex v2: 14-Candidate Canary Screen -> 30-Scenario (`2016s`) + Official 30-Day (`8640s`) Championship (`nextgen_apex_hybrid.py`, `2026-12-01`)
- **Nguoi chay / Moi truong:** `dphong` — Local AMD Ryzen 9 8945HS (`12` CPU workers, exact official SuperLU simulator, `30/30` kich ban x `2,016` steps + `6/6` toa nha x `8,640` steps 30 ngay).
- **Thu muc log:**
  - `experiment_logs/wave_nextgen_rl_v3/canary_14candidates_6scen_2016s.csv` (vong sang loc 14 ung vien vat ly + MPC + Shielded RL)
  - `experiment_logs/wave_nextgen_apex/` (`apex_summary_2016s.csv`, `apex_30scenarios_2016s.csv`, `apex_30day_8640s.csv`, `apex_final_30day_8640s.csv`, `apex_final_winner.json`)
- **Phat hien cot loi tu sang loc 14 ung vien & sua 2 loi vat ly an:**
  1. Loai bo `arm7c_tou_precool (-0.0583)`, `arm8a/8b_mpc (-0.0206/-0.0242)`, `arm5_ahu_iql_shielded (-0.3108)`.
  2. **Sua loi Cold-Floor Margin Shaving trong `boost2`/`boost4`:** `boost4_ultra_hybrid` (`-12.2642`) bi am `-0.0146` tren vung khi hau lanh `Fairbanks` (`-0.0901` tren `B2/fairbanks_2`) do `low - delta` got mong dem suoi `0.04K -> 0.032K` o `-25°C` va ha nhiet precharge sang `344K`. Trong `NextGenCleanApexBasePolicy`, chung ta giu nguyen precharge `345K` va ap dung **Asymmetric Cold-Safe Smooth Margin** (`new_high = high + delta`, `new_low = low - delta` chi khi `OAT >= 14°C`), bien `Fairbanks` tu `-0.0146` thanh **`+0.1158` den `+0.1581`**!
  3. **Sua loi Xac suat Den tre Poisson tren chu ky 30 ngay (`8,640s`):** Mo hinh `RandomizedArrivalDepartureOccupancy` co $p_{\text{arrive}} = 1/36$ moi buoc 5 phut. Voi `EMPTY_CONFIRMATION_HOURS = 0.25` (3 buoc = 15m), toa nho `B7` (`36` nguoi) co xac suat $(35/36)^{108} = 5.0\%$/ngay di lam chua co ai den luc `06:15` (`68%`/thang -> gay tat dieu hoa nham `-0.4920` tren `B7/phoenix_3`). Quy tac **Poisson Occupancy-Gated Vacancy** (`0.25h` khi `peak_occ >= 50` hoac `n_zones >= 50`, nguoc lai giu `0.50h`) thu hoi ngay **`+0.4565`** tren `B7/phoenix_3` ma van giu tron **`+0.2170`** tiet kiem ngay le Veterans Day tren `B8/fairbanks_8` (`peak_occ = 60`)!
- **Ket qua Stage 1 — Full 30 Kich ban x `2,016` steps (7 ngay):**
  - `arm5_nextgen_sym_precool` *(`0.00984` LB)*: `864s = -4.7286` | `2016s = -12.2830` | `comfort = -0.4502` | `energy = 32.5791` | `carbon = 27.4856`
  - `arm5_param_iql_v3` *(`0.00984` LB)*: `864s = -4.7235` | `2016s = -12.2673` (`+0.0157` vs Arm 5, thang `17/30`)
  - `boost4_ultra_hybrid`: `864s = -4.7220` | `2016s = -12.2642` (`+0.0189` vs Arm 5, thua `-0.0146` o `Fairbanks`)
  - **`apex_base_clean` (`NextGenCleanApexBasePolicy`, Winner Submit):** `864s = -4.7059` | **`2016s = -12.2322`** (**`+0.5101` vs Old Base**, **`+0.0508` vs Arm 5**, **thang `23/30` kich ban**, **thang tuyet doi ca `5/5` vung khi hau**: `Fairbanks +0.1158`, `Phoenix +0.0441`, `Singapore +0.0386`, `Denver +0.0346`, `Atlanta +0.0210`; cai thien dong thoi ca 3 thanh phan `comfort -0.3938`, `energy 32.5485`, `carbon 27.4313`!).
  - `apex_norew_clean` (`NextGenCleanApexNoRewBasePolicy`): `864s = -4.6797` | **`2016s = -12.2295`** (**`+0.5128` vs Old Base**, **`+0.0535` vs Arm 5**, thang `22/30`).
- **Ket qua Stage 2 — Official 30-Day (`8,640` steps) Validation (Poisson-Safe Apex v2):**
  - `arm0_old_base`: Mean 30d = `-73.9547` (`Est. LB MAE = 0.008560`)
  - `arm3_arx2_smooth_ref` (`0.00982` Core): Mean 30d = `-72.3388` (`Est. LB MAE = 0.008373`)
  - `arm5_nextgen_sym_precool` (`0.00984` LB): Mean 30d = `-72.0519` (`Est. LB MAE = 0.008339`)
  - `apex_norew_clean`: Mean 30d = **`-71.9751`** (**`+0.0769`/toa**, Sum6 **`+0.4612`** vs Arm 5, `Est. LB MAE = 0.008330`)
  - **`apex_base_clean` *(Grand 30-Day Champion — Default trong `submit_nextgen_apex_inference_only.ipynb`)***: Mean 30d = **`-71.9737`** (**`+1.9810` vs Old Base**, **`+0.3651` vs `arm3`**, **`+0.0782`/toa (`Sum6 = +0.4694`) vs `Arm 5`**, ha **`Est. LB MAE = 0.008330`**): `B8/fairbanks_8 (+0.2170)`, `B2/fairbanks_2 (+0.1943)`, `B5/singapore_4 (+0.0559)`, `B4/denver_2 (+0.0201)`, `B1/atlanta_2 (+0.0175)`, `B7/phoenix_3 (-0.0355)`.

---

### NextGen Crown v4: Audited Synthesis Ablation, Full 30-Scenario & Official 30-Day Championship (`nextgen_crown_v4.py`, `2026-12-02`)
- **Nguoi chay / Moi truong:** Local AMD Ryzen 9 8945HS (`Boiler(energy_balance=True)` exact SuperLU simulator, `0` billing exploit, `0` `wu_weights.py`, `0` `Data v3`, `0` `water - 0.5 K` / `330 K` hold, `0 torch` khi inference).
- **Thu muc log:** `experiment_logs/wave_crown_v4/` (`r1_step1_c2_c1.csv`, `r1_batch2a_c1_c3.csv`, `r1_clean_vs_g80.csv`, `r1_boost_ab.csv`, `r1_winner_verified.csv`, `r2_full30_2016s.csv`, `r2_day30_8640s.csv`).
- **Vong 1 — Ablation Doi chung 8 Kich ban Dai dien (`pthichdoithu.md` x `2,016` steps):**
  - `arm5` (`0.00984` LB): `-22.8423`
  - `apex_base_clean` (`Apex v2`): `-22.7369`
  - `apex_v3_mpc_clean` *(Anchor)*: `-22.4077` (`+0.3292` vs Apex v2)
  - `+ [C2] drift_clip_K = 8.0` (`crown_v4_c2`): **`-22.3461`** (**`+0.0617`**, `fairbanks_1 +0.2489 -> -77.3776`, `fairbanks_2 +0.2414 -> -28.8440`, `denver_2 +0.0036`, `0` regression)
  - `+ [C1] standby=262K + True-Sat CtrlY RLS + C_tot Fallback + Deep-Freeze Precharge + [C4a] Econ 5%` (`v4_clean`): **`-22.2417`** (**`+0.1661` vs Anchor**, `fairbanks_2 +0.8077 -> -28.0363`, `denver_2 +0.0040 -> -6.1625`, `fairbanks_1 = -77.3841`)
  - **Cac co che bi LOAI BO qua ablation (theo quy tac khong giam diem `atlanta_2 / denver_2 / singapore_4 / fairbanks_2`):**
    - `[C3]` `Size-Aware Margin (p=0.50/0.35)`: giam diem o `phoenix_3` (`-0.0043`), `phoenix_4` (`-0.0029`), `singapore_4` (`-0.0069`) khi chong len `Smooth Margin [0.032, 0.080]` -> **LOAI BO**.
    - `[C4b]` `_relax_band`: giam diem o `denver_2` (`-0.0088`, comfort `-0.5455 -> -0.5842`) -> **LOAI BO**.
    - `[C5]` `0.75/0.80` post-RLS slash tai `dp >= 15 bar`: gay lech pha RLS (`-0.58` tren `fairbanks_1`); thay bang **`theta[:, 5]`-only `0.80` prior dong nhat** (giu envelope `theta[:, :2]` o `0.75`, khong slash hau RLS) -> thu hoi **`+0.3086`** tren `fairbanks_1` va giu tron loi the `phoenix_4 (+0.045)`, `denver_2 (+0.019)`, `atlanta_2 (+0.006)`, `fairbanks_8 (+0.015)`.
    - `Online 8-Feat RLS` (`Boost 3`) ON vs OFF: **GIU ON** (`+0.0052` tren `denver_2`, `+0.0002` tren `phoenix_4`).
    - `5-Step Shielded MPC` ON vs OFF: **GIU ON** (`+0.2482` tren `fairbanks_1`, giam 57% comfort regret).
  - **`nextgen_crown_v4` *(Winner Vong 1 — + Desert Pre-Cool Gentle Ramp `T > hi + 2.5 K`, `rec = 2.0`)***: **`-22.1704`** (**`+0.6719` vs `Arm 5`**, **`+0.5665` vs `apex_base_clean`**, **`+0.2374` vs `apex_v3_mpc_clean` (thang `8/8`)**, **DANH BAI `ApexCrownZeroNN (-22.1768)` voi `+0.0064`**, thang `5/8` kich ban: `atlanta_2 -1.3437 (+0.1201)`, `denver_2 -6.1435 (+0.1047)`, `fairbanks_1 -77.3783 (+0.0681)`, `phoenix_4 -17.6071 (+0.0584)`, `singapore_4 -10.2047 (+0.0365)`!).
- **Vong 2a — Full 30 Kich ban x `2,016` steps (`r2_full30_2016s.csv`):**
  - `arm0_old_base`: `-12.7423` | `arm5`: `-12.2830` (`cmf -0.4502`, `eng 32.579`, `crb 27.486`) | `apex_base_clean`: `-12.2322` (`cmf -0.3938`, `eng 32.549`, `crb 27.431`)
  - **`nextgen_crown_v4`**: **`-12.0703`** (`MAE = 0.005987`, **`+0.6720` vs Old Base**, **`+0.2128` vs `Arm 5`**, **`+0.1620` vs `apex_base_clean`**) — cai thien dong thoi ca 3 thanh phan (**`cmf = -0.3379` (-24.9% vs Arm 5), `eng = 32.324`, `crb = 27.014`**); thang `Arm 5` **`27/30`** (`5/5` khi hau, **`6/6` toa nha**), thang `apex_base_clean` **`21/30`** (**`6/6` toa nha**: `B1 +0.5921`, `B2 +0.1537`, `B8 +0.1409`, `B5 +0.0453`, `B4 +0.0306`, `B7 +0.0092`).
- **Vong 2b — Official 30-Day (`8,640` steps x `6` Toa nha, `r2_day30_8640s.csv`):**
  - `arm0_old_base`: `-73.9547` (`Est. MAE 0.008560`) | `arm5`: `-72.0519` (`Est. MAE 0.008339`, Public LB `0.00984`) | `apex_base_clean`: `-71.9737` (`Est. MAE 0.008330`)
  - **`nextgen_crown_v4` *(Grand 30-Day Champion — Default trong `submit_nextgen_crown_v4_inference_only.ipynb`)***: **`-70.0733`** (**`+3.8814` vs Old Base**, **`+1.9786`/toa (`Sum6 = +11.8720`) vs `Arm 5`**, **`+1.9004`/toa (`Sum6 = +11.4025`) vs `apex_base_clean`**, ha **`Est. 30d MAE = 0.008110`** -> quy chieu vung **`0.0095x` LB**!):
    - `B8/fairbanks_8`: `-184.4136 -> -177.4440` (**`+6.9696`**, `cmf -5.315 -> -2.785`)
    - `B2/fairbanks_2`: `-91.1948 -> -87.0215` (**`+4.1733`**, `cmf -5.828 -> -2.490`)
    - `B5/singapore_4`: `-45.7276 -> -45.5625` (**`+0.1651`**, `cmf -1.017 -> -0.899`)
    - `B7/phoenix_3`: `-46.9622 -> -46.8931` (**`+0.0691`**, `cmf -0.688 -> -0.653`)
    - `B1/atlanta_2`: `-23.1989 -> -23.1484` (**`+0.0505`**, `cmf -0.526 -> -0.522`)
    - `B4/denver_2`: `-40.3449 -> -40.3700` (`-0.0251`, `cmf -0.981 -> -0.918`)
- **Tầng ML/RL, An toan Ngay Le & Toc do 1-Thread CPU:** Cap nhat `hierarchical_residual_ppo.py` (`CrownV4HierarchicalRLPolicy`, `base_policy='crown_v4'`, pure NumPy `97 KB < 100 KB`, Zero-Init Identity, Hard Comfort Shield, smoke-tested end-to-end 1-iter PPO + reload) + `run_hierarchical_ppo_kaggle.ipynb` (`gpu=True, internet=True, batch_scenarios=10`) + `submit_nextgen_crown_v4_inference_only.ipynb` (`gpu=False, internet=False, 0 torch`, `SmartBuildingsInferenceServer`). Bo sung ngat ngay le giua tuan (`comfort_mode_soon == False` tai `05:00-06:00`), loai bo `copy.deepcopy(history)` + vector hoa `_group_temperature` / `_ctrly_learn` / fast-path OFF -> ha latency 1-thread `OMP_NUM_THREADS=1` xuong **`6.70 ms/step` tren toa nang nhat 85 phong (`B2/fairbanks_2`, `-37.5%`)** va **`3.91 ms/step` tren 30 phong (`B8/fairbanks_8`)** (re-verified 8 Rep: `-22.1705`, van thang `ApexCrownZeroNN -22.1768` `+0.0063`).

---

### SMDP Options v4: Kaggle GPU Paired Control-Variate GePPO & Telescoping Option X-Ray (`f8abb39`, `2026-12-04`)
- **Nguoi chay / Moi truong:** `dphong` — Kaggle GPU (`run_hierarchical_ppo_kaggle.ipynb`, commit `f8abb39`, `base_policy='crown_v4'`, `params=539`, `n_iters=12`, `train_steps=1080`, `batch_scenarios=10`, `replay=2`, `lr=2.5e-3`, Split `building_fold(f1)` unseen `building_train_2` + `building_train_5`).
- **Thu muc log:** `experiment_logs/wave_smdp_options_v4/` (`rl_train_log.txt`, `rl_val_details.csv`, `rl_option_decisions_val.csv`, `rl_snapshot_decisions.csv`, `hierarchical_ppo_weights.json`).
- **Ket qua OOF 10 Kich ban Unseen (`building_train_2` + `building_train_5` x `2,016` steps):**
  - **Base `nextgen_crown_v4` (`0.00971` LB):** `val_mean_2016 = -9.7226`
  - **`Iter 04`:** `val_mean = -9.7401` (`gain = -0.0175`, **thang `9/10` kich ban**, `worst = -0.2103` tai `B2/fairbanks_2` do `O1_PRECOND_DAY1 = -0.1992` chua hoi tu)
  - **`Iter 08`:** `val_mean = -9.7243` (`gain = -0.0017`, thang `7/10`, `worst = -0.0309`)
  - **`Iter 12` *(Cuoi cung)*:** `val_mean = -9.7233` (`gain = -0.0007`, **thang `7/10` kich ban**: `B2/denver_8 +0.0295`, `B5/phoenix_1 +0.0048`, `B5/denver_3 +0.0026`, `B5/atlanta_6 +0.0019`, `B2/phoenix_6 +0.0016`, `B5/singapore_4 +0.0012`, `B2/singapore_1 +0.0001`; `worst = -0.0353` tai `B2/fairbanks_2`).
  - **Trang thai Checkpoint:** Do `val_mean (-9.7233) < base_val (-9.7226)`, co che an toan `is_best` da **giu nguyen Zero-Init Identity (`"zero_init_identity": true`)** trong `hierarchical_ppo_weights.json` -> **KHONG thay doi notebook submit hien tai (`0.00971` LB)**.
- **Phat hien dot pha tu bang phan ra Telescoping SMDP Option Diagnostics (`Iter 12`, tong tren 10 kich ban unseen):**
  - `O1_PRECOND_DAY1` (`10` options): `sum_dr = +0.0003` (`sum_dcmf = +0.0031`, hoi tu sach tu `-0.1992` o Iter 4 ve duong!)
  - **`O1_PRECOND_LRN` (`40` options, Ngay 2–5): `sum_dr = +0.1630`** (`pre = -0.061h`; Snapshot X-Ray tren `B2/fairbanks_2` dat **`+0.0336`**, `B2/denver_8` dat **`+0.0056`**!)
  - `O3_EOD_COAST` (`48` options): `sum_dr = +0.0017`
  - **`O2_OCC_MORN` (`48` options): `sum_dr = -0.1568`** (`tank = -1.93K`, `rel = 0.073`) & **`O2_OCC_PEAK`: `sum_dr = -0.0148`** (`tank = -1.86K`, `rel = 0.059`) -> Tong `O2` lam mat **`-0.1716`**, triet tieu dung toan bo **`+0.1650`** thanh qua cua `O1 + O3` (`+0.1650 - 0.1716 = -0.0066` -> `-0.0007`/kich ban)!
- **Nguyen nhan goc re & Huong sua chinh xac cho `SMDP Options v4.1` (Chi tiet xem [`PHAN_TICH_KET_QUA_SMDP_V4.md`](PHAN_TICH_KET_QUA_SMDP_V4.md)):**
  1. **No nhiet lien pha (`Inter-Option Thermal Debt` do `gamma_opt = 0.20` tai `hierarchical_residual_ppo.py#L1910`):** Doi chieu `rl_option_decisions_val.csv` voi `rl_snapshot_decisions.csv` chung minh ban than `O2_OCC_MORN` khi chay co lap tu trang thai goc $\pi_0$ chi lech `-0.00125` tren `B2/fairbanks_2` (`-0.00002` tren `denver_8`). `96.8%` khoan am `-0.1568` cua `O2_OCC_MORN` la hoa don nang luong dot bu cho san be tong nguoi do `O1_PRECOND_LRN` cat ngan suoi som `-0.22h..-0.26h` truoc `07:30 AM` (bo tui `100%` tien gas tiet kiem truoc `07:30`, nhung chi bi tinh `20%` hoa don tra no nhiet sau `07:30` o khung dien dat hon `18¢ vs 16¢`!). Nguoc lai, vao Ngay 5 vang nguoi dot xuat tren `denver_8` (`t=1391..1656`, khong co `O2`), `O1` an sach **`+0.05396`**!
  2. **Buoc nhay `relax_prior = -3.0` (`sigmoid(-3) = 0.0474 > 0` tai `mu_res = 0`, dong `1887`):** Tao do lech khoi Base ngay khi tat `zero_init_identity` va ha `tank_bias_K` buoi sang mua dong.
  3. **De xuat v4.1:** Dat `gamma_opt = 1.0` giua cac pha trong cung ngay (`day_idx`) de khep kin hach toan nhiet ca ngay + chuan hoa goc khong $\tilde{\sigma}(u) = \max(0, (\sigma(p+u)-\sigma(p))/(1-\sigma(p)))$ + khoa `tank_bias_K >= 0` trong `O2_OCC_MORN` khi `OAT < 10°C`.

---

### Mau dien cho Wave moi (Copy block nay khi push dot moi)

```markdown
### Wave X: <Ten thi nghiem> (<Ngay YYYY-MM-DD>)
- **Nguoi chay / Commit:** `<git commit hash>`
- **Cau hinh chinh:** `BASE_MODE=...`, `alpha_nn=...` hoac `TARGET_WATER_ONLY=...`, `COMFORT_SHIELD=...`
- **File dinh kem:** `experiment_logs/wave_X_.../` (`*.csv`, `*.json`, `*.png`)
- **Ket qua chi tiet (3-Fold OOF, 864 steps):**
  - Fold 0 (`[...]`) : Base `...` -> Model `...` (Diff `...`)
  - Fold 1 (`[...]`) : Base `...` -> Model `...` (Diff `...`)
  - Fold 2 (`[...]`) : Base `...` -> Model `...` (Diff `...`)
  - **OOF Mean:** Base `-5.0692` -> Model `...` (**Diff `...`**)
  - Chi so phu: `nn_mae` (Stage 1) hoac `shield_rate` & `Mean 4D Gate` (Stage 2), `Kaggle LB = ...` (neu co)
- **Phan tich nguyen nhan:** <Tai sao tang / tai sao giam o fold nao?>
- **De xuat huong cho Wave tiep theo:** <Giu nguyen / giam alpha_nn / bat TARGET_WATER_ONLY / ghep Stage 1 + Stage 2>
```
