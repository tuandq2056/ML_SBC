# Phân Tích Chuyên Sâu Từng Thế Hệ Model & Controller (`GA 8 Gen` → `Stage 1/2` → `Arm 5–10` → `Crown v4–v6` → `SMDP` → `CleanV3 / TwoNode`)

> Tài liệu này đi lần lượt từng thế hệ **Model / Controller** theo trình tự thời gian, ghi rõ: **(1) Cách làm**, **(2) Kết quả đo được**, **(3) Insight nhận được**, và **(4) Vì sao bỏ / quyết định chuyển sang thế hệ kế tiếp**.

---

## Model #1: Giai đoạn Khởi đầu (`19/11 – 24/11` — `GA 8 Gen` → `TorchWarmStartNES` → `PerZoneResidual` → `EmptyDayConsistentPolicy`)

### 1. Nhánh đầu tiên: `EvolvedBasePolicy` (GA 8 gen vật lý) & `TorchWarmStartNES`
* **Cách làm:**
  - Thay vì tiến hóa trực tiếp `676` trọng số MLP ($\mathcal{O}(D^3)$), tiến hóa **`8` gen chiến lược vĩ mô** trên nền `PIDWaterResetPolicy` (`pre_heat_min`, `pre_cool_min`, `coast_min`, `reset_full_k`, `reheat_full_k`, `effort_quantile`, `max_static_pressure`, `econ_bias_k`).
  - Sau đó thử nâng cấp lên **`TorchWarmStartNES`** trên `3` kịch bản trực giao (`fairbanks_1`, `phoenix_6`, `denver_2`) để tối ưu bộ 8 gen này.
* **Kết quả đo được:**
  - GA trên `B1/fairbanks_1`: Baseline `-15.22226` $\to$ Gen 03 **`-11.54116`** (**`+24.18%`**, bật sưởi sớm `33.9m`, tắt sớm `13.8m`, hạ trần áp suất `2000 -> 1576.7 Pa`).
  - Zero-shot sang `B2/fairbanks_2`: `-60.50100` $\to$ **`-44.85109`** (**`+25.87%`**). Nhưng chạy Kaggle (`pop=4, gen=3`) bị cạn đa dạng và chững ở `-12.07751`.
  - Chạy `TorchWarmStartNES` (`3` thế hệ, `144` bước): cả `3` thế hệ đứng im ở **`-0.10716`**, mất **`22m 59s`**, **GPU `0%`**.
* **Insight & Vì sao bỏ:**
  1. Trong `144` bước đầu (`00:00–12:00`), `fairbanks_1 = 0`, `denver_2 = 0`, chỉ có `phoenix_6 = -0.32147` nên không tạo được gradient phân hóa giữa các cá thể.
  2. Simulator chạy `100%` trên CPU khiến GPU Kaggle ngồi chơi (`0%`), đốt oan quota `30h` GPU chỉ để tìm `8` con số.
  3. Không thể chạy GA/NES online lúc thi (`30 × 8,640` bước sẽ timeout).

### 2. Nhánh GPU đầu tiên: `PerZoneResidualActor` → `TD3-Residual`
* **Cách làm:**
  - Cố định Base (`DualMaxFoundationPolicy` trên `PIDWaterResetPolicy`), huấn luyện mạng neural chia sẻ trọng số theo từng phòng (`[err_norm, oat_norm, hour_norm, flow_val]`) cộng $\Delta a$ vào `damper` và `valve`.
  - Nâng cấp lên ResNet 3 tầng (`256->256->128`) + TwinCritic (`BATCH_SIZE=1024`, `1,500` steps) để chữa lỗi GPU `0%`, rồi chuyển từ target hardcode (`[-0.03, -0.02]`) sang **TD3-Residual** chuẩn Bellman (`GAMMA=0.99`, `max_delta=0.03`, L2 anchor).
* **Kết quả đo được (`288` steps trên `10` held-out scenarios):**
  - `HybridGPUPolicy v1` (target hardcode, `max_delta=0.08`): `-0.4676` vs Base `-0.4635` (**`-0.0041`**).
  - `TD3-Residual` (Bellman Critic, `max_delta=0.03`): `-0.4643` vs Base `-0.4635` (**`-0.0009`** — thu hẹp **`78%`** khoảng cách thua).
* **Insight & Vì sao bỏ:**
  1. **Chọc sai tầng hành động:** Cộng $\Delta a$ thẳng vào `damper/valve` từng phòng phá vỡ cân bằng năng lượng đã được tối ưu ở tầng AHU/vật lý.
  2. **Lỗi Credit Assignment:** Gán `1` scalar reward chung của cả tòa nhà cho từng zone riêng lẻ làm tín hiệu học bị nhiễu.
  3. **Nền Base cũ yếu:** Phát hiện **`EmptyDayConsistentPolicy` (`0.01006` LB)** mạnh hơn hẳn `PIDWaterReset` (với `Bounded RLS 6D`, `Joint AHU Search`, `Deep Setback 274K`, `EmptyDay 2h`, `72h Water Hold`).
* **Quyết định bước tiếp:** Bỏ GA 8 gen và bỏ chỉnh `damper/valve` trên `PIDWaterReset`; đóng gói `EmptyDayConsistentPolicy` thành Tầng 1 ([`physics_foundation.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/train_stage1_thermal.ipynb#L23-L250)), chuyển RL lên tầng chiến lược cấp tòa nhà.

---

## Model #2: `Warp+ResiP` (`TD3+BC symlog` sập `-19.9`) → `Stage 1 ThermalResidualResNet (0.00997 LB)` → `Stage 2 IQL-AWR` (`24/11 – 28/11`)

### 1. Thử nghiệm thất bại mở đường: `Warp+ResiP` + `TD3+BC` + `symlog` (`1146–1154`)
* **Cách làm:**
  - Dùng **DeepSets** (mã hóa từng zone + `mean/max` pool) và **`RationalQuadraticWarp1D`** (`8` bins, `bound = 1.05`, khởi tạo Identity) biến dạng 4 tham số chiến lược `(SAT, Press, Recirc, Water)` + `ResiP Gate`, huấn luyện bằng `TD3+BC` + hàm nén reward `symlog` + `5-Fold GroupKFold`.
* **Kết quả đo được:**
  - Trên `288s` (`12` kịch bản): tưởng thắng `+0.0085` (`-0.2755 -> -0.2670`), nhưng thực chất `99.1%` bước bị tắt AHU.
  - Khi chạy đủ **`864s` (`30` kịch bản)**: Base **`-5.0692`** $\to$ sập xuống **`-19.8996`** (**`-14.8304`**, riêng **Fold 3 `building_train_4` rớt `-81.3099`**, Q-value ảo vọt lên `+0.60`).
* **Insight & Vì sao bỏ:**
  1. **`symlog` che mất vách đá Comfort:** Phạt comfort nặng gấp `50–100×` tiền điện nhưng `log1p` nén lại khiến Actor ham tiết kiệm điện và phá comfort.
  2. **OOD Extrapolation:** `TD3` tất định tối ưu `Q1` đơn lẻ không có Uncertainty Penalty tự query vào vùng ảo.
  3. **`5-Fold` trên `6` tòa** gây lệch/thiếu đại diện vật liệu (sau đó đổi sang **Balanced 3-Fold `(1,7)|(2,5)|(4,8)`**).

### 2. Đột phá Stage 1 Supervised: `ThermalResidualResNet` (`11D → 17D → 18D`)
* **Cách làm (`thermal_residual_net.py`, `58824ae`, `4e922d6`):**
  - Không đụng action, chỉ học phần dư sai số nhiệt `rls_err_K` từ đặc trưng **strictly causal** (cấm đưa `power` vào input để chống future leak).
  - Mạng per-zone ResNet-MLP (`hidden=192`, `LayerNorm + GELU`), `Zero-Init` head + `0.80 * tanh`, loss `SmoothL1(beta=0.10) + 1e-3 * pred^2`.
  - Cộng vào `_free_drift` và **trừ `nn_corr` khỏi target của `bounded_rls` trong `_learn`** để chống double-counting.
* **Kết quả đo được:**
  - **Wave 1 (`11D`, `alpha=0.5`, `864s`):** `-5.0692` $\to$ **`-4.9062` (`+0.1630`)**, thắng **`6/6` tòa** (`B8 +0.4588`, `B2 +0.2762`), đạt **`0.00997` Public LB** (Rank `#308`).
  - **Wave 6a (`17D`, `LOOCV-6`):** Đưa Stage 1 lên `-4.8876`.
  - **Data v3 (`18D`, bỏ `zone_ua_norm` tĩnh, thêm `12` tòa synth):** Val MAE giảm **`32.22%`** (`Peak 44.70%`), OOF `7d` đạt **`-12.5505` (`+0.1918` vs Base, `6/6` tòa)**, Blind Holdout `minneapolis` thắng **`4/4` (`+0.0961`)**.

### 3. Stage 2 Offline RL: `Stochastic IQL-AWR` + `3-Paper Upgrade` + `CRN Δr` (`Wave 2 → Wave 7b`)
* **Cách làm (`warp_resip.py`, `notebooks_meoluoi3/`):**
  - Bỏ `symlog`, dùng **Stochastic IQL-AWR** (`tau=0.70`, `EPI_PENALTY=0.50`, `CAPS`) + **3-Paper Upgrade** (Soft-Margin Shield `0.05` + Dodeja gỡ trần Water + bỏ `LayerNorm` trên Actor theo DAWN) + **Counterfactual `Δr = r_n - r_anc`** + Co-adapted Stage 1 Replay.
* **Kết quả đo được:**
  - **Wave 2 (`WATER_ONLY=False`):** `-5.0699` (`-0.0007` vs Base) → chỉnh 4D thô vào 3 trục AHU không thắng nổi `_choose_ahu`.
  - **Wave 2b (`Run 4a`, `WATER_ONLY=True`):** `-5.0615` (`+0.0077`, **`0.00998` LB**), giảm lỗ đuôi **`8.7×`** so với no-shield (`-0.0097` vs `-0.0843`); `Spline` thắng `Linear` (`-5.0735`).
  - **Wave 3 (`Run 6b`, Stage 1 + Stage 2, `MRO diff=0`):** **`-4.8954`** (`+0.1738` vs Base, `+0.0108` vs Stage 1, **`0.00997` LB**).
  - **Wave 4 (`Run 7a`):** `Δr` khử `99.58%` nhiễu thời tiết (`SNR 15.38×`), an toàn gấp **`5.8×`** Pure BC (`worst = -0.0042` vs `-0.0241`, BC thua `18/30`).
  - **Wave 7b (`Run 9b`, `17D` S1 + `WaterOnly tau=0.60`):** Đạt đỉnh OOF **`-4.8778`** (`+0.1914` vs Base, **`17W/13T/0L`**, thắng `6/6` tòa trên `8,640s`).
* **Insight & Vì sao chuyển hướng khỏi Stage 2 hậu kỳ:**
  - Stage 2 `WaterOnly` đạt độ an toàn tuyệt đối (`0` thua), nhưng mức cộng thêm trên Stage 1 (`+0.0096 .. +0.0108` trên `864s` ≈ `1.25e-5/step`) quá nhỏ để đổi chữ số thứ 5 trên LB (`0.00997`).
  - Lý do bị kẹt trần: RL chỉ sửa hậu kỳ *sau* `_choose_ahu` với `N_STEP = 6`, không chạm được vào 5 vách đá cứng của `EmptyDayConsistentPolicy` (`72h hold 345K`, `1h precond`, `2h empty_confirm`) → chuyển sang **Model #3 (`Smooth Physics` + `OnlineAdaptive`)** và **Model #4 (`NextGen Arm 5`)**.

---

## Model #3: `Smooth Physics` + `Run 10a/10b (31D Parameter-AWR)` + `OnlineAdaptiveThermalPolicy` (`28–29/11`)

### 1. `SmoothEmptyDayConsistentPolicy` & `Run 10a` (`Smooth Climate Gating`, `709bd92`, `a344d45`)
* **Cách làm (`smooth_physics_foundation.py`):**
  - Thay `5` vách đá rời rạc của `EmptyDayConsistentPolicy` bằng đường cong liên tục:
    1. Warm-idling water target mềm mại theo `oat_c` & `EMA(heat_impulse)` (thay thế `72h hard hold`).
    2. Adaptive Preconditioning ramp theo `OAT`: `clip(1.2 - oat_c / 15.0, 0.75, 2.5)` giờ.
    3. S-Curve Recovery (`3.5` bước) tránh giật quạt đột ngột.
    4. Continuous Bayesian arrival curve `06:00–08:00`.
    5. One-Way Physics Safety Interlock (`T < T_low - 0.15 K -> 345 K`).
  - `SmoothClimateGatedPolicy` (`Run 10a`): dùng `sigmoid((10°C - OAT)/2.5°C)` pha trộn mượt giữa `WaterOnly` (trời ấm) và `Full 4D` (trời lạnh).
* **Kết quả đo được:** Rollout 7 ngày (`2,016s`, `30` kịch bản) của `v3_18f` Stage 1 trên nền mới đạt **`+0.1743`** vs Old Base (`6/6` tòa thắng).

### 2. `Run 10b`: `Smooth Base` + `Causal 31D Parameter-Space AWR` (`70373f1`, `2af222b`)
* **Cách làm:**
  - Hiện thực hóa ý tưởng **Hyper-RL**: thay vì chỉnh 4 action *sau* `_choose_ahu`, cho mạng `31D` `ParameterActorNet` (`Zero-Init Identity`) điều chỉnh **tham số nội tại** của `Smooth Base` (`precondition_hours`, `empty_confirm_hours`, `comfort_margin`, `water_target` headroom) học từ `Data v3`.
* **Kết quả đo được (`30` kịch bản, Material-Balanced 3-Fold):**
  - `864s`: **`-4.9389`** (**`+0.1303`** vs Old Base `-5.0692`).
  - `2,016s`: **`-12.6006`** (**`+0.1417`** vs Old Base `-12.7423`), **thắng `Smooth Base` `27/30` kịch bản**, thắng `5/6` tòa (`Fairbanks +0.6512`, `B8 +0.4480`, `B2 +0.4339`).
  - Lộ điểm yếu: làm **`Singapore` giảm `-0.1125`** do rút ngắn thời gian pre-cool quá sớm.

### 3. `OnlineAdaptiveThermalPolicy` (`online_adaptive_policy.py`, `7f8a38f`)
* **Cách làm:**
  - Thiết kế cơ chế **Test-Time Self-Supervised Online Adaptation** chạy thuần CPU (`< 2 ms/step`):
    - Lấy ngay sai số nhiệt thực tế $y_{\text{total}} = (T_{\text{obs}} - \hat{T}_{\text{pred,Base}}) \cdot \text{denom}$ so với một bộ **Pure-Base RLS độc lập** làm nhãn tự sinh.
    - Lưu vào replay buffer trượt 24h (`deque(maxlen=288)`), cứ `12` bước (1 giờ) cập nhật `OnlineThermalAdapter` (`18 -> 32 -> 1` + `linear_skip`, `Zero-Init`, `SGD lr=1e-5`, Huber `delta=0.2`).
    - Forward bằng NumPy view zero-copy, kèm **5 lớp an toàn** (nổi bật: **Epistemic Shrinkage** `MSE_nn > 1.2 * MSE_base -> alpha_eff = 0`).
* **Kết quả đo được:** Pass **`18/18` pytest**; tốc độ CPU thực tế: Base `1.06 ms`, Smooth Base `1.31 ms`, `OnlineAdaptive + SmoothWater` **`1.56 ms`**, `OnlineAdaptive + FrozenResNet Ensemble` **`2.69 ms`** (`~23s` cho `8,640` bước).

### 4. Insight & Vì sao chuyển sang `NextGen Arm 5` (Model #4)
* `Smooth Base + 31D Param-AWR` cải thiện rõ trên nền `EmptyDayConsistentPolicy` cũ (`-12.6006` vs `-12.7423`), nhưng ngay sau đó `arm5` (`NextGenSymmetricPhysicsPolicy`) ra đời với mức **`-12.2830`** (`0.00984` LB) — bỏ xa nền cũ tới `~0.46` điểm (7 ngày) nhờ `2R2C ARX`, `Zero-Burner 310K Free-Coast` và `Symmetric Pre-Cool`.
* Vì vậy, toàn đội chuyển nền sang `arm5`, còn toàn bộ triết lý **`Zero-Init + 5-Layer Safety + Epistemic Shrinkage + Pure-Base RLS`** của `OnlineAdaptiveThermalPolicy` được kế thừa thẳng sang `Boost 3`, `Apex`, `Crown` và `SMDP v5`.

---

## Model #4: `NextGen Arm 5 (0.00984)` → `Arm 7–10 (5-Step MPC)` → `Crown v4 (0.00971)` → `Crown v6 (0.00958 LB)` (`29/11 – 06/12`)

### 1. `NextGen Arm 5` (`nextgen_physics_base.py`, `2c8ad2f`) & `RL v3` (`a807bc4`)
* **Cách làm:** Xây nền vật lý giải tích sạch (`0` exploit, `energy_balance=True`): `2R2C ARX` observer + lưới `91` điểm + **`Zero-Burner 310K Free-Coasting` (`arm4`)** + **`Symmetric Smoothstep Pre-Cool` (`arm5`)**. Sau đó ghép `Param-IQL v3` (`35D`) và `AHU-IQL v3` (`Data v3`).
* **Kết quả đo được:**
  - **`arm5`:** 7 ngày đạt **`-12.2830`** (`+0.4593` vs `arm0`, `27/30` thắng `arm3`); 30 ngày đạt **`-72.0519`** (`6/6` thắng); **Public LB `0.00984`** (giảm `0.00013` từ `0.00997`).
  - `arm5_param_iql_v3`: `+0.0157` (`7.8e-6`/step → vẫn đứng yên `0.00984` LB). `arm5_ahu_iql_v3` nổ `-1.6875` ở Fairbanks. `arm6_full_if_else` thua `24/30` (`-0.0138`).
* **Insight:** Trên `arm5`, **Energy + Carbon chiếm `96.5%–97.8%` tổng loss** (Comfort chỉ còn `2.2%–3.5%`). RL chỉ chỉnh `comfort_margin` không thể đẩy nổi LB.

### 2. `Arm 7 → Arm 10`: 5-Step Shielded MPC (`101b325`, `8582156`, `3744993`, `55d9c91`)
* **Cách làm:** Thử `5` patch `if-else` (`arm7a..d`), **5-Step Vectorized Physics MPC (`arm8a`)**, vá bằng **Hard 1-Step Comfort Shield + Exact Coil Cap (`arm8_mpc_shield`)**, và hợp nhất thành **`arm10_clean_base`** (`standby_minimum=200 K` khi trống + vá lỗi bật AHU cuối tuần).
* **Kết quả đo được (`10` kịch bản × `2,016s` vs `arm5 = -15.4648`):**
  - `arm7a/c/d` & `arm9c_penguin`: đều lỗ (`-0.0017` đến `-0.0912`). `arm7b` chỉ thắng ở lạnh (`fairbanks +0.0211`), thua ấm (`atlanta -0.0473`).
  - `arm8a_mpc_ahu`: cắt mạnh Energy (`-0.0739`) + Carbon (`-0.0343`), thắng `4/5` khí hậu nhưng thua Fairbanks (`-0.0641`). `arm8_mpc_shield` thắng `7/10` (`fairbanks_1 +0.0222`).
  - **`arm10_clean_base` (`014af8a`):** **`-15.1842`** (**`+0.2806` (+1.81%)** vs `arm5`, riêng `fairbanks_1 +2.750`).

### 3. `NextGen Apex v2` (`01141b0`) → `NextGen Crown v4` (`0bc926f`, `0.00971 LB`)
* **Cách làm:**
  - `Apex v2` sửa 2 lỗi của `boost2/arm7`: **Asymmetric Cold-Safe Margin** (chỉ co đáy khi `OAT >= 14°C`, không xén đáy lạnh Fairbanks) và **Poisson Occupancy-Gated Vacancy** (`0.50h` cho tòa `< 50` người).
  - **`Crown v4`** tổng hợp cả 5 tầng: `2R2C ARX` + `8-Feat Online Residual` + `exact_dynamic_gas_cost_ratio` + `pump_w` + `5-Step Shielded MPC` + `standby 262 K` + **`CtrlY` Group-Level Heating-Rate RLS** (`180 kW` Day 1–2 fallback) + `5% Econ` + `0.80` prior.
* **Kết quả đo được:**
  - `Apex v2`: `-12.2322` (`+0.0508` vs `arm5`, cứu `B7/phoenix_3 +0.4565` trên 30d).
  - **`Crown v4`:** 7 ngày đạt **`-12.0703`** (`+0.2128` vs `arm5`, `27/30` thắng, giảm `24.9%` comfort regret); 30 ngày đạt **`-70.0733`** (`+11.8720` tổng, `6.70 ms/step` tòa 85 phòng); **Public LB `0.00971`**.

### 4. `Crown v5 (H1b)` (`202829f`) → `Crown v6 (Thermal OccSense)` (`c274ce9`, `0.00958 LB`)
* **Cách làm:**
  - `Crown v5`: thêm **`H1b`** căn riêng bước cuối **`05:55 AM`** (`OAT < 8°C`) bù `observation_delay = 1` trước mốc `06:00:00`.
  - **`Crown v6`**: thêm **`Causal Thermal Occupancy Sensing`** (bộ quan sát 2 nút tách lập nhận diện phòng trống buổi chiều từ chữ ký nhiệt `70 W/người`, nới dải `[-3 K, +10 K]`).
* **Kết quả đo được (Fold 1, `10` unseen scenarios × `2,016s` vs `Crown v4 = -9.72266`):**
  - `v4 + MP2`: `-9.72721` (`-0.00455`, `3/7`) → **Loại**.
  - `Crown v5`: `-9.71230` (**`+0.01036`**, `W/L = 4/0`).
  - `v4 + OccSense`: `-9.70769` (**`+0.01497`**, `W/L = 8/0`).
  - **`Crown v6` (`v4 + H1b + OccSense`):** **`-9.69763`** (**`+0.02503`**, **`W/L = 9/0`**, `worst = 0.00000`) → **Public LB `0.00958` (Kỷ lục cao nhất của nhóm)**.
* **Insight & Bước tiếp:** `H1b + OccSense` cộng hưởng tuyến tính đánh thẳng vào năng lượng dư thừa buổi chiều và trễ pha `05:55`. Bước tiếp theo (Model #5) là thử dạy **SMDP RL** trên nền `Crown v6` để khai thác thêm phần còn lại.


---

## Model #5: `SMDP Options v4/v5` → `ARX Barrier` → `CRN + Gauss-Hermite` → `Zero-Comfort-Debt Gate` → `Per-AHU DeepFreeze` (`04/12 – 10/12`)

### 1. `SMDP Options v4` (`f8abb39`) & Nợ nhiệt liên pha (`b6a6855`)
* **Cách làm:** Đặt `SMDPOptionTorchPolicy` (`539` tham số, 3 đầu độc lập `o1`, `o2`, `o3` trên 4 cửa sổ rời nhau trong ngày; ban đêm/cuối tuần khóa `P0_PASSIVE`) lên trên `Crown v4` (`0.00971`). Huấn luyện bằng Paired Control-Variate GePPO trên Fold 1 (`4` tòa train `1,080` bước, `2` tòa OOF ẩn `B2/B5` `2,016` bước).
* **Kết quả đo được (Fold 1 OOF):**
  - `Iter 12`: **`-9.7233`** (`-0.0007` vs `Crown v4 = -9.7226`, `W/L = 7/3`, `worst = -0.0353` ở `B2/fairbanks_2`) → Cổng an toàn giữ nguyên `Zero-Init`.
* **Insight:** Phân rã ma trận bảo toàn lộ **Nợ nhiệt liên pha (Inter-Phase Thermal Debt)**: `O1_PRECOND_LRN` cắt sưởi sớm trông như thắng **`+0.1630`**, nhưng thực chất đẩy toàn bộ hóa đơn bù nhiệt sang pha kế tiếp `O2_OCC` (**`-0.1716`**).

### 2. `SMDP Options v5` (`20405ba`) → `ARX Dynamic Barrier` (`706f750` / `7d1446a`) → `CRN + 7-pt Gauss-Hermite` (`efb3d53`)
* **Cách làm:** Nâng lên `1,369` tham số, bổ sung `3-Regime O1_LRN Gate`, `O3 relax-only`, `ARX Dynamic Control Barrier` (`706f750`), cô lập baseline `O2/O3` theo mean-centered (`43cb1bd`), và **3 trụ cột `efb3d53`**: `Per-Step CRN` triệt tiêu sai số đối lưu, `Stage-1 7-pt Gauss-Hermite`, và `Stage-2 GePPO` có KL anchor.
* **Kết quả đo được:**
  - `12h39 (62342d3)`: Fold 1 đạt **`-9.6963`** (`+0.0014` vs `Crown v6 = -9.6976`, `6W/4L`, `worst = -0.0051`).
  - **`ARX Dynamic Barrier (706f750)`:** Lập đỉnh Fold 1 **`-9.6949`** (**`+0.0025`** vs `Crown v6 = -9.6974`, **`8W/2L`**, `worst = -0.0008`).
  - `CRN` (`efb3d53`): Triệt tiêu nhiễu đối lưu từ `0.0029` (và `0.0089` trên `phoenix_6`) xuống **`0.000e+00`**.
  - **Thực tế trên Kaggle LB (`30` ngày):** Tất cả các bản `SMDP v5` (kể cả `smdp_trained`) đều rớt từ **`0.00958` → `0.00959–0.00960`**.
* **Insight:** `706f750` thực chất có `O2_PEAK` đứng `0.000` ở `48/48` sự kiện và `d_cmf = -0.01059` (bán comfort lấy điểm OOF). Ngoài ra `1,369` tham số học trên `4` tòa trong `3.5` ngày (`1,080–1,368` bước lúc RLS chưa hội tụ) bị **lệch phân phối thời gian** khi chạy `30` ngày, và macro SMDP chọn `1` scalar chung toàn tòa không xử lý được tòa có AHU lõi `24°C` và AHU rìa `-0.68°C .. 19.6°C` cùng tồn tại.

### 3. `Zero-Comfort-Debt Gate` (`3a47bc7`, `010ac57`), `ModeStep` (`98cf847`) & `Per-AHU DeepFreeze` (`3ed1574` → `285f552`)
* **Cách làm:**
  - Gài **Test-Time Online Safe Self-Calibration** (`opt_trust`, `ahu_trust` tự khóa về `0` khi có lỗi comfort) + **Zero-Comfort-Debt Gate** (`worst_d >= -0.005`, `wins >= losses + 2`, `total_dcmf >= -0.003`).
  - Thử `Crown v6 ModeStep` (`0` RL, đóng băng `model_error` lúc đổi ca `06/19h`) và **`Per-AHU DeepFreeze`** (bù sưởi sáng sớm riêng cho AHU cực lạnh `OAT < -10°C`).
* **Kết quả đo được:**
  - `Stage1_CF` (`010ac57`): `+0.0007` (`7W/2L`) ở 7d, `+0.00359` ở 30d (`a71f024`), `+0.0086` trên 3-Fold (`98cf847`); ở `results (3)` đạt `+0.0001` (`worst = -0.0087`) → Gate chặn không cho ghi đè, giữ `Zero-Init` (`0.00958`).
  - `Crown v6 ModeStep` (`98cf847`): `+0.00977` trên `30` scens (`18W/12L`) nhưng **rớt LB `0.00960`** (`92.8%` điểm cộng chỉ đến từ 1 outlier `building_train_1`, còn `4/6` tòa âm năng lượng và `B7` lỗ `-0.02096`).
  - **`Per-AHU DeepFreeze` (`285f552`, `results (4)`):** Fold 1 đạt `+0.0241` (`fairbanks_2 +0.24052`), nhưng test chéo cả `6` tòa `fairbanks` (`CRN`) lộ **`B2/fairbanks_2 +0.22532` vs `B1/fairbanks_1 -0.13145`** (đốt thêm `-0.19964` tiền gas chỉ để cứu `+0.06819` comfort; `4` tòa khác `0.00000`).
* **Insight:** Kiểm định 7 ngày rất dễ bị `1` outlier (`B1` hoặc `B2`) đánh lừa. Dư địa nới band bên trong `Crown v6` chỉ còn `~0.16°C` (`phoenix_6`), trong khi phạt comfort rất đắt. Muốn vượt `0.00958` phải quay về đánh thẳng vào **`97% Energy + Carbon`** (sửa lỗi trễ pha cảm biến và vật lý gió hồi) chứ không phải ép biên comfort bằng Macro SMDP.


---

## Model #6: `wm_lab (ZoneWorldModel + DPC)` → `AWR_Hist24` (`Near-Optimal V3`) → `SOTA Proc 7d` Gate 4 OOD (`11/12 – 12/12`)

### 1. `wm_lab v1/v2`: `ZoneWorldModel` + `DPC_FineTuned` (`0d3c22c`)
* **Cách làm:** Chuyển từ Model-Free SMDP sang **Model-Based World Model** ([`dpc_policy.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/dpc_policy.py)): học `ZoneWorldModel` dự báo nhiệt độ vùng ($T_{t+1}$) và năng lượng (`Energy`), warm-start bằng Imitation (`Phase A`), sau đó tối ưu trực tiếp chính sách qua gradient của World Model (**Differentiable Predictive Control — DPC**).
* **Kết quả đo được:**
  - `ZoneWorldModel` đạt `1-step MAE = 0.1137°C`, `12-step MAE = 0.1958°C`, `Eng R² = 0.960`, `Imitation Acc = 98.4%`.
  - Nhưng khi chạy thực chiến `DPC_FineTuned` trên `600` bước ở `fairbanks_2`, điểm sập xuống **`-399.641`** (so với `Crown` là **`-12.204`**).
* **Insight:**
  - Sai số `0.114°C` của NN tuy nhỏ trên giấy nhưng vẫn **kém mịn hơn `10–20×`** so với bộ thích nghi online (`0.004–0.011°C`).
  - Dùng `mean-pool` trên các phòng làm che khuất phòng góc đang đóng băng; thêm vào đó `wm_lab v2` thiếu `water_press_cmd` + `ep_last_state` (`max_next_temp_err = 6.4805°C`) và dùng khóa `VAV_*` thay vì `room_*` (`max_zone_cmf_sum_err = 1.2470`).

### 2. `Near-Optimal V3` & `AWR_Hist24` (`396d66c`, `4c5d38c`)
* **Cách làm:** Sửa sạch lỗi schema `room_*`, bổ sung đủ `27D/9D` Markov features + `ep_last_state`, đổi sang **cửa sổ lịch sử `H=24`**, `max+mean pooling`, và đối chiếu `AWR_Hist24` với `DPC` trên tập dữ liệu `Near-Optimal V3` (`Pilot-6`, `1,395,360` mẫu).
* **Kết quả đo được:**
  - Sửa schema & Markov features: `max_zone_cmf_sum_err` giảm từ `1.2470` → **`1.19e-07`**, `max_next_temp_err` giảm từ `6.4805°C` → **`0.0°C`**.
  - Cửa sổ `H=24` cải thiện dự báo giá trị: `RTG_MAE` giảm `0.1307` → **`0.1108`**, `Pearson` tăng `0.7980` → **`0.8763`**.
  - Trên `denver_3`, `AWR` nhảy từ **`-40.260` lên `-15.763`** (tốt hơn `DPC` gấp **`> 2.2×`**).
* **Insight:** Tách riêng Supervised học động lực học/lợi thế và dùng lịch sử `H=24` kết hợp `max+mean pooling` giúp mô hình nhận diện được quán tính nhiệt và phòng góc cực đoan, tránh bẫy TD(0) thô ban đêm (`90×` trọng số `OFF`).

### 3. Đưa Mô hình qua Cổng Kiểm định OOD Thực thụ — `SOTA Proc 7d` (`10dea55`, `733f05e`)
* **Cách làm:** Trước khi cho RL/DPC chạy tiếp, dựng **Gate 4 (Pure OOD Evaluation)** trên tập dev chưa từng thấy (`0%` rò rỉ tòa nhà, thời tiết và behavior) để kiểm tra xem World Model + Critic có thực sự tổng quát hóa được vật lý hay chỉ overfit tập train.
* **Kết quả đo được ([`sota_proc_7d_4gate_audit.json`](file:///home/tuanlala/Downloads/results%20%285%29/sota_proc_7d_4gate_audit.json) — `all_passed: true`):**
  - `ood_dev_dt_mae_c = 0.0445°C` (giảm hơn `2.5×` so với `0.1137°C` của `wm_lab v2`).
  - `ood_dev_eng_mae = 0.00598`.
  - **`bellman_q_rank_acc_anchor_gt_noisy = 1.0`** (Critic phân biệt chính xác `100%` quỹ đạo chuẩn tốt hơn quỹ đạo nhiễu trên tòa nhà OOD).
* **Insight chốt hạ:** Chuỗi phát triển từ `GA 8 Gen` → `ResiP / Param-AWR` → `NextGen Arm 5 (0.00984)` → `Crown v4 (0.00971)` → `Crown v6 (0.00958)` → `SMDP v4/v5` → `wm_lab + SOTA Proc 7d` cho thấy một quy luật nhất quán: **vật lý sạch quyết định trần điểm LB (`0.00958`), còn ML/World Model chỉ có cơ hội vượt lên khi dữ liệu sạch 100% rò rỉ và đạt chuẩn Gate 4 OOD (`0.0445°C`, Bellman rank `1.0`)**.
