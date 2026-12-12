# Master Playbook Toàn Bộ Cuộc Trò Chuyện (`19/11/2026 → 12/12/2026`)

> **Nguồn tổng hợp:** Trích xuất trực tiếp từ toàn bộ **`6,240` steps** (`570` lượt trao đổi, `2.6 MB` trong `chat_export.md`) — chuẩn hóa theo đúng 3 trục cho từng bước: **(1) Kết quả so với trước đó**, **(2) Insight rút ra**, **(3) Quyết định kỹ thuật**.

---

## Bảng Tổng Quan Quỹ Đạo Các Mốc Chính

| Chặng | Thời gian | Mốc nổi bật | Điểm số / Kết quả chính | Insight cốt lõi chuyển hướng |
|---|---|---|---|---|
| **1** | `19/11 – 24/11` | Starter -> GA 8 gen -> `EmptyDayConsistent` | `fairbanks_1` GA `+24.18%`; Base `EmptyDay` `0.01006` LB | Không tiến hóa trực tiếp trọng số NN hay chạy GA lúc test; chọn `EmptyDayConsistentPolicy` làm nền |
| **2** | `24/11 – 28/11` | `TD3-Res` -> `TD3+BC symlog` sập -> `Wave 1` -> `Wave 5` -> `Data v2` | Sập `-19.9` (`symlog`); `Wave 1/3` **`0.00997` LB**; `Data v2` `6.5M` mẫu | Bỏ `symlog` + `288s`; dùng `Balanced 3-Fold`, `CRN Δr` (SNR `15.4x`), `ThermalResNet`, chuyển sang Hyper-RL |
| **3** | `28/11 – 01/12` | `Data v3` (`18` tòa) -> `Run 10a/10b` -> `Arm 5` -> `Arm 7/8` | `v3_18f` `+0.1918`; `Arm 5` **`0.00984` LB**; `Param-IQL` `+0.0157` | `97.8%` loss của `arm5` là **Energy + Carbon**; bỏ chỉnh margin nhỏ, đánh trực tiếp vào MPC & nước |
| **4** | `01/12 – 07/12` | `Arm 8/10` -> `Crown v4` -> `Crown v5` -> `Crown v6` -> `SMDP v5` | `Arm 10` `+0.2806`; **`Crown v4` `0.00971`**; **`Crown v6` `0.00958` LB** | `Crown v6` (`H1b` + `Thermal OccSense`) lập đỉnh `0.00958`; cần `CRN` + tách head để trị nợ nhiệt liên pha |
| **5** | `07/12 – 12/12` | `SMDP v5` LB -> `audit.py` -> `wm_lab` -> `CleanV3` -> `Near-Opt V3` -> `SOTA` | `SMDP/ModeStep` rớt `0.00960`; `CleanV3_Comp2` **`+0.326` OOD**; `Near-Opt V3` `100%` | Lộ lỗi trễ pha `applied[-2]` (`SNR +30.01`), bẫy outlier `B1`, `90x` TD(0) ngày/đêm; chuẩn hóa `SOTA Proc 7d` |
| **6** | `12/12` | Nghiệm thu `results(5)` + `TwoNode` + `Crown` 7 tầng + `Modal` + `Git` | **`sota_proc_7d.npz` PASS 4/4 Gates** (`10.1M` mẫu, OOD `0.0445°C`) | Sẵn sàng kiểm chứng song song toàn bộ mốc lịch sử trên **Modal** và huấn luyện trên bộ `SOTA Proc 7d` sạch |

---

## CHẶNG 1 (`19/11 – 24/11` | Steps 1–1020): Từ Phân Tích Đề Đến `EmptyDayConsistentPolicy`

### 1.1. Phân tích bài toán & Định hình lớp RL (Steps 1–75 | `19/11 – 22/11`)
* **Kết quả so với trước đó:** Chưa chạy thực nghiệm. Xác định thông số môi trường: mỗi kịch bản 30 ngày = `8,640` bước (`5` phút/bước); tập train gồm `6` tòa nhà ($K \in [3, 9]$ AHU, $V \in [28, 85]$ Zone; `building_train_1` có `352` chiều obs, `building_train_8` có `271` chiều) $\times$ `5` trạm thời tiết = `30` kịch bản; tập test ẩn `30` kịch bản. Hàm thưởng $r_t = 0.6 \cdot \delta_t - 0.2 \cdot c_t - 0.2 \cdot e_t \le 0$; metric là MAE so với `0`. Giới hạn vật lý: VAV damper mở tối thiểu `10%`, tuần hoàn tối đa `70%`.
* **Insight rút ra:** Bài toán thuộc lớp Contextual POMDP, Variable-Dimensional MDP, Hybrid Action Space ($\{0,1\}^{K+1}$ và $[-1,1]^{3K+2+2V}$), Zero-Shot Generalization, Long Horizon & Delayed Feedback (trễ nhiệt `30–60` phút). AHU có tính bất đối xứng ($T_{\text{supply}} = \min(T_{\text{mixed}}, T_{\text{setpoint}})$): khi ngoài trời $< -6.8^\circ\text{C}$, AHU mất tác dụng sưởi, toàn bộ tải sưởi phụ thuộc HWS. Phạt tiện nghi $\delta_t$ nhân trọng số theo số người (`0` nếu trống người), lệch $> 5\text{ K}$ bị phạt bậc hai không giới hạn.
* **Quyết định kỹ thuật:** Chốt hướng giải bằng RL theo khung **Hierarchical RL (HRL)** tách tầng chiến lược (macro `15–30` phút) và tầng chấp hành (micro `5` phút).

### 1.2. Đối chiếu tài nguyên Kaggle T4x2 & Biểu diễn cấu trúc tòa nhà (Steps 76–83 | `22/11`)
* **Kết quả so với trước đó:** Đánh giá cấu hình `Kaggle 2x T4` (`30h` GPU/tuần).
* **Insight rút ra:** Decision Transformer, GNN-RL (PyG động chậm lúc inference), và Neural-MPC (timeout lặp `8,640` bước) không hợp với giới hạn runtime. Biểu diễn tòa nhà dạng **Grid 2D/3D** là bẫy vì tòa chữ L/U gây padding lớn và luồng khí HVAC chạy theo đường ống (Ducts) chứ không theo ô lưới kề.
* **Quyết định kỹ thuật:** Loại bỏ Grid, Decision Transformer, GNN-RL, Neural-MPC. Chọn biểu diễn **Cây phân cấp** bằng flat batch tensor + **Parameter Sharing** + **Imitation / Residual**.

### 1.3. Smoke test môi trường & Phân tích `pid_plus.py` + SOTA Kaggle (Steps 84–222 | `23/11`)
* **Kết quả so với trước đó:** Chạy `building_train_1/fairbanks_1` (`288` bước = 1 ngày, `4` AHU, `39` phòng, obs `352`, act `92+5`) đo được tốc độ **~44 ms/bước** (`12s` / 288 bước). Đối chiếu benchmark: `pid_water` ở Fairbanks thua `fixed_setpoint` tới `600` điểm do hardcode `REHEAT_FULL_K = 2.0 K`, `RESET_FULL_K = 4.0 K`, `RESET_EFFORT_QUANTILE = 0.25`; Nihal Sulaiman đạt **`0.01244` LB** vs baseline **`0.01853`** nhờ setback + holiday + Optuna.
* **Insight rút ra:** Nghịch lý PID vs Reward: PID triệt tiêu sai số $e(t) \to 0$ gây lãng phí trong deadband $[21^\circ\text{C}, 24^\circ\text{C}]$. Pure Model-Free RL thất bại do phạt bậc hai khi exploration và gãy shape; Optuna lại cứng nhắc. Không thể train `85` agent độc lập cho `85` phòng.
* **Quyết định kỹ thuật:** Chốt kiến trúc **Physics-Informed Residual RL** ($a_t = a_{\text{base}}(s_t) + \Delta a_t$) kế thừa `PIDWaterResetPolicy`.

### 1.4. Evolutionary RL (ERL) trên 8 gen vật lý & Thử nghiệm GA đầu tiên (Steps 223–639 | `23/11`)
* **Kết quả so với trước đó:**
  - GA trên `building_train_1/fairbanks_1`: Baseline $X_0 = -15.22226$ $\to$ Gen 01 `-13.21957` (`+13.15%`) $\to$ Gen 02 `-12.64129` (`+16.95%`) $\to$ Gen 03 **`-11.54116`** (**`+3.68111` / `+24.18%`**; `pre_heat_min=33.88`, `coast_min=13.82`, `max_static_pressure=1576.69 Pa`).
  - Zero-shot sang `building_train_2/fairbanks_2`: Baseline `-60.50100` $\to$ Champion **`-44.85109`** (**`+25.87%`**). Chạy lại trên Kaggle (`pop=4, gen=3`) chững ở `-12.07751`.
* **Insight rút ra:** Chỉ bật sưởi sớm ~34p, tắt sớm ~14p và hạ trần áp suất quạt đã tiết kiệm lớn. Tuy nhiên không thể chạy GA online lúc test (`259,200` bước sẽ timeout) và quần thể `4` cá thể quá nhỏ để tìm toàn cục.
* **Quyết định kỹ thuật:** Mở rộng tập đánh giá ra nhiều khí hậu và nâng cấp thuật toán tìm kiếm.

### 1.5. 3 thái cực khí hậu trực giao & Chạy `TorchWarmStartNES` (Steps 640–844 | `23–24/11`)
* **Kết quả so với trước đó:** Đo thống kê 6 trạm thời tiết (`Fairbanks -42..28.9°C`, `Phoenix 0.4..46.1°C`, `Denver -21.1..37.2°C`, `Singapore 22.9..34.0°C`...). Chạy `TorchWarmStartNES` (`3` thế hệ, `144` bước) trên `3` kịch bản trực giao: cả 3 thế hệ đứng im **`-0.10716`**, mất **`22m59s`**, **GPU `0%`**.
* **Insight rút ra:** Trong `144` bước đầu (`00:00–12:00`), `fairbanks_1 = 0.0`, `denver_2 = 0.0`, `phoenix_6 = -0.32147` nên trung bình kẹt `-0.10716`. Simulator chạy `100%` trên CPU làm GPU ngồi chơi (`0%`), đốt oan quota `30h` GPU Kaggle chỉ để chỉnh `8` số.
* **Quyết định kỹ thuật:** Dừng tiến hóa `8` gen trên CPU; cố định Base Policy và dồn toàn lực vào **Residual Core trên GPU** với tách Held-out Buildings (`Train = B1,4,5,8`, `Test = B2,7`).

### 1.6. `DualMaxFoundationPolicy`, `PerZoneResidualActor`, sửa lỗi GPU 0% & chuyển sang `EmptyDayConsistentPolicy` (Steps 845–1020 | `24/11`)
* **Kết quả so với trước đó:** Fix `5` lỗi API `smart_buildings` (`ctrl['zones']`, `supply_air_damper_percentage_command`, `_zone_band`, `/kaggle/working`). Phát hiện notebook `EmptyDayConsistentPolicy` đạt **`0.01006` LB** (với 6 cơ chế: EmptyDay 2h, Deep Setback `274 K`, Weekend Water Hold `72h 345K`, Bounded RLS `6` tham số $\lambda=0.997$, Joint AHU Search, Error Reserve). Đóng gói `physics_foundation.py` (`11` lớp) làm Tầng 1 mới.
* **Insight rút ra:** (1) *Base-Residual Mismatch*: Base ép cứng biên làm triệt tiêu gradient Residual; (2) GPU báo `0%` vì mạng nhỏ (`64->32`) chạy xong trong `<0.05s` nên bộ lấy mẫu `10–15s` của Kaggle bỏ lỡ; (3) `EmptyDayConsistentPolicy` vẫn có `4` điểm mù: RLS tuyến tính thiếu giờ mặt trời/người, lưới AHU thô `2–3K`, Error Reserve co dải bị động, reset RLS mỗi tập.
* **Quyết định kỹ thuật:** Nâng cấp GPU actor lên ResNet 3 tầng (`256->256->128`) + TwinCritic (`1,500` steps, `BATCH=1024`), chuyển Base sang `EmptyDayConsistentPolicy` (`physics_foundation.py`), fix `os.chdir(DATA_ROOT)` cho `gin`.

---

## CHẶNG 2 (`24/11 – 28/11` | Steps 1021–1795): Từ Sập `TD3+BC` Đến `Wave 1–5` & `Data v2`

### 2.1. `HybridGPUPolicy` → `TD3-Residual` → Chuyển sang Meta-RL `DeepSets` (Steps 1021–1080 | `24–25/11`)
* **Kết quả so với trước đó:** `HybridGPUPolicy v1` (`288` bước, `max_delta=0.08`) đạt `-0.4676` vs Base `-0.4635` (**`-0.0041`**). Chuyển sang Conservative + `TD3-Residual` (Bellman `GAMMA=0.99`, `max_delta=0.03`, L2 anchor): rút ngắn chênh lệch xuống **`-0.0009`** (thu hẹp **`78%`** khoảng cách thua).
* **Insight rút ra:** (1) Chọc trực tiếp `damper/valve` phá tối ưu cục bộ của `_choose_ahu`; (2) `if/else` target thủ công không bằng Bellman Critic; (3) Vừa chạy sim CPU vừa train GPU làm GPU idle 99%; (4) `steps=144` thiếu chu kỳ 24h và `hour` nhảy vọt ở `00:00`.
* **Quyết định kỹ thuật:** Tách hẳn thu buffer `.parquet` CPU khỏi train GPU. Nâng cấp lên **Hierarchical Residual RL** cấp tòa nhà (`4` biến chiến lược `(d_low, d_high, d_water, log_comfort_scale)`), dùng **DeepSets**, **5-Fold `GroupKFold`**, **DAWN**, **N-Step (`N=6`) TD3+BC**, Block-Persistent OU Noise (`8` bước).

### 2.2. `Warp RL + ResiP` (`warp_resip.py`): Từ thắng giả `288s` đến sập `-19.9` ở `864s` (Steps 1081–1154 | `25–26/11`)
* **Kết quả so với trước đó:**
  - Chạy nhanh `12` kịch bản × `288` bước: Base `-0.2755` → Warp+ResiP **`-0.2670`** (`+0.0085`, `B4 +0.0810`), nhưng EDA lộ **`99.1%`** mẫu ở `288s` bị AHU tắt (`reward=0`), chỉ **`0.59%`** explore thắng Base.
  - Chạy full `30` kịch bản × **`864` bước (72h)** với `symlog` + `TD3+BC`: Base **`-5.0692`** → sập nặng xuống **`-19.8996`** (**`-14.8304`**, riêng **Fold 3 `B4` rớt `-81.3099`**, Q-value vọt lên `+0.60`).
* **Insight rút ra:**
  1. `288` bước rơi vào Ngày 1 nghỉ lễ nên che giấu hoàn toàn độ khó thật; bắt buộc dùng **`864` bước (`72h`)** trở lên.
  2. **`symlog` che mất "vách đá" Comfort Violation** (phạt gấp 50–100x tiền điện nhưng `log1p` nén lại khiến Actor ham tiết kiệm điện và sập comfort).
  3. Tối ưu đơn lẻ `Q1` không có Uncertainty Penalty gây **OOD Extrapolation**.
  4. `5-Fold` trên `6` tòa gây hụt đại diện phân phối.
* **Quyết định kỹ thuật:** Bỏ hoàn toàn `symlog` (chuẩn hóa tuyến tính `r / std`), đổi sang **Stochastic IQL-AWR + Epistemic Penalty + CAPS + Physics Safety Shield**, thu tách bằng `collect_and_profile.ipynb`, lập **Key Snapshot Profiler** (`profile_key_snapshots.ipynb`) và chuyển sang **Balanced 3-Fold**.

### 2.3. `Wave 0`, `Material-Balanced 3-Fold`, `Wave 1 (0.00997 LB)`, `Snapshots` & `Wave 2` (Steps 1399–1609 | `26–27/11`)
* **Kết quả so với trước đó:**
  - **Wave 0 (`51,480` RL, `1.39M` thermal):** Mean Base `-5.0692`. Lỗi `rls_rmse_K` vọt lên `0.1791 K` (`B2`), `0.1590 K` (`B8`) tập trung lúc khởi động sáng Day 2/3. `corr_water` dương trên `6/6` tòa.
  - **Chốt chia Fold (`9a093db`):** Thay `(1,4)|(2,7)|(5,8)` (lệch vật liệu nặng/nhẹ) bằng **`(1,7) | (2,5) | (4,8)`** (`base spread` giảm `1.175 -> 0.283`, mỗi fold đúng `1` nặng + `1` nhẹ).
  - **Wave 1 — Stage 1 (`ThermalResidualResNet`, `alpha=0.5`):** OOF `-5.0692` → **`-4.9062`** (**`+0.1630`**, thắng `6/6` tòa, `B8 +0.4588`, `B2 +0.2762`), đạt **`0.00997` Public LB** (Rank `#308`).
  - **Snapshots (`H=24`):** Hạ nước nóng (`water_310K/325K`) thắng **`4/4` vị trí** (`POS_3 +0.1425`, `POS_1 +0.0464`); các đòn AHU đa số âm (`recirc_eco -0.1053`, `sat_-2K -0.0608`).
  - **Wave 2 (`IQL-AWR + Shield`, `WATER_ONLY=False`):** `-5.0699` (**`-0.0007`** vs Base).
* **Insight rút ra:** Stage 1 bù đúng điểm mù `_free_drift` nên thắng cả `6/6` tòa; ngược lại, chỉnh 4D thô vào 3 trục AHU không thắng nổi `_choose_ahu`. Dư địa thật của RL nằm ở **`water_target`** và **ghép chồng trên nền Stage 1**.
* **Quyết định kỹ thuật:** Thiết kế **Data v2** (`7` ngày `2,016` bước, `17` features, đa chính sách trực giao) và chuyển Stage 2 sang `Water-Only` + Co-adapted trên Stage 1.

### 2.4. `Data v2` (`180.9k` RL / `6.5M` thermal), `Wave 2b → Wave 5` (`meoluoi`) & Tái định vị Hyper-RL (Steps 1610–1795 | `27–28/11`)
* **Kết quả so với trước đó:**
  - **Data v2 (`2,016` steps):** Đảo chiều độ khó ở Ngày 3–7 (`B1/fairbanks_1` nhảy từ `-17.4` lên `-81.1`, **`2.74x/step`**; `ortho_water` thắng `33.6%` lúc active; phát hiện bug dấu `viol_flag = reg > 1e-5` luôn ra `0%`). `Counterfactual Δr` khử `99.32%–99.65%` phương sai thời tiết (**SNR `12.12x–16.87x`**), riêng `pid_water` có `dr_std` gấp `~266x` `ortho_all`.
  - **Wave 2b (`Run 4a`):** `Spline` thắng `Linear` (`-5.0735`); **3-Paper Upgrade** (Soft-Margin Shield `0.05` + Dodeja + bỏ LN của DAWN) đạt `-5.0615` (`+0.0077`, **`0.00998` LB**), giảm lỗ đuôi `8.7x`.
  - **Wave 3 (`Run 6b`, Stage 1 + Stage 2, MRO diff `0.00000000`):** OOF **`-4.8954`** (`+0.1738`, **`0.00997` LB**).
  - **Wave 4 (`Run 7a`):** `Δr` an toàn gấp `5.8x` Pure BC (`worst = -0.0042` vs `-0.0241`, BC thua `18/30`).
  - **Wave 5 (`Run 7b`, Co-adapted Stage 1 + `Δr`, `1728` steps):** `WaterOnly` thắng **`17W/13T/0L`** so với Stage 1, 6 ngày thắng `6/6` tòa không drift.
* **Insight rút ra:** (1) Tách notebook **Inference-Only** (attach `.pt`) để tránh Kaggle rerun train lại gây timeout; (2) Trong Data v2, `Hours 5–7` (`11.9%` thời gian) đốt `31.2%` loss, `Active+Unoccupied` (`30.5%`) đốt `17.1%` loss; (3) RL hậu kỳ sau `_choose_ahu` với `N=6` bị kẹt trần `+0.01` vì không chạm được vào các hằng số cứng của Base (`72h hold`, `1h precond`, `2h empty_confirm`).
* **Quyết định kỹ thuật:** Ngừng tối ưu thêm AHU hậu kỳ; đóng gói Data v2 (`verify_data_v2_downstream.ipynb`) và chuyển sang **Physics-in-the-Loop / Hyper-RL** + nâng cấp Data v3.

---

## CHẶNG 3 (`28/11 – 01/12` | Steps 1796–3028): `Data v3`, `Smooth/Online`, Phá Giải `0.00770` & `Arm 5 (0.00984)`

### 3.1. Kiểm định 4 Cổng `Data v2` & Bước nhảy `Data v3` (`18` tòa, `v3_18f`) (Steps 1796–2266 | `28/11`)
* **Kết quả so với trước đó:**
  - **Cổng 3a/3b Data v2:** `v2_17f` giảm Val MAE `-29.2%` (so với `-17.1%` của `v2_11f`), OOF 30 kịch bản đạt `-4.8982` (`v2_11f`) và `-4.9048` (`v2_17f`) ở `864s`. Nhưng sang **Cổng 4 (Blind Holdout 4 tòa × `minneapolis_1..4`)**: `v2_11f` đạt **`+0.1697`** (`4/4` thắng), còn `v2_17f` rớt hơn 58% xuống **`+0.0769`** (âm ở `minneapolis_1`).
  - **Thu & Audit `Data v3` (`42` scenarios, `18` buildings = `6` shipped + `12` synth, `168,840` RL rows, `5.69M` thermal rows):** `ortho_water` thắng **`40.06%`**, `ortho_margin` `22.97%`, `ortho_sched` `22.79%`, còn `ortho_recirc` lỗ (`dr_mean = -0.00198`).
  - **Kiểm định 4 Cổng Data v3:** `v3_18f` (bỏ `zone_ua_norm` tĩnh, thêm `neighbor_temp_diff`, `dT_15m/30m`, `temp_spread_ahu`, `d_oat_30m`, `dow`) đạt: Val MAE giảm **`32.22%`** (Peak **`44.70%`**), OOF 7 ngày đạt **`-12.5505` (`+0.1918` vs Base, thắng `6/6` tòa)**, và Blind Holdout thắng **`4/4`** (`+0.0961`, vá lỗi âm ở `minneapolis_3`).
* **Insight rút ra:** Đặc trưng hình học tĩnh `zone_ua_norm` gây overfit nặng khi chỉ có 6 tòa; thay bằng `12` tòa synthetic + đặc trưng vi phân phổ quát giúp chuyển giao OOD sạch.
* **Quyết định kỹ thuật:** Nghiệm thu Data v3 + `v3_18f` (`4e922d6`), tách vai `pid_water` chỉ cho Critic, lập kế hoạch Smooth Physics (`Run 10a/10b`).

### 3.2. `meoluoi3` `Run 8a–9b`, `OnlineAdaptiveThermalPolicy` & `Run 10a/10b` (Steps 2225–2770 | `28–29/11`)
* **Kết quả so với trước đó:**
  - `meoluoi3` trên Data v2: `Run 8a` (`LOOCV-6`, `17D` + `WaterOnly`) lập đỉnh OOF **`-4.8782`** (`17W/13T/0L`); `Run 9b` (`wateronly_tau60`) thắng `6/6` tòa `8,640s` (`-4.8778`).
  - `OnlineAdaptiveThermalPolicy` (`7f8a38f`): pass `18/18` pytest, tốc độ **`1.56–2.69 ms/step`** trên CPU (`deque(maxlen=288)` + 4 lớp an toàn + Epistemic Shrinkage `MSE_nn > 1.2 * MSE_base`).
  - `Run 10a` trên Data v3: Stage 1 `v3_18f` đạt `+0.1743` (`6/6` tòa).
* **Insight rút ra:** Khí hậu ấm chỉ cần `WaterOnly`, vùng cực lạnh cần `Full 4D`. Submit notebook có lẫn cell train/rollout khiến Kaggle `IS_RERUN=True` bị timeout 9h.
* **Quyết định kỹ thuật:** Bắt buộc tách riêng **Inference-Only Notebook** để nộp Kaggle.

### 3.3. Giải mã `penguin069 0.00770` & Bước nhảy `NextGen Arm 5 (0.00984 LB)` (Steps 2771–2935 | `29–30/11`)
* **Kết quả so với trước đó:**
  - Benchmark `penguin069` (`WideHotStorage340`) trên `fairbanks_8`: đạt `-3.7191` (`0.01291`) khi `energy_balance=False`, nhưng khi server bật **`energy_balance=True`** thì rơi về `-6.5295` (`0.02267`) — ngang `SmoothRefined` (`-6.5194`).
  - **`arm5_nextgen_sym_precool` (`2c8ad2f`):** 7 ngày đạt **`-12.2830`** (**`+0.4593`** vs `arm0` `-12.7423`, thắng `27/30` vs `arm3`); 30 ngày đạt **`+1.9028`** (`6/6` tòa); **Public LB = `0.00984`** (nhảy từ `0.00997`).
* **Insight rút ra:** Server Kaggle đã vá `energy_balance=True` (khóa exploit `0.00770`). Trong `arm5`, đóng góp lớn nhất đến từ `2R2C ARX + Smoothstep` (`+0.3135`) và `Zero-Burner 310K Free-Coast` (`+0.0565`). Sau `arm5`, Comfort chỉ còn `~3.5%` tổng loss, còn **Energy (`52%`) + Carbon (`44.5%`) chiếm `~96.5%`**. `arm5` còn lệch `gas_cost_ratio = 0.30` (thực tế `~0.487`) và phát hiện 2 dead-code bug trong `nextgen_rl_v3.py`.
* **Quyết định kỹ thuật:** Bỏ Base cũ `EmptyDayConsistent`, chuyển sang nền `arm5`, push gói `arm6` đấu OOF Tournament.

### 3.4. OOF Tournament `arm5` vs `arm6` vs `Dual RL v3` & Thiết kế `Arm 7 / Arm 8 MPC` (Steps 2942–3028 | `01/12`)
* **Kết quả so với trước đó (30 kịch bản × `2,016` bước):**
  - `arm6_full_if_else`: `-12.2969` (**`-0.0138`** vs `arm5`, tăng điện chiller ở Singapore/Phoenix).
  - `arm5_param_iql_v3`: **`-12.2673`** (**`+0.0157`** vs `arm5`, `17/30` wins, LB vẫn giữ **`0.00984`**).
  - `arm5_ahu_iql_v3`: `-12.2945` (`21/30` wins nhưng nổ **`-1.6875`** ở Fairbanks).
* **Insight rút ra:** `arm5_param_iql_v3` chỉ ăn được vào miếng comfort (`2.2%`, `+7.8e-6/step`), không đủ đổi chữ số thứ 5 trên LB. `ahu_iql_v3` nổ do lệch phân phối (`Data v3` thu từ `arm0` tank `338.5K` vs `arm5` `326.3K`). Đồng thời phát hiện `comfort_cost = 65,000` đắt gấp ~10x thực tế và thiếu nhìn trước đa bước (5-step MPC) + TOU (`16/18/20¢`).
* **Quyết định kỹ thuật:** Loại `arm6`; dừng làm offline dataset mới; xây `arm7a..d` và `arm8a/b` (**5-step vectorized physics MPC** trực tiếp trên `2R2C ARX` online của `arm5`) để ablation nhanh trên 10 kịch bản.

---

## CHẶNG 4 (`01/12 – 07/12` | Steps 3040–4683): `Arm 7–10`, `Crown v4 (0.00971)`, `Crown v6 (0.00958)` & `SMDP v4/v5`

### 4.1. Ablation `Arm 7–9`, `Arm 10 (+0.2806)` & `Hierarchical PPO` (Steps 3040–3336 | `01/12`)
* **Kết quả so với trước đó (`10` kịch bản × `2,016` bước vs `arm5 = -15.4648`):**
  - `arm7a_cost_med (-0.0017)`, `arm7a2_cost_low (-0.0121)`, `arm7c_tou_precool (-0.0912, 9/10 thua)`, `arm7d_fast_vacancy (-0.0640, 9/10 thua)`, `arm9b/9c_penguin (-0.0319 / -0.0812)` đều **thua**. `arm7b` chỉ thắng ở lạnh (`fairbanks +0.0211`), thua ấm (`atlanta -0.0473`).
  - `arm8a_mpc_ahu`: cắt `energy (-0.0739)` + `carbon (-0.0343)` mạnh nhất bảng, thắng `4/5` khí hậu (`singapore +0.0248`, `denver +0.0197`), chỉ thua `fairbanks (-0.0641)`. Vá bằng `arm8_mpc_shield` thắng `7/10` (chỉ kẹt outlier `denver_3 -0.1417`).
  - **`arm10_clean_base` (`014af8a`):** `val_mean_2016 = -15.1842` (**`+0.2806` (+1.81%)** vs `arm5`, riêng `fairbanks_1` nhảy `-80.3679 -> -77.6181`). `Hierarchical Residual PPO` (macro 30p): `Iter 09` nhích thêm `+0.0020` (`-15.1822`) rồi tụt ở `Iter 18 (-0.0198)`.
* **Insight rút ra:** Đổi comfort lấy điện luôn lỗ (đúng định lý `3.9x` Shadow Price); 15p vacancy quá sớm; tắt sưởi không người (`standby 200K`) + `arm8_mpc_shield` cho bước nhảy `+0.2806`, còn PPO 30p bị trễ do cờ `comfort_mode_soon` chỉ bật 1h trước mở cửa.
* **Quyết định kỹ thuật:** Loại `arm7a/c/d`, `arm9b/c`; nộp `arm10_clean_base` (`014af8a`).

### 4.2. `NextGenCrownV4Policy (0.00971 LB)`, Snapshot Oracle & 2-Stage Masked PPO (Steps 3337–3559 | `03–04/12`)
* **Kết quả so với trước đó:**
  - **`NextGenCrownV4Policy` (`0bc926f`):** Full 30 kịch bản `2016s` đạt **`-12.0703`** (**`+0.2128`** vs `arm5`, `27/30` thắng, giảm `24.9%` comfort regret); 30 ngày `8,640s` đạt **`-70.0733`** vs `-72.0519` (`+11.8720` tổng, `6.70 ms/step` tòa 85 phòng); **Public LB = `0.00971`**.
  - **Snapshot Counterfactual Oracle (`horizon=48` trên `Crown v4`):** `ahu_band_shift` lỗ **100%** (`max_pos_gain = 0.0`); `precond_delta_h` đảo dấu (`+0.04184` ở `P1_0330` vs `+0.03487` lùi `-0.35h` ở `P2`); `relax_0.025K` và `eod_coast` thắng đều.
  - **2-Stage Masked PPO (`0476bcf`):** `Stage-1 WarmStart` overfit tụt VAL OOF `-0.0171`, PPO nhảy `kl/d = 0.0858` -> Gate giữ nguyên Zero-Init.
* **Insight rút ra:** `93.8%` thắng lợi của `Crown v4` (`+11.14 / +11.87`) dồn ở `fairbanks_2/8`; tuyệt đối bỏ nén band `ahu_band_shift` và bỏ nạp lạnh TOU. PPO 30p sai khung thời gian với `precond` và nổ KL khi cập nhật từng kịch bản đơn lẻ.
* **Quyết định kỹ thuật:** Chuyển hẳn sang **Phase-Factored SMDP Options (`smdp_options_v4`, `f8abb39`)** (`539` params, 4 pha `O1_PRECOND`, `O2_OCC_MORN`, `O2_OCC_PEAK`, `O3_EOD_COAST`, Paired Control Variate, Clipped GePPO + KL Anchor).

### 4.3. `Crown v5 (H1b)`, `Crown v6 (Thermal OccSense, 0.00958 LB)` & `SMDP v5` (Steps 3714–4683 | `05–07/12`)
* **Kết quả so với trước đó:**
  - `SMDP v4` trên `Crown v4`: thắng `7/10` nhưng mean `-9.7233` vs `-9.7226` (`-0.0007`) do **nợ nhiệt liên pha** (`O1 +0.1630` đẩy `-0.1716` sang `O2`).
  - **CPU Base Ablation (Fold-1, `10` unseen scenarios × `2,016s`):**
    - `Crown v4`: `-9.72266`
    - `v4 + MP2`: `-9.72721` (**`-0.00455`**, `3/7`) -> **Loại**.
    - `Crown v5` (`v4 + H1b` căn `05:55`): `-9.71230` (**`+0.01036`**, `W/L = 4/0`).
    - `v4 + OccSense`: `-9.70769` (**`+0.01497`**, `W/L = 8/0`).
    - **`NextGenCrownV6Policy` (`v4 + H1b + OccSense`, `c274ce9`):** **`-9.69763`** (**`+0.02503`**, **`W/L = 9/0`**, `worst = 0.00000`) -> **Public LB `0.00958` (Kỷ lục cao nhất của nhóm)**.
  - **Tiến hóa `SMDP v5` trên `Crown v6` (`Fold 1`):**
    - Bản đầu (`20405ba`): `best_iter = 0` do `O1_DAY1` sập `fairbanks_2 (-0.285)` và `o1_lrn` bị `buf = 0`.
    - Mở khóa 5 nút (`b182671`): `Iter 10` đạt **`-9.6935` (`+0.0039`, `6W/4L`)**, nhưng `gamma_opt=0.35` làm `fairbanks_2` lỗ `-0.0090` và chung head `o2` khóa `O2_PEAK`.
    - Tách head `o2_morn/o2_peak` (`5ce404a` -> `62342d3`): `Iter 05` đạt **`-9.6963` (`+0.0014`, `6W/4L`, `fairbanks_2 +0.01387`, `phoenix_6 +0.00920`)**, nhưng `Iter 10` rơi lại `-9.6977` do `zero_baseline` ở `O2/O3` ăn nhầm nợ `O1`.
    - Đổi `O2/O3` sang mean-centered (`43cb1bd`) + **3 Trụ cột `efb3d53`** (`Per-Step CRN` triệt tiêu sai số `0.0029` xuống **`0.000e+00`**, `Stage-1 7-pt Gauss-Hermite`, `Stage-2 GePPO` + bảo vệ vùng ven `< 19°C` đảo chiều `denver_3/o3` từ `-0.00020` lên `+0.00010`).
* **Insight rút ra:** `H1b + OccSense` cộng hưởng tuyến tính thắng sạch `9/0` và tạo đỉnh LB `0.00958`. Không khóa `CRN` thì nhiễu đối lưu làm lệch điểm ngang bằng gain RL; không dùng `mean-centered` ở `O2/O3` thì nợ pha trước bóp nghẹt pha sau.
* **Quyết định kỹ thuật:** Chốt `Crown v6` làm Base chuẩn; đẩy `efb3d53` và hoàn thiện báo cáo môn học `bao_cao_ket_qua_mon_hoc.md`.

---

## CHẶNG 5 (`07/12 – 12/12` | Steps 4706–6022): `SMDP LB Drop`, `White-Box Audit`, `CleanV3` & `SOTA Proc 7d`

### 5.1. Đỉnh OOF `7d1446a`, Sập LB `0.00960` & `Zero-Comfort-Debt Gate` (`3a47bc7`, `010ac57`) (Steps 4706–4992 | `07–08/12`)
* **Kết quả so với trước đó:** `706f750` (`ARX Dynamic Barrier`, nới `0.10–0.14 K`) lập đỉnh Fold 1 `-9.6949` (`+0.0025`, `8W/2L`), nhưng kiểm tra lại lộ `O2_PEAK` đứng `0.000` ở `48/48` sự kiện và `d_cmf = -0.01059`. Khi chạy CRN trên `efb3d53` (`180a2ab`), chỉ riêng nhiễu đối lưu cũ đã làm `phoenix_6` lệch `0.0089`. Trên **Kaggle LB**, các bản `SMDP v5` đều rớt từ **`0.00958` → `0.00959–0.00960`**.
* **Insight rút ra:** `1,369` tham số học trên `4` tòa train (`~3.5` ngày) bị **overfit hình học & horizon**; mở `r_scale` lên `0.08–0.14 K` gây lạm comfort trên chuỗi `30` ngày (`8,640` bước).
* **Quyết định kỹ thuật:** Commit `3a47bc7`, `010ac57`: chuyển sang **Test-Time Online Safe Self-Calibration** (`opt_trust`, `ahu_trust` tự cắt về `0` khi có lỗi comfort) + **Zero-Comfort-Debt Gate** (`worst_d >= -0.005`, `wins >= losses + 2`, `total_dcmf >= -0.003`).

### 5.2. Mode 1/2/3, White-Box `audit.py` & `Per-AHU DeepFreeze` (`results(3)/(4)`, `285f552`) (Steps 5003–5274 | `09–10/12`)
* **Kết quả so với trước đó:**
  - `Stage1_CF` (`010ac57`) đạt `+0.0007` (`7W/2L`, `29cc4d7`) ở 7d, `+0.00359` ở 30d (`a71f024`), `+0.0086` trên 3-Fold (`98cf847`); còn `Crown v6 ModeStep (0 RL)` đạt `+0.00977` OOF nhưng **rớt Kaggle LB `0.00960`**.
  - **White-Box `audit.py`:** Lộ **`97.1%–97.3%`** lỗ của `Crown v6` là Energy+Carbon; `phoenix_6` bám trần `23.74/23.90°C`; `atlanta_3/denver_8` có `intra_same_AHU conflict = 0`; **`ModeStep` ăn 92.8% từ 1 outlier `B1`** nhưng làm `phoenix_6` tốn thêm `+2.82 kWh` chiller và `fairbanks_2` tốn `+4.12 kWh` gas; `fairbanks_2` tụt góc phòng `-0.68°C` / `16.88°C` lúc `05:55` do `CtrlY` nhìn trung bình nhóm.
  - **`Per-AHU DeepFreeze` (`3ed1574 -> 285f552`, `results(4)`):** Fold 1 đạt `+0.0241` (`fairbanks_2 +0.24052`, 9 ca khác `+0.0000`), nhưng test chéo cả 6 tòa `fairbanks` lộ `B2 +0.22532` vs **`B1 -0.13145`** (đốt gas đắt hơn comfort cứu được).
* **Insight rút ra:** Kiểm định 7 ngày rất dễ bị 1 outlier đánh lừa. Bật sưởi sớm luôn lỗ năng lượng ở `B1`; Gate giữ `Zero-Init` bảo vệ `0.00958` là quyết định chính xác.
* **Quyết định kỹ thuật:** Dừng `Macro SMDP PPO` trên `Crown v6`; đóng gói báo cáo `FINAL_EXPERIMENTS_AND_GIT_REPORT.md`.

### 5.3. `wm_lab v1/v2`, `exp_overnight_20261211`, `CleanV3_Comp2` & `Crown v7` (Steps 5339–5729 | `11–12/12`)
* **Kết quả so với trước đó:**
  - **`wm_lab v1/v2`:** `ZoneWorldModel` đạt `1-step MAE = 0.1137°C`, `12-step MAE = 0.1958°C`, `Eng R² = 0.960`, `Imitation Acc = 98.4%`, nhưng chạy thực chiến `DPC_FineTuned` trên `600` bước sập **`-399.641` trên `fairbanks_2`** (vs `Crown -12.204`) vì `0.114°C` kém mịn `~10–20x` bộ thích nghi online và `mean-pool` che mất phòng góc đóng băng.
  - **`exp_overnight_20261211` (`5bde726`):** Xác nhận trễ 1 bước **`corr(counts[2:], gt_sum[:-2]) = 1.0`**; sửa pha `applied[-2] + prev - older` đẩy **`SNR = +30.01` (`94.9%` hit)**; *Afternoon Oracle* đo dư địa `+0.188..+0.860`/5d (`B2/fb2` cũ `0.0%` recall); `BranchA_Final_v1` gãy tuần 2–4 trên `B7/fb7 (-0.7660)` do `tau_rev = 0.45` quá nhạy, trong khi tắt thu hồi (`BranchA_Abl_noRev`) đạt `8W/0L (+0.09169)`.
  - **`CleanV3_Comp2` (`c992780`, `6` tham số, `0` NN: `H1 moved>=2` + `H3 airflow return` + `H4 OAT precond`):** Thắng **`+0.20419`** trên `18x30d` (`13/5`) và **`+0.32619`** trên `12x30d OOD` (`9/3`, thắng cả `ASHP`; nóng OOD `+0.00095`). `Crown v7 OccRelax6` (`4589337`) thắng `7/23/0` trên `30x30d` (`0.00666206 -> 0.00666018`).
* **Insight rút ra:** Mỏ vàng thật nằm ở **nhận diện nhiều người rời phòng buổi chiều đúng pha trễ `applied[-2]` + gió hồi theo `airflow` + sưởi sớm liên tục theo `OAT`**. Đính chính mốc LB nhóm chuẩn là **`0.00958`** (không phải `0.00953`).
* **Quyết định kỹ thuật:** Giữ nhánh vật lý sạch `CleanV3_Comp2 / OccRelax6` tách riêng, còn nhánh ML/RL quay về xử lý triệt để gốc rễ dữ liệu.

### 5.4. `Near-Optimal V3` (`Pilot-6`) → `SOTA Proc 7d` (`collect_sota_data.py` & `audit_sota_data.py`) (Steps 5623–6021 | `11–12/12`)
* **Kết quả so với trước đó:**
  - Chấm $\delta_\tau$: `Data v3` chỉ có **`4.8%`** sweet-spot (`32.9%` block đêm nổ mẫu số `max=+127,926`); `wm_lab v2` **`100%` sụp đổ** (`delta_tau = +1.3612`).
  - **`Near-Optimal V3` (`Pilot-6`, `1,395,360` mẫu, `OU rho=0.80`, `sigma=0.05`, `disc=0.025`):** **`100%` sweet-spot**, `0%` sụp đổ, sửa bug khóa `VAV_* -> room_*` (`cmf_err: 1.2470 -> 1.19e-07`), thêm `ep_last_state` (`next_temp_err: 6.48°C -> 0.0°C`), chứng minh **`H=24`** (`RTG Pearson: 0.7980 -> 0.8763`) và khắc phục bẫy `90x` TD(0) ngày/đêm (`denver_3 AWR: -40.260 -> -15.763`).
  - Kiểm toán **4-Gate Legitimacy** phát hiện `Pilot-6` vẫn dính 2 lỗi phương pháp (trộn `OccRelax6` tune trên dev, và sinh trên 6 tòa dev gốc).
* **Insight rút ra:** Để không bị "augmentation bẩn", phải tách hoàn toàn tập sinh data (`10` tòa procedural `seed >= 500` × `18` weather strips mới), dùng **Multi-Behavior (`Crown v6` + `PIDWaterReset`)**, tắt nhiễu lúc `night_idle` (**VaGraM**), và tác động cục bộ 1 AHU/block 30p (**CoDA**).
* **Quyết định kỹ thuật:** Push commit `733f05e` (`run_sota_kaggle.ipynb`) chạy qua đêm trên Kaggle CPU tạo `sota_proc_7d.npz` + `4-Gate Audit`.

---

## CHẶNG 6 (`12/12` | Steps 6029–6240): Nghiệm thu `SOTA Proc 7d`, Giải mã `TwoNode` & Hạ tầng `Modal`

### 6.1. Nghiệm thu `results (5)` (`sota_proc_7d.npz`) & Bắt bệnh `suongvideo` Colab (Steps 6022–6088 | `12/12`)
* **Kết quả so với trước đó:**
  - **`sota_proc_7d.npz` (`1.5 GB`, `80` episodes, `10,128,384` mẫu zone, `5.13h`) ĐẠT `4/4` GATES (`all_passed: true`):**
    - Gate 1: `max_zone_cmf_sum_err = 4.77e-07`, `max_next_temp_err = 0.0`, `finite = true`.
    - Gate 2: `vif_max = 1.585`, `vif_mean = 1.365`; `coda_target_act_diff = 0.0877 > nontarget 0.0640`, `coda_target_dt_diff = 0.1653°C`; `pct_near_opt = 100.0%`, `pct_better_than_own = 15.0%`, `pct_collapsed = 0.0%`.
    - Gate 3: `0` overlap tòa/thời tiết dev, `0` behavior tune trên dev.
    - Gate 4 (Pure OOD trên tập dev chưa từng thấy): **`ood_dev_dt_mae_c = 0.0445°C`**, **`ood_dev_eng_mae = 0.00598`**, **`bellman_q_rank_acc = 1.0`**.
  - *(Nhánh phụ `suongvideo`: xác định `inspect_report.py` trên `origin/main` vẫn lấy `deleted`, V3 timeout xóa khỏi `work` sau khi S1 commit, và bản sửa `models.colab.yaml` ở local chưa push).*
* **Insight rút ra:** Bộ dữ liệu `sota_proc_7d.npz` đã vượt qua bài test khắt khe nhất (train 100% trên tòa procedural mới, chấm OOD trên 6 tòa dev thật vẫn đạt MAE nhiệt `0.0445°C` và Bellman Q ranking `100%`).
* **Quyết định kỹ thuật:** Giữ `sota_proc_7d.npz` làm tập huấn luyện chuẩn mới cho World Model / Offline RL.

### 6.2. Giải mã `TwoNodeDispatchPolicy` (`meoluoi`), Supervised trước RL & 7 Tầng `Crown` (Steps 6089–6191 | `12/12`)
* **Kết quả so với trước đó:** Phân tích trực tiếp mã nguồn `TwoNodeDispatchPolicy` (`meoluoi`) và MRO của `NextGenCrownV6Policy` (`7` tầng kế thừa từ `physics_foundation.py` đến `nextgen_crown_v6.py`) + chữ ký nhiệt `PERSON_W = 70.0 W` (`1..6` người dịch chuyển, `cap = ceil(peak/n_zones)`).
* **Insight rút ra:** `TwoNodeDispatchPolicy` mới của `meoluoi` không dùng offline supervised learning mà làm **Online Self-Supervised System ID** (3 đại lượng LMS/NLMS: `load`, `mode_step`, `gain` + lưới 3D `504` điểm/AHU). Trong khi đó, nhánh Supervised của bạn trước RL đóng 3 vai trò: hiểu vật lý không nhiễu `R`, làm cổng kiểm định OOD (Gate 4), và neo an toàn (`Gnu-RL Imitation`).
* **Quyết định kỹ thuật:** Xác định 2 điểm cắm sạch để ghép Supervised từ `sota_proc_7d.npz` vào `TwoNodeDispatchPolicy` / `Crown` (học phần dư $\hat{r}_{\text{nn}}$ cộng vào `load_tot` và trừ khi cập nhật `load` để tránh double-counting).

### 6.3. Thiết kế Container `Modal`, Cào 103 Commits Git & Trích xuất Full Transcript (Steps 6192–6240 | `12/12`)
* **Kết quả so với trước đó:**
  - Thiết kế kiến trúc container **Modal** (`Python 3.12` theo `pyproject.toml`, Image code `~115 MB` tách khỏi `modal.Volume` chứa `sota_proc_7d.npz`, `.map()` song song 30 CPU worker + GPU T4/L4).
  - Cào đủ **`103` commits** (`3bb6c32 -> 733f05e`: `tuandq2056` `53`, `dphongn` `25`, `meoluoi` `18`, upstream `7`) và trích xuất sạch toàn bộ `570` lượt trao đổi từ `transcript_full.jsonl` (`20 MB`) ra `chat_export.md` (`2.6 MB`).
* **Insight rút ra:** Dùng Modal `.map()` song song 30 container sẽ rút ngắn kiểm chứng 30 ngày (`8,640` bước) từ `6–7h` Kaggle xuống vài phút, đảm bảo kiểm chứng lại được toàn bộ các mốc từ Wave 0 đến `CleanV3` / `TwoNode` / `sota_proc_7d`.
* **Quyết định kỹ thuật:** Tổng hợp thành bản Master Playbook này làm tài liệu tham chiếu gốc để viết báo cáo kỹ thuật và triển khai `modal_lab.py`.
