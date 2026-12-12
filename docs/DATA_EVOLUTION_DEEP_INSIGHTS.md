# Phân Tích Chuyên Sâu Từng Thế Hệ Data (`288s` → `Wave 0` → `Data v2` → `Data v3` → `Near-Opt V3` → `SOTA Proc 7d`)

> Tài liệu này đi lần lượt từng thế hệ dữ liệu bạn đã thiết kế và kiểm định theo 4 trục: **(1) Cách làm**, **(2) Kết quả đo được**, **(3) Insight nhận được**, và **(4) Vì sao bỏ / quyết định nâng cấp sang thế hệ kế tiếp**.

---

## Cái #1: Bước Khởi Đầu `288s` → `Wave 0 / Data v1` (`864s = 72 giờ`)

### 1. Trước Wave 0: Bẫy `288` bước (`24h`)
* **Cách làm:** Thu `12` kịch bản $\times$ `288` bước (`24h`) để test nhanh `Warp+ResiP`.
* **Kết quả đo được:** Base `-0.2755` vs Warp `-0.2670` (`+0.0085`). Khi soi vào `.parquet` (`6,768` mẫu), **`99.1%`** bước có `AHU_ON = False` (`reward = 0.0`), chỉ **`0.9%`** bật máy; tỷ lệ explore thắng anchor chỉ **`0.59%`**.
* **Insight:** Cả `48/48` file thời tiết đều bắt đầu vào **Chủ Nhật `06:00`**, nên `288` bước đầu rơi trọn vào ngày nghỉ + khởi tạo mát. Ví dụ `building_train_1` trông chỉ có `-0.0535` ở `288s`, nhưng qua Thứ Hai–Thứ Ba (`864s`) vọt lên **`-6.6836`** (`> 120×`).

### 2. `Wave 0 / Data v1` (`collect_and_profile.ipynb`, `bc624f8`)
* **Cách làm:** Kéo dài lên **`864` bước (`72h`)** trên đủ `30` kịch bản (`6` tòa $\times$ `5` thời tiết), thu **`51,480` mẫu RL** (Explore đổi đồng thời cả 4 trục `SAT, Press, Recirc, Water`) và **`1,392,130` mẫu thermal**.
* **Kết quả đo được:**
  - Mốc Base (`864s`): **`-5.0692 ± 4.5757`** (`fairbanks -9.4892`, `phoenix -5.3011`, `singapore -4.2976`, `denver -3.2145`, `atlanta -3.0437`).
  - Lần chạy `TD3+BC` với `symlog` + `5-Fold GroupKFold` trên bộ này sập nặng xuống **`-19.8996`** (Fold 3 `building_train_4` rớt **`-81.3099`**).
* **Insight nhận được:**
  1. **Material-Balanced 3-Fold (`9a093db`):** `5-Fold` trên `6` tòa gây mất đại diện vật liệu; bộ 3-Fold nháp `(1,4)|(2,7)|(5,8)` dồn cả 2 tòa nhẹ vào Fold 1 (`base spread = 1.175`). Đổi sang **`(1,7) | (2,5) | (4,8)`** giảm `spread` xuống **`0.283`**, cân bằng cả tòa nặng/nhẹ (`ext_dens = [1191.0, 882.4, 806.9]`).
  2. **Điểm nóng sai số nhiệt (`Stage 1`):** `99%` thời gian RLS bám sát (`rls_mae_K = 0.0116–0.0248 K`), nhưng `rls_rmse_K` vọt lên **`0.1791 K` (`B2`)** và **`0.1590 K` (`B8`)** vào cú khởi động sáng Day 2/3 (`4–8×` ban ngày) → mở đường cho **Stage 1 `ThermalResidualResNet` (`0.00997` LB)**.
  3. **Hành động:** Khi active, Explore thắng Base **`28.02%–34.90%`**; **`corr_water` dương `6/6` tòa** (`+0.025 .. +0.219`) → cấm hạ `water_target` khi đang active sưởi.
  4. **Lỗi `symlog`:** Nén `log1p` làm phẳng "vách đá" Comfort Violation (`50–100×` tiền điện), khiến RL phá comfort.
* **Vì sao bỏ để lên `Data v2`:**
  1. Explore đổi cả 4 kênh cùng lúc → **đa cộng tuyến**, không tách được nhân quả kênh nào làm lãi/lỗ.
  2. `864s` mới qua 1–2 ngày làm việc, chưa thấy độ trôi ở Ngày 3–7.
  3. Thiếu tách 3 KPI BOPTEST (`comfort / energy / carbon`) và chỉ quanh 1 policy (`EmptyDay`).

---

## Cái #2: `Data v2` (`2,016s = 7 ngày`, `180,900` RL / `6.50M` thermal) — [`collect_data_v2.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/collect_data_v2.py)

* **Cách làm:**
  - Kéo dài lên **`7` ngày (`2,016` bước)** trên `30` kịch bản gốc.
  - Dùng **3 hành vi**: `Anchor` (`EmptyDay`), **`Orthogonal Single-Axis Explore`** (mỗi block 30p chỉ nhích **1 trục** `SAT / Press / Recirc / Water`), và `PIDWaterResetPolicy` (mẫu phản chứng).
  - Bổ sung đặc trưng lên **`17D`** (`zone_ua_norm`, `dT_30m`, `temp_spread_ahu`, `dow_sin/cos`, `d_oat_30m`), tách 3 KPI BOPTEST, và chạy `CRN` để tính lợi thế phản thực tế $\Delta r = r_n - r_{\text{anc}}$.
* **Kết quả đo được:**
  - **Độ sạch trực giao:** `VIF` gần `1.0` (`d_sat=1.002`, `d_press=1.002`, `d_recirc=1.003`, `d_water=1.02`, `oat_C=1.017`).
  - **Counterfactual $\Delta r$:** Khử **`99.32%–99.65%`** phương sai thời tiết (**SNR `12.12× – 16.87×`**).
  - **Đảo thứ hạng ở Ngày 3–7:** Anchor `2016s = -12.7423` (Ngày 3–7 nặng gấp `1.14×` Ngày 0–3; `B1/fairbanks_1` nhảy từ `-17.4` lên **`-81.1`, `2.74×/step`**).
  - **Tỷ lệ thắng theo trục:** `ortho_water` thắng **`33.6%`** lúc active (**`44.1%`** lúc `Act+Occ`), cao hơn hẳn `ortho_press` (`19.6%`), `ortho_sat` (`18.9%`), `ortho_recirc` (`17.5%`).
  - **Cổng 3a/3b & Cổng 4 (Blind Holdout `4` tòa × `minneapolis_1..4`):**
    - `v2_17f` giảm Val MAE `-29.22%` (Peak `-41.29%`), nhưng sang **Blind Holdout** thì **`v2_11f` giữ `91.5%` phong độ (`+0.1697`, `4/4` thắng)** còn **`v2_17f` rớt hơn `58%` (`+0.0769`, âm ở `minneapolis_1`)**.
* **Insight nhận được:**
  1. **Đảo thứ hạng tòa nhà ở Ngày 3–7 (`864s` từng đánh giá sai):** Trung bình 3 ngày đầu `-0.00587/step` tăng lên `-0.00666/step` ở Ngày 3–7 (`1.14×`), active `57.6% -> 75.1%`; riêng `B1/fairbanks_1` nhảy từ `-17.4` lên **`-81.1` (`2.74×/step`)**, chiếm `32.5%` tổng loss (`B1 + B8 + B2` gánh **`70.2%`**).
  2. **Overfit hình học của `zone_ua_norm`:** Đưa đặc trưng tĩnh tòa nhà vào mạng trên tập chỉ có `6` tòa (`4` train/fold) làm `v2_17f` gãy trên Blind Holdout `minneapolis` (`+0.0769`, âm ở `minneapolis_1`).
  3. **Phân rã ngân sách mất điểm (`60,300` bước Anchor):**
     - Đêm `18h–4h` (`46.3%` steps) chỉ chiếm **`7.7%`** loss (`32.4%` tắt máy = `0.0`).
     - **Khởi động sáng `Hours 5–7` (`11.9%` thời gian) đốt `31.2%` tổng loss** (`55×` ban ngày; riêng `Hour 06` = **`15.78%`** tổng loss cả tuần; lỗi RLS `> 0.3 K`: Giờ 5 `5.3%`, Giờ 6 `2.8%`).
     - **`Active + Unoccupied` (`30.5%` steps) đốt `17.1%` tổng loss** do `EMPTY_CONFIRMATION_HOURS = 2.0h` và **`HOLD_STEPS = 72h` găm `345 K`** suốt `92.8%` thời gian `Active+Empty`.
  4. **Tách vai `pid_water`:** `dr_std = 0.618` (gấp `~266×` `ortho_all`, `true_viol = 38.34%`), chỉ dùng cho Critic học biên an toàn, lọc bỏ khỏi Actor AWR.
  5. **Bug dấu `viol_flag`:** Phát hiện `reg > 1e-5` luôn ra `0%` vì `normalized_productivity_regret <= 0` → sửa thành `reg < -1e-5`.
* **Vì sao bỏ để lên `Data v3`:**
  1. Mới có **`6` tòa gốc**, thiếu đa dạng hình học để train mạng `17D/18D` tổng quát.
  2. Khóa cứng hằng số lịch/người (`precond=1.0h`, `empty_confirm=2.0h`, `margin=0.12`), RL không học được cách sửa cú sốc `06:00 AM` và `Active+Empty`.

---

## Cái #3: `Data v3` (`42` kịch bản = `18` tòa, `168,840` RL / `5.69M` thermal) — [`collect_data_v3.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/collect_data_v3.py)

* **Cách làm:**
  - Mở rộng lên **`18` tòa (`6` shipped + `12` synthetic `0601..0615`) = `42` kịch bản** (`30` shipped + `12` synth), bỏ `pid_water`.
  - Loại `zone_ua_norm` tĩnh, nâng cấp lên **`v3_18f`** (thêm `neighbor_temp_diff`, `dT_15m`, `dT_30m`, `temp_spread_ahu`, `d_oat_30m`, `dow_sin/cos`).
  - Mở thêm trục thăm dò tham số lịch/biên: `ortho_sched` (`precondition_hours`, `empty_confirm_hours`) và `ortho_margin`.
* **Kết quả đo được ([`data_v3_audit_summary.json`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/data_v3_out/data_v3_audit_summary.json)):**
  - `VIF`: `dSAT=1.0006`, `dPress=1.002`, `dRecirc=1.0017`, `dWater=1.008`, `dMargin=1.0034`, `dPrecond=1.9249`, `dEmptyConf=1.9226`; `SNR = 9.56×`, `max_shift = 0.0093`, `blind_leak_matches = []`.
  - **`ortho_water`** thắng **`40.06%`** (`42.10%` shipped / `34.89%` synth), `ortho_margin` **`22.97%`**, `ortho_sched` **`22.79%`** (Shard 0 `viol_pct = 1.73% < Anchor 2.30%`), còn `ortho_recirc` lỗ (`dr_mean = -0.00198`).
  - **Cổng 3a/3b & Cổng 4 cho `v3_18f`:** Val MAE giảm **`32.22%`** (`Peak 44.70%`), OOF 7 ngày đạt **`-12.5505` (`+0.1918` vs Base, thắng `6/6` tòa)**, và Blind Holdout thắng **`4/4`** (`+0.0961`, vá được lỗi âm `-0.0067` của `v2_11f` tại `minneapolis_3`).
* **Insight nhận được:**
  - Thêm `12` tòa synthetic + đặc trưng vi phân phổ quát giúp Stage 1 học được vật lý xuyên tòa nhà sạch hơn hẳn.
  - Tuy nhiên, khi chấm `Data v3` theo chuẩn **Regret Ratio ($\delta_\tau$)** của `Wang et al. (arXiv:2408.07986v1)`:
    - `mean delta_tau = +0.0119`, **`90.5%` quỹ đạo quá sát Anchor (`< 0.03`)**, chỉ **`4.8%`** rơi vào vùng cận tối ưu `[0.03, 0.35]`.
    - Khi chia block `1h` (`tau=12`) vào ban đêm ($r_{\text{opt}} \approx 0$), mẫu số chia cho `~0` làm `32.9%` block bị nổ số (`max = +127,926.36`).
* **Vì sao bỏ để sang `wm_lab` / `Near-Optimal V3`:**
  1. Quá sát Anchor (`4.8%` sweet-spot) → Critic không có đủ cặp tương phản rõ rệt để phân biệt ranh giới tốt/xấu.
  2. Lệch phân phối khi đổi Base: thu trên `arm0` (`tank_K = 338.54 K`) mang sang `arm5` (`tank_K = 326.27 K`) làm `ahu_iql` nổ `-1.6875` ở Fairbanks.
  3. Vẫn lưu theo cấu trúc vector gộp/cặp cũ (`warp_replay_v3`), thiếu `ep_last_state` và thiếu ma trận `(V, 27)` / `(V, 9)` cấp zone chuẩn cho World Model & History Critic.

---

## Cái #4: `wm_lab v2` (`148 MB`) → `Near-Optimal V3` (`Pilot-6`, `218.2 MB`, `1,395,360` mẫu) — [`collect_near_optimal.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/collect_near_optimal.py)

* **Cách làm:**
  - **`wm_lab v2`:** Chuyển sang schema per-zone `(V, 19)` và `(V, 8)` trên nền `Crown v6`, bơm nhiễu Gaussian độc lập ở mọi bước (`sigma = 0.22`, lật bit `6%`).
  - **`Near-Optimal V3 (Pilot-6)`:** Nâng schema lên **`27D / 9D`** + `ep_last_state`, thay nhiễu i.i.d. bằng **nhiễu Ornstein-Uhlenbeck có nhớ (`ou_rho = 0.80` ≈ 25 phút, `sigma = 0.05`)** kích hoạt theo Bernoulli, giảm lật bit (`disc_scale = 0.025`, `hold = 2`), chạy `5` mức hành vi (`anchor`, `ou_eps 0.15/0.30/0.45`, `crown_v6_relax`) trên `6` tòa $\times$ `864` bước.
* **Kết quả đo được ([`near_opt_v3_pilot6_s864_audit.json`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/data/near_opt_v3_pilot6_s864_audit.json) & [`REPORT_DATA_V3_AND_WM.md`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/REPORT_DATA_V3_AND_WM.md)):**
  - **`wm_lab v2`:** **`100%` quỹ đạo sụp đổ (`mean delta_tau = +1.3612`)**, `next_temp_err = 6.4805°C`, `cmf_err = 0.8126`. World Model `dt_MAE = 0.1137°C` (`12-step MAE = 0.1958°C`, `Eng R² = 0.960`), `DPC_FineTuned` sập **`-399.641`** trên `fairbanks_2` (vs `Crown -12.204`).
  - **`Near-Optimal V3 (Pilot-6)`:** **`100.0%` vào vùng `[-0.05, 0.35]`** (`54.2%` Tier 1 `[0.03..0.15]`, `16.7%` Tier 2 `[0.15..0.35]`), **`0.0%` sụp đổ**, `mean delta_tau = +0.0795` (`p50 = 0.0752`, `p90 = 0.1570`), `next_temp_err = 0.0000°C`, `cmf_err = 1.19e-07`.
  - **Kiểm chứng học trên GPU (OOF Fold 1):** `eng_MAE` giảm `0.02965 -> 0.02446`, `dt_MAE` giảm `0.0635°C -> 0.0511°C`, **`H=24` Critic** giảm `RTG_MAE` `0.1307 -> 0.1108` và tăng `Pearson` **`0.7980 -> 0.8763`**, `AHU_Acc = 98.67%–99.67%`, và `denver_3 AWR = -15.763` (vượt `>2.2×` `DPC_Imit -39.880` / `DPC_FT -35.589`).
* **Insight nhận được (3 bug kỹ thuật cực nặng được phanh phui):**
  1. **Bug `VAV_*` vs `room_*` trong [`wm_lab/schema.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/schema.py):** `zone_reward_infos` của simulator dùng khóa `room_1..room_V`; query bằng `VAV_*` âm thầm trả `0.0` (`cmf_err = 1.2470 -> 1.19e-07`).
  2. **Thiếu `ep_last_state` & `water_press_cmd`:** Gây lệch trạng thái chuyển tiếp tới `6.48°C`.
  3. **Bẫy `TD(0)` ngày/đêm:** Dùng TD(0) thô khiến trọng số AWR ban đêm (`OFF`, $r=0$) gấp **`90×`** ban ngày (`ON`, $r<0$) và tắt sạch AHU (`Eng=0`); đổi sang **CRN counterfactual advantage** + **`H=24`** + `max+mean pooling` mới chạy đúng.
  4. **Nhiễu OU có nhớ (`rho = 0.80`)** giữ phân phối bám sát chuyên gia mà vẫn tạo đúng độ dốc $\delta_\tau$ theo $\epsilon$.
* **Vì sao không dừng ở `Pilot-6 V3` mà nâng lên `SOTA Proc 7d`:**
  Khi kiểm toán **4-Gate Legitimacy**, `Pilot-6 V3` bị **vi phạm Gate 3 (Zero-Leakage)** và hụt khí hậu khi tách Fold:
  1. Vẫn sinh trên đúng `6` tòa dev gốc (chồng lấn 100% với tập đánh giá dev).
  2. Trộn nhánh `crown_v6_relax` (`OccRelax6`) — nhánh đã tune trên tập dev.
  3. Khi tách Fold 1 khỏi `Pilot-6`, 4 kịch bản train còn lại thiếu khí hậu nóng khiến `phoenix_6` tụt **`-196.642`**.

---

## Cái #5: `SOTA Proc 7d` (`sota_proc_7d.npz`, `1.58 GB`, `10,128,384` mẫu) — [`collect_sota_data.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/collect_sota_data.py) & [`audit_sota_data.py`](file:///home/tuanlala/.gemini/antigravity/scratch/smart-buildings-2026/wm_lab/audit_sota_data.py)

* **Cách làm (giải quyết dứt điểm bài toán chống "Augmentation Bẩn"):**
  1. **UED Procedural Breadth (`arXiv:2610.18511`):** Sinh **`10` tòa procedural mới hoàn toàn (`seed >= 500`, `<= 90` zones)** ghép với **`18` weather strips chưa từng dùng** trong `training_set.yaml` (`20` kịch bản $\times$ `7` ngày = `2,016` bước).
  2. **Unbiased Multi-Behavior (`ExORL / B2RL`):** Chỉ dùng 2 bộ điều khiển không tune trên dev (`NextGenCrownV6Policy` + `PIDWaterResetPolicy`), loại bỏ mọi nhánh tune dev.
  3. **VaGraM Decision Windows + CoDA Single-AHU:** Tắt `100%` nhiễu lúc `night_idle` (`58.33%` tổng bước); chỉ bơm OU (`rho=0.80, sigma=0.06`) lên **đúng 1 AHU mỗi block 30 phút** ở 3 cửa sổ quyết định (`prestart`, `day_active`, `afternoon_dep`).
* **Kết quả đo được ([`sota_proc_7d_4gate_audit.json`](file:///home/tuanlala/Downloads/results%20%285%29/sota_proc_7d_4gate_audit.json) — `all_passed: true`):**
  - **Gate 1 (Integrity):** `finite = true`, `next_temp_err = 0.0`, `cmf_sum_err = 4.77e-07`.
  - **Gate 2 (CoDA & VIF):** `VIF max = 1.585`, `mean = 1.365`; tác động đích cô lập rõ (`target_act_diff = 0.0877 > nontarget 0.0640`, `target_dt_diff = 0.1653°C`); **`100.0%` near-opt**, **`15.0%` better than own base**, **`0.0%` collapsed**.
  - **Gate 3 (Zero-Leakage):** `0` tòa dev, `0` weather dev, `0` behavior tune dev.
  - **Gate 4 (Pure OOD trên 6 tòa dev chưa từng thấy):** World Model đạt **`ood_dev_dt_mae_c = 0.0445°C`**, **`ood_dev_eng_mae = 0.00598`**, và Pure 1-step Bellman `Q` xếp hạng đúng Anchor > Noisy **`100%` (`1.0`)**.
* **Insight & Quyết định:** Đây là bộ dữ liệu đầu tiên và duy nhất hiện tại **vừa sạch 100% không leak dev, vừa chuyển giao vật lý & Bellman ranking sang tòa dev chưa từng thấy**, sẵn sàng dùng cho huấn luyện World Model / Offline RL (không cần bỏ).
