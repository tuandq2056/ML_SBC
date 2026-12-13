# Ground-Truth Evidence Ledger (`INT3405E2___ML_TNP` — Group 16)

- **Phiên bản kiểm toán:** `HEAD = 97f7ad8` (`108` commits trên nhánh `main`, từ `3bb6c32` đến `97f7ad8`).
- **Nhóm 16 (`INT3405E2___ML_TNP`):**
  1. **Đinh Quang Tuân** — MSSV `24021654` — GitHub: `tuandq2056` — Kaggle: `TuanDinhVN`
  2. **Hoàng Đức Nhuận** — MSSV `24021590` — GitHub: `meoluoi` — Kaggle: `meoluoi3` (`@brea_d`)
  3. **Nguyễn Duy Phong** — MSSV `24020269` — GitHub: `dphongn` — Kaggle: `Phong NguyenD`
- **Vai trò của tài liệu này:** Đây là **Sổ cái Bằng chứng Duy nhất (`Single Source of Truth`)** cho Pha 2 (`02_architect`), Pha 3 (`03_writer`), Pha 4 (`04_reviewer`) và Pha 5 (`Reviser`). Mọi con số, phương trình, tên file/class, kết quả ablation và trích dẫn trong bài báo **bắt buộc** đối chiếu khớp 100% với tài liệu này.

---

## 1. Phát biểu Bài toán, Bản vá Vật lý Trình mô phỏng & Giao thức Kiểm định

### 1.1. Không gian Trạng thái – Hành động Lai & Ràng buộc Vật lý Cốt lõi
- **Môi trường:** `smart_buildings` (Google Research HVAC Finite-Difference Simulator), bước thời gian rời rạc $\Delta t = 5\text{ phút} = 300\text{ s}$ (`288` bước/ngày; `2,016` bước cho kịch bản `7d`; `8,640` bước cho kịch bản `30d`).
- **Không gian hành động lai (Hybrid Discrete–Continuous Action Space):** Với tòa nhà có $K$ bộ xử lý không khí (`AHU`, thường $K \in \{1, 2, 3\}$), 1 nguồn nhiệt nước nóng (`Boiler` hoặc `ASHP`) và $V$ hộp lưu lượng biến thiên (`VAV`, $V \in [23, 139]$):
  - **Rời rạc ($K + 1$ chiều):** Trạng thái bật/tắt bơm nhiệt/nồi hơi $u_{\text{run}}^{\text{hw}} \in \{0, 1\}$ và quạt các AHU $u_{\text{fan},k} \in \{0, 1\}$.
  - **Liên tục ($3K + 2 + 2V$ chiều):** Điểm đặt nhiệt độ nước cấp $T_{\text{hw,sp}} \in [310, 355]\text{ K}$ (hoặc `[303, 350] K` theo action spec từng thiết bị), áp suất tĩnh bơm nước $\Delta p_{\text{hw}} \in [0, 200]\text{ kPa}$, nhiệt độ gió cấp AHU $T_{\text{sup,sp},k} \in [285, 303]\text{ K}$, áp suất tĩnh ống gió $p_{\text{st},k} \in [0, 20,000]\text{ Pa}$, tỷ lệ gió hồi $u_{\text{rec},k} \in [0, 1]$, và cặp ngưỡng nhiệt độ làm mát/sưởi từng phòng $[\underline{T}_{z,t}, \overline{T}_{z,t}]$ (`zone_air_heating_temperature_setpoint`, `zone_air_cooling_temperature_setpoint`).
- **Bất đối xứng nhiệt động lực của AHU (`Cooling-Only AHU Coil`):**
  - Dàn trao đổi nhiệt ở AHU chỉ có khả năng **làm lạnh** luồng gió trộn (không có dàn sưởi sơ cấp tại AHU):
    $$T_{\text{sup},k} = \min\big(T_{\text{mix},k},\; T_{\text{sup,sp},k}\big), \quad T_{\text{mix},k} = u_{\text{rec},k}\, T_{\text{ret},k} + (1 - u_{\text{rec},k})\, T_{\text{out}}$$
  - Toàn bộ nhiệt lượng sưởi ấm đến từ **dàn sưởi lại (`VAV Reheat Coil`)** ở từng phòng, trao đổi nhiệt với vòng nước nóng $T_{\text{hw}}$ khi $T_{\text{hw}} > T_{\text{sup},k}$.
- **Bốn bản vá vật lý quan trọng trên trình mô phỏng (`Upstream & Competition Patches`):**
  1. `9567419` / `95cea5b` (`thinhngo-x`): Sửa lỗi ánh xạ định danh cảm biến cư trú VAV (`occupancy sensor ID`).
  2. `a01e18c` (`Elias Shieh`): Bỏ qua các buồng kỹ thuật/hành lang siêu nhỏ diện tích $< 20\text{ m}^2$ khỏi phép tính điểm tiện nghi.
  3. `1a2ec6b` (`StnCsn`): Kích hoạt **`Boiler(energy_balance=True)`** — bắt buộc bảo toàn năng lượng nhiệt dung nước trong nồi hơi/bồn chứa, đóng hoàn toàn lỗ hổng gian lận xung nhiệt (*pulse-charging exploit* trong `EmptyDayConsistentPolicy` đời đầu vốn lách luật bằng cách bật rồi tắt nồi hơi liên hoàn để hưởng nước nóng miễn phí).
  4. `1fb7560` (`StnCsn`): Tính nhiệt độ gió hồi $T_{\text{ret},k}$ theo **trung bình có trọng số lưu lượng gió thực tế** ($\sum_z \dot{m}_z T_z / \sum_z \dot{m}_z$) thay vì trung bình cộng không trọng số.
- **Hai cấu hình nguồn nước nóng trong tập đánh giá ẩn (Hidden Plant Heterogeneity):**
  - **`Boiler` có bồn trữ nhiệt (`has_storage_tank = True`):** Tồn tại trên toàn bộ 6 tòa dev (`building_1, 2, 4, 5, 7, 8`); tốc độ nguội tự nhiên rất chậm ($\alpha_{\text{loss}} \approx 0.997$/bước), cho phép tích nhiệt trước giờ điện cao điểm.
  - **`ASHP` bơm nhiệt nguồn khí không bồn (`has_storage_tank = False`):** Xuất hiện trong tập kiểm thử ẩn trên Kaggle LB và được tái tạo trong tập `ood_v4` (`oodv4_ashp_s930`, `oodv4_ashp_s940`); nhiệt dung nước nhỏ, mất nhiệt nhanh ($\Delta T_{\text{hw}} < -0.55\text{ K}$/bước khi tắt), hiệu suất phụ thuộc nhiệt độ ngoài trời theo `COP(OAT)`. Mọi giả định cứng về bồn trữ nhiệt đều gây sụp đổ OOD trên `ASHP`.
- **Độ trễ cảm biến POMDP (`observation_delay = 1`):**
  - Kiểm toán Clean-Room (`experiment_logs/exp_two_node_dispatch_20261212/reports/TONG_HOP_INSIGHT_VA_LICH_SU_WAVE.md` & `5bde726`) chứng minh tín hiệu `zone_occupancy` bị trễ đúng 1 bước thời gian (`5` phút): khi căn chỉnh lùi 1 bước, hệ số tương quan sự kiện rời phòng với xung sụt nhiệt $+70\text{ W/người}$ đạt **`corr = 1.000`**, kéo tỷ số tín hiệu trên nhiễu từ **`SNR = -0.42` lên `+30.01`**.

### 1.2. Hàm Mục tiêu Phần thưởng & Cấu trúc Chi phí
- Trọng số hàm mục tiêu chuẩn của trình mô phỏng (`audit.py`, commit `4c5d38c`):
  - **Tiện nghi nhiệt (`Comfort`):** trọng số `$0.6$` — phạt bậc 1 chuyển mượt sang bậc 2 với hệ số cong `5.0 K` khi nhiệt độ phòng vượt ra ngoài dải $[\underline{T}_{z,t}, \overline{T}_{z,t}]$ trong khung giờ làm việc (`comfort_mode = True`, tiêu chuẩn `06:00–18:00` ngày làm việc; ngày lễ/cuối tuần tắt).
  - **Chi phí năng lượng (`Energy / TOU Electricity + Gas`):** trọng số `$0.2$` — giá điện theo khung giờ (`Time-of-Use`: cao điểm `12:00–18:00` hệ số `1.675`, bán cao điểm `08:30–12:00` & `18:00–21:30` hệ số `1.213`, thấp điểm hệ số `1.000`; mùa hè từ tháng 6 nhảy hệ số cao điểm `2.455`).
  - **Phát thải Carbon (`Carbon Emission`):** trọng số `$0.2$` — cường độ phát thải lưới điện biến thiên theo giờ trong ngày (đỉnh ban đêm/chiều tối, đáy giữa trưa nhờ năng lượng mặt trời) cộng phát thải khí đốt tự nhiên.
- **Phân rã ngân sách tổn thất (`White-Box Loss Budget Audit`, commit `4c5d38c`, `audit.py`):**
  - Trên các bộ điều khiển giữ dải tiện nghi an toàn, **`97.1% – 97.3%`** tổng chi phí phạt đến từ **Năng lượng + Carbon**, chỉ **`2.7% – 2.9%`** đến từ vi phạm tiện nghi vi mô; tuy nhiên chỉ cần sai lệch biên $>0.5\text{ K}$ ở 1 phòng góc trong giờ `comfort_mode`, hàm phạt bậc 2 với trọng số `0.6` sẽ xóa sạch toàn bộ lợi ích tiết kiệm điện cả tuần.

### 1.3. Ba Tập Đánh giá Nội bộ Chuẩn hóa & Kỹ thuật Giảm Phương sai CRN
1. **Tập Dev đầy đủ (`30 Scenarios = 6 Shipped Buildings × 5 Climates`):**
   - 6 tòa nhà công bố: `building_1` (`23` VAV, gỗ/nhẹ), `building_2` (`27` VAV, trung bình), `building_4` (`70` VAV, bê tông nặng), `building_5` (`62` VAV, trung bình-nặng), `building_7` (`59` VAV, kính/nhẹ), `building_8` (`72` VAV, bê tông nặng).
   - 5 vùng khí hậu: `fairbanks` (cực lạnh `<-20°C`), `minneapolis` (lạnh lục địa), `denver` (bán khô hạn, biên độ ngày đêm rất lớn), `los_angeles` (ôn hòa), `phoenix` (nóng khô sa mạc `>35°C`).
   - **Phân chia Material-Balanced 3-Fold CV (`building_profiler.py`, commit `66250f2`):** Chia cân bằng quán tính nhiệt & vật liệu thành **Fold 1 `[building_1, building_7]`**, **Fold 2 `[building_2, building_5]`**, **Fold 3 `[building_4, building_8]`**, giảm độ lệch chuẩn điểm số giữa các fold từ **`1.175` xuống `0.283`** (`-75.9%`).
2. **Tập Dev 30 Ngày Chuẩn (`18×30d Dev = 6 Buildings × 3 Climates [denver, fairbanks, phoenix]`, `8,640` bước/kịch bản = `155,520` bước) & `30×30d Full Dev` (`259,200` bước):**
   - Bắt buộc dùng chân trời `30d` để kiểm tra hiện tượng trôi trạng thái khối nhiệt và lỗi khóa ngưỡng tuần `2–4` (vốn vô hình trên `7d`).
3. **Tập Kiểm định Ngoại lai Không Nhìn Thấy (`12×30d Unseen OOD Suite — ood_v4`, `103,680` bước):**
   - Xây dựng từ bộ sinh tòa nhà ngẫu nhiên hóa vật lý `DEFAULT_RANGES` (`74 – 139` zones, 2–3 tầng, độ dẫn tường/cửa sổ biến thiên rộng, bao gồm **2 tòa dùng `ASHP` không bồn chứa** `oodv4_ashp_s930`, `oodv4_ashp_s940` và tòa nhiều phòng góc `oodv4_df_s950`).
4. **Ghép cặp Hạt giống Ngẫu nhiên Chung theo Từng Bước (`Per-Step Common Random Numbers — CRN`, commit `efb3d53`, `modal_ablation_crown.py`):**
   - Đồng bộ hóa chính xác chuỗi sự kiện cư trú ngẫu nhiên Poisson và nhiễu thời tiết ở mỗi bước $t$ giữa hai nhánh đối chứng, giúp phát hiện tin cậy các cải tiến cỡ $10^{-5}$ – $10^{-6}$ trên Normalized Cost mà không bị nhiễu Monte Carlo lấn át.

---

## 2. Bốn Trụ cột Phương pháp & Công thức Toán học Đã Kiểm chứng

### Trụ cột A: Kỹ thuật Dữ liệu Đa thế hệ, Neural World Model & Safe Offline RL (`tuandq2056` & `meoluoi`)

#### A.1. Chuỗi Tiến hóa 5 Thế hệ Dữ liệu (`docs/DATA_EVOLUTION_DEEP_INSIGHTS.md`, commit `b3c1931`)
| Thế hệ Dữ liệu | File / Script Chính & Commit | Quy mô & Thiết kế Kích thích | Phát hiện / Chỉ số Chất lượng Đã Kiểm chứng |
| :--- | :--- | :--- | :--- |
| **Gen 1 — `Data V1`** | `collect_data.py` (`66250f2`) | `45,000` bước RL (`15` kịch bản × `3,000` bước), nhiễu kích thích đồng thời đa kênh | **Thất bại nhận dạng:** Đa cộng tuyến nặng (`VIF >> 5`), bao phủ trạng thái hẹp, khiến mạng `17f` học nhầm tham số hình học tĩnh (`zone_ua_norm`) gây sụp đổ OOD trên `minneapolis`. |
| **Gen 2 — `Data V2` (Orthogonal Single-Axis)** | `collect_data_v2.py` (`223d6f6`, `4e922d6`) | `180,900` bước RL / `6.5M` mẫu nhiệt phòng; kích thích **đơn trục trực giao** + nhánh đối chứng `Counterfactual Δr` | Khử đa cộng tuyến xuống **`VIF ≈ 1.002`**; tăng tỷ số tín hiệu/nhiễu phần thưởng **`SNR = 12.1x – 16.9x`**; kiểm chứng mù trên `minneapolis` chứng minh bỏ đặc trưng tĩnh nâng `11f -> 17f` an toàn. |
| **Gen 3 — `Data V3` (18-Building Procedural)** | `collect_data_v3.py` (`0d3c22c`) | `18` tòa (`6` tòa gốc + `12` tòa tổng hợp procedural), `42` kịch bản, vector đặc trưng động học `18f` | Giảm **`-32.22%` Validation MAE** dự báo $\Delta T_{z}$ của `ThermalResidualResNet` so với `Data V2` trên tòa chưa từng thấy. |
| **Gen 4 — `Near-Optimal V3`** | `wm_lab/schema.py`, `collect_near_opt_v3.py` (`10dea55`) | Nhiễu tương quan thời gian **Ornstein-Uhlenbeck (`OU`, $\rho = 0.80$)** quanh quỹ đạo cận tối ưu `Crown`; vá lỗi lệch tên `VAV_*` vs `room_*` & `ep_last_state` | Giảm lỗi lệch ánh xạ phòng từ **`1.2470°C` xuống `1.19e-7°C`** và lỗi nhảy trạng thái nối episode từ **`6.48°C` xuống `0.0°C`**; **`100%`** mẫu nằm trong vùng sweet-spot (`mean Δτ = +0.0795`); tương quan Critic `H=24` tăng từ **`Pearson r = 0.7980` lên `0.8763`** (`denver_3` AWR đạt **`-15.763`**). |
| **Gen 5 — `SOTA Proc 7d` (Zero-Leakage UED)** | `collect_sota_data.py`, `audit_sota_data.py` (`733f05e`) | **`10` tòa procedural hoàn toàn mới (`seed >= 500`)** × **`18` dải thời tiết chưa dùng** = **`10,128,384` mẫu** (`0%` trùng tòa dev) | Vượt qua tuyệt đối **4/4 Cổng Kiểm định (`4/4 Audit Gates`)**: *(G1)* `0` rò rỉ tòa dev; *(G2)* `max VIF = 1.585 < 2.0`; *(G3)* `100%` quỹ đạo near-optimal; *(G4)* Pure-OOD `ΔT MAE = 0.0445°C`, thứ tự xếp hạng giá trị Bellman `Q` đạt **`Spearman rank = 1.000`**. |

#### A.2. Kiến trúc Safe Offline RL 2 Giai đoạn (`ThermalResidualResNet` + `DeepSetsWarpResiPActor`)
- **Vị trí mã nguồn:** `src/models/thermal_residual_net.py`, `src/models/warp_resip.py`, `src/training/train_stage1.py`, `src/training/train_stage2_iql.py` (commits `66250f2`, `9a093db`, `3639b0d`, `df29b50`).
- **Stage 1 — `ThermalResidualResNet`:** Dự báo phần dư biến thiên nhiệt độ phòng $\widehat{\Delta T}_{z,t+1}$ quanh mô hình RC vật lý từ đặc trưng động học không chứa định danh tĩnh tòa nhà (`11D -> 18D`).
- **Stage 2 — `DeepSetsWarpResiPActor` (Permutation-Invariant Residual Policy):**
  - Mã hóa tập các phòng có kích thước biến thiên $V$ bằng kiến trúc bất biến hoán vị `DeepSets` ($\phi(x_z)$ gộp qua `mean + max + quantile`), kết hợp biến đổi spline đơn điệu từng kênh **`RationalQuadraticWarp1D` (`ChannelAwareSplineWarp`)** để nắn mượt hành động cơ sở $a^{\text{base}}_t$:
    $$a_t = \Pi_{\mathcal{S}_{\tau}}\Big(a^{\text{base}}_t + \alpha_{\text{res}}\, f_{\theta}\big(\text{DeepSets}(\{s_{z,t}\}_{z=1}^V),\; s_{\text{plant},t}\big)\Big)$$
  - **Huấn luyện `IQL-AWR` với Lợi thế Đối chứng (`Counterfactual Advantage`, Wave 4, commit `9bd1236`):**
    - Thay phần thưởng thô $r_t$ (bị chi phối bởi thời tiết ngoài trời) bằng hiệu phần thưởng ghép cặp $\Delta r_t = r_t(\pi) - r_t(\pi_{\text{base}})$, loại bỏ **`99.58%` phương sai nhiễu thời tiết** và an toàn hơn **`5.8x`** so với Behavioral Cloning (`BC`) thuần túy.
  - **Ổn định hóa mượt thời gian `CAPS` (Conditioning for Action Policy Smoothness, Mysore et al., ICRA 2021)** + **Bỏ `LayerNorm` ở nhánh Actor theo `DAWN` (`Wave 2b Run 3b`, commit `49030f6`):** Khắc phục hiện tượng bão hòa biên residual (nâng biên độ đóng góp RL từ `+0.0001` lên **`+0.0077`**).
  - **Lá chắn Biên Mềm (`Soft-Margin Safety Shield`, tham chiếu Galesloot 2026, Wave 2b `Run 1 -> 5`):** Giới hạn biên can thiệp nhiệt độ phòng theo ngưỡng mềm $\tau_{\text{margin}} = 0.05$ (điểm tối ưu Pareto giữa `1e-6`, `0.05`, `0.15`, $\infty$).
- **Biến thể RL Không gian Tham số Nhân quả (`31D / 35D Causal Parameter-Space AWR / Param-IQL`, commits `70373f1`, `2af222b`, `a807bc4`):**
  - Điều chỉnh trực tiếp vector siêu tham số vật lý theo ngữ cảnh khí hậu thay vì ghi đè lệnh cơ cấu chấp hành thô, giữ trọn bảo toàn vật lý ở tầng dưới (`-12.6006`, `27/30` thắng ở `Smooth Base`; `-12.2673`, **`0.00984` Public LB** trên `NextGen + RL v3`).

---

### Trụ cột B: Điều khiển Vật lý Grey-Box Thích nghi 7 Tầng & Cảm biến Cư trú Nhân quả (`dphongn`, `meoluoi`, `tuandq2056`)

#### B.1. Tiến trình Kiến trúc từ `NextGen Physics Base` $\rightarrow$ `Apex v2` $\rightarrow$ `Crown v4/v5/v6/v7` $\rightarrow$ `CleanV3 × Crown`
- **Vị trí mã nguồn chính:**
  - `src/policies/nextgen_physics_base.py` (`NextGenPhysicsBasePolicy`, commits `b7f9b87`, `2c8ad2f`)
  - `src/policies/nextgen_apex_hybrid.py` (`NextGenApexHybridPolicy`, commits `01141b0`, `26b4fb2`, `c59e8ce`)
  - `src/policies/nextgen_crown_v4.py` (`NextGenCrownV4Policy`, commits `202829f`, `0bc926f`)
  - `src/policies/nextgen_crown_v5.py` (`NextGenCrownV5Policy`, commit `b6a6855`)
  - `src/policies/nextgen_crown_v6.py` (`NextGenCrownV6Policy`, commit `c274ce9`)
  - `notebooks/crown_meo_30d/build_crown_meo_30d.py` & `experiment_logs/wave_crown_meo/` (`CleanV3 × Crown` $2^3$ Factorial, commits `1bdc853`, `c77797a`)

#### B.2. Bảy Cơ chế Vật lý & Thống kê Cốt lõi trong Dòng `Crown`
1. **Thả trôi Nồi hơi Thực sự Không Đốt (`True Zero-Burner Free-Coasting at 310 K`, `NextGen Arm 4`, `nextgen_physics_base.py`):**
   - Phát hiện lỗi ở baseline cũ đặt $T_{\text{hw,sp}} = 315\text{ K}$ khi nghỉ khiến nồi hơi vẫn đốt bù thất thoát vỏ bồn. Hạ điểm đặt nghỉ xuống sàn phần cứng **`310.0 K`** kết hợp ngắt bơm khi tổng cầu sưởi $\sum_z Q_{\text{reh},z} = 0$, triệt tiêu hoàn toàn gas rò rỉ ban đêm/mùa hè.
2. **Đường cong Làm mát Sớm Đối xứng Hermite (`Symmetric Cubic Hermite Pre-Cooling`, `NextGen Arm 5`):**
   - Trong khung điện rẻ trước đỉnh nắng/TOU (`precool_window_h = 3.5h`), dịch chuyển mượt trần làm mát theo đa thức bậc ba không giật đạo hàm hai đầu:
     $$s(p) = 3p^2 - 2p^3, \quad p \in [0, 1]$$
   - Tránh xung tải quạt/dàn lạnh đột ngột lúc kích hoạt; đưa `NextGen Arm 5` đạt **`-12.2830`** (`+0.4593` so với Old Base trên `7d`), **`-72.0519`** (`6/6` thắng tuyệt đối trên `30d`) và **`0.00984` Public LB**.
3. **Biên An toàn Lạnh Bất đối xứng & Xác suất Phòng trống Poisson (`Poisson-Safe Apex v2`, `nextgen_apex_hybrid.py`):**
   - **Asymmetric Cold-Safe Margin:** Chỉ nâng sàn sưởi $\underline{T}_{z}$ thêm $\delta_{\text{low}} \in [0.032, 0.080]\text{ K}$ khi $T_{\text{out}} \ge 14.0^\circ\text{C}$ (tắt ở khí hậu lạnh để không tốn gas), lật ngược kết quả ở `Fairbanks` từ **`-0.0146` sang `+0.1158`**.
   - **Poisson Occupancy-Gated Vacancy (`_vacancy_Thresholds`):** Trong trình mô phỏng, mỗi cá nhân có xác suất phát tín hiệu chuyển động trong mỗi bước 5 phút là $1/36$. Với phòng có $m$ người độc lập sau $k$ bước không phát hiện chuyển động, xác suất báo nhầm phòng trống là:
     $$P_{\text{false\_vac}}(k, m) = \left(\frac{35}{36}\right)^{m \cdot k}$$
     Ở ngưỡng tĩnh cũ `1.5h` ($k=18$), phòng 1 người có xác suất cắt nhiệt nhầm rất cao; nhưng với phòng đông người ước lượng $\hat{m} \ge 6$ (`<50` occ group), ngay tại `0.50h` ($k=6$), $(35/36)^{36} \approx 36.3\%$ mỗi cửa sổ và tích lũy theo chu kỳ kiểm định hạ tỷ lệ cắt nhầm cả ngày từ **`5.0%/ngày` xuống `0.24%/ngày`**, cứu riêng kịch bản `building_7 / phoenix_3` **`+0.4565`** điểm thưởng (`2016s mean = -12.2322`, dương trên cả `5/5` vùng khí hậu).
4. **Nhận dạng Nhiệt Trực tuyến RLS Phân nhóm `CtrlY` + Tiên nghiệm Hình học Ngày 1–2 (`Crown v4`, `nextgen_crown_v4.py`):**
   - Khởi tạo tổng nhiệt dung hữu hiệu tòa nhà trong 2 ngày đầu chưa hội tụ RLS bằng công thức diện tích sàn – chu vi:
     $$C_{\text{tot}} = \sum_{z=1}^{V} \Big(3800\, A_z + 21000\sqrt{A_z}\Big) \quad [\text{J/K}]$$
   - Bộ ước lượng Bình phương Tối thiểu Đệ quy (`8-Feature Online RLS` với hệ số quên $\lambda_{\text{rls}}$) tách nhóm phòng theo hướng nắng/tải điều khiển (`CtrlY`), kẹp hệ số khớp nối nước nóng `theta[:, 5] = 0.80` để chống suy biến ma trận hiệp phương sai khi van đóng, kết hợp **Bộ quy hoạch 5 bước có Lá chắn (`5-Step Shielded MPC` trên nhiệt độ nước nóng + TOU/Carbon/Pump chính xác + Bộ phân loại trực tuyến `Boiler` vs `ASHP`)** $\rightarrow$ đạt **`0.00971` Public LB** với tốc độ **`6.70 ms/step`**.
5. **Căn chỉnh Khởi động Sáng theo Trễ Quan sát `05:55 AM` (`Crown v5`, `H1b`, `nextgen_crown_v5.py`):**
   - Do `observation_delay = 1`, trạng thái nhiệt lúc `06:00` thực chất phản ánh hành động bước `05:55`. Kích hoạt điểm đặt tiện nghi sớm 1 bước lúc `05:55` có điều kiện cổng lạnh $T_{\text{out}} < 8.0^\circ\text{C}$ giúp triệt tiêu gai phạt đầu giờ sáng (`+0.01036` trên các kịch bản lạnh, `4W/0L`).
6. **Cảm biến Rời phòng Nhân quả Căn chỉnh Trễ dựa trên Cân bằng Nhiệt $+70\text{ W}$ (`Causal Lag-Aligned Thermal OccSense`, `Crown v6`, `nextgen_crown_v6.py`):**
   - Khi tổng số người báo cáo của tòa nhà giảm đúng $\Delta N = -1$ (hoặc $\Delta N \le -2$ khi mở rộng sang `H1` của `CleanV3`), đối chiếu bước nhảy phần dư công suất nhiệt phòng sau khi trừ tải nền để định vị chính xác người vừa rời khỏi phòng nào dựa trên dấu vân tay sinh nhiệt cơ thể **`+70 W/người`**:
     - Điều kiện hiệu chuẩn khắt khe: `SNR > 8 * MAD`, `best > 3 * second_best`, số mẫu tích lũy tối thiểu **`occ_min_samples = 8`**, bảo toàn tổng `sum(credit) == moved`, kèm cầu chì tự ngắt vĩnh viễn `_occ_sense_dead = True` nếu phát hiện bất thường.
     - Khi xác nhận phòng đã thực sự trống vào buổi chiều, nới dải tiện nghi phòng đó (bản `Crown v6`: **`-3.0 K / +10.0 K`**; bản `Crown v7 OccRelax6`: nâng biên lạnh lên **`-6.0 K / +10.0 K`**).
   - Đưa `Crown v6` lên **`-9.6974`** trên Fold-1 OOF (`+0.0252`/kịch bản so với `Crown v4`, `9W/1T/0L`) và đạt **`0.00958` Public LB**; bản `Crown v7 OccRelax6` giảm tiếp **`124.14 kWh` khí đốt** trên `30×30d` (`7W/23T/0L`).
7. **Tương tác Phi cộng tính `H3 × H4` trong Thiết kế Giai thừa $2^3$ (`CleanV3 × Crown`, commits `53a5245`, `1bdc853`, `c77797a`):**
   - Ba cơ chế sạch từ kiểm toán `CleanV3` ghép vào nền `Crown v7`:
     - **`H1` (`Multi-Mover OccSense`, `moved >= 2`):** Cho phép phân bổ tín hiệu rời phòng khi có nhiều người rời đồng thời theo tỷ lệ phần dư nhiệt dương.
     - **`H3` (`Flow-Weighted Return Air Mixing`):** Thay trung bình cộng nhiệt độ phòng bằng trung bình có trọng số lưu lượng VAV thực tế khớp với bản vá simulator `1fb7560`.
     - **`H4` (`Sub-Zero Cold Morning Pre-Conditioning`):** Tăng cường tiền gia nhiệt có kiểm soát khi buổi sáng băng giá sâu ($T_{\text{out}} < -5^\circ\text{C}$).
   - **Phát hiện khoa học quan trọng ($2^3$ Full Factorial trên `30×30d = 259,200` bước):** Khi bật `H3` một mình (`05_h3`), điểm số **xấu đi nhẹ (`-0.916e-6`, `5W/18T/7L`)** vì nhiệt độ gió hồi ước lượng chính xác hơn làm lộ mức thiếu nhiệt thực ở các phòng lạnh mà bộ tiền gia nhiệt cũ chưa kịp bù; nhưng khi **kết hợp `H3 + H4` (`07_h34`)**, hai cơ chế cộng hưởng phi tuyến tạo mức cải thiện **`+13.972e-6` (`5W/25T/0L`, `0` kịch bản thua)**, đưa cả **`07_h34` (`0.0066471258`)** và **`01_full6` (`0.0066480194`)** đạt kỷ lục nhánh `Crown` là **`0.00957` Public LB**!

---

### Trụ cột C: Quy hoạch Lưới Đóng 3 Chiều với Quan sát Viên 2 Nút Nhiệt (`TwoNodeDispatchPolicy` — `meoluoi`)

- **Vị trí mã nguồn & báo cáo kiểm chứng:**
  - `experiment_logs/exp_two_node_dispatch_20261212/code/two_node_dispatch.py` (`TwoNodeDispatchPolicy`)
  - `experiment_logs/exp_two_node_dispatch_20261212/submissions/submission_two_node_dispatch_00931.ipynb` (Kaggle `ref 59740050`, **`0.00931` Public LB**)
  - `experiment_logs/exp_two_node_dispatch_20261212/reports/BAO_CAO_CHI_TIET_TWO_NODE_DISPATCH.md`, `GIAI_TRINH_THAM_SO_VA_ABLATION.md`, `TONG_HOP_INSIGHT_VA_LICH_SU_WAVE.md` (commits `bbe968d`, `02a4fba`, `e3ec6bc`).
- **Nguồn gốc kế thừa & Nâng cấp của nhóm (Provenance):**
  - Kế thừa khung kiến trúc quan sát 2 nút nhiệt + quy hoạch lưới đóng 3 chiều `(Pressure × SAT × Recirc)` từ notebook công khai `HeatBalanceDispatchPolicy` của tác giả `nmindui` (`0.00953` Public LB).
  - Nhóm thiết kế và tích hợp toàn bộ hệ nâng cấp vật lý – kinh tế học của dự án (kéo điểm Public LB giảm sâu từ `0.00953` công khai / `0.00957` `Crown×CleanV3` xuống **`0.00931` Public LB**, giảm thêm **`-2.31%`** so với `0.00953` và **`-2.72%`** so với `0.00957`):
    1. Tỷ số chi phí điện/khí đốt biến thiên thời gian thực theo **biểu giá TOU mùa đông/mùa hè + Cường độ Carbon theo giờ + Công suất bơm thủy lực**.
    2. **Bộ nhận diện trực tuyến `Boiler` vs `ASHP` không nhãn** + mô hình hiệu suất bơm nhiệt `COP(OAT)` để tự động tắt tích nhiệt bồn ảo trên tòa `ASHP`.
    3. **Cổng hủy tiền gia nhiệt ngày nghỉ (`comfort_mode_soon` Holiday Abort):** Ngăn đốt nồi hơi lúc rạng sáng thứ Hai/ngày lễ không làm việc.
    4. **Chế độ tiền nạp lạnh sâu (`Cold Precharge` khi $T_{\text{out}} < -5^\circ\text{C}$)** và đường cong phạt tiện nghi bậc 1–bậc 2 chính xác hệ số `5.0 K`.
    5. **Mở rộng lưới mịn `14` mức nhiệt độ gió cấp (`14-pt SAT Grid`)** trong tổng lưới **`9 Pressure × 14 SAT × 4 Recirc = 504` tổ hợp/AHU/bước**.
    6. **Cảm biến rời phòng đa người `1..6` (`Multi-Occupant Thermal Departure Calibration`)** với biên mở khóa mạnh **`-7.0 K / +10.5 K`** và cơ chế **dẫn dắt khởi động thích nghi theo phân vị `q90` (`Adaptive q90 Lead Time`)**.

#### C.1. Phương trình Quan sát Viên 2 Nút Nhiệt (`2-Node Air + Structural Mass Implicit Euler + NLMS`)
Mỗi phòng $z$ được mô hình hóa bởi **nút không khí nhanh** $T_{z,t}$ và **nút khối nhiệt kết cấu ẩn (tường/sàn bê tông)** $T_{m,z,t}$ giải bằng lược đồ **Euler Ẩn (`Implicit Euler`)** ổn định vô điều kiện ở bước $\Delta t = 300\text{ s}$:
$$C_{a,z}\frac{T_{z,t+1} - T_{z,t}}{\Delta t} = G_{\text{out},z}(T_{\text{out},t} - T_{z,t+1}) + G_{m,z}(T_{m,z,t+1} - T_{z,t+1}) + \dot{m}_{z,t} c_p (T_{\text{in},z,t} - T_{z,t+1}) + Q_{\text{int},z,t}$$
$$C_{m,z}\frac{T_{m,z,t+1} - T_{m,z,t}}{\Delta t} = G_{m,z}(T_{z,t+1} - T_{m,z,t+1})$$
Các độ dẫn nhiệt hữu hiệu và tải nội sinh được cập nhật trực tuyến mỗi bước bằng thuật toán **Normalized Least Mean Squares (`NLMS`)** có chiếu miền vật lý dương, giúp nắm bắt hiệu ứng "trả nhiệt chậm" của khối bê tông suốt các tuần `2–4`.

#### C.2. Quy hoạch Nghiệm Đóng trên Lưới 3 Chiều (`9 × 14 × 4 = 504-Point Joint Closed-Form Dispatch`)
- Thay vì chọn áp suất ống gió $p_{\text{st},k}$, nhiệt độ gió cấp $T_{\text{sup,sp},k}$ và tỷ lệ gió hồi $u_{\text{rec},k}$ theo các quy tắc tách rời tuần tự (vốn làm các vòng điều khiển đánh nhau: hạ áp suất quạt quá thấp khiến VAV thiếu lưu lượng phải đốt thêm gas reheat, hoặc mở gió tươi sai điểm sương), bộ điều khiển lượng hóa **vector hóa bằng NumPy thuần** toàn bộ `504` ứng viên $(p_{\text{st}}, T_{\text{sup,sp}}, u_{\text{rec}}) \in \mathcal{G}_9 \times \mathcal{G}_{14} \times \mathcal{G}_4$ cho từng AHU:
  1. Với mỗi bộ ba ứng viên, giải nghiệm đóng trạng thái cân bằng VAV lưu lượng $\dot{m}_{z}$, công suất dàn lạnh AHU $Q_{\text{cool},k}$, công suất quạt $P_{\text{fan},k}(p_{\text{st}}, \dot{m})$, công suất sưởi lại từng phòng $Q_{\text{reh},z}$ và nhiệt độ phòng bước kế tiếp $\widehat{T}_{z,t+1}$ qua mô hình 2 nút Euler ẩn.
  2. Tính trực tiếp hàm chi phí tổng hợp khớp với hàm mục tiêu cuộc thi (gồm chi phí điện quạt + máy lạnh + bơm, chi phí gas/điện nước nóng quy đổi qua hiệu suất $\eta_{\text{boiler}}$ hoặc $\text{COP}_{\text{ASHP}}(T_{\text{out}})$, trọng số TOU + Carbon tức thời, phạt vi phạm tiện nghi bậc 1–bậc 2 `5.0 K`, và số hạng giảm chấn chống giật hành động).
  3. Chọn nghiệm tối ưu toàn cục $(p_{\text{st}}^\star, T_{\text{sup,sp}}^\star, u_{\text{rec}}^\star) = \arg\min_{g \in \mathcal{G}_{504}} \mathcal{J}_k(g)$ với chi phí tính toán chỉ **`2.68 ms/step`** trên tập dev (`4.33 ms/step` trên các tòa OOD lớn tới `139` phòng), không cần bất kỳ thư viện giải quy hoạch phi tuyến hay GPU nào.

---

### Trụ cột D: Học Tăng cường Phân tầng Theo Pha (`SMDP Options PPO v4/v5`) & Mô hình Thế giới Phả hệ Phòng (`ZoneWorldModel + DPC`) (`tuandq2056`, `dphongn`, `meoluoi`)

#### D.1. Kiến trúc `Phase-Factored SMDP Options PPO v4/v5`
- **Vị trí mã nguồn:** `src/smdp/` & các notebook huấn luyện/đánh giá Kaggle `notebooks/run_hierarchical_ppo_crown_v6_kaggle.ipynb` (`INLINE_RL_WEIGHTS` Pure-NumPy inference, commits `f8abb39`, `0dbf2ec`, `b6a6855`, `20405ba`, `efb3d53`, `3a47bc7`, `32b619a`, `1774495`).
- **Thiết kế:** Chia ngày vận hành `288` bước thành các **Option gắn với pha vật lý của tòa nhà** (`Night Coast`, `Morning Pre-Heat`, `Occupied Morning`, `TOU Peak Pre-Cool / Coast`, `Evening Setback`). Tại đầu mỗi pha $\tau_m$, chính sách cấp cao chọn vector điều chỉnh tham số vật lý của bộ điều khiển `Crown` (`539` tham số ở `v4` $\rightarrow$ `1,369` tham số mạng gọn ở `v5`).
- **Ba phát hiện toán học & kỹ thuật quan trọng trong `SMDP v4 -> v5`:**
  1. **Nợ Nhiệt Liên-Option (`Inter-Option Thermal Debt`, `dphongn` phát hiện ở commits `0dbf2ec`, `b6a6855`):** Ở `SMDP v4` ban đầu, hệ số chiết khấu liên-option đặt $\gamma_{\text{opt}} = 0.20$ cùng mỏ neo `sigmoid(-3) = 0.04743` khiến Option `O2` (tiết kiệm điện buổi trưa/chiều) trục lợi ngắn hạn bằng cách để bồn nước/khối nhà nguội kiệt rồi đẩy "nợ nhiệt" sang Option kế tiếp chịu phạt; **`96.8% – 99.8%`** tổn thất của `O2` đến từ lỗi thiển cận này. Khắc phục bằng **`gamma_opt = 1.0`** (bảo toàn tổng thưởng cả ngày) và **`zero_anchor_relax = True`** (`Δ = 0` tại khởi tạo).
  2. **Tích phân Cầu phương `7-Point Gauss-Hermite` + `GePPO` + `ARX Dynamic Control Barrier` (`tuandq2056`, commits `706f750`, `efb3d53`):** Kết hợp ghép cặp `Per-Step CRN` với tích phân xác suất `7-pt Gauss-Hermite` giảm phương sai gradient chính sách và rào chắn động học `ARX` cùng cổng **`Zero-Comfort-Debt Gate`** (`3a47bc7`).
  3. **Kỷ lục OOF 7 Ngày & Bài học Quá khớp Chân trời (`7d -> 30d Horizon Overfit`):** `Crown v6 + SMDP v5` lập kỷ lục điểm Fold-1 OOF 7 ngày cao nhất toàn dự án **`-9.6949`** (`+0.0025` so với `Crown v6`, `8W/2L`, `worst_d = -0.00083`), nhưng trên Kaggle Public LB `30d` đạt **`0.00960`** (kém nhẹ `0.00958` của `Crown v6` thuần vật lý; bản anti-overfit `efb3d53` của `meoluoi` đạt **`0.00959`**) — chứng minh RL học trên cửa sổ `7d` dễ tối ưu quá sát trạng thái tuần 1 mà thiếu biên an toàn cho sự tích lũy nhiệt tuần `2–4`.

#### D.2. Mô hình Thế giới Mức Phòng (`ZoneWorldModel`) & `Differentiable Predictive Control (DPC)`
- **Vị trí mã nguồn:** `wm_lab/` (`REPORT_DATA_V3_AND_WM.md`, commits `4c5d38c`, `396d66c`, `10dea55`, `f23a1df`).
- **Độ chính xác dự báo:** `ZoneWorldModel` đạt sai số dự báo mở vòng `12` bước (`1` giờ) **`12-step MAE = 0.1958°C`**, hệ số xác định năng lượng **`Energy R² = 0.960`**.
- **Kết quả âm định lượng của `Gnu-RL Imitation + DPC`:** Khi đóng vòng điều khiển trực tiếp qua gradient của mạng (`DPC`), tổng thưởng sụp đổ xuống **`-399.641`** (so với **`-12.204`** của `Crown` trên cùng tập kiểm thử). Nguyên nhân gốc rễ được chứng minh gồm 2 cơ chế: *(i)* sai số 1 bước của mạng nơ-ron (`0.114°C`) vẫn lớn gấp **`10x–25x`** so với bộ lọc vật lý trực tuyến `2R2C / NLMS` (`0.004–0.011°C`) vốn hiệu chỉnh liên tục theo từng phòng; *(ii)* tầng gộp trung bình `mean-pool` qua các phòng che mờ vi phạm nhiệt cục bộ ở 1–2 phòng góc (*corner-zone masking*), khiến gradient DPC hy sinh phòng góc để hạ công suất AHU.

---

## 3. Hệ thống Bảng Số liệu Thực nghiệm Đã Kiểm chứng

### Bảng 3.1. Chuỗi Safe Offline RL (`Wave 0 -> Wave 7b`, Tập Dev `30` Kịch bản `7d` & Kiểm chứng `30d`)
| Wave / Biến thể | Commit / Tác giả | Cơ chế Kỹ thuật Cốt lõi | Điểm Nội bộ (`7d` Mean $R_{\text{ep}}$ $\uparrow$) | Thống kê `W/T/L` hoặc Đa Hạt giống | Public LB ($J$ $\downarrow$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Heuristic Baseline (`Daniel Wu` / Starter)** | `3bb6c32` | Quy tắc cố định theo lịch, không thích nghi | `-5.1200` *(chuẩn Wave 0–7)* | — | `~0.01000` |
| **Wave 1 (`ThermalResNet + DeepSets Warp IQL`)** | `bc624f8` (`tuandq2056`, `dphongn`) | `11D` Stage 1 + DeepSets Actor + Hard Shield | `-4.9062` | Thắng đều 3 Fold | `0.00997` |
| **Wave 2b `Run 4a` (Pareto Soft-Margin + DAWN)** | `3639b0d`, `49030f6` (`meoluoi`) | `ChannelAwareSplineWarp` + Bỏ Actor `LayerNorm` + `Soft-Margin = 0.05` | `-4.9018` *(pilot)* | Tăng biên RL `+0.0001 -> +0.0077` | `0.00998` |
| **Wave 3 `Run 6b` (`S1 + S2` MRO Verified)** | `df29b50` (`meoluoi`) | Đồng bộ chuẩn hóa `Stage 1 + Stage 2` (`MRO diff = 0`) | `-4.8954` | Thắng toàn bộ 3 Fold | `0.00997` |
| **Wave 4 (`Counterfactual Δr` Advantage)** | `9bd1236` (`meoluoi`) | Huấn luyện trên $\Delta r = r(\pi)-r(\pi_{\text{base}})$ | `-4.8891` | Khử `99.58%` nhiễu thời tiết; an toàn hơn BC `5.8x` | `Not Submitted (Internal Gate)` |
| **Wave 5–6 (`LOOCV-6` × `3-Seed` + `EPI`)** | `d18c448` (`meoluoi`) | Kiểm định Leave-One-Building-Out 6 tòa × 3 seed + Extrinsic Probe | `-4.8834 ± 0.0005` | Bỏ `EPI` làm mất `-16.6%` mức tăng | `Not Submitted (Internal Gate)` |
| **Wave 7b (`wateronly_tau60`)** | `6e3574a` (`meoluoi`) | Ràng buộc RL chỉ điều biến kênh nước nóng ($\tau=60$) | **`-4.8778`** | `17W / 13T / 0L` (`7d`); **`6/6` thắng `30d`** | `Not Submitted (Internal Gate)` |

*(Lưu ý quy chiếu: Các Wave 0–7b đánh giá trên thang điểm chuẩn hóa sớm quanh `-4.88` đến `-5.12`; từ nhánh `Smooth Base / NextGen` trở đi sau khi đồng bộ toàn bộ bản vá `Boiler(energy_balance=True)` + `airflow return mixing` trên bộ `30` kịch bản `2,016` bước, thang tổng thưởng `7d` là quanh `-12.74` $\rightarrow$ `-12.20` trên toàn `30` kịch bản và `-9.72` $\rightarrow$ `-9.69` trên Fold-1 `[building_1, building_7]`).*

### Bảng 3.2. Tiến hóa Nhánh Vật lý Thích nghi (`Old Base -> NextGen -> Apex v2 -> Crown v4/v5/v6`)
| Phiên bản / Mô-đun | File / Commit Chính | Nâng cấp Vật lý & Thống kê | Điểm Nội bộ (`7d` $R_{\text{ep}}$ $\uparrow$) | Điểm `30d` / OOF Đối chứng | Public LB ($J$ $\downarrow$) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Patched Base (`post-1a2ec6b`)** | `1a2ec6b`, `1fb7560` | Base sau bản vá bảo toàn năng lượng Boiler & trộn gió theo lưu lượng | `-12.7423` (`30` scens) | `30d` mean: `-74.5880` (`6` bldgs) | `~0.01005` |
| **Smooth Base + `31D Param-AWR`** | `70373f1`, `2af222b` (`dphongn`) | Sửa lỗi cập nhật RLS kép + RL điều biến 31 tham số vật lý | `-12.6006` (`30` scens) | `27/30` kịch bản thắng | `Not Submitted (Merged -> Arm 5)` |
| **`NextGen Arm 5` (`nextgen_physics_base.py`)** | `b7f9b87`, `2c8ad2f` (`dphongn`) | Lưới `91-pt` SAT/Econ + `atan2` clock + **`310 K` Free-Coast** + **Hermite $3p^2-2p^3$** | `-12.2830` (`+0.4593`) | `30d` mean: **`-72.0519`** (`6/6` thắng) | `0.00984` |
| **`NextGen + RL v3` (`35D Param-IQL`)** | `a807bc4`..`5e404d7` (`dphongn`) | `Param-IQL` 35 chiều đồng bộ tọa độ với `NextGen Arm 5` | `-12.2673` (`+0.0157`) | Cải thiện nhẹ trên `7d` | `0.00984` |
| **`Poisson-Safe Apex v2` (`nextgen_apex_hybrid.py`)** | `01141b0`, `26b4fb2` (`dphongn`) | Biên lạnh bất đối xứng `OAT >= 14°C` + Phòng trống **Poisson `0.24%/ngày`** | **`-12.2322`** (`+0.0508`) | Dương cả `5/5` khí hậu (`Fairbanks +0.1158`, `B7/phx +0.4565`) | `Not Submitted (Merged -> Crown v4)` |
| **`NextGen Crown v4` (`nextgen_crown_v4.py`)** | `202829f`, `0bc926f` (`dphongn`, `meoluoi`, `tuandq2056`) | Hợp nhất `Apex` + `Boost 1..4` (TOU/Carbon/Pump, `Boiler/ASHP`, `CtrlY` RLS, tiên nghiệm $C_{\text{tot}}$, `theta[:,5]=0.80`, `5-Step MPC`, `262 K`) | Fold-1 OOF: `-9.7226` | Tốc độ suy luận **`6.70 ms/step`** | `0.00971` |
| **`NextGen Crown v5` (`nextgen_crown_v5.py`)** | `b6a6855` (`dphongn`) | Căn chỉnh khởi động `05:55 AM` theo `observation_delay=1` cổng `OAT < 8°C` (`H1b`) | `+0.01036` *(kịch bản lạnh)* | `4W / 0L` trên nhóm khí hậu lạnh | `Not Submitted (Merged -> Crown v6)` |
| **`NextGen Crown v6` (`nextgen_crown_v6.py`)** | `c274ce9` (`dphongn`) | **`Causal Lag-Aligned Thermal OccSense`** (`+70 W`, `SNR>8*MAD`, `occ_min_samples=8`, `-3/+10 K`) | Fold-1 OOF: **`-9.6974`** | `+0.0252`/scen vs `Crown v4` (`9W/1T/0L`) | **`0.00958`** |
| **`Crown v6 + SMDP v5` (Best OOF RL)** | `1774495`, `7d1446a` (`dphongn`, `tuandq2056`) | Hierarchical Phase-Factored PPO (`1,369` params, `gamma_opt=1.0`, `INLINE_RL_WEIGHTS`) | Fold-1 OOF: **`-9.6949`** | `+0.0025` vs `Crown v6` (`8W/2L`, `worst=-0.00083`) | `0.00960` *(overfit 7d->30d)* |
| **`Crown v6 + SMDP v5` (`efb3d53` Anti-Overfit)** | `e9a889d` (`meoluoi`, `tuandq2056`) | `Per-Step CRN + 7-pt Gauss-Hermite + GePPO` chính quy hóa mạnh | Cải thiện CRN ổn định | Giảm khoảng cách `7d -> 30d` | `0.00959` |

### Bảng 3.3. Thiết kế Giai thừa Đầy đủ $2^3$ Trên `30×30d` (`259,200` Bước/Nhánh): Cộng hưởng Phi tuyến `CleanV3 × Crown`
*(Nguồn gốc: `experiment_logs/wave_crown_meo/30d/comparison/ranking.csv` & `effects.csv`, commits `1bdc853`, `c77797a` — đánh giá trên toàn bộ `30` kịch bản × `30` ngày = `259,200` bước CRN; thước đo `Mean Normalized Cost` $J_{30\text{d}} \downarrow$).*

| Mã Nhánh | Tổ hợp Cơ chế (`Base = Crown v7 OccRelax6`) | Mean `30d` Cost ($J_{30\text{d}}$ $\downarrow$) | $\Delta J$ vs `00_base6` ($\times 10^{-6}$, dương = tốt hơn) | `W / T / L` (trên `30` kịch bản `30d`) | Public LB ($J$ $\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `00_base_crown_v6` *(tham chiếu trước v7)* | `Crown v6` gốc (`occ_release_cold_k = 3.0 K`) | `0.0066620636` | `-1.882` *(kém `00_base6`)* | `0W / 23T / 7L` vs `00_base6` | `0.00958` |
| `00_base6` (`Crown v7 OccRelax6`) | Nâng biên xả lạnh chiều `3.0 -> 6.0 K` (`-124.14 kWh` gas) | `0.0066601819` | `0.000` *(mốc chuẩn)* | — | `Not Submitted (Base Arm)` |
| `02_h1` | `+ H1` (`Multi-mover OccSense moved >= 2`) | `0.0066611398` | `-0.958` | `4W / 20T / 6L` | `Not Submitted (Ablation Arm)` |
| `05_h3` | `+ H3` (`Flow-weighted return air` đơn lẻ) | `0.0066610975` | `-0.916` | `5W / 18T / 7L` | `Not Submitted (Ablation Arm)` |
| `06_h4` | `+ H4` (`Sub-zero OAT <-5°C morning precond` đơn lẻ) | `0.0066477174` | `+12.465` | `5W / 25T / 0L` | `Not Submitted (Ablation Arm)` |
| `03_h13` | `+ H1 + H3` (thiếu `H4` bù lạnh sáng) | `0.0066619866` | `-1.805` | `6W / 14T / 10L` | `Not Submitted (Ablation Arm)` |
| `04_h14` | `+ H1 + H4` (thiếu `H3` trộn gió theo lưu lượng) | `0.0066494193` | `+10.763` | `8W / 18T / 4L` | `0.00959` |
| `08_full3` | `+ H1 + H3 + H4` nhưng giữ `occ_release_cold_k = 3.0 K` | `0.0066499409` | `+10.241` | `7W / 16T / 7L` | `0.00959` |
| **`01_full6`** | **`+ H1 + H3 + H4` trên nền `OccRelax6` (`6.0 K`)** | **`0.0066480194`** | **`+12.163`** | **`9W / 17T / 4L`** | **`0.00957`** |
| **`07_h34` (Optimal Synergy)** | **`+ H3 + H4` trên nền `OccRelax6` (`6.0 K`)** | **`0.0066471258`** | **`+13.056`** *(vs `00_base6`; `+13.972` vs `05_h3`)* | **`5W / 25T / 0L` (`0` thua!)** | **`0.00957`** |

*(Ghi chú nhất quán nội bộ – LB: Cả 4 điểm nộp Kaggle LB của bảng giai thừa này — `04_h14 = 0.00959`, `08_full3 = 0.00959`, `01_full6 = 0.00957`, `07_h34 = 0.00957` — xếp hạng **trùng khớp tuyệt đối 100%** với thứ tự `Mean 30d CRN Cost` nội bộ!)*

### Bảng 3.4. Đột phá Quy hoạch Lưới Đóng 3 Chiều 2 Nút Nhiệt (`TwoNodeDispatchPolicy`, `0.00931` Public LB)
*(Nguồn gốc: `experiment_logs/exp_two_node_dispatch_20261212/reports/BAO_CAO_CHI_TIET_TWO_NODE_DISPATCH.md` & `GIAI_TRINH_THAM_SO_VA_ABLATION.md`, commits `bbe968d`, `02a4fba`).*

#### (a) Đối chứng Ngang hàng trên `18×30d Dev` và `12×30d Unseen OOD` (`ood_v4`, gồm cả `ASHP`)
| Bộ điều khiển | `18×30d Dev` ($\Delta R_{\text{ep}}$/scen vs `Crown v6` $\uparrow$) | Tỷ lệ Thắng `18×30d Dev` | `12×30d Unseen OOD` ($\Delta R_{\text{ep}}$/scen vs `Crown v6` $\uparrow$) | Tỷ lệ Thắng `12×30d OOD` | Tốc độ Suy luận (`ms/step` $\downarrow$) | Public LB ($J$ $\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NextGen Crown v6`** | `0.00000` *(mốc chuẩn)* | — | `0.00000` *(mốc chuẩn)* | — | `~6.70 ms` | `0.00958` |
| **`CleanV3_Comp2` (`ref 59697638`)** | `+0.20419` | `15 / 18` | `+0.32619` | `10 / 12` | `~6.80 ms` | `0.00959` |
| **`CleanV3 × Crown 07_h34`** | Cải thiện `-0.22%` cost (`30×30d`) | `5W / 25T / 0L` | Tương thích `ASHP` | — | `~6.75 ms` | `0.00957` |
| **`TwoNodeDispatchPolicy` (`ref 59740050`)** | **`+1.20860`** | **`18 / 18` (`100%`)** | **`+0.76694`** | **`11 / 12` (`91.7%`)** | **`2.68 ms` (dev) / `4.33 ms` (OOD)** | **`0.00931`** |

#### (b) Giải phẫu Đóng góp Từng Thành phần (`144-Container Leave-One-Out Modal CRN Ablation` của `TwoNodeDispatchPolicy`)
*(Đánh giá bằng cách tắt từng mô-đun một trên cùng bộ `18×30d Dev` + `12×30d OOD`; Tổng $\Delta R_{\text{loss}}$ âm càng lớn chứng tỏ mô-đun bị tắt đóng góp dương càng quan trọng).*

| Thành phần Bị Loại bỏ (Leave-One-Out Variant) | Tổn thất Tổng Điểm Thưởng Khi Bắt Tắt (Đóng góp Ròng của Thành phần $\uparrow$) | Cơ chế Vật lý Giải thích |
| :--- | :---: | :--- |
| **Tắt Quy hoạch Áp suất Ống gió 3D (`No 3D Static Pressure Grid` $\rightarrow$ cố định 1 mức áp suất)** | **`+54.48` tổng điểm thưởng bị mất** *(thành phần quan trọng số 1)* | Áp suất quạt $p_{\text{st}}$ quyết định đồng thời điện năng quạt bậc 3 VÀ lưu lượng gió tối đa cấp tới VAV: giải đồng thời `(Pressure × SAT × Recirc)` ngăn hiện tượng quạt chạy thừa áp khi tải nhẹ hoặc thiếu áp ép VAV đốt gas reheat khi tải nặng. |
| **Tắt Nút Khối Nhiệt Kết cấu Thứ 2 (`2-Node -> 1-Node Air-Only Observer`)** | **`+9.65` tổng điểm thưởng bị mất** *(thành phần quan trọng số 2)* | Nút 1 chiều không thấy lượng nhiệt/lạnh tích trong bê tông sàn/tường, dẫn đến ước lượng sai tốc độ bật lại nhiệt độ phòng sau khi cắt quạt và dự báo hụt tải sưởi sáng hôm sau trên chuỗi 30 ngày. |
| **Tắt Lưới Tỷ lệ Gió hồi / Economizer Đồng thời (`No Joint Recirc Grid`)** | Đóng góp dương nhất quán trên các khí hậu chuyển mùa (`Denver`, `LA`) | Tối ưu đồng thời `u_rec` với `SAT` giúp tận dụng làm mát tự nhiên (`free cooling`) đúng thời điểm $T_{\text{out}} < T_{\text{ret}}$ mà không làm lạnh quá mức các phòng biên cần sưởi lại. |
| **Tắt Cảm biến Rời phòng Đa người `1..6` (`No Multi-Occ Departure Release -7/+10.5 K`)** | Đóng góp dương mạnh ở các tòa văn phòng tải nội sinh cao | Giải phóng sớm các phòng trống buổi chiều với biên mở rộng `-7.0/+10.5 K` cắt cả công suất quạt lẫn gas reheat cuối ngày. |
| **Tắt Nhận diện `Boiler/ASHP` & Tỷ số Giá TOU/Carbon/Pump** | Ngăn sụp đổ OOD trên 2 tòa `ASHP` (`oodv4_ashp_s930/s940`) & tiết kiệm chi phí giờ cao điểm | Không tích nhiệt ảo trên hệ `ASHP` không bồn và dịch chuyển tải điện khỏi đỉnh giá TOU `12:00–18:00`. |

---

## 4. Danh mục Toàn diện Kết quả Âm & Phân tích Cơ chế Thất bại (Negative Results & Failure Modes)

Đây là phần bắt buộc theo chuẩn NeurIPS để chứng minh chiều sâu khoa học và giải thích tại sao nhóm chuyển hướng kiến trúc:

| STT | Giả thuyết / Nhánh Thử nghiệm | Số liệu Thất bại Đã Kiểm chứng | Nguyên nhân Gốc rễ Vật lý / Thống kê & Quyết định Thiết kế |
| :---: | :--- | :--- | :--- |
| **N1** | **Offline RL Trực tiếp trên Hành động Thô (`TD3+BC symlog`, Wave đầu)** | Sụp đổ xuống **`-19.8996`** (tệ hơn baseline `~4x`) | Không gian hành động lai `>150` chiều có biên không đối xứng và ràng buộc cứng `T_sup = min(T_mix, T_sp)`; sai lệch ngoại suy Q-value ở các tổ hợp van chưa thấy đẩy hệ thống vào vùng vi phạm tiện nghi bậc 2. $\rightarrow$ Chuyển sang **Residual Policy có Safety Shield** và **Parameter-Space RL**. |
| **N2** | **Đặc trưng Tĩnh Tòa nhà trong Mạng Dự báo Nhiệt (`zone_ua_norm` trong `17f` trên `Data V1`)** | Quá khớp nặng trên `6` tòa train, sụp đổ trên kiểm thử mù `minneapolis` (`4e922d6`) | Với chỉ `6` tòa gốc, bất kỳ đặc trưng hình học tĩnh nào cũng trở thành "mã định danh tòa nhà" (`building ID memorization`). $\rightarrow$ Loại bỏ đặc trưng tĩnh nhận dạng, sinh `Data V2/V3/SOTA Proc 7d` kích thích trực giao (`VIF <= 1.585`). |
| **N3** | **Đóng vòng Trực tiếp Mô hình Thế giới Mạng Nơ-ron (`ZoneWorldModel + Gnu-RL / DPC`)** | Mở vòng rất tốt (`12-step MAE = 0.1958°C`, `Eng R² = 0.960`), nhưng đóng vòng DPC sụp đổ xuống **`-399.641`** vs `Crown -12.204` (`f23a1df`) | Hai nguyên nhân vật lý: *(1)* Sai số 1 bước của NN (`0.114°C`) lớn gấp **`10x–25x`** bộ lọc vật lý trực tuyến `2R2C/NLMS` (`0.004–0.011°C`); *(2)* Hàm mục tiêu gộp `mean-pool` che khuất vi phạm ở 1–2 phòng góc (*corner-zone masking*). $\rightarrow$ Khẳng định ưu thế của **Online Grey-Box Observer + Per-Zone Closed-Form Dispatch**. |
| **N4** | **Nợ Nhiệt Liên-Option trong `SMDP Options v4` ($\gamma_{\text{opt}} = 0.20$ + mỏ neo `sigmoid(-3)`)** | Option `O2` làm tụt điểm toàn cục; phân tích nhân quả (`0dbf2ec`) chỉ ra **`96.8% – 99.8%`** tổn thất do lệch chiết khấu & mỏ neo | Với $\gamma_{\text{opt}} = 0.20$, Option buổi trưa "vay nợ nhiệt" bằng cách tắt gia nhiệt sớm, hưởng trọn phần thưởng tiết kiệm điện tức thời và đẩy toàn bộ án phạt sụt nhiệt cho Option chiều/sáng hôm sau. $\rightarrow$ Sửa bằng **`gamma_opt = 1.0`** và **`zero_anchor_relax = True`**. |
| **N5** | **Khoảng cách Chân trời `7d -> 30d` của Hierarchical RL (`Crown v6 + SMDP v5`)** | Lập kỷ lục OOF `7d` **`-9.6949`** (`8W/2L` vs `Crown v6`), nhưng Public LB `30d` tụt từ **`0.00958` lên `0.00960`** (`1774495`) | Chính sách RL tinh chỉnh trên tập kịch bản `7d` tận dụng biên nhiệt sát giới hạn của tuần đầu tiên; sang tuần `2–4` khi thời tiết chuyển pha lạnh/nóng kéo dài và khối bê tông tích lũy độ lệch, biên mỏng này bị xuyên thủng. $\rightarrow$ Thúc đẩy bắt buộc kiểm chứng **`30×30d` + `12×30d OOD`**. |
| **N6** | **Hiện tượng Đảo chiều `7d WIN -> 30d LOSS` (`Exact Air` trong `Crown v7` & `BranchA tau_rev=0.45`)** | `Exact Air` thắng `7d` nhưng thua `30d` (`0.00960` LB); `BranchA_Final_v1` thắng tuần 1 nhưng sụp đổ nặng ở tuần `2–4` (`5bde726`, `4589337`) | Các ngưỡng khóa cứng hoặc xấp xỉ không khí tức thời không tính đến sự trôi trạng thái khối nhiệt chậm (`structural mass drift`) và sự thay đổi mẫu cư trú qua nhiều tuần lễ. $\rightarrow$ Thiết lập **Cổng Kỷ luật `Gate 1` (0-Submit nếu chưa thắng `30d` + `OOD`)**. |
| **N7** | **Tái thiết kế Từ đầu Không Kế thừa Cấu trúc (`BranchB_CleanSlate` & `02_WeatherCtrlY` & `cliff_tail`)** | `BranchB_CleanSlate` sụp xuống **`-7548.85`**; `02_WeatherCtrlY` (`+10m` slack) tốn thêm **`+229.23 kWh` gas** (`0W/27T/3L`); `cliff_tail` (`90` containers) âm ròng (`02a4fba`) | Bỏ qua cấu trúc bảo vệ biên phần cứng hoặc nới thời gian chờ dư thừa đều gây rò rỉ năng lượng tích lũy lớn trên `8,640` bước. |
| **N8** | **Điểm mù Phân vị `q90` ở Tòa Nhà Quá Nhiều Phòng Góc (`TwoNodeDispatchPolicy` trên `oodv4_df_s950/denver_1`)** | Kịch bản OOD duy nhất thua (`11/12` thắng, riêng `oodv4_df_s950/denver_1` thua **`-4.158`** điểm thưởng) | Cơ chế tính thời gian khởi động dẫn dắt theo phân vị `q90` (`lead_quantile = 0.90`) giúp lọc nhiễu tốt trên `95%` tòa nhà chuẩn, nhưng khi tòa nhà OOD có `>10%` số phòng là phòng góc mất nhiệt cực đoan trong đêm băng giá `Denver`, đuôi `10%` còn lại chưa kịp ấm lúc `06:00`. *(Hạn chế trung thực cho Section 6 Discussion & Future Work).* |

---

## 5. Kiểm toán Cơ sở Chọn Tham số & Độ phủ Ablation 4 Nhãn (4-Tag Parameter Audit)

Mọi siêu tham số cốt lõi của hai bộ điều khiển đỉnh cao (`CleanV3 × Crown 07_h34 / 01_full6` — `0.00957` LB, và `TwoNodeDispatchPolicy` — `0.00931` LB) đã được kiểm toán chặt chẽ, bao gồm **chiến dịch `226` container Modal CRN** (`modal_ablation_crown.py`, commit `c5f5845`: `136` container `7d` trong `crown_v6_group_a_all_canary8.csv` + `90` container `30d` trong `crown_v6_p3_30d_confirm_full30.csv`) và **`144` container Modal CRN** (`GIAI_TRINH_THAM_SO_VA_ABLATION.md`, commit `02a4fba`).

### Bảng 5.1. Kiểm toán Tham số Nhánh `NextGen Crown v4–v7 & CleanV3 × Crown` (`226` Modal CRN Containers)
| Tham số & Vị trí (`file / class`) | Giá trị Đang Dùng | Nhãn Phân loại Chuẩn | Cơ sở Vật lý / Bằng chứng Thực nghiệm Đối chứng (CRN) |
| :--- | :---: | :---: | :--- |
| `resting_water_setpoint = 310.0 K` (`nextgen_physics_base.py`) | `310.0 K` | `[Physics/Simulator]` | Sàn dưới phần cứng của `action_spec` nồi hơi; hạ từ `315 K` xuống `310 K` (`NextGen Arm 4`) tắt hoàn toàn đốt bù thất thoát vỏ bồn khi không có cầu sưởi. |
| `morning_observation_align = 05:55` (`nextgen_crown_v5.py`, `H1b`) | `1 step (5 min)` trước `06:00` | `[Physics/Simulator]` | Khớp chính xác với độ trễ `observation_delay = 1` (`corr = 1.0`); kiểm chứng cổng lạnh `OAT < 8°C` đạt `+0.01036` (`4W/0L`). |
| `occupant_heat_signature = 70.0 W` (`nextgen_crown_v6.py`) | `70.0 W/person` | `[Physics/Simulator]` | Hằng số nhiệt sinh học ẩn trên mỗi cá nhân được mã hóa trong trình mô phỏng `smart_buildings` (`SNR` nhảy từ `-0.42` lên `+30.01` sau căn chỉnh trễ 1 bước). |
| `poisson_miss_prob = 35/36` (`nextgen_apex_hybrid.py`) | `35/36` mỗi bước `5 min` | `[Physics/Simulator]` | Suy trực tiếp từ tốc độ phát sự kiện cảm biến chuyển động ngẫu nhiên của simulator; hạ sai số cắt nhiệt nhầm xuống `0.24%/ngày` (`+0.4565` ở `B7/phoenix_3`). |
| `occ_release_cold_k` (`Crown v6 -> v7 OccRelax6`) | **`6.0 K`** *(nâng từ `3.0 K`)* | `[Ablated]` | Quét 3 mức trên **`30×30d` Modal CRN (`90` containers, `crown_v6_p3_30d_confirm_full30.csv`)**: cực trị chữ V ngược rõ rệt tại **`6.0 K`** (`3.0 K` thua `-1.882e-6` `0W/23T/7L`, tốn thêm `+124.14 kWh` gas; `8.0 K` quá sâu làm nguội khối nhà khiến sáng hôm sau tốn gas sưởi bù, kém hơn `6.0 K`). Khẳng định thêm trên LB: `01_full6 (6.0 K) = 0.00957` thắng `08_full3 (3.0 K) = 0.00959`! |
| `occ_min_samples` (`nextgen_crown_v6.py`) | **`8` mẫu** | `[Ablated]` | Quét `4 vs 8 vs 12` trên cả `7d` và **`30×30d` Modal CRN**: trên `7d`, mức `4` trông như thắng giả tạo, nhưng khi lên `30×30d`, lợi ích của `4` **co rút `25x` và phát sinh `7` kịch bản thua** do hiệu chuẩn nhầm nhiễu thời tiết đầu tuần; mức `8` đạt cân bằng an toàn tối ưu (`0` sụp đổ hiệu chuẩn). |
| `preheat_lead_cap_h` (`nextgen_crown_v4/v6.py`) | **`1.65 h`** | `[Ablated]` | Quét trên Modal CRN (`1.25h, 1.65h, 2.10h` trong `crown_v6_group_a_all_canary8.csv`): `1.25h` bị phạt lạnh đầu giờ ở `Fairbanks/Denver`, `2.10h` đốt thừa gas sáng sớm; **`1.65h`** nằm đúng đáy tối ưu chữ V. |
| `boiler_max_power_est_kw` (`nextgen_crown_v4/v6.py`) | **`180.0 kW`** | `[Ablated]` | Quét Modal CRN (`130, 180, 240 kW`): vùng phẳng ổn định cao nguyên quanh `180 kW`, tương thích công suất danh định trung bình các tòa `23–72` VAV. |
| `mpc_discount_gamma` (`5-Step Shielded MPC`) | **`0.92`** | `[Ablated]` | Quét Modal CRN (`0.85, 0.92, 0.98`): `0.92` cân bằng tốt nhất giữa chi phí TOU tức thời và quán tính nhiệt bồn nước `25` phút. |
| `precool_window_h` (`Hermite Pre-Cooling`) | **`3.5 h`** | `[Ablated]` | Quét Modal CRN (`2.5h, 3.5h, 4.5h`): **`3.5h`** trước khung đỉnh giá điện `12:00` tối ưu hóa tích lạnh vào kết cấu mà không gây lạnh quá ngưỡng buổi sáng. |
| `h4_subzero_oat_gate_c` (`CleanV3 × Crown`, `H4`) | **`-5.0 °C`** | `[Ablated]` | Quét Modal CRN (`-8°C, -5°C, -2°C`) + giai thừa $2^3$ (`+12.465e-6` độc lập, `+13.972e-6` khi đi cùng `H3`): `-2°C` kích hoạt dư thừa ở ngày mát nhẹ, `-8°C` bỏ sót các sáng băng giá vừa ở `Denver/Minneapolis`. |
| `h1b_morning_align_oat_gate_c` (`Crown v5/v6`) | **`8.0 °C`** | `[Ablated]` | Quét Modal CRN (`4°C, 8°C, 12°C`): **`8.0°C`** giữ trọn `+0.01036` ở khí hậu lạnh mà không bật quạt sớm vô ích ở `LA/Phoenix`. |
| `c_tot_geom_prior = (3800*A, 21000*sqrt(A))` (`Crown v4`) | `3800, 21000` | `[Heuristic - Needs Ablation]` | Xấp xỉ vật lý nhiệt dung không khí trần ~3.2m + lớp bề mặt tường chu vi cho 2 ngày đầu trước khi RLS hội tụ; ảnh hưởng tắt dần theo hàm mũ sau ngày thứ 3. |

### Bảng 5.2. Kiểm toán Tham số Nhánh `TwoNodeDispatchPolicy` (`144` Modal CRN Containers & `23` `DEFAULTS`)
*(Nguồn đối chiếu: `experiment_logs/exp_two_node_dispatch_20261212/reports/GIAI_TRINH_THAM_SO_VA_ABLATION.md`).*

| Nhóm Tham số (`two_node_dispatch.py`) | Giá trị Đang Dùng | Nhãn Phân loại Chuẩn | Cơ sở Vật lý / Bằng chứng Thực nghiệm Đối chứng |
| :--- | :---: | :---: | :--- |
| **Hàm phạt tiện nghi phi tuyến & Trọng số (`comfort_quad_k`, `w_comfort/energy/carbon`)** | `5.0 K`; `0.6 / 0.2 / 0.2` | `[Physics/Simulator]` | Khớp chính xác tuyệt đối với công thức tính điểm thưởng của `smart_buildings` (`evaluate.py` / `reward.py`). |
| **Biểu giá điện TOU Mùa đông / Mùa hè & Bước thời gian $\Delta t$** | `1.0 / 1.213 / 1.675` (hè `2.455`); `dt = 300 s` | `[Physics/Simulator]` | Tham số biểu giá chuẩn của môi trường thi đấu và chu kỳ lấy mẫu 5 phút. |
| **Lưới Áp suất Ống gió 3D (`pressure_grid_pts`)** | **`9` mức áp suất** | `[Ablated]` | Kiểm chứng Leave-One-Out (`144` containers): đóng góp **`+54.48` tổng điểm thưởng** so với giữ áp suất tĩnh cố định. |
| **Nút Khối Nhiệt Thứ 2 (`2-node air + structural mass`)** | **Bật (`2-Node Implicit Euler`)** | `[Ablated]` | Kiểm chứng Leave-One-Out (`144` containers): đóng góp **`+9.65` tổng điểm thưởng** so với mô hình 1 nút không khí. |
| **Lưới Nhiệt độ Gió cấp (`sat_grid_pts`) & Gió hồi (`recirc_grid_pts`)** | **`14` mức SAT × `4` mức Recirc** (`504-pt` tổng) | `[Ablated]` | Nâng từ lưới thô của `HeatBalanceDispatchPolicy` lên `14` mức mịn; chạy chỉ `2.68 ms/step`, cải thiện mượt điểm chọn giữa làm lạnh tự nhiên và sưởi lại VAV. |
| **Biên Xả Phòng trống Đa người `1..6` (`vacant_heat_relax`, `vacant_cool_relax`)** | **`-7.0 K` / `+10.5 K`** | `[Ablated]` | Kiểm chứng trong tổ hợp nâng cấp `HBDV2 -> TwoNodeDispatchPolicy` (`+1.20860` trên `18×30d`, `+0.76694` trên `12×30d OOD`). |
| **Phân vị Dẫn dắt Khởi động Sáng (`lead_quantile`)** | **`q90` (`0.90`)** | `[Ablated]` | Thắng `18/18` kịch bản dev và `11/12` kịch bản OOD; đã thử nhánh `cliff_tail` (`90` containers để vá đuôi `10%` ở `oodv4_df_s950/denver_1`) nhưng `cliff_tail` gây tốn năng lượng ròng trên `29/30` kịch bản còn lại nên giữ `q90`. |
| **Ngưỡng Tiền nạp Lạnh Sâu (`cold_precharge_oat_c`)** | **`-5.0 °C`** | `[Ablated]` | Đồng nhất với ngưỡng vật lý `-5.0°C` đã kiểm chứng ở `H4` (`CleanV3 × Crown`). |
| **Hệ số Quên / Tốc độ Học Quan sát Viên `NLMS` & Tham số Nền Kế thừa** | Giữ từ khung `HeatBalanceDispatchPolicy` | `[Inherited]` | Kế thừa ổn định từ baseline công khai `nmindui` (`0.00953` LB), không chỉnh tay tránh overfit. |
| **Hệ số Giảm chấn Chống Giật Lệnh (`slew_penalty_weights`)** | Trọng số phạt bước nhảy nhỏ trong $\mathcal{J}_k(g)$ | `[Heuristic - Needs Ablation]` | Giữ chuyển động van/quạt êm giữa 2 bước 5 phút liên tiếp, quy mô nhỏ hơn 2 bậc độ lớn so với chi phí điện/tiện nghi. |

---

## 6. Danh mục Tài liệu Tham khảo Có Thật & Ánh xạ Ứng dụng (Verified References)

Chỉ sử dụng các tài liệu tham khảo đã được xác minh trong `references/REFERENCES_AND_PAPERS.md`, `NEURIPS_REPORT.md` và mã nguồn repo:

1. **Kostrikov, I., Nair, A., & Levine, S. (2022).** *Offline Reinforcement Learning with Implicit Q-Learning (IQL).* In **International Conference on Learning Representations (ICLR 2022)**.
   - *Ứng dụng trong hệ thống:* Nền tảng thuật toán expectile regression cho Stage 2 Offline RL (`train_stage2_iql.py`, `35D Param-IQL`), tránh truy vấn giá trị Q trên các hành động ngoài phân phối dữ liệu.
2. **Peng, X. B., Kumar, A., Zhang, G., & Levine, S. (2019).** *Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning (AWR).* **arXiv:1910.00177**.
   - *Ứng dụng trong hệ thống:* Cơ chế cập nhật chính sách có trọng số lợi thế $\exp(A/\beta)$ kết hợp với lợi thế đối chứng `Counterfactual Δr` (Wave 4) và `31D Causal Parameter-Space AWR`.
3. **Zaheer, M., Kottur, S., Ravanbakhsh, S., Poczos, B., Salakhutdinov, R. R., & Smola, A. J. (2017).** *Deep Sets.* In **Advances in Neural Information Processing Systems (NeurIPS 2017)**.
   - *Ứng dụng trong hệ thống:* Kiến trúc mã hóa bất biến hoán vị cho phép một mạng chính sách/world model duy nhất xử lý các tòa nhà có số lượng phòng VAV bất kỳ ($V \in [23, 139]$) trong `DeepSetsWarpResiPActor`.
4. **Durkan, C., Bekasov, A., Murray, I., & Papamakarios, G. (2019).** *Neural Spline Flows.* In **Advances in Neural Information Processing Systems (NeurIPS 2019)**.
   - *Ứng dụng trong hệ thống:* Phép biến đổi spline hữu tỷ bậc hai đơn điệu từng kênh `RationalQuadraticWarp1D` (`ChannelAwareSplineWarp` trong `warp_resip.py`), đã chứng minh vượt trội so với biến đổi tuyến tính ở Wave 2b.
5. **Mysore, S., Mabsout, B., Mancuso, R., & Saenko, K. (2021).** *Regularizing Action Policies for Smooth Control with Reinforcement Learning (CAPS).* In **IEEE International Conference on Robotics and Automation (ICRA 2021)**.
   - *Ứng dụng trong hệ thống:* Tổn thất chính quy hóa độ trơn thời gian và không gian của hành động residual, ngăn hiện tượng rung lắc van/quạt cao tần.
6. **Sutton, R. S., Precup, D., & Singh, S. (1999).** *Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.* **Artificial Intelligence**, 112(1–2), 181–211.
   - *Ứng dụng trong hệ thống:* Khung lý thuyết Semi-MDP và Options cho bộ điều khiển phân tầng theo pha vận hành trong ngày (`SMDP Options PPO v4/v5`), nơi nhóm phát hiện và giải quyết bài toán *Inter-Option Thermal Debt* ($\gamma_{\text{opt}} = 1.0$).
7. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** *Proximal Policy Optimization Algorithms (PPO).* **arXiv:1707.06347**.
   - *Ứng dụng trong hệ thống:* Thuật toán tối ưu hóa chính sách cấp cao trong `SMDP Options v4/v5` (mở rộng sang `GePPO` kết hợp tích phân `7-pt Gauss-Hermite` và ghép cặp `Per-Step CRN`).
8. **Bacher, P., & Madsen,H. (2011).** *Identifying Suitable Models for the Heat Dynamics of Buildings.* **Energy and Buildings**, 43(7), 1511–1522.
   - *Ứng dụng trong hệ thống:* Cơ sở mô hình mạch nhiệt điện trở – tụ điện bậc thấp (`1-Node` / `2R2C` Air + Structural Thermal Mass) dùng trong cả `Online RLS` của `Crown v4–v7` và `2-Node Implicit Euler + NLMS Observer` của `TwoNodeDispatchPolicy`.
9. **Drgoňa, J., Arroyo, J., Cupeiro Figueroa, I., Blum, D., Arendt, K., Kim, D., Ollé, E. P., Oravec, J., Wetter, M., Vrabie, D. L., & Helsen, L. (2020).** *All You Need to Know About Model Predictive Control for Buildings.* **Annual Reviews in Control**, 50, 190–232.
   - *Ứng dụng trong hệ thống:* Cơ sở thiết kế điều khiển dự báo theo mô hình cho tòa nhà (vận dụng trong `5-Step Shielded Boiler MPC` của `Crown` và phép đối chứng với `Differentiable Predictive Control — DPC` trong `wm_lab/`).
10. **Chen, B., Cai, Z., & Bergés, M. (2019).** *Gnu-RL: A Precocial Reinforcement Learning Solution for Building HVAC Control Using a Differentiable MPC Policy.* In **Proceedings of the 6th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation (BuildSys 2019)**.
    - *Ứng dụng trong hệ thống:* Đối chứng trực tiếp trong nhánh `wm_lab/` (`Gnu-RL Imitation + DPC`), nơi nhóm chứng minh bằng thực nghiệm tại sao DPC trên mạng nơ-ron sụp đổ (`-399.641`) trên hệ nhiều phòng VAV do sai số mở vòng `0.114°C` và hiện tượng `mean-pool` che khuất phòng góc.
11. **ASHRAE (2021 / Standard 55 & Guideline 36).** *Thermal Environmental Conditions for Human Occupancy* & *High-Performance Sequences of Operation for HVAC Systems.* **American Society of Heating, Refrigerating and Air-Conditioning Engineers**.
    - *Ứng dụng trong hệ thống:* Cơ sở kỹ thuật HVAC cho quy trình economizer làm mát tự nhiên, đặt lại áp suất tĩnh ống gió (`duct static pressure reset`), đặt lại nhiệt độ gió cấp (`SAT reset`) và công suất tỏa nhiệt sinh học người ngồi văn phòng (`~70 W` sensible heat).
12. **Goldfeder, J., Dean, S., Jiang, Z., Wang, X., Dong, B., Lipson, H., & Sipple, J. (2024).** *The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability.* **arXiv:2410.03756** (`github.com/google/sbsim`, Google Research) & **Các Nguồn Cộng đồng Công khai Đã Kế thừa Minh bạch:**
    - Bản vá vật lý cộng đồng trên trình mô phỏng cuộc thi: `thinhngo-x` (`9567419`), `Elias Shieh` (`a01e18c`), `StnCsn` (`1a2ec6b` `Boiler(energy_balance=True)`, `1fb7560` airflow return mixing).
    - Public Baselines trên Kaggle: `Daniel Wu` (starter heuristic), `jazivxt` (occupancy heuristic), `penguin069` (`EmptyDayConsistentPolicy`), và `nmindui` (`HeatBalanceDispatchPolicy`, `0.00953` Public LB — nền tảng kiến trúc 2 nút + lưới 3D được nhóm kế thừa và nâng cấp thành `TwoNodeDispatchPolicy` `0.00931` Public LB).
13. **Galesloot, M. F. L., Rhemrev, T., & Jansen, N. (2026).** *Robust Probabilistic Shielding for Safe Offline Reinforcement Learning.* **arXiv:2605.10293**.
    - *Ứng dụng trong hệ thống:* Cơ sở lý thuyết về lá chắn an toàn cho Offline RL, vận dụng trực tiếp trong thiết kế đường cong Pareto 4 điểm của `Soft-Margin Safety Shield` ($\tau_{\text{margin}} = 0.05$) ở Wave 2b.
14. **Ma, G., Li, L., Wang, H., Liu, Z., Bacon, P.-L., & Tao, D. (2026).** *What Makes Value Learning Efficient in Residual Reinforcement Learning? (DAWN: Data-Anchored Warmup and Normalization).* **arXiv:2602.10539** (ICML Spotlight).
    - *Ứng dụng trong hệ thống:* Giải quyết sự lệch thang đo cấu trúc giữa hành động cơ sở và hành động phần dư trong Residual RL; truyền cảm hứng cho thực nghiệm Wave 2b `Run 3b` giữ chuẩn hóa ở Critic nhưng loại bỏ `LayerNorm` gây bão hòa ở mạng Actor, nâng biên đóng góp residual từ `+0.0001` lên `+0.0077`.
