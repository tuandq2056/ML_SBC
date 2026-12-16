# Phân Tích Chuyên Sâu: Từ Các Nhánh RL Tiền Nhiệm Đến `SMDP Options + GePPO` (Toán Học, Engineering, Kết Quả, Thất Bại & Insight)

> **Mục đích tài liệu:** Tài liệu ôn tập chuyên sâu (Toán học + Engineering + Bằng chứng thực nghiệm) phục vụ bảo vệ đồ án cho phần **Học tăng cường phân tầng `SMDP Options v4/v5 + GePPO`** (`hierarchical_residual_ppo.py`). Mọi công thức, tên biến, số tham số và kết quả đều trích xuất trực tiếp từ mã nguồn thực tế và log thực nghiệm trong repo `ML_SBC`.

---

## 1. Bối Cảnh & Các Vấn Đề Trước Khi Có `SMDP Options + GePPO`

Trước khi thiết kế `SMDP Options + GePPO`, nhóm đã triển khai và kiểm chứng **4 thế hệ học máy / RL** đi từ mức bước 5 phút (step-level) lên mức siêu tham số (macro/parametric). Mỗi thế hệ đều mang lại insight quan trọng nhưng cuối cùng đều vấp phải các rào cản căn bản:

| Thế hệ tiền nhiệm | Kiến trúc / Thuật toán | Kết quả nội bộ & LB | Vấn đề cốt lõi bộc lộ (Root Cause) |
| :--- | :--- | :--- | :--- |
| **1. `TD3+BC symlog`** *(Wave 0, `Data V1`)* | Offline RL thô ở mức bước 5 phút, nén thưởng bằng $\mathrm{symlog}(r)$ | Old 3-Fold 7d: **`-19.8996`** *(tệ gấp `4×` so với nền `-5.07`)* | **(i) $Q$-extrapolation** trên không gian hành động lai chiều cao ($53\text{--}293$D) với $\mathrm{VIF} \gg 5$; **(ii) `symlog` nén mất "vách đá tiện nghi bậc hai" $> 5\text{ K}$**, khiến Actor coi nhẹ vi phạm nhiệt độ cực đoan. |
| **2. `ThermalResidualResNet` + `Warp-IQL`** *(Wave 1–7b, `Data V1–V2`, pre-patch)* | Mạng dự báo sai số nhiệt (`11D → 18D`) + IQL/AWR + `RationalQuadraticSpline` + Soft-Margin Shield `0.05` + `DAWN` + $\Delta r_t$ | Old 7d: `-5.0692 → -4.9062` (`0.00997` LB) → **`-4.8778`** (`17/13/0`, `6/6` 30d; đỉnh `0.00996` LB ở Run 8/9b) | **(i) Khung pre-patch gắn cứng vào `arm0` (`EmptyDay`)**, khi sang nền vật lý mới (`Arm 5`, `Crown v4`) toàn bộ dữ liệu bị lệch phân phối; **(ii) Tính năng tĩnh `zone_ua_norm`** trên 6 tòa gây tụt **`-58%`** OOD trên `minneapolis` (`+0.1697 → +0.0769`). |
| **3. `31D Param-AWR` (`Run 10b`) & `35D Param-IQL` (`NextGen RL v3`)** *(`Data V3 → Arm 5`)* | Học tăng cường ngoại tuyến điều chỉnh vector siêu tham số của bộ điều khiển vật lý | `Param-AWR`: `-12.6006` (`27/30` trên nền cũ); `Param-IQL` trên `Arm 5`: `+0.0157` (hòa **`0.00984` LB**); `AHU-IQL`: **`-1.6875`** trên `fairbanks` | **Base-Policy Distribution Coupling (Lệch phân phối theo nền):** `Data V3` thu thập quanh `arm0` (nhiệt độ bình nước TB **`338.54 K`**, `90.5%` quỹ đạo có regret $\delta_\tau < 0.03$, chỉ `4.8%` rơi vào vùng hữu ích $[0.03, 0.35]$). Khi triển khai trên `Arm 5` (bình nước free-coast TB **`326.27 K`**), hàm $Q(s,a)$ bị ngoài phân phối hoàn toàn! |
| **4. `Entity-Factored PPO v2/v3`** *(trên `Crown v4/v5`, `MACRO_STEPS = 6 = 30 phút`)* | On-policy PPO trực tiếp trên simulator, kiến trúc bất biến số phòng (`DeepSets` pooling Zone → AHU → Plant) | `Crown v5 + Entity PPO`: `0.00970` LB *(chủ yếu từ `Crown v5` base)* | **(i) Horizon vẫn quá dài** ($2{,}016 / 6 = 336$ bước/tuần); **(ii) Sai số Critic $V_\phi(s)$** lớn hơn nhiều so với biên cải thiện nhỏ của nền mạnh (`Crown v4–v6` có `97.1%` chi phí là Điện+Carbon, biên dư `phoenix_6` chỉ `0.16°C`); **(iii) Dead gradients** ở các bước mà actuator thực tế là no-op (đêm, cuối tuần, sau khi `CtrlY` đã khóa giờ mở máy). |

### Tóm tắt 5 "nút thắt tử huyệt" mà `SMDP Options + GePPO` sinh ra để giải quyết
1. **Distribution shift của Offline RL** (dữ liệu thu trên `arm0` chết đứng trên `Arm 5`/`Crown`) $\Rightarrow$ Phải chuyển sang **học trực tuyến có tương tác (on-policy / near-on-policy)** ngay trên đúng nền $\pi_0$ mạnh nhất (`Crown v4/v5/v6`).
2. **Horizon quá dài & phân bổ tín dụng mờ (Credit Assignment)** ở chu kỳ 5 phút hay 30 phút $\Rightarrow$ Tín hiệu điều khiển bị nhiễu thời tiết và nhiễu đối lưu nuốt chửng.
3. **Sai số xấp xỉ Critic $V_\phi(s)$ lớn hơn chính mức lợi nhuận cần học** ($\Delta R \sim 10^{-3}\text{--}10^{-2}$ trên nền `Crown v6` đã cực mạnh).
4. **Học nhiễu trên bước vô nghĩa (No-op steps) & phá vỡ khởi tạo an toàn** (mạng neural khởi tạo ngẫu nhiên làm trượt khỏi vách đá tiện nghi `65,000×` ngay từ vòng 0).
5. **Xung đột liên pha (Inter-phase Thermal Debt):** Pha sáng cắt bớt thời gian tiền điều hòa (`O1`) để tiết kiệm điện tức thì nhưng để lại khối bê tông lạnh, buộc pha trưa (`O2_OCC_MORN`) phải trả nợ nhiệt gấp bội.

---

## 2. `SMDP Options + GePPO` Xử Lý Vấn Đề Cũ Nhờ Đâu? (Phân Tích Sâu Toán Học & Engineering)

Toàn bộ thiết kế nằm trong [`hierarchical_residual_ppo.py`](file:///c:/Users/dphong/ML_SBC/hierarchical_residual_ppo.py) (3.847 dòng), kết hợp **6 trụ cột Toán học** với **6 lớp Engineering chặt chẽ**.

---

### Trụ cột 1: Rút Gọn Không Gian Thời Gian Bằng Semi-MDP Options (Sutton, Precup & Singh, 1999)

#### a. Ý nghĩa Toán học
Thay vì giải bài toán MDP ở tần suất 5 phút ($T = 2{,}016$ bước/tuần) hay 30 phút ($336$ bước/tuần), ta đặt bộ điều khiển vật lý vòng kín `Crown v4/v6` làm **chính sách cấp thấp $\pi_0$** và định nghĩa bài toán cấp cao như một **Semi-MDP (SMDP)** trên tập các *Options* rời nhau theo nhịp sinh học ngày làm việc $\mathcal{O} = \{o_1, o_2, o_3, o_{\text{passive}}\}$.

Mỗi option $o_m = \langle \mathcal{I}_m, \pi_{\theta_m}, \beta_m \rangle$ có:
- **Tập khởi tạo $\mathcal{I}_m$** và **điều kiện kết thúc $\beta_m(s)$** được xác định **tất định theo đồng hồ vật lý & trạng thái lịch** (renewal windows), nên mỗi ngày làm việc chỉ có đúng **4 điểm ra quyết định**:
  1. **`O1_PRECOND`** (`rem_open` $\approx 4.1\text{ h} \to \text{elapsed} = 1.5\text{ h}$): ra **1 quyết định duy nhất mỗi sáng** trước khi `CtrlY` khóa giờ khởi động, chỉnh độ lệch thời gian tiền điều hòa $\Delta h_{\text{precond}} \in (-0.35\text{ h}, +0.15\text{ h})$.
     - *Nâng cấp ở v5:* tách làm 2 head **`o1_day1`** (thứ Hai — đóng băng vì `CtrlY` chưa học xong) và **`o1_lrn`** (thứ Ba–Sáu — khi `CtrlY` đã hội tụ).
  2. **`O2_OCC_MORN`** (`07:30 → 12:00`, khung giá điện trung bình `18¢/kWh`) và **`O2_OCC_PEAK`** (`12:00 → rem_close = 0.75 h`, khung cao điểm `20¢/kWh`): chỉnh `(tank_bias, ahu_relax, comfort_guard)`.
  3. **`O3_EOD_COAST`** (`rem_close = 0.75 h → end_hour + 0.25 h`): 45 phút cuối ngày, chỉ mở kênh nới biên `relax` (khóa `o3_tank = 0` ở bản ARX Barrier `706f750`) để thả trôi nhiệt về cuối ca.
  4. **`P0_PASSIVE`** (ban đêm, cuối tuần, ngày lễ trống): **đóng băng tuyệt đối về $\pi_0$ ($u \equiv 0$)**.

**Tại sao giải quyết được vấn đề cũ?**
- Giảm độ dài chuỗi quyết định từ `2,016` bước xuống còn **`~20` sự kiện option/tuần** (giảm **`100×`** độ sâu phân bổ tín dụng!).
- Triệt tiêu **100%** rủi ro phá hoại ban đêm/cuối tuần và loại bỏ hoàn toàn bước no-op.

#### b. Triển khai Engineering (`SMDPOptionRuntime`, L985–1318)
- `SMDPOptionRuntime.step_before_action(...)` chạy một máy trạng thái hữu hạn (*finite state machine*) theo `target_logical != self.logical_opt` (L1160): chỉ lấy mẫu/suy luận **1 lần duy nhất tại thời điểm mở pha**, giữ nguyên macro-action suốt pha, rồi đóng sự kiện `_close_open_event(st)` khi chuyển pha.
- **3-Regime `O1_LRN` Physical Gate (L1213–1225):**
  - Nếu trời đóng băng (`OAT < 0°C` hoặc `cold_gap_max >= 1.5 K`) và RL đòi trì hoãn (`raw_a0 < 0`) $\Rightarrow$ **cắt về `0.0`** (cấm trì hoãn sáng băng giá, để `Per-AHU DeepFreeze` xử lý).
  - Nếu trời ấm (`OAT >= 8°C` và `cold_gap_max < 0.8 K`) và RL đòi sưởi sớm hơn (`raw_a0 > 0`) $\Rightarrow$ **cắt về `0.0`**.
  - Nén bất đối xứng biên độ dương `eff_a0 = 0.15 * raw_a0` khi `raw_a0 >= 0` (tránh đốt tiền sưởi quá sớm).

---

### Trụ cột 2: Khử Phương Sai Tuyệt Đối Bằng Biến Kiểm Soát Ghép Cặp (Paired Control Variate) & Bảo Toàn Viễn Vọng (Telescoping Conservation)

#### a. Ý nghĩa Toán học
Trong RL chuẩn, để ước lượng Advantage $\hat{A}_m = G_m - V_\phi(s_m)$ ta phải huấn luyện mạng Critic $V_\phi(s_m)$. Nhưng trong HVAC:
$$R_m(\pi_\theta) = \underbrace{R_m^{\text{weather + building}}}_{\sim -2.0 \text{ đến } -10.0} + \underbrace{\Delta R_m(\pi_\theta \text{ vs } \pi_0)}_{\sim 10^{-3} \text{ đến } 10^{-2}}$$
Sai số xấp xỉ của Critic $V_\phi$ dù chỉ $1\%$ cũng đã lớn gấp **`10–100×`** bản thân tín hiệu $\Delta R_m$ cần học!

**Lời giải toán học — Paired Control Variate dưới CRN:**
Ta chạy sẵn chính sách nền $\pi_0$ trên **cùng kịch bản và cùng chuỗi hạt giống nhiễu đối lưu từng bước** ($\omega_t = \text{CRN}(s, t)$), thu chuỗi thưởng chuẩn $r_{s,t}^{\text{base}}$. Phần thưởng chênh lệch của option $m$ chiếm khoảng $[t_{\text{start}}^{(m)}, t_{\text{acct}}^{(m)})$ được định nghĩa chính xác là:
$$\Delta r_m = \sum_{t = t_{\text{start}}^{(m)}}^{t_{\text{acct}}^{(m)} - 1} \Big(r_t(\pi_\theta; \omega_t) - r_t(\pi_0; \omega_t)\Big)$$

Với quy tắc gán biên `acct_end = max(min(t_end, T), min(next_t0, day_end))` (L2891), hàm `compute_telescoping_smdp_returns` (L2868–2907) thỏa mãn **Định lý Bảo toàn Viễn vọng (Exact Telescoping Conservation)** — không thất lạc một bước nào:
$$\sum_{m} \Delta r_m \;+\; \Delta r_{\text{passive}} \;\equiv\; \sum_{t=0}^{T-1}\big(r_t(\pi_\theta) - r_t(\pi_0)\big) = R_{\text{ep}}(\pi_\theta) - R_{\text{ep}}(\pi_0)$$

**Xử lý bệnh Inter-phase Thermal Debt bằng SMDP Same-Day Discounting ($\gamma_{\text{opt}}$):**
Lợi tức tích lũy trong cùng ngày làm việc được tính ngược từ cuối ngày về đầu ngày (L2898–2903):
$$\Delta G_m = \Delta r_m + \gamma_{\text{opt}}\,\Delta G_{m+1}\cdot\mathbb{I}\!\big[\text{day}(m+1) = \text{day}(m)\big]$$
- Khi $\gamma_{\text{opt}} = 0$ (tối ưu thiển cận từng pha): `O1_PRECOND_LRN` học cách cắt sưởi buổi sáng để ăn `+0.0618`, đẩy khối bê tông lạnh sang `O2_OCC_MORN` khiến `O2_OCC_MORN` lỗ `-0.0526` (thậm chí `-0.1716` trên bản v4 cũ!).
- Khi đặt **$\gamma_{\text{opt}} \in \{0.55, 1.0\}$**: khoản lỗ ở `O2_OCC_MORN` và `O2_OCC_PEAK` được **cộng ngược trực tiếp vào hóa đơn $\Delta G$ của `O1_LRN`**! Vì vậy `O1_LRN` buộc phải từ bỏ hành vi "vay nóng buổi sáng, trả nợ buổi trưa".

#### b. Triển khai Engineering
- **Bản vá `_collect_superlu_memo` (L1580–1604):** Khi cần nhân bản môi trường simulator để chạy các nhánh phản thực tế cùng trạng thái (`copy.deepcopy(env)`), ma trận thưa đã phân rã `scipy.sparse.linalg.SuperLU` không thể `deepcopy` theo cách mặc định trong Python. Hàm đệ quy `_collect_superlu_memo` duyệt toàn bộ đồ thị đối tượng và ánh xạ các node `_SuperLU` giữ nguyên con trỏ an toàn trong `memo`, giúp `_clone_env_fast(env)` chạy chuẩn xác không crash.
- **Khóa CRN từng bước (`_step_crn_seed`, `_seed_step_crn`, L1929–1940):** Khóa `np.random` / kernel RNG theo cặp `(scenario_label, step_idx)` + ép đơn luồng `OMP_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1` (L40–41) để triệt tiêu phương sai đối lưu về `0.000e+00`.

---

### Trụ cột 3: Kiến Trúc Mạng Residual Hạng Thấp + Zero-Anchored Sigmoid (`1,369` Tham Số, `0 PyTorch` Lúc Inference)

#### a. Ý nghĩa Toán học
Mỗi option head $k \in \{\texttt{o1\_day1}, \texttt{o1\_lrn}, \texttt{o2\_morn}, \texttt{o2\_peak}, \texttt{o3}\}$ kết hợp một **nhánh tuyến tính vật lý** + một **nhánh phi tuyến hạng thấp (`SMDP_HID_DIM = 12`)**, kẹp mềm ở $\pm 3.5$ (`SMDPOptionNumpyActor.latent_mean`, L911–925):
$$\mu_{\text{res}}(x) = 3.5\,\tanh\!\left(\frac{x W_{\text{lin}} + b_{\text{out}} + \tanh(x W_1 + b_1)\,W_2}{3.5}\right)$$

**Giải toán đếm chính xác `1,369` tham số của `smdp_options_v5`:**
Với mỗi head $(d_{\text{in}}, d_{\text{out}})$ và $H = 12$, số tham số là $d_{\text{in}} d_{\text{out}} + d_{\text{out}} + H d_{\text{in}} + H + H d_{\text{out}}$:
- `o1_day1` ($16 \to 1$): $16 + 1 + 192 + 12 + 12 = \mathbf{233}$
- `o1_lrn` ($16 \to 1$): $\mathbf{233}$
- `o2_morn` ($18 \to 3$): $54 + 3 + 216 + 12 + 36 = \mathbf{321}$
- `o2_peak` ($18 \to 3$): $\mathbf{321}$
- `o3` ($14 \to 3$): $42 + 3 + 168 + 12 + 36 = \mathbf{261}$
- **Tổng cộng:** $233 + 233 + 321 + 321 + 261 = \mathbf{1{,}369}$ tham số (`< 13 KB` JSON thuần NumPy!).

**Khởi tạo Đồng nhất Tuyệt đối + Zero-Anchored Sigmoid (`_zero_anchored_sigmoid`, L928–933):**
- Khởi tạo $W_{\text{lin}} = 0, b_{\text{out}} = 0, b_1 = 0, W_2 = 0$ và $W_1$ trực giao (`_ortho_np`, QR decomposition) $\implies$ lúc bắt đầu $\mu_{\text{res}}(x) \equiv 0$.
- Kênh đối xứng (`precond`, `tank`): $a = \tanh(u) \implies a(0) = 0$.
- Kênh không âm (`relax`, `comfort_guard`): Ở v4 dùng $\sigma(-3 + u)$ gặp 2 lỗi: (1) tại $u = 0$, $\sigma(-3) = 0.047 \neq 0$ (phá vỡ đồng nhất Base!), và (2) đạo hàm $\sigma'(-3) = 0.045$ quá nhỏ (vanishing gradient, mạng không học nổi `relax`).
- Ở v5, ta đặt prior $p_0 = -0.35$ (hoặc `-1.1` ở bản `706f750`) rồi neo gốc `0` bằng **Zero-Anchored Sigmoid**:
  $$a_{\text{rel}}(u) = \max\!\left(0,\; \frac{\sigma(u) - \sigma(p_0)}{1 - \sigma(p_0)}\right), \qquad u = p_0 + \mu_{\text{res},1}$$
  - Tại $\mu_{\text{res},1} = 0 \iff u = p_0$: **$a_{\text{rel}}(p_0) = 0$ tuyệt đối** (giữ đồng nhất bit-for-bit với `Crown v6 Base`!).
  - Nhưng đạo hàm phải tại điểm xuất phát đạt:
    $$\left.\frac{\partial a_{\text{rel}}}{\partial u}\right|_{u = p_0^+} = \frac{\sigma(p_0)(1 - \sigma(p_0))}{1 - \sigma(p_0)} = \sigma(p_0)$$
    Với $p_0 = -0.35$, độ dốc ban đầu là $\sigma(-0.35) \approx \mathbf{0.413}$ — **nhạy gấp `~9×` so với v4**, mở khóa hoàn toàn khả năng học kênh `relax`!

---

### Trụ cột 4: Stage-1 CRN Counterfactual Oracle + Cầu Phương Gauss-Hermite 7 Điểm (`_fit_smdp_counterfactual_policy`, L2196–2344)

#### a. Tại sao cần Stage-1 trước Stage-2 GePPO?
PPO thuần túy dùng thăm dò ngẫu nhiên trên không gian liên tục bị phương sai rất lớn khi chỉ có `~60–76` sự kiện option mỗi vòng trên 4 tòa nhà train. Vì ta đã có **bản vá SuperLU deepcopy + CRN**, ta có thể chạy **Counterfactual Oracle** (`_smdp_cf_oracle_worker`, L2016): dừng đồng hồ tại từng điểm mở pha, nhân bản môi trường ra nhiều nhánh ứng với lưới nút hành động `knots` $= (k_0, k_1, \dots, k_M)$, chạy thẳng trên simulator thật để thu **đường cong thưởng phản thực tế chính xác** $(\Delta r(k_m), \Delta\text{Cmf}(k_m))$.

#### b. Toán học: Hàm Lợi Ích Ghét Rủi Ro & Tích Phân Gauss-Hermite 7 Điểm
1. **Hàm lợi ích Zero-Comfort-Debt (L2233–2236):**
   $$U(k_m) = \begin{cases} \Delta r(k_m) - 4.0\max(0, -\Delta\text{Cmf}(k_m) - 0.001) - 2\times 10^{-5}\,\mathbb{I}[k_m \neq 0], & \text{nếu } \Delta r(k_m) \ge 0 \\ 2.0\,\Delta r(k_m) - 4.0\max(0, -\Delta\text{Cmf}(k_m) - 0.001) - 2\times 10^{-5}\,\mathbb{I}[k_m \neq 0], & \text{nếu } \Delta r(k_m) < 0 \end{cases}$$
   *Ý nghĩa toán học:* Phạt gấp **`2×`** mọi thua lỗ (downside risk aversion), phạt gấp **`4×`** phần vượt nợ tiện nghi quá `0.001`, và đặt rào cản tối thiểu `2e-5` (hurdle rate) để mạng chỉ dám can thiệp khi lãi thực sự vượt nhiễu.

2. **Tối ưu kỳ vọng bền vững bằng Cầu phương Gauss-Hermite 7 điểm (L2207–2297):**
   Thay vì tối ưu điểm $\max_\theta U(a(\mu_\theta(x)))$ (dễ đâm sát vách đá sắc nhọn — *sharp cliff*), ta tối ưu **lợi ích kỳ vọng dưới nhiễu Gaussian cục bộ** $u = \mu_\theta(x) + \sigma_{\text{rob}}\,z,\; z \sim \mathcal{N}(0, 1)$ ($\sigma_{\text{rob}} = 0.12$ cho `O1`, `0.18` cho `O2/O3`):
   $$J_{\text{CF}}(\theta) = \mathbb{E}_{z \sim \mathcal{N}(0,1)}\!\Big[\tilde{U}\big(a(\mu_\theta(x) + \sigma_{\text{rob}} z)\big)\Big] \approx \sum_{q=1}^{7} w_q\,\tilde{U}\!\big(a(\mu_\theta(x) + \sigma_{\text{rob}} z_q)\big)$$
   với 7 nút & trọng số Gauss-Hermite chuẩn hóa theo $\mathcal{N}(0,1)$:
   - $z_q \in \{\pm 3.75044,\; \pm 2.36676,\; \pm 1.15441,\; 0.0\}$
   - $w_q \in \{0.000548,\; 0.030757,\; 0.240123,\; 0.457143\}$ ($\sum_{q=1}^7 w_q = 1$).
   - **Lý do dùng Gauss-Hermite 7 điểm thay vì lấy mẫu Monte Carlo:**
     - **Phương sai gradient bằng `0` tuyệt đối** (tất định 100%, không cần reparameterization noise).
     - **Chính xác đại số cho mọi đa thức tới bậc $2n - 1 = 13$**.
     - Tự động **"làm trơn (Gaussian smoothing)"** hàm mục tiêu: nếu bên cạnh điểm cực đại có một vách đá comfort (nút $z_q = \pm 1.15, \pm 2.37$ rơi xuống vực), trung bình có trọng số $w_q$ tự động **đẩy chính sách lùi xa khỏi vách đá**!
   - **Nội suy tuyến tính từng đoạn khả vi (L2289–2295):** $\tilde{U}(a)$ nội suy tuyến tính giữa 2 nút lưới kề nhau $[k_m, k_{m+1}]$, cho phép `loss.backward()` lan truyền đạo hàm giải tích trực tiếp về trọng số của head!

#### c. Engineering chống Overfit ngay trong Stage-1 (L2242–2306)
- **Cân bằng khí hậu (Climate Balance):** Gán trọng số mẫu $w_s = 1/\sqrt{\max(\max_m |U_{s,m}|, 0.0012)}$ để kịch bản lạnh biên độ lớn (`+0.020`) không áp đảo kịch bản nóng biên độ nhỏ (`+0.002`).
- **Ưu tiên tuyến tính hơn phi tuyến (Hierarchical Ridge, L2299–2306):** Phạt $W_2$ (`4e-3`) **nặng gấp `6.7×`** phạt $W_{\text{lin}}$ (`6e-4`), cộng thêm phạt neo $W_1$ quanh khởi tạo trực giao `3e-4 ||W_1 - W_{1,\text{init}}||^2` và tiêm nhiễu Gaussian `0.06 N(0,1)` vào đầu vào `x_in` trong `85%` bước đầu.

---

### Trụ cột 5: Stage-2 Per-Option, Per-Factor Clipped GePPO + Exact Reference KL Anchor + Zero-Baseline RMS (L3455–3570)

#### a. Tại sao dùng GePPO (Queeney et al., NeurIPS 2021) thay vì PPO chuẩn?
PPO chuẩn (`Schulman et al., 2017`) chỉ được dùng dữ liệu on-policy sinh ra từ đúng $\pi_{\text{old}}$ của vòng hiện tại. Trong bài toán SMDP của mình, **mỗi vòng chỉ sinh ra `~60–76` sự kiện option** — quá ít để cập nhật ổn định nếu vứt bỏ dữ liệu các vòng trước!

**Cơ chế Toán học của GePPO (Generalized PPO, L3503–3545):**
Ta giữ lại một cửa sổ replay (`replay_batches` gồm `replay_window` vòng gần nhất) chứa các mẫu hành động $u_j$ sinh từ chính sách hành vi cũ $\pi_{\text{behav}}(\cdot | x)$ với log-prob $\ell_{\text{behav},j}$.
1. Tính **tỷ số quan trọng hiện tại** so với chính sách hành vi:
   $$\rho_j(\theta) = \exp\!\Big(\mathrm{clip}\big(\ell_{\theta,j} - \ell_{\text{behav},j},\; -4,\; 4\big)\Big) = \frac{\pi_\theta(u_j \mid x)}{\pi_{\text{behav}}(u_j \mid x)}$$
2. Tính **tâm vùng tin cậy tham chiếu (reference importance ratio)** giữa $\pi_{\text{old}}$ và $\pi_{\text{behav}}$:
   $$\rho_{\text{ref},j} = \mathrm{clip}\!\left(\frac{\pi_{\text{old}}(u_j \mid x)}{\pi_{\text{behav}}(u_j \mid x)},\; 0.5,\; 2.0\right)$$
3. **Hàm mục tiêu cắt trượt của GePPO** (cắt quanh $\rho_{\text{ref},j}$ thay vì cắt quanh $1.0$ như PPO chuẩn!):
   $$\mathcal{L}_j^{\text{GePPO}}(\theta) = -\mathbb{E}_{i \in \mathcal{A}_j}\!\left[\min\!\Big(\rho_{i,j}(\theta)\,\hat{A}_{i,j},\;\; \mathrm{clip}\big(\rho_{i,j}(\theta),\; \rho_{\text{ref},i,j}(1-\epsilon),\; \rho_{\text{ref},i,j}(1+\epsilon)\big)\,\hat{A}_{i,j}\Big)\right]$$
   *Ý nghĩa toán học:*
   - Khi mẫu là on-policy ($\pi_{\text{behav}} = \pi_{\text{old}}$), $\rho_{\text{ref},j} = 1$, GePPO **quy về chính xác PPO chuẩn**.
   - Khi mẫu là off-policy từ vòng trước ($\pi_{\text{behav}} \neq \pi_{\text{old}}$), vùng tin cậy $[1-\epsilon, 1+\epsilon]$ được **dịch tâm đúng về $\rho_{\text{ref},j}$** (giữ nguyên bán kính tương đối quanh $\pi_{\text{old}}$!), đảm bảo bất đẳng thức cải thiện đơn điệu của Queeney et al. (2021) vẫn giữ nguyên trong khi **tăng kích thước batch hiệu dụng lên gấp nhiều lần**!
   - **Per-Factor Decomposition:** Tách riêng từng kênh hành động $j$ (`tank`, `relax`, `guard`) và lọc bằng **mặt nạ hoạt động nhị phân $m_{i,j} > 0.5$** (`act_idx`, L3518), tuyệt đối không nhân chéo log-prob các kênh độc lập với nhau (tránh nổ phương sai tỷ số $\prod_j \rho_j$!).

#### b. Chuẩn hóa Advantage Phân Nhánh: Zero-Baseline RMS vs. Mean-Centering (L3527–3538)
Đây là một điểm tinh tế cực hay về mặt thống kê:
- Trước hết, nhân trọng số cân bằng khí hậu $w_s = 1/\sqrt{\max(\mathrm{RMS}_s, 0.015)}$ (`wdg_j = w_j * dg_j`). Riêng với `o1_lrn`, áp dụng phạt bất đối xứng `1.4×` cho các mẫu âm (`wdg_j < 0`) để sợ mất comfort buổi sáng hơn.
- **Nhánh 1 — `O1` (`zero_baseline=True`, L3533–3535): Zero-Baseline RMS**
  $$\hat{A}_j = \mathrm{clip}\!\left(\frac{\tilde{w}\Delta G_j}{\max(\mathrm{RMS}(\tilde{w}\Delta G_j),\; 0.005)},\; -4,\; 4\right)$$
  *Tại sao KHÔNG trừ trung bình?* Vì tại `O1` đầu ngày, khi hành động $a = 0$ thì chắc chắn $\Delta G = 0$ là **mốc 0 tuyệt đối (true zero baseline)**. Nếu cả batch `O1` đều thua Base ($\Delta G < 0$), phép trừ trung bình thông thường sẽ biến các mẫu "ít thua hơn" thành **Advantage DƯƠNG** và khuyến khích mạng lặp lại hành động thua lỗ! Chia RMS giữ nguyên dấu thật: thua Base luôn là $\hat{A} < 0$, thắng Base luôn là $\hat{A} > 0$!
- **Nhánh 2 — `O2 / O3` (L3536–3538): Mean-Centering**
  $$\hat{A}_j = \mathrm{clip}\!\left(\frac{\tilde{w}\Delta G_j - \overline{\tilde{w}\Delta G_j}}{\max(\mathrm{std}(\tilde{w}\Delta G_j),\; 0.005)},\; -4,\; 4\right)$$
  *Tại sao `O2/O3` lại CẦN trừ trung bình?* Vì `O2/O3` kế thừa dư âm nhiệt buổi sáng của `O1` (một hằng số lệch dịch chuyển toàn bộ các mẫu `O2` trong ngày). Trừ trung bình khử sạch độ lệch thừa kế đó để gradient của `O2/O3` chỉ phản ánh đóng góp riêng của chính nó!

#### c. Exact Closed-Form Gaussian KL Anchor & Dừng Sớm Schulman $k_3$ (L3546–3569)
- **Neo KL giải tích về chính sách tham chiếu $\pi_{\text{ref}}$ (Stage-1 hoặc $\pi_0$):** Với hai phân phối Gaussian cùng độ lệch chuẩn cố định $\sigma_{0,j}$, phân kỳ KL có dạng đóng chính xác:
  $$D_{\text{KL}}\!\big(\mathcal{N}(\mu_{\theta,j}, \sigma_{0,j}^2)\,\|\,\mathcal{N}(\mu_{\text{ref},j}, \sigma_{0,j}^2)\big) = \frac{(\mu_{\theta,j}(x) - \mu_{\text{ref},j}(x))^2}{2\,\sigma_{0,j}^2}$$
  Cộng vào hàm mất mát với trọng số $\beta_{\text{anchor}}\cdot \beta_{\text{mult}}$ ($\beta_{\text{mult}} = 1.0$ cho `o1`, `0.45` cho `o2`, `0.55` cho `o3`), kết hợp thêm phạt L2 trên trọng số `ridge_penalty(ref_head)`.
- **Dừng sớm KL bằng bộ ước lượng Schulman $k_3$ (L3565–3569):**
  $$\widehat{D}_{\text{KL}}(\pi_{\text{old}} \| \pi_{\text{new}}) = \mathbb{E}\!\Big[(e^{\Delta \ell} - 1) - \Delta \ell\Big], \qquad \Delta \ell = \ell_{\text{new}} - \ell_{\text{old}}$$
  Vì $e^z - 1 - z \ge 0\;\forall z \in \mathbb{R}$, bộ ước lượng này **luôn không âm và có phương sai thấp hơn hẳn** $\mathbb{E}[-\Delta \ell]$; nếu vượt `kl_stop` thì ngắt ngay vòng lặp `ppo_epochs`.

---

### Trụ cột 6: Lớp Phanh An Toàn Vật Lý & Test-Time Safe Self-Calibration (Engineering)
1. **ARX Dynamic Control Barrier & AHU Calm Shield (`_compute_ahu_calm_shield`, L576–602):**
   - Chỉ cho phép nới biên `relax` trên các phòng **đang có người** (`occ_mask = ~_occ_active_released`, không nhầm với phòng trống đã được `Crown v6 OccSense` thả nổi!).
   - Yêu cầu mọi phòng có người trong AHU không vi phạm biên và có khoảng dự trữ `min_margin >= 0.015 K`, `model_error <= 0.06 K`, kết hợp rào cản động 1 bước ARX `0.008 + 0.04*|free_z| + 0.65*err_arr` để tự động siết `relax` về 0 khi phòng sắp chạm biên.
2. **Zero-Comfort-Debt Checkpoint Gate:** Chỉ lưu trọng số khi thỏa đồng thời trên Validation OOF: `val_score > base_val`, `worst_d >= -0.005`, `wins >= losses + 2`, và `total_dcmf >= -0.003`.
3. **Test-Time Online Safe Self-Calibration (`opt_trust`, `ahu_trust`, L1262–1296):** Khởi tạo thận trọng (`o1_lrn=0.65, o2_morn=0.50, o2_peak=0.65, o3=0.50`); nếu bất kỳ AHU nào chạm vi phạm `viol_k > 1e-4`, lập tức cắt `ahu_trust *= 0.25` (lần vi phạm thứ 2 cắt thẳng về `0.0`), cắt `opt_trust *= 0.40` (lần 2 về `0.0`) và ngắt ngay `cur_rel = 0.0` trả quyền cho `Crown v6 Base`!

---

## 3. Kết Quả Thu Được vs. Thất Bại Thực Tế (Nghịch Lý `7 ngày OOF` vs. `30 ngày Kaggle LB`)

### Bảng đối chứng toàn bộ tiến hóa của `SMDP Options`
| Thế hệ / Commit | Thành phần chính | `Fold-1 OOF` (`10×7d`, $2{,}016$ bước) | $\Delta R$ vs Base | `W / T / L` & `worst` | **Kaggle Public LB** (`30d`, tòa ẩn) | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Crown v6 Base`** (`59472870`) | **0 RL** (thuần vật lý) | `-9.6974` *(CRN `-9.6956`)* | `0.0000` | — | **`0.00958`** | Mốc chuẩn thắng cuộc của nhánh 1 nút |
| 1. `SMDP v4 + Crown v4` | `544` params, `relax_prior=-3.0`, $\gamma_{\text{opt}}$ cũ | `-9.7233` *(Base `-9.7226`)* | `-0.0007` | `7/0/3`, `-0.0353` | — | Giữ `Zero-Init` (dính nợ liên pha `-0.1716`) |
| 2. `SMDP v5` (bản đầu) + `v6` | `1,369` params, chưa có ARX Barrier | `-9.7242` *(Base `-9.6974`)* | `-0.0268` | `3/0/7`, `-0.2652` | — | Giữ `Zero-Init` |
| 3. `SMDP v5` (`62342d3`, 12h39) | Sửa ưu tiên, chưa có 3-Regime Gate | `-9.6963` *(Base `-9.6976`)* | `+0.0014` | `6/0/4`, `-0.0051` | — | `O1_LRN` ăn `+0.0618` đẩy nợ `-0.0526` sang `O2_MORN` |
| **4. `SMDP v5 ARX Barrier`** (`706f750`) | `ARX Barrier` + `3-Regime O1 Gate` + $\gamma_{\text{opt}} = 0.55$ | **`-9.6949`** *(Kỷ lục OOF!)* | **`+0.0025`** | **`8/0/2`**, **`-0.0008`** | **`0.00960`** *(tệ hơn `+0.00002`)* | **Thắng đẹp 7d (5/5 pha dương, hội tụ đơn điệu) nhưng THUA LB 30d!** |
| **5. `SMDP v5 CRN + CF`** (`efb3d53`) | Đồng bộ `CRN` + `Stage-1 7-pt GH CF` + `Stage-2 GePPO` | `-9.6942` *(CRN Base `-9.6956`)* | `+0.0014` | `7/0/3` | **`0.00959`** *(tệ hơn `+0.00001`)* | Nhẹ overfit hơn `706f750` nhưng vẫn kém Base `0.00958` |
| **6. `SMDP v5 Safe Self-Calib`** (`010ac57`) | `Stage1_CF` sạch + `opt_trust` + `Zero-Comfort-Debt Gate` | **`Stage1_CF: -9.6949`** (`+0.0007`, `7/1/2`, `d_cmf=+0.0010`)<br>`GePPO Iter 05: -9.6973` (`-0.0017`, `d_cmf=-0.0265`)<br>`GePPO Iter 10: -9.6992` (`-0.0036`, `d_cmf=-0.0282`) | `+0.0007` *(chỉ giữ `Stage1_CF`)* | `7/1/2`, `-0.0005` | `0.00959` *(cả 3-Fold Ensemble cũng `0.00959`)* | **Bằng chứng đanh thép:** Chính `Stage-2 GePPO` gây trượt nợ tiện nghi và bị `Zero-Comfort-Debt Gate` loại bỏ! |

### Tóm gọn hai mặt Thành công & Thất bại
- **Thành công kỹ thuật thực sự (trên đúng bài toán 7d mà nó được đặt ra):**
  - Chấm dứt xung đột sáng–trưa (`O1_LRN + O2_MORN = +0.01807`, cắt `5×` hao hụt tiện nghi từ `-0.0534` xuống `-0.0106`).
  - Lần đầu tiên đạt hội tụ đơn điệu trên 10 kịch bản ẩn `Fold 1` (`-9.6974 → -9.6964 → -9.6949`, `8W/0T/2L`, `worst = -0.0008`, **cả 5/5 pha SMDP đều dương**).
  - Chứng minh `Stage-1 CRN Counterfactual + 7-pt Gauss-Hermite` vượt trội về độ ổn định và độ sạch tiện nghi (`d_cmf = +0.0010`) so với `Stage-2 GePPO` (`d_cmf = -0.0282`).
- **Thất bại thực chiến (OOD 30 ngày trên Kaggle Public LB):**
  - **Nghịch lý đảo chiều (7d → 30d Reversal):** Bản càng thắng đậm trên `Fold-1 7d` (`706f750: +0.0025`) lại càng tụt sâu trên `LB 30d` (`0.00960`); bản nhẹ tay hơn (`efb3d53: +0.0014` và `3-Fold Ensemble`) bớt tệ hơn (`0.00959`) nhưng **không một bản SMDP nào vượt nổi `Crown v6 Base (0.00958)`**!

---

## 4. Phân Tích 5 Nguyên Nhân Gốc Rễ Của Thất Bại & Các Insight Định Hình Giai Đoạn Sau

### Năm nguyên nhân gốc rễ (Root Causes)
1. **Dịch chuyển độ dài chuỗi — *Week-1 RLS Overfit* (`3.5–7 ngày` train/val vs. `30 ngày` LB):**
   - Trong `Crown v6`, các bộ lọc online (`2R2C ARX`, `CtrlY`, `OccSense`) cần vài ngày đầu để hội tụ. Trên chuỗi train `3.5 ngày` (`1,368` bước) và val `7 ngày` (`2,016` bước), SMDP học cách **bù đắp sai số quá độ của bộ lọc RLS ở Tuần 1**.
   - Sang **Tuần 2–4 của chuỗi 30 ngày (`8,640` bước)**, bộ lọc RLS của `Crown v6` đã hội tụ chuẩn xác (cộng thêm xuất hiện các ngày nghỉ lễ giữa tuần không có dày trong cửa sổ 7 ngày) $\implies$ phần can thiệp của RL trở nên **thừa thãi hoặc đẩy lệch biên**!
2. **Thống kê mẫu nhỏ ($p \gg n$) & "Nhớ mặt tòa nhà" (*Building Fingerprinting*):**
   - Mạng có **`1,369` tham số** nhưng chỉ huấn luyện trên **4 tòa nhà** (`~60–76` sự kiện option/iter).
   - Các feature quy mô tĩnh được đưa vào v5 (`log_n_zones`, `log_c_tot`, `prev_day_occ_peak` — L501) vô tình đóng vai trò như **"mã định danh (ID)"** giúp mạng ghi nhớ hành vi riêng của 4 tòa nhà train thay vì học quy luật vật lý bất biến.
3. **Iterative Validation Leakage trên 1 Fold duy nhất (`Fold 1 = B2, B5`):**
   - Việc tinh chỉnh liên tục qua nhiều phiên bản trong khi chỉ kiểm chứng trên đúng `10` kịch bản `7d` của `Fold 1` vô tình biến tập validation thành một phần của vòng tối ưu.
4. **Vách đá phạt tiện nghi bất đối xứng (`65,000×`) & kẽ hở của `opt_trust` trên 30 ngày:**
   - Trên chuỗi 30 ngày, trong 3–5 ngày đầu ôn hòa (`min_margin >= 0.04`), cơ chế tự phục hồi cho phép `opt_trust` bò ngược lên `1.0`. Khi sang Tuần 2–3 thời tiết đột ngột gắt hơn, mạng ở mức `1.0` ăn cú phạt tiện nghi đầu tiên trước khi kịp hạ trust về 0 — mà 1 cú phạt bậc hai xóa sạch lãi năng lượng cả tuần!
5. **Trần cấu trúc vật lý của nền 1 nút (Structural Ceiling):**
   - Biên lợi nhuận tối đa mà `SMDP v5` vắt thêm được trên `Crown v6` là `+0.0025` trên `-9.6974` (**chỉ ~`0.026%`!**). Trong khi đó, nút cổ chai khổng lồ của toàn bộ nhánh `Crown` lại nằm ở **kiến trúc vật lý 1 nút + khóa áp suất đơn `p_exact` vào phòng tệ nhất** — điều mà 4 scalar residual của SMDP không bao giờ sửa được!

---

### Ba Insight Lớn Định Hình Toàn Bộ Phần Sau Của Dự Án
Thất bại có kiểm soát của `SMDP GePPO` **không hề vô ích** — ngược lại, nó chính là bước ngoặt khoa học dẫn thẳng tới 3 thành tựu lớn nhất của nhóm:

1. **Thiết lập Quy chuẩn Đánh giá 30 ngày CRN bắt buộc (*Mandatory Gate 1*):**
   - Chấm dứt hoàn toàn việc tin vào điểm `7 ngày`! Mọi cải tiến sau đó đều bắt buộc vượt qua bài kiểm tra **`18×30d` / `30×30d` CRN** và bộ **OOD 12 tòa ẩn (`ood_v4`)** — chính quy trình này đã bắt sống cú bẫy `occ_min_samples = 4` (tụt **`25.4×`** từ 7d sang 30d trong kiểm toán `226` containers) và mở khóa `CleanV3 × Crown` (`07_h34 = 0.00957` LB).
2. **Đổi chiến lược từ "vá residual RL trên nền 1 nút" sang "nâng cấp mô hình vật lý 2 nút + lưới 3D":**
   - Khi nhận ra biên lợi nhuận vắt từ `Crown v6` bằng RL chỉ là `+0.026%` nhưng rủi ro OOD rất cao, nhóm dồn lực sang **`TwoNodeDispatchPolicy`** (2 nút Không khí + Khối nhiệt bê tông & lưới 3D `504` điểm + 6 nâng cấp của nhóm), tạo cú nhảy khổng lồ **`+1.20860`** trên `18×30d` (`18/18` thắng) và đưa Public LB tụt thẳng từ **`0.00958 → 0.00931`**!
3. **Thiết kế lại hoàn toàn bài toán Dữ liệu cho Học Máy tương lai (`Proc 7d`, `10.13M` mẫu):**
   - Từ bài học `p >> n` (4 tòa nhà), `arm0-lock`, và `90×` thiên lệch ban đêm, Tuân đã xây dựng bộ dữ liệu **`Proc 7d`** trên **10 tòa nhà procedural hoàn toàn mới (`UED`) × 18 dải thời tiết × đa chính sách (`Crown v6 + PIDWaterReset`)**, vượt qua **4/4 cổng kiểm toán** (`VIF_max = 1.585`, `Zero Leakage`, `OOD MAE = 0.0445°C`, `Bellman Q-rank = 1.0`) — đặt nền tảng sạch để huấn luyện Value Critic $V_\phi(s)$ dài hạn tích hợp trực tiếp vào lưới `504` điểm trong nghiên cứu tương lai.

---

## 5. Bộ 5 Câu Hỏi "Xoáy – Đáp Xoay" Cho Tuân Khi Bảo Vệ Phần `SMDP GePPO`

1. **Hỏi:** *Tại sao các em dùng Paired Control Variate ($\Delta r_m = R_m(\pi_\theta) - R_m(\pi_0)$) thay vì học mạng Critic $V_\phi(s)$ như PPO chuẩn?*
   - **Đáp:** Trong HVAC, `>99%` phương sai phần thưởng đến từ thời tiết và kích thước tòa nhà ($-2$ đến $-10$), trong khi mức cải thiện trên nền `Crown v6` chỉ cỡ $10^{-3}\text{--}10^{-2}$. Sai số xấp xỉ của Critic lớn hơn nhiều lần tín hiệu cần học. Dùng thưởng tất định của $\pi_0$ dưới cùng hạt giống CRN làm Control Variate vừa khử phương sai thời tiết về `0`, vừa thỏa mãn bảo toàn viễn vọng chính xác (`sum(dr) + passive_dr == R_ep(pi) - R_ep(pi_0)`).
2. **Hỏi:** *GePPO khác gì PPO chuẩn về mặt công thức toán, và tại sao phải dùng nó ở đây?*
   - **Đáp:** PPO chuẩn cắt tỷ số $\rho = \pi_\theta / \pi_{\text{old}}$ quanh tâm `1.0`, chỉ dùng được dữ liệu on-policy của vòng hiện tại. Vì SMDP chỉ có `~60–76` option events/vòng nên cần tái sử dụng replay nhiều vòng cũ ($\pi_{\text{behav}}$). GePPO dịch tâm vùng cắt về tỷ số tham chiếu $\rho_{\text{ref}} = \mathrm{clip}(\pi_{\text{old}}/\pi_{\text{behav}}, 0.5, 2.0)$, vừa giữ đảm bảo cải thiện đơn điệu (Queeney et al., NeurIPS 2021) vừa tận dụng được dữ liệu off-policy.
3. **Hỏi:** *Cầu phương Gauss-Hermite 7 điểm trong Stage-1 có ý nghĩa toán học gì? Sao không lấy mẫu Monte Carlo hay tối ưu điểm trực tiếp?*
   - **Đáp:** Tối ưu điểm trực tiếp dễ đẩy hành động sát vách đá phạt comfort bậc hai; lấy mẫu Monte Carlo thì có phương sai cao. Gauss-Hermite 7 điểm tính tích phân kỳ vọng dưới nhiễu $\mathcal{N}(0, \sigma_{\text{rob}}^2)$ chính xác cho đa thức đến bậc `13` với **0 phương sai**, khả vi trực tiếp qua nội suy tuyến tính từng đoạn trên lưới phản thực tế, và tự động đẩy chính sách lùi xa khỏi các vùng vách đá comfort.
4. **Hỏi:** *Tại sao chuẩn hóa Advantage của `O1` dùng Zero-Baseline RMS (không trừ mean), còn `O2/O3` lại trừ mean?*
   - **Đáp:** Tại `O1` đầu ngày chưa có nợ nhiệt pha trước nên $\Delta G = 0$ tại $a = 0$ là mốc chuẩn thật — nếu trừ mean thì các hành động thua Base nhẹ sẽ bị biến thành Advantage dương. Ngược lại, `O2/O3` kế thừa dư âm nhiệt buổi sáng của `O1` (dịch hằng số toàn bộ mẫu trong ngày), nên phải trừ mean để tách riêng đóng góp của chính `O2/O3`.
5. **Hỏi:** *Tóm lại trong 2 câu: Tại sao `SMDP v5` lập kỷ lục `OOF 7d` (`-9.6949`, `8/0/2`) nhưng lại thua `Crown v6 Base` trên `Public LB 30d` (`0.00959–0.00960` vs. `0.00958`)?*
   - **Đáp:** Do **3 nguyên nhân chính**: (1) *Week-1 RLS overfit* — trên chuỗi 3.5–7 ngày, SMDP học bù sai số quá độ lúc RLS chưa hội tụ, sang Tuần 2–4 trên chuỗi 30 ngày thì phần bù này trở nên thừa/quá tay; (2) $p \gg n$ (`1,369` tham số học trên 4 tòa nhà kèm feature tĩnh `log_n_zones`, `log_c_tot`) và validation leakage trên 1 Fold; (3) biên lợi nhuận còn lại của nền 1 nút quá nhỏ (`~0.026%`) so với vách đá phạt comfort `65,000×` trên tòa OOD.
