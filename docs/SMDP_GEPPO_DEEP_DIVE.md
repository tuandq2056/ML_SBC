# Phân tích Chuyên sâu: SMDP Options + GePPO (`hierarchical_residual_ppo.py`)

> Tài liệu tổng hợp ôn tập bảo vệ — đối chiếu trực tiếp từ mã nguồn `hierarchical_residual_ppo.py` và số liệu thực nghiệm trong báo cáo (`paper_latex_v3/sections/05_results.tex`, `paper_latex_v3/sections/appendix.tex`).

---

## 1. Những điểm yếu mà các thế hệ cũ đã phơi bày

Trước khi thiết kế `SMDP Options + GePPO`, các thế hệ RL điều khiển theo bước 5 phút đi trước (`TD3+BC`, `Warp-IQL`, `AHU-IQL`, `ZoneWorldModel + DPC`) đã bộc lộ **3 điểm yếu chí mạng** kèm số liệu thực nghiệm rõ ràng:

1. **Điều khiển từng bước 5 phút (288 bước/ngày) cực kỳ dễ phá ổn định tầng vật lý:**
   * **`TD3+BC symlog`** (RL 5 phút thô): sập xuống **`-19.8996`** (tệ gấp **`4×`** so với mốc nền `-4.9` trên thang 7 ngày cũ).
   * **`ZoneWorldModel + DPC`** (lái 5 phút qua World Model): sập xuống **`-399.641`** trên `fairbanks_2` do sai số mô hình tích lũy qua chuỗi bước dài và phép gộp trung bình (`mean-pool`).
   * Phân tích trắng (`audit.py`) trên **`Crown v6`** cho thấy bộ vật lý đã kiểm soát **`97.1%–97.3%`** thành phần Energy + Carbon; ở tòa nhà sát biên như `phoenix_6`, biên độ an toàn nhiệt độ chỉ còn **`0.16°C`** — chỉ cần RL 5 phút nới tay nhẹ vài bước là rơi thẳng vào vách phạt thoải mái (tăng phạt **`3.9×`**). Ngay cả **`Warp-IQL`** muốn sống sót cũng bắt buộc phải gắn khiên bảo vệ `0.05` (giảm đuôi vi phạm **`8.7×`**).

2. **Mạng Critic bị nhiễu thời tiết áp đảo & mù trước hiệu ứng trễ từ sáng đến chiều:**
   * **Nhiễu thời tiết chiếm gần hết phương sai:** Trong `Warp-IQL` (`Data V2`), khi đổi từ phần thưởng thô sang phần thưởng chênh lệch $\Delta r = r_{\text{AI}} - r_{\text{gốc}}$ (chạy cùng thời tiết), phương sai nhiễu thời tiết giảm tới **`99.58%`** (`-4.9018 -> -4.8891 -> -4.8778`). Điều đó chứng tỏ gần như toàn bộ biến động reward thô đến từ thời tiết chứ không phải hành động của AI.
   * **Critic 1 bước (`TD(0)`) bị thiên lệch ban đêm:** Trọng số học bị dồn lệch **`90×`** vào các bước nhàn rỗi ban đêm. Khi sửa bằng cách dự đoán lợi ích dài hạn `H=24` ở `HistoryAWRPolicyNet`, sai số `RTG MAE` giảm từ `0.1307` xuống `0.1108`, tương quan Pearson tăng từ `0.7980` lên **`0.8763`**.
   * **Nợ nhiệt liên pha (`Inter-phase thermal debt`):** Ở `SMDP v4`, hành động bật sớm buổi sáng gây nợ nhiệt kéo sang buổi trưa làm mất **`-0.1716`** điểm — bằng chứng trực tiếp cho thấy một quyết định lúc 8h sáng ảnh hưởng nặng đến buổi chiều mà ước lượng ngắn hạn không bắt được.

3. **Lệch phân phối giữa tập train cũ và bộ điều khiển nền mới (`Base-Distribution Shift`):**
   * Dữ liệu offline `Data V3` bị khóa chặt quanh bộ nền cũ `arm0`: **`90.5%`** số rollout có độ lệch regret $\delta_\tau < 0.03$, nhiệt độ nước trung bình của `arm0` là **`338.54 K`**.
   * Khi nâng cấp bộ điều khiển vật lý lên `Arm 5` (nhiệt độ nước trung bình giảm xuống **`326.27 K`**, lệch **`12.27 K`**), mạng **`AHU-IQL`** học từ `Data V3` (dù từng thắng `21/30` với `+0.0195` trên nền cũ) bị sập giá trị Q xuống **`-1.6875`** trên `fairbanks`; còn **`35D Param-IQL`** đem lên Public LB chỉ hòa hoàn toàn (**`0.00984` vs `0.00984`**).

---

## 2. Các Insight cốt lõi cần giải quyết

Từ 3 thất bại trên, kiến trúc mới bắt buộc phải thỏa mãn **4 yêu cầu**:
1. **Tách tầng điều khiển theo thời gian:** Không tranh việc lái vòng lặp 5 phút với `Crown v6`. AI chỉ làm "quản lý theo ca", ra vài quyết định vĩ mô mỗi ngày ở các cửa sổ thực sự có dư địa.
2. **Triệt tiêu nhiễu thời tiết mà không cần mạng Critic:** Định giá trực tiếp công/tội của AI trên đúng đơn vị điểm thật của cuộc thi, loại bỏ sai số xấp xỉ của mạng $V_\phi(s)$.
3. **Gắn trách nhiệm xuyên suốt trong ngày:** Hành động buổi sáng phải chịu trách nhiệm cho kết quả nhiệt độ của cả buổi trưa và buổi chiều cùng ngày để xóa nợ nhiệt liên pha.
4. **Học trực tiếp trên bộ nền hiện hành & chống quá khớp đỉnh nhọn:** Không học lại log offline của bộ nền cũ; lúc mới khởi tạo phải giống hệt `Crown` (`bit-for-bit parity`), cập nhật thận trọng và chọn vùng tham số phẳng.

---

## 3. Khung `SMDP Options + GePPO` giải quyết được những vấn đề gì?

| Vấn đề của thế hệ cũ | Cơ chế giải quyết trong `SMDP Options + GePPO` |
| :--- | :--- |
| **1. Lái 5 phút phá ổn định tầng vật lý** | Giữ nguyên `Crown v6` chạy vòng lặp 5 phút bên dưới; AI chỉ can thiệp **3–4 lần/ngày** qua 4 pha (`o1_lrn`, `o2_morn`, `o2_peak`, `o3`), tắt hoàn toàn vào ngày 1 và ban đêm/cuối tuần (`PASSIVE`), kèm cổng biên nhiệt độ cứng (`>= 0.24 K` ở `O2`, `>= 0.18 K` ở `O3`). |
| **2. Critic đoán sai vì nhiễu & nợ nhiệt giữa pha** | Chạy song song cặp đối chứng `[AI + Crown]` và `[Crown gốc]` trên **cùng một chuỗi ngẫu nhiên thời tiết (`CRN`)**, lấy hiệu từng bước `step_r - base_step_r` để **bỏ hoàn toàn mạng Critic**, và cộng dồn phần thưởng cùng ngày (`gamma_opt = 1.0`) để bắt `O1` gánh nợ nhiệt cả ngày. |
| **3. Lệch phân phối khi nâng cấp bộ nền** | Bỏ hẳn dữ liệu offline cũ; chạy rollout **Online trực tiếp trên `Crown v6`**, khởi tạo bằng **Stage 1 (7-pt Gauss-Hermite)** trên đường cong phản thực tế để chọn vùng phẳng, rồi tinh chỉnh bằng **Stage 2 (`GePPO` + Neo KL + KL Early Stop)**. |

---

## 4. Cơ sở Lý thuyết & Chứng minh Toán học

### 4.1. Trừu tượng hóa thời gian — SMDP Options (Sutton, Precup & Singh, 1999)
* **Tài liệu gốc:** Sutton, R. S., Precup, D., & Singh, S. (1999). *Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning*. Artificial Intelligence, 112(1–2), 181–211.
* **Toán học:** Thay vì MDP bước cố định $\Delta t = 5\text{ phút}$, mỗi Option $o_k$ kéo dài qua khoảng thời gian biến thiên $[t_{\text{start}}, t_{\text{acct}})$ trong khi chính sách cơ sở $\pi_0$ (`Crown v6`) điều khiển từng bước bên dưới. Gọi $\delta_t = r_t^{\pi_\theta} - r_t^{\pi_0}$ là phần thưởng chênh lệch tại bước $t$. Phần thưởng trực tiếp của Option $k$ là:
  $$\Delta r_k = \sum_{t=t_{\text{start}}}^{t_{\text{acct}}-1} \delta_t$$
  Khi đặt hệ số chiết khấu liên pha $\gamma_{\text{opt}} = 1.0$ trong **cùng một ngày**, tổng phần thưởng thỏa mãn **đẳng thức bảo toàn cộng lồng (telescoping conservation)**:
  $$\sum_{k \in \text{ngày}} \Delta r_k + \Delta r_{\text{passive}} = \sum_{t=0}^{T-1} \big(r_t^{\pi_\theta} - r_t^{\pi_0}\big)$$
  Return mục tiêu của Option $k$ được tính lùi từ cuối ngày về đầu ngày:
  $$dG_k = \begin{cases} \Delta r_k + \gamma_{\text{opt}}\, dG_{k+1}, & \text{nếu } \mathrm{day}(k+1) = \mathrm{day}(k) \\ \Delta r_k, & \text{nếu là Option cuối cùng trong ngày} \end{cases}$$
  *Hệ quả:* Không thất thoát bất kỳ bước điểm nào so với metric thật, và `O1` buổi sáng phải chịu trách nhiệm toàn phần nếu làm `O2`, `O3` buổi chiều bị phạt.

### 4.2. Triệt tiêu Critic không chệch — Paired Control Variates + CRN
* **Tài liệu gốc:** Lý thuyết giảm phương sai Monte Carlo bằng *Control Variates* kết hợp *Common Random Numbers (CRN)*.
* **Toán học:** Gọi $\xi = (\xi_0, \dots, \xi_{T-1})$ là chuỗi biến ngẫu nhiên ngoại sinh của môi trường (được khóa cùng seed tại từng bước thời gian $t$). Xét hiệu $\Delta R(\theta, \xi) = R(\pi_\theta, \xi) - R(\pi_0, \xi)$. Phương sai của nó là:
  $$\mathrm{Var}\big(\Delta R(\theta, \xi)\big) = \mathrm{Var}\big(R(\pi_\theta, \xi)\big) + \mathrm{Var}\big(R(\pi_0, \xi)\big) - 2\,\mathrm{Cov}\big(R(\pi_\theta, \xi), R(\pi_0, \xi)\big)$$
  Vì $\pi_\theta$ nằm trong vùng lân cận của $\pi_0$ và chịu cùng chuỗi thời tiết $\xi$, hiệp phương sai $\mathrm{Cov}$ rất lớn $\Rightarrow$ phương sai ngoại sinh bị triệt tiêu gần như hoàn toàn. Mặt khác, vì $\pi_0$ không phụ thuộc vào tham số $\theta$:
  $$\nabla_\theta \mathbb{E}[\Delta R(\theta, \xi)] = \nabla_\theta \mathbb{E}[R(\pi_\theta, \xi)] - \underbrace{\nabla_\theta \mathbb{E}[R(\pi_0, \xi)]}_{= 0} = \nabla_\theta \mathbb{E}[R(\pi_\theta, \xi)]$$
  Gradient hoàn toàn **không chệch (unbiased)**, cho phép **loại bỏ hoàn toàn mạng Critic $V_\phi(s)$**.

### 4.3. Khởi tạo đồng nhất tuyệt đối — Zero-Anchored Sigmoid
Mỗi Option head trong `SMDPOptionNumpyActor` kết hợp một nhánh tuyến tính và một nhánh phi tuyến hạng thấp:
$$\mu_{\text{res}}(x) = 3.5 \cdot \tanh\left(\frac{x W_{\text{lin}} + b_{\text{out}} + \tanh(x W_1 + b_1) W_2}{3.5}\right)$$
Với kênh nới biên nhiệt độ $a_{\text{relax}} \in [0, 1)$, nếu dùng hàm sigmoid thường $\sigma(z_0 + \mu_{\text{res}})$ thì ngay tại khởi tạo 0 ($\mu_{\text{res}} = 0$), đầu ra vẫn khác 0 ($\sigma(z_0) > 0$), làm lệch bộ gốc ngay từ đầu. Phép biến đổi **Zero-Anchored Sigmoid** khắc phục triệt để:
$$a_{\text{relax}}(\mu_{\text{res}}) = \max\left(0,\; \frac{\sigma(z_0 + \mu_{\text{res}}) - \sigma(z_0)}{1 - \sigma(z_0)}\right)$$
Tại $\mu_{\text{res}} = 0 \Rightarrow a_{\text{relax}}(0) = 0.0$ chính xác tuyệt đối.

### 4.4. Chống quá khớp đỉnh nhọn — Cầu phương Gauss-Hermite 7 điểm (Stage 1)
Trên các đường cong phản thực tế đo bằng CRN qua các mốc hành động (`knots`), ta định nghĩa hàm lợi ích sợ rủi ro $U(a)$:
$$U(a) = \begin{cases} \Delta r(a) - 4.0\,\max(0, -\Delta c(a) - 0.001) - 2\times 10^{-5}\cdot\mathbb{I}_{a\neq 0}, & \Delta r(a) \ge 0 \\ 2.0\,\Delta r(a) - 4.0\,\max(0, -\Delta c(a) - 0.001) - 2\times 10^{-5}\cdot\mathbb{I}_{a\neq 0}, & \Delta r(a) < 0 \end{cases}$$
Thay vì tối ưu đơn điểm tại $\mu_{\text{lat}}$ (dễ rơi vào đỉnh nhọn cục bộ trên 7 ngày), ta tối ưu kỳ vọng dưới nhiễu Gaussian $u \sim \mathcal{N}(\mu_{\text{lat}}, \sigma_{\text{rob}}^2)$ bằng **cầu phương Gauss-Hermite 7 điểm**:
$$\mathbb{E}_{u \sim \mathcal{N}(\mu_{\text{lat}}, \sigma_{\text{rob}}^2)}[U(a(u))] \approx \sum_{m=1}^{7} w_m\, U_{\text{interp}}\big(a(\mu_{\text{lat}} + \sigma_{\text{rob}}\, z_m)\big)$$
với 7 nút chuẩn $z_m \in \{\pm 3.7504, \pm 2.3668, \pm 1.1544, 0\}$ và trọng số $w_m$ tương ứng. Nếu một điểm $\mu_{\text{lat}}$ nằm sát vách phạt comfort, các điểm nút ở rìa sẽ kéo kỳ vọng sụt mạnh $\Rightarrow$ ép mô hình chọn **vùng phẳng an toàn**.

### 4.5. Cập nhật chính sách có tái sử dụng mẫu — GePPO (Queeney et al., NeurIPS 2021) (Stage 2)
* **Tài liệu gốc:** Queeney, J., Paschalidis, I. C., & Cassandras, C. G. (2021). *Generalized Proximal Policy Optimization with Sample Reuse*. NeurIPS 2021.
* **Toán học:** Để tái sử dụng các rollout từ `replay_window` vòng gần nhất (sinh bởi $\pi_{\text{behav}}$) mà vẫn giữ vùng tin cậy bám quanh chính sách hiện tại $\pi_{\text{old}}$, đặt:
  $$\rho_\theta = \frac{\pi_\theta(u|x)}{\pi_{\text{behav}}(u|x)}, \qquad \rho_{\text{ref}} = \mathrm{clip}\left(\frac{\pi_{\text{old}}(u|x)}{\pi_{\text{behav}}(u|x)},\; 0.5,\; 2.0\right)$$
  Hàm mục tiêu GePPO kẹp tỷ số quanh $\rho_{\text{ref}}$ thay vì quanh $1.0$:
  $$\mathcal{L}_{\text{GePPO}}(\theta) = -\mathbb{E}\Big[\min\big(\rho_\theta \hat{A},\; \mathrm{clip}(\rho_\theta,\, \rho_{\text{ref}}(1-\epsilon),\, \rho_{\text{ref}}(1+\epsilon))\hat{A}\big)\Big] + \beta_{\text{anchor}} m_k \mathbb{E}\left[\frac{(\mu_\theta - \mu_{\text{ref}})^2}{2\sigma_0^2}\right]$$
  Sau mỗi epoch, phân kỳ KL không âm $\widehat{\mathrm{KL}} = \mathbb{E}[e^{\Delta \log p} - 1 - \Delta \log p]$ được kiểm tra để dừng sớm ngay khi $\widehat{\mathrm{KL}} > \mathrm{kl\_stop}$.

---

## 5. Lựa chọn Tham số & Đối chiếu Dòng Code Engineering

Toàn bộ phần triển khai nằm trong `hierarchical_residual_ppo.py`:

| Hạng mục Engineering | Tham số cụ thể & Lý do vật lý / thống kê | Vị trí dòng code |
| :--- | :--- | :--- |
| **Khóa pha & Rào biên vật lý** | `o1_day1 = 0.0` (ngày 1 bộ `CtrlY` đang khởi động nguội); ở `v5`, khóa `tank_ok = 0.0` tại `O2/O3` (tránh dao động bồn nước nóng); chỉ cho mở `relax` khi `calm_frac >= 0.55` & `min_occ_margin >= 0.24 K` (`O2`), hoặc `calm_frac >= 0.35` & `min_occ_margin >= 0.18 K` (`O3`) để bảo vệ tuyệt đối các tòa sát biên như `phoenix_6` (chỉ dư `0.16°C`). | `L613–L669` (`compute_smdp_option_mask`) |
| **Kiến trúc siêu gọn & Neo 0** | `SMDPOptionNumpyActor` (tổng `1,369` tham số ở `v5`, `544` ở `v4`, chạy NumPy thuần `0 PyTorch` lúc suy luận); hàm `_zero_anchored_sigmoid` đảm bảo khởi tạo giống hệt `Crown` từng bit. | `L878–L952` (`SMDPOptionNumpyActor`) |
| **Tin cậy trực tuyến (`opt_trust`)** | Khi chạy thật trên tòa nhà mới, mức tin cậy khởi đầu thấp (`o1_lrn: 0.35`, `o2_morn: 0.30`, `o2_peak: 0.30`, `o3: 0.45`), chỉ tăng thêm `+0.12` sau mỗi pha kéo dài $\ge 6$ bước không vi phạm comfort và giữ biên $\ge 0.04\text{ K}$. | `L1026–L1053` (`SMDPOptionRuntime`) |
| **Đồng bộ hạt giống CRN** | Gọi `_seed_step_crn(scen_label, st, _seed_kernel_rng)` trước mỗi `env.step(act)` để khóa chuỗi nhiễu thời tiết/mô phỏng giống hệt nhau giữa bản AI và bản gốc. | `L1965–L1993` (`_smdp_rollout_worker`) |
| **Stage 1: GH 7 điểm & Phạt L2** | 7 điểm `gh_z, gh_w`; phạt **`2.0×`** khi `dr < 0`, **`4.0×`** khi vi phạm comfort `> 0.001`, phí hành động `2e-5`; bán kính làm trơn $\sigma_{\text{rob}} = 0.12$ (`O1`, nhạy cảm hơn) và `0.18` (`O2/O3`); phạt L2 nhánh MLP `4e-3 * w2^2` gấp ~`6.7×` nhánh tuyến tính `6e-4 * w_lin^2` để ưu tiên luật vật lý tuyến tính thay vì học vẹt 4 tòa train. | `L2207–L2306` (`_fit_smdp_counterfactual_policy`) |
| **Cộng lồng cùng ngày** | `compute_telescoping_smdp_returns`: cộng dồn `dG` lùi trong cùng `day_idx` (với `gamma_opt = 1.0` ở cấu hình `v5`). | `L2868–L2907` |
| **Cân bằng khí hậu & Advantage** | Trọng số kịch bản $w_s = 1/\sqrt{\max(\mathrm{RMS}_s, 0.015)}$ để tòa lạnh (biên độ $\pm 0.020$) không nuốt mất gradient của tòa mát ($\pm 0.002$). Ở `O1`, phạt bất đối xứng `1.4×` khi âm và chuẩn hóa theo `RMS` không trừ mean (vì $a=0 \Rightarrow dG=0$ là mốc chuẩn thật); ở `O2/O3`, trừ mean để không bị phạt oan bởi nợ nhiệt kế thừa từ buổi sáng. | `L3465–L3470`, `L3528–L3538` (`train_smdp_options`) |
| **Siêu tham số GePPO & Ngắt KL** | `train_steps = 1368` (~4.75 ngày), `clip_eps = 0.20`, `replay_window = 2`, `ppo_epochs = 8`, `beta_anchor = 0.015` (nhân `0.45` cho `O2`, `0.55` cho `O3`), dừng cập nhật ngay khi $\widehat{\mathrm{KL}} > \mathrm{kl\_stop} = 0.035$. | `L2932–L2939`, `L3505–L3569` |

---

## 6. Kết quả thực nghiệm — Có ổn không? Không ổn ở đâu?

### 6.1. Kết quả đạt được
* **Trên tập kiểm chứng chéo 7 ngày (`Fold-1 7d`):** **Đạt kỷ lục toàn nhánh RL** — `SMDP v5` đạt **`-9.6949`**, thắng `8/10` kịch bản so với `Crown v6` thuần (`-9.6974`).
* **Trên tập thi 30 ngày (`Public LB`):**
  * `Crown v6 + SMDP Options v5` (bản best 7d OOF): **`0.00960`**
  * `Crown v6 + SMDP v5` (có cầu phương 7-pt Gauss-Hermite): **`0.00959`** (cải thiện được `0.00001` nhờ làm phẳng đỉnh nhọn)
  * `Crown v6` gốc (tắt hoàn toàn RL): **`0.00958`**

### 6.2. Đánh giá trung thực: Ổn về thuật toán trên 7 ngày, nhưng CHƯA ỔN khi kéo dài ra 30 ngày
Về mặt thiết kế thuật toán, `SMDP Options + GePPO` đã giải quyết trọn vẹn cả 3 căn bệnh của các đời RL trước (không bao giờ sập như `TD3+BC` hay `DPC`, loại bỏ hoàn toàn mạng Critic, và không bị lệch phân phối bộ nền cũ). Tuy nhiên, xét trên thước đo cuối cùng là vận hành **30 ngày** trên Public LB, việc gắn thêm `SMDP` vẫn làm điểm **kém đi nhẹ (`0.00959` so với `0.00958`)** so với để nguyên bộ vật lý `Crown v6`.

### 6.3. Không ổn ở đâu? (2 nguyên nhân gốc rễ)
1. **Quá khớp vào giai đoạn quá độ Tuần 1 (`Week-1 RLS Overfit`):**
   Toàn bộ quá trình huấn luyện (`1368` bước $\approx 4.75$ ngày) và đánh giá chéo (`2016` bước $= 7$ ngày) đều diễn ra trong **Tuần đầu tiên**. Ở Tuần 1, bộ ước lượng tham số nhiệt trực tuyến `RLS` của `Crown v6` vẫn đang trong pha khởi động và hội tụ dần, nên còn tồn tại sai số dự báo nhất định — tạo ra "khe hở" để `SMDP` học cách can thiệp bù đắp và ăn điểm (`8W/2L` trên 7 ngày). Nhưng khi ra bài thi **30 ngày**, suốt **Tuần 2 đến Tuần 4**, bộ `RLS` của `Crown v6` đã hội tụ sát vật lý thật; lúc này thói quen can thiệp học từ Tuần 1 của `SMDP` trở nên **dư thừa và lệch pha**, làm hao hụt điểm ở 3 tuần sau.
2. **Trần tối ưu của bộ nền 1-node đã quá sát biên:**
   `Crown v6` đã giải quyết `97.1%–97.3%` bài toán Energy + Carbon ở tầng vật lý (`0.00958`), để lại biên độ cải thiện cực mỏng cho việc điều chỉnh lịch bật sớm hay nới biên nhiệt độ. Muốn bứt phá thực sự trên 30 ngày (`0.00958 -> 0.00931`), nút thắt nằm ở cấu trúc vật lý tầng dưới (chuyển từ mô hình nhiệt 1 nút sang mô hình **2 nút nhiệt + tối ưu hóa phân phối lưới 3 chiều** trong `TwoNodeDispatchPolicy`), chứ không nằm ở việc chỉnh nhẹ tham số vĩ mô phía trên bộ 1 nút.
