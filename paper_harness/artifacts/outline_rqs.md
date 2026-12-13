# NeurIPS Paper Architecture, Research Questions & Unified Notation Contract (`outline_rqs.md`)

- **Mã học phần & Nhóm:** `INT3405E2___ML_TNP` — **Nhóm 16 (Group 16)**
- **Tác giả (Đóng góp ngang nhau — Equal Contribution):**
  - **Đinh Quang Tuân** (`24021654` — `tuandq2056`)
  - **Hoàng Đức Nhuận** (`24021590` — `meoluoi`)
  - **Nguyễn Duy Phong** (`24020269` — `dphongn`)

---

## 1. Tiêu đề Báo cáo & Luận điểm Học thuật Trung tâm (Title & Core Thesis)

### Tiêu đề Chính thức (Song ngữ Chuẩn Báo cáo Học thuật NeurIPS)
> **Physics-Informed Grey-Box Adaptation, Closed-Form Two-Node 3D Dispatch, and Horizon-Safe Learning for Scalable Multi-Zone HVAC Control**
> *(Thích nghi Vật lý Xám, Quy hoạch Nghiệm Đóng 3 Chiều Hai Nút Nhiệt và Học Tăng cường An toàn Chân trời Dài cho Điều khiển HVAC Đa Vùng Quy mô Lớn)*

### Luận điểm Trung tâm (Core Thesis)
Điều khiển tối ưu hệ thống HVAC thương mại đa vùng dưới ràng buộc bảo toàn năng lượng (`Boiler(energy_balance=True)`), độ trễ quan sát cảm biến (`POMDP observation_delay = 1`) và sự bất định cấu hình thiết bị ẩn (`Boiler` có bồn trữ nhiệt vs. `ASHP` không bồn chứa, số lượng phòng biến thiên $V \in [23, 139]$) không thể giải quyết hiệu quả bằng Học tăng cường hộp đen đầu-cuối (vốn sụp đổ do ngoại suy hành động lai `>150` chiều hoặc quá khớp chân trời ngắn `7d -> 30d`), và cũng không đạt tối ưu toàn cục nếu dùng các quy tắc vật lý tách vòng tuần tự 1 nút không khí.

Báo cáo chứng minh một lộ trình khoa học khép kín qua **4 Câu hỏi Nghiên cứu (`RQ1–RQ4`)**: từ **(i)** nhận dạng hệ thống trực tuyến căn chỉnh trễ và cảm biến cư trú nhân quả `+70 W` (`Crown v4–v7` & `CleanV3 × Crown`, hạ chi phí LB từ `~0.01000` xuống **`0.00957`**), sang **(ii)** giải đồng thời cân bằng nhiệt 2 nút (không khí + khối kết cấu công trình) trên lưới đóng 3 chiều `504` điểm (`TwoNodeDispatchPolicy`, đạt **`0.00931` Public LB** với tốc độ **`2.68 ms/step`**), đồng thời **(iii–iv)** giải mã định lượng ranh giới thành công/thất bại của Safe Offline RL, Hierarchical `SMDP Options PPO`, Neural `ZoneWorldModel + DPC` và xác lập giao thức kiểm định không rò rỉ (`SOTA Proc 7d` `10.13M` mẫu + `370` container Modal CRN `30d/OOD`).

---

## 2. Bốn Câu hỏi Nghiên cứu Xương sống (The Four Research Questions)

| Mã RQ | Phát biểu Câu hỏi Nghiên cứu | Các Trụ cột & Thành viên Phủ sóng | Bằng chứng Định lượng Trọng tâm từ `evidence_ledger.md` |
| :---: | :--- | :--- | :--- |
| **RQ1** | **Nhận dạng Trực tuyến, Căn chỉnh Trễ POMDP & Cộng hưởng Vật lý Xám:** *Làm thế nào để nhận dạng trực tuyến động lực nhiệt, cấu hình nguồn nhiệt ẩn (`Boiler` vs. `ASHP`) và trạng thái rời phòng ngẫu nhiên dưới độ trễ cảm biến 1 bước (`corr = 1.0`) mà vẫn bảo toàn an toàn tiện nghi trên mọi vùng khí hậu?* | `dphongn`, `meoluoi`, `tuandq2056` (`NextGen Arm 5 -> Apex v2 -> Crown v4–v7 -> CleanV3×Crown`) | `310 K` Free-Coast + Hermite $3p^2-2p^3$ (`0.00984` LB); Poisson Vacancy `5.0% -> 0.24%/ngày` (`+0.4565` ở `B7/phx`); `Crown v4` (`0.00971` LB); `OccSense +70 W` (`SNR -0.42 -> +30.01`, `0.00958` LB); Giai thừa $2^3$ `30×30d` chứng minh cộng hưởng phi tuyến **`H3 × H4`** (`H3` lẻ `-0.916e-6`, `H3+H4` **`+13.972e-6` `5W/25T/0L`**, **`0.00957` LB**). |
| **RQ2** | **Khớp nối Đa Vòng Lặp & Quy hoạch Nghiệm Đóng 3 Chiều Hai Nút Nhiệt:** *Tại sao việc mô hình hóa nút khối nhiệt kết cấu thứ hai và giải đồng thời lưới 3 chiều `(9 Pressure × 14 SAT × 4 Recirc = 504-pt)` lại tạo bước nhảy hiệu năng vượt xa các bộ điều khiển vật lý tách vòng 1 nút?* | `meoluoi` (kế thừa minh bạch khung `HeatBalanceDispatchPolicy` của `nmindui` + tích hợp tri thức vật lý toàn nhóm) | `TwoNodeDispatchPolicy` đạt **`0.00931` Public LB** (`2.68 ms/step`), thắng **`18/18` dev (`+1.20860`)** và **`11/12` OOD (`+0.76694`)** gồm 2 tòa `ASHP`; `144` container Leave-One-Out chứng minh **Lưới áp suất 3D đóng góp `+54.48`** và **Nút khối nhiệt thứ 2 đóng góp `+9.65`**. |
| **RQ3** | **Kỹ thuật Dữ liệu, Safe Offline / Hierarchical RL & Khoảng cách Chân trời `7d -> 30d`:** *Trong điều kiện dữ liệu và cấu trúc lá chắn nào Học tăng cường cải thiện an toàn bộ điều khiển nền, và tại sao các chính sách mạng nơ-ron (`SMDP PPO`, `ZoneWorldModel + DPC`) vấp phải bẫy quá khớp chân trời `7d -> 30d` hoặc sụp đổ đóng vòng?* | `tuandq2056`, `meoluoi`, `dphongn` (`Data V1->SOTA Proc 7d`, `Wave 1–7b`, `SMDP v4/v5`, `wm_lab`) | `Data V1->SOTA Proc 7d` (`10.13M` mẫu, `VIF <= 1.585`, `Pure-OOD MAE = 0.0445°C`, `Q-rank = 1.0`); `Counterfactual Δr` khử `99.58%` phương sai thời tiết; `Soft-Margin 0.05` + `DAWN` (`+0.0001 -> +0.0077`) + `wateronly_tau60` (`6/6` thắng `30d`); sửa nợ nhiệt `SMDP v4` ($\gamma_{\text{opt}}=0.20 \to 1.0$) lập kỷ lục `7d` OOF **`-9.6949`** nhưng LB `0.00960` vs `0.00958`; giải mã `DPC` `-399.641` (`0.114°C` vs `0.004–0.011°C` `2R2C` + `mean-pool` che phòng góc). |
| **RQ4** | **Kiểm định CRN Chân trời Dài, Đảo chiều `7d -> 30d` & Độ bền Tham số:** *Làm thế nào để phát hiện sớm hiện tượng đảo chiều `7d WIN -> 30d LOSS` và chứng minh hệ siêu tham số không chứa "magic numbers" quá khớp?* | `tuandq2056`, `dphongn`, `meoluoi` (`Material-Balanced 3-Fold`, `ood_v4`, `370` Modal CRN containers) | `Material-Balanced 3-Fold` giảm lệch fold `1.175 -> 0.283`; phát hiện đảo chiều `Exact Air` & `BranchA tau_rev=0.45` ở tuần `2–4`; chạy **`226` + `144` = `370` container Modal CRN** khóa bảng kiểm toán 4 nhãn (chứng minh cực trị chữ V tại `occ_release_cold_k = 6.0 K`, `occ_min_samples = 8`, `1.65h`, `-5°C`). |

---

## 3. Bảng Khóa Ký hiệu Toán học Thống nhất (Unified Mathematical Notation Lock)

**Tất cả 4 phiên Writer ở Pha 3 BẮT BUỘC dùng đúng các ký hiệu sau (tuyệt đối không tự đặt tên biến khác cho cùng một đại lượng):**

| Ký hiệu LaTeX | Ý nghĩa Vật lý / Toán học | Đơn vị / Miền Giá trị |
| :---: | :--- | :--- |
| $t, \Delta t, N_{\text{steps}}$ | Chỉ số bước thời gian rời rạc; chu kỳ lấy mẫu $\Delta t = 300\text{ s}$ (`5` phút); tổng số bước (`2,016` cho `7d`, `8,640` cho `30d`) | Bước, giây (`s`) |
| $k \in \{1,\dots,K\};\; z \in \{1,\dots,V\}$ | Chỉ số bộ xử lý không khí (`AHU`, $K \in \{1,2,3\}$) và chỉ số phòng/hộp `VAV` ($V \in [23, 139]$) | Không thứ nguyên |
| $T_{z,t},\; T_{m,z,t}$ | Nhiệt độ không khí phòng $z$ (quan sát được) và nhiệt độ nút khối nhiệt kết cấu ẩn (tường/sàn bê tông) tại bước $t$ | $\text{K}$ hoặc $^\circ\text{C}$ |
| $T_{\text{out},t},\; T_{\text{ret},k,t},\; T_{\text{mix},k,t}$ | Nhiệt độ ngoài trời (`OAT`), nhiệt độ gió hồi theo trọng số lưu lượng, và nhiệt độ gió trộn trước dàn lạnh AHU $k$ | $\text{K}$ hoặc $^\circ\text{C}$ |
| $[\underline{T}_{z,t},\; \overline{T}_{z,t}]$ | Dải điểm đặt nhiệt độ tiện nghi phòng $z$: sàn sưởi (`heating setpoint`) $\underline{T}_{z,t}$ và trần làm mát (`cooling setpoint`) $\overline{T}_{z,t}$ | $\text{K}$ |
| $T_{\text{sup,sp},k,t},\; T_{\text{sup},k,t}$ | Điểm đặt nhiệt độ gió cấp AHU $k$ và nhiệt độ gió cấp thực tế sau dàn lạnh $T_{\text{sup},k,t} = \min(T_{\text{mix},k,t}, T_{\text{sup,sp},k,t})$ | $\text{K}$ (`[285, 303] K`) |
| $p_{\text{st},k,t},\; u_{\text{rec},k,t}$ | Áp suất tĩnh ống gió AHU $k$ (`[0, 20000] Pa`) và tỷ lệ tuần hoàn gió hồi (`recirculation Damper`, `[0, 1]`) | $\text{Pa}$, tỷ lệ `[0, 1]` |
| $T_{\text{hw},t},\; T_{\text{hw,sp},t},\; \Delta p_{\text{hw},t}$ | Nhiệt độ nước nóng thực tế, điểm đặt nhiệt độ nước cấp (`[310, 355] K`), và chênh áp bơm nước nóng (`[0, 200] kPa`) | $\text{K}$, $\text{kPa}$ |
| $\dot{m}_{z,t},\; Q_{\text{reh},z,t},\; Q_{\text{cool},k,t}$ | Lưu lượng khối không khí qua VAV $z$, công suất nhiệt dàn sưởi lại VAV $z$, và công suất làm lạnh dàn AHU $k$ | $\text{kg/s}$, $\text{W}$ |
| $C_{a,z}, C_{m,z}, G_{\text{out},z}, G_{m,z}$ | Nhiệt dung không khí phòng, nhiệt dung khối kết cấu, độ dẫn thất thoát ra ngoài trời và độ dẫn trao đổi khí–khối kết cấu | $\text{J/K}$, $\text{W/K}$ |
| $\mathcal{G}_{504} = \mathcal{G}_9 \times \mathcal{G}_{14} \times \mathcal{G}_4$ | Lưới quy hoạch đóng 3 chiều cho mỗi AHU: `9` mức áp suất $p_{\text{st}}$ × `14` mức $T_{\text{sup,sp}}$ × `4` mức $u_{\text{rec}}$ (`504` điểm) | Không gian rời rạc |
| $R_{\text{ep}} \le 0$ vs. $J > 0$ | Tổng phần thưởng tích lũy episode ($R_{\text{ep}} = \sum_{t=1}^{N_{\text{steps}}} r_t \le 0$, **càng lớn/gần 0 càng tốt** $\uparrow$) vs. Chi phí chuẩn hóa mỗi bước / Điểm LB ($J \propto |R_{\text{ep}}|/N_{\text{steps}} > 0$, **càng nhỏ càng tốt** $\downarrow$) | Thước đo đánh giá |

---

## 4. Hợp đồng Phân vùng Không Chồng Lấn cho 4 Phiên Writer Song song (Phase 3 Section Contract)

Để 4 Sub-Agent ở Pha 3 chạy song song tuyệt đối an toàn và ghép lại thành một bài báo liền mạch, mỗi file được cấp **dải số thứ tự Section, Phương trình (`Eq.`), Bảng (`Table`) và Hình (`Figure`) riêng biệt**:

### File 3A: `paper_harness/artifacts/drafts/sec_1_intro_related.md`
- **Phạm vi sở hữu:**
  - Khối Tiêu đề, Danh sách 3 tác giả (`Group 16 — INT3405E2___ML_TNP`, Equal Contribution), và **Abstract** (~220–260 từ, nêu đủ bài toán, 3 trụ cột giải pháp, kết quả từ `~0.01000` $\rightarrow$ `0.00957` $\rightarrow$ **`0.00931` Public LB**, `2.68 ms/step`, `10.13M` mẫu UED & `370` container CRN).
  - **Section 1: Introduction** (`1.1` Bài toán Điều khiển Lai HVAC & Ba Thách thức Vật lý – Thống kê; `1.2` Hệ thống 4 Câu hỏi Nghiên cứu `RQ1–RQ4`; `1.3` Tóm tắt Đóng góp Khoa học Chính của Nhóm).
  - **Section 2: Problem Background, Related Work & White-Box Baseline Audit** (`2.1` Cấu trúc Trình mô phỏng `smart_buildings` & 4 Bản vá Bảo toàn Vật lý; `2.2` Tổng quan Nghiên cứu Liên quan [Grey-Box RC/MPC, Safe Offline RL `IQL/AWR/CAPS/Shielding`, Hierarchical `SMDP` & Differentiable MPC `Gnu-RL`]; `2.3` Kiểm toán Ngân sách Tổn thất `97.1%–97.3%` & Điểm yếu của các Public Baselines).
- **Tài sản Độc quyền (Không trùng với file khác):**
  - **Figure 1:** Sơ đồ `mermaid` (`flowchart LR`) tổng quan kiến trúc nghiên cứu 4 trụ cột & giao thức kiểm định `30d CRN / OOD`.
  - **Table 1:** So sánh đặc tính kỹ thuật giữa các Public Baselines (`Starter`, `EmptyDayConsistent`, `HeatBalanceDispatch` gốc) và các thế hệ hệ thống của Nhóm 16 (`Warp-IQL`, `Crown v6 / CleanV3×Crown`, `SMDP v5`, `TwoNodeDispatchPolicy`).
  - **Equations:** **Eq. (1)** (ràng buộc dàn lạnh bất đối xứng $T_{\text{sup},k,t} = \min(T_{\text{mix},k,t}, T_{\text{sup,sp},k,t})$) và **Eq. (2)** (hàm mục tiêu `0.6 Comfort + 0.2 Energy + 0.2 Carbon` với hàm phạt bậc 1–bậc 2 hệ số cong `5.0 K`).

---

### File 3B: `paper_harness/artifacts/drafts/sec_2_method.md`
- **Phạm vi sở hữu:**
  - **Section 3: Methodology**
    - `3.1` Nhận dạng Hệ thống Căn chỉnh Trễ (`observation_delay = 1`, `corr = 1.0`), Phân loại Trực tuyến `Boiler` vs. `ASHP` & Cảm biến Cư trú Ngẫu nhiên (Mô hình Phòng trống **Poisson `(35/36)^{mk}`** và Định vị Rời phòng Nhân quả **`+70 W` `Causal OccSense`** với cầu chì `_occ_sense_dead`).
    - `3.2` Điều khiển Vật lý Xám Thích nghi 7 Tầng (`NextGen -> Crown v4–v7`) & Cơ chế Cộng hưởng Phi tuyến `H3 × H4` (`310 K` Free-Coasting, đường cong Hermite $3p^2-2p^3$, `CtrlY` 8-Feature RLS + tiên nghiệm hình học $C_{\text{tot}}$, `5-Step Shielded Boiler MPC`, trộn gió hồi theo lưu lượng `H3` kết hợp tiền gia nhiệt âm sâu `H4`).
    - `3.3` Quan sát Viên Khối Nhiệt 2 Nút (`2-Node Implicit Euler + NLMS`) & Quy hoạch Nghiệm Đóng Lưới 3 Chiều `504` Điểm (`TwoNodeDispatchPolicy`: giải đồng thời `9 Pressure × 14 SAT × 4 Recirc`, tỷ số giá TOU/Carbon/Bơm thời gian thực, `COP` bơm nhiệt `ASHP`, hủy sưởi ngày lễ `comfort_mode_soon`, xả đa người `1..6` `-7.0/+10.5 K`, dẫn dắt `q90`).
    - `3.4` Học Tăng cường Phần dư An toàn (`DeepSets Channel-Aware Spline-Warp IQL` + `Counterfactual Δr` + `Soft-Margin Pareto Shield` + `DAWN`) & Điều khiển Phân tầng Theo Pha (`SMDP Options PPO v5` với khử Nợ Nhiệt Liên-Option $\gamma_{\text{opt}} = 1.0$, `7-pt Gauss-Hermite + GePPO`, `Zero-Comfort-Debt Gate`, suy luận `Pure-NumPy`).
- **Tài sản Độc quyền:**
  - **Figure 2:** Sơ đồ `mermaid` (`flowchart TD`) kiến trúc vòng lặp đóng của `TwoNodeDispatchPolicy` (`2-Node Implicit Euler NLMS` $\rightarrow$ `9×14×4 Vectorized Closed-Form Dispatch`) đặt cạnh tầng bảo vệ an toàn của `Crown`.
  - **Table 2:** Bảng Ký hiệu Toán học & Miền Ràng buộc Vật lý của Hệ thống.
  - **Equations:** **Eq. (3)** đến **Eq. (10)** (đánh số `\tag{3}` .. `\tag{10}` đúng thứ tự: `(3)` Hermite $3p^2-2p^3$; `(4)` Poisson $P_{\text{false\_vac}}$; `(5)` Tiên nghiệm $C_{\text{tot}}$ & phần dư `+70 W`; `(6)`–`(7)` Hệ phương trình vi phân rời rạc Euler ẩn 2 nút $T_{z,t+1}, T_{m,z,t+1}$; `(8)` Bài toán tối ưu nghiệm đóng $\arg\min_{g \in \mathcal{G}_{504}} \mathcal{J}_k(g)$; `(9)` Chính sách Residual `DeepSets Spline-Warp` có lá chắn $\Pi_{\mathcal{S}_\tau}$ & $\Delta r_t$; `(10)` Hàm mục tiêu `SMDP` không chiết khấu liên-pha $\gamma_{\text{opt}} = 1.0$).

---

### File 3C: `paper_harness/artifacts/drafts/sec_3_experiments.md`
- **Phạm vi sở hữu:**
  - **Section 4: Experimental Setup & Zero-Leakage Data Scaling**
    - `4.1` Giao thức Đánh giá Đa Chân trời (`Material-Balanced 3-Fold`, `30×7d`, `18×30d Dev`, `30×30d Full Dev`, `12×30d Unseen OOD ood_v4` gồm `ASHP` và ghép cặp `Per-Step CRN`).
    - `4.2` Tiến hóa 5 Thế hệ Dữ liệu (`Data V1 -> Data V2 -> Data V3 -> Near-Optimal V3 -> SOTA Proc 7d` `10.13M` mẫu) & Kiểm định 4 Cổng Không Rò rỉ (`4-Gate Audit`).
  - **Section 5: Experimental Results, RQ Ablations, Negative Results & Parameter Audit**
    - `5.1` Tổng quan Tiến trình Hiệu năng Xuyên suốt & Nhất quán Nội bộ – Public LB (`~0.01000` $\rightarrow$ **`0.00931`**).
    - `5.2` Trả lời **RQ1**: Ablation Chuỗi `NextGen -> Crown v6/v7` & Bảng Giai thừa Đầy đủ $2^3$ `CleanV3 × Crown` (`259,200` bước/nhánh) chứng minh tương tác phi cộng tính `H3 × H4`.
    - `5.3` Trả lời **RQ2**: Đối chứng `TwoNodeDispatchPolicy` trên `18×30d Dev` + `12×30d OOD` & Giải phẫu `144` Container Leave-One-Out (`+54.48` từ Pressure 3D, `+9.65` từ nút khối nhiệt thứ 2).
    - `5.4` Trả lời **RQ3**: Kết quả `Wave 1–7b` Safe Offline RL, Kỷ lục `7d` OOF `-9.6949` vs. Quá khớp `30d` của `SMDP v5`, và Phân tích Sụp đổ Đóng vòng của `ZoneWorldModel + DPC` (`-399.641`).
    - `5.5` Trả lời **RQ4**: Danh mục 8 Kết quả Âm & Đảo chiều `7d WIN -> 30d LOSS` (`N1–N8`) + Kiểm toán Tham số 4 Nhãn trên tổng cộng **`370` Container Modal CRN (`226` + `144`)**.
- **Tài sản Độc quyền:**
  - **Figure 3:** Sơ đồ `mermaid` (`flowchart TD`) giải thích cơ chế vật lý gây đảo chiều `7d WIN -> 30d LOSS` và sự khác biệt giữa `1-Node / Neural DPC` vs. `2-Node 3D Closed-Form Dispatch`.
  - **Tables:** **Table 3** (5 thế hệ dữ liệu & 4-Gate `SOTA Proc 7d`), **Table 4** (Tổng hợp hiệu năng xuyên suốt các mốc chính + tốc độ `ms/step` + Public LB), **Table 5** (Ma trận giai thừa $2^3$ `30×30d` `CleanV3 × Crown`), **Table 6** (Đối chứng `TwoNodeDispatchPolicy` & `144`-container Leave-One-Out), **Table 7** (Tổng hợp Safe Offline RL `Wave 1–7b`, `SMDP v4/v5` & `wm_lab`), **Table 8** (Danh mục 8 kết quả âm `N1–N8`), **Table 9** (Bảng kiểm toán cơ sở tham số 4 nhãn hợp nhất).
  - **Equations:** Tham chiếu trực tiếp `Eq. (1)–(10)` từ các phần trước, không đánh số phương trình mới để giữ hệ thống đánh số gọn 10 phương trình chuẩn.

---

### File 3D: `paper_harness/artifacts/drafts/sec_4_discussion_appendix.md`
- **Phạm vi sở hữu:**
  - **Section 6: Discussion, Limitations & Future Work**
    - `6.1` Tổng hợp Bài học Thiết kế: Khi nào Vật lý Xám Nghiệm Đóng thắng Học Tăng cường Đầu-Cuối (và vai trò không thể thay thế của các công cụ kiểm định RL/CRN).
    - `6.2` Phân tích Trung thực Các Giới hạn Hiện tại (`Honest Limitations`): Điểm mù phân vị `q90` ở tòa nhà nhiều phòng góc cực đoan (`oodv4_df_s950/denver_1`, `-4.158`), giả định tuyến tính hóa bậc nhất từng bước của mô hình 2 nút khi chuyển pha tải đột ngột, và độ trễ hội tụ hiệu chuẩn rời phòng trong 2–3 ngày đầu.
    - `6.3` Hướng Phát triển Tiếp theo: Ghép hàm giá trị (`Value-Guided Terminal Cost` huấn luyện trên `SOTA Proc 7d` `10.13M` mẫu) làm chi phí biên cuối chân trời cho bộ giải nghiệm đóng 2 nút 3 chiều, và cơ chế phân vị thích nghi theo tỷ lệ phòng góc (`Adaptive Tail-Risk Quantile`).
  - **References:** Danh mục **14 tài liệu tham khảo đầy đủ chuẩn học thuật `[1]–[14]`** kèm 1 câu ghi chú ánh xạ ứng dụng cho từng nguồn.
  - **Appendix A: Chronological Notebook & Submission Evolution (`M01–M29`)** — trình bày **Table A.1** đầy đủ từ `submissions.csv`.
  - **Appendix B: Team Member Contributions, Provenance & AI Disclosure** — trình bày **Table B.1** (phân công chi tiết 3 thành viên `24021654`, `24021590`, `24020269`) và **Table B.2** (bảng minh bạch Kế thừa tài nguyên công khai, bao gồm ghi nhận sòng phẳng `smart_buildings`, bản vá `StnCsn`, `penguin069`, `nmindui` `HeatBalanceDispatchPolicy` và vai trò công cụ AI) từ `contributions.md`.
- **Tài sản Độc quyền:**
  - **Tables:** **Table A.1**, **Table B.1**, **Table B.2** (và danh mục tài liệu tham khảo `[1]–[14]`).
