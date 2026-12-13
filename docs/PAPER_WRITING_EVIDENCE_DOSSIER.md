# Hồ sơ Tổng hợp Bằng chứng, Cột mốc, Công thức & Insight Phục vụ Tự Viết Báo (`INT3405E2___ML_TNP` — Nhóm 16)

> **Mục đích tài liệu:** Đây là **cẩm nang dữ kiện gốc đầy đủ nhất** để 3 thành viên Nhóm 16 tự viết tay báo cáo học thuật chuẩn NeurIPS (nộp 14/12) và ôn tập bảo vệ (17/12). Toàn bộ số liệu, phương trình, kết quả dương/âm, bảng ablation Modal CSV, mã commit và tài liệu tham khảo đã được đối chiếu chéo trực tiếp với mã nguồn, `git shortlog`, file kết quả thực nghiệm và vòng phản biện độc lập `review_r1.md`.

---

## PHẦN 0: THÔNG TIN NHÓM, QUY ƯỚC THƯỚC ĐO & BẢNG KÝ HIỆU THỐNG NHẤT

### 0.1. Thông tin Chính thức Nhóm 16 & Thống kê Kho mã (`git shortlog -sn HEAD`)
- **Học phần / Mã nhóm:** `INT3405E2___ML_TNP` — **Nhóm 16 (Group 16)**
- **Tổng số commit trên `HEAD` (`main`):** **`111` commits** (`56 + 27 + 21 = 104` commits của Nhóm 16 + **`7`** commits upstream/bản vá cộng đồng: `3` `smart-buildings-2026`, `2` `StnCsn`, `1` `Elias Shieh`, `1` `thinhngo-x`).

| STT | Họ và Tên | MSSV | GitHub | Kaggle | Commits (`HEAD`) | Trụ cột Phụ trách Chính (Thỏa thuận Đóng góp Ngang nhau `33.3% × 3`) |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| 1 | **Đinh Quang Tuân** | `24021654` | `tuandq2056` | `TuanDinhVN` | `56` | Kiến trúc nền tảng (`Material-Balanced 3-Fold`, `ThermalResNet`, `DeepSets Warp-IQL`), Kỹ thuật dữ liệu 5 thế hệ (`Data V1 -> SOTA Proc 7d` `10.13M` mẫu), `5-Step Shielded MPC`, `wm_lab` (`ZoneWorldModel + DPC`), Core `SMDP Options PPO v4/v5`. |
| 2 | **Hoàng Đức Nhuận** | `24021590` | `meoluoi` | `meoluoi3` (`@brea_d`) | `21` | Safe Offline RL (`Wave 2b–7b`: `Soft-Margin` Pareto, `DAWN`, `Counterfactual Δr`, `LOOCV-6`, `wateronly_tau60`), đồng hợp nhất `Crown v4` (`0.00971` LB), Clean-Room Audit `CleanV3` (`H1/H3/H4`, `ood_v4` gồm `ASHP`), nâng cấp **`TwoNodeDispatchPolicy` (`0.00931` LB)** + `144` container LOO. |
| 3 | **Nguyễn Duy Phong** | `24020269` | `dphongn` | `Phong NguyenD` | `27` | Bản vá `SuperLU deepcopy`, `31D/35D Param-RL`, dòng Grey-Box (`NextGen Arm 1–5` `0.00984` LB $\rightarrow$ `Poisson-Safe Apex v2` $\rightarrow$ `Crown v5/v6/v7` với `Causal OccSense 70 W` `0.00958` LB), giải mã Nợ nhiệt `SMDP v4` & thực nghiệm `SMDP v5`, giai thừa $2^3$ `CleanV3 × Crown` (`0.00957` LB) + `226` container Modal CRN. |

*(Lưu ý khi viết tay: Nếu ghi tỷ lệ đóng góp `33.3% × 3`, cần nói rõ đây là thỏa thuận của nhóm theo phạm vi 3 trụ cột và tác động khoa học, không đo bằng số commit thô.)*

### 0.2. Quy ước Dấu & Các Thang điểm (Tránh Tuyệt đối Lỗi Đảo Dấu)
1. **Tổng phần thưởng Episode (`Episodic Reward`, $R_{\text{ep}} \le 0$):** Càng lớn (càng gần $0$) càng tốt ($\uparrow$). Độ cải thiện $\Delta R_{\text{ep}} = R_{\text{ep}}(\pi_{\text{cand}}) - R_{\text{ep}}(\pi_{\text{ref}}) > 0$ là thắng (`WIN`). Cần ghi rõ đang ở thang nào trong 3 thang sau:
   - *Thang sớm `Wave 0–7b` (`30×7d`):* `-5.1200` $\rightarrow$ `-4.8778`.
   - *Thang hậu bản vá `1a2ec6b/1fb7560`:* `30×7d` (`-12.7423` $\rightarrow$ `-12.2322`); `6×30d` (`-74.5880` $\rightarrow$ `-72.0519`).
   - *Thang `Fold-1 OOF` `[building_1, building_7]` (`10×7d`):* `-9.7226` $\rightarrow$ `-9.6949`.
2. **Chi phí Chuẩn hóa mỗi bước / Kaggle Public LB ($J > 0$):** Càng nhỏ càng tốt ($\downarrow$).
   - *Chi phí nội bộ `30×30d Full Dev` ($J_{30\text{d}} = |R_{\text{ep}}| / 8640$):* nằm quanh `0.006662` $\rightarrow$ `0.006647`.
   - *Kaggle Public LB ($J_{\text{LB}}$):* nằm quanh `~0.01000` $\rightarrow$ **`0.00931`** (độ phân giải 5 chữ số thập phân = `1e-5`, đánh giá đơn lẻ trên tập ẩn).
   - **Quy ước độ giảm chi phí:** Luôn dùng $\Delta J_{\text{gain}} = J_{\text{ref}} - J_{\text{cand}} > 0$ (dương = giảm chi phí = tốt hơn). **KHÔNG dùng đơn vị `bps`** cho chênh lệch điểm LB thô (ví dụ `0.00957 -> 0.00931` là `-26 × 10^{-5}` điểm LB = `-2.72%`, không viết `-26 bps`).
3. **Thống kê Leave-One-Out (LOO):** Khi tắt một thành phần $c$, viết $\Delta R_{\text{ep}} = R_{\text{ep}}(\text{ablated}) - R_{\text{ep}}(\text{full}) < 0$ (ví dụ `-54.48` và `-9.65`).

### 0.3. Bảng Ký hiệu Toán học Chuẩn (Đã Sửa Mọi Xung Đột)
| Ký hiệu | Ý nghĩa | Đơn vị / Miền |
| :---: | :--- | :--- |
| $t, \Delta t, N_{\text{steps}}$ | Bước rời rạc; $\Delta t = 300\text{ s}$ (`5` phút, `288` bước/ngày); `2,016` (`7d`) hoặc `8,640` (`30d`) | s, bước |
| $k \in \{1..K\};\; z \in \{1..V\}$ | Chỉ số `AHU` ($K \in \{1,2,3\}$) và chỉ số phòng `VAV` ($V \in [23, 139]$, lọc buồng $<20\text{ m}^2$) | — |
| $T_{z,t},\; T_{m,z,t}$ | Nhiệt độ không khí phòng $z$ (quan sát được) và nút khối nhiệt kết cấu ẩn (tường/sàn bê tông) | $\text{K}$ / $^\circ\text{C}$ |
| $T_{\text{out},t},\; T_{\text{ret},k,t},\; T_{\text{mix},k,t}$ | Nhiệt độ ngoài trời (`OAT`), nhiệt độ gió hồi theo trọng số lưu lượng, nhiệt độ gió trộn | $\text{K}$ / $^\circ\text{C}$ |
| $[\underline{T}_{z,t}, \overline{T}_{z,t}]$ | Sàn sưởi & trần làm mát tiện nghi phòng $z$ (phạt khi `comfort_mode = True`, chuẩn `06:00–18:00`) | $\text{K}$ |
| $T_{\text{sup,sp},k,t},\; T_{\text{sup},k,t}$ | Điểm đặt gió cấp (`[285, 303] K`) và nhiệt độ gió cấp thực tế sau dàn lạnh | $\text{K}$ |
| $p_{\text{st},k,t},\; u_{\text{rec},k,t}$ | Áp suất tĩnh ống gió (`[0, 20000] Pa`) và tỷ lệ tuần hoàn gió hồi (`[0, 1]`) | $\text{Pa}$, `[0,1]` |
| $T_{\text{hw},t},\; T_{\text{hw,sp},t},\; \Delta p_{\text{hw},t}$ | Nhiệt độ nước nóng thực, điểm đặt (`[310, 355] K` dev / `[303, 350] K` tùy spec), chênh áp bơm (`[0, 200] kPa`) | $\text{K}$, $\text{kPa}$ |
| $\dot{m}_{z,t},\; Q_{\text{reh},z,t},\; Q_{\text{cool},k,t}$ | Lưu lượng khối VAV $z$, công suất sưởi lại VAV $z$, công suất dàn lạnh AHU $k$ | $\text{kg/s}$, $\text{W}$ |
| $C_{a,z}, C_{m,z}, G_{\text{out},z}, G_{m,z}$ | Nhiệt dung khí, nhiệt dung khối kết cấu, độ dẫn ra ngoài trời, độ dẫn khí–kết cấu | $\text{J/K}$, $\text{W/K}$ |
| $d_{z,t}$ vs. $e_{z,t}$ | $d_{z,t} = \max(0, \underline{T}_{z,t}-T_{z,t}, T_{z,t}-\overline{T}_{z,t})$ (độ lệch tiện nghi) vs. $e_{z,t} = T_{z,t} - \widehat{T}_{z,t\mid t-1}$ (sai số dự báo 1 bước NLMS) | $\text{K}$ |
| $\mathcal{G}_{504} = \mathcal{G}_9 \times \mathcal{G}_{14} \times \mathcal{G}_4$ | Lưới quy hoạch đóng 3 chiều mỗi AHU (`9` Pressure × `14` SAT × `4` Recirc = `504` ứng viên) | — |

---

## PHẦN 1: BẢN CHẤT VẬT LÝ BÀI TOÁN, 4 BẢN VÁ SIMULATOR & NGÂN SÁCH TỔN THẤT

### 1.1. Hai Phương trình Vật lý Nền tảng của `smart_buildings` (`Goldfeder et al., 2024, arXiv:2410.03756`)
1. **Bất đối xứng dàn lạnh AHU (chỉ làm lạnh, không sưởi sơ cấp) & trộn gió theo lưu lượng:**
   $$T_{\text{sup},k,t} = \min\big(T_{\text{mix},k,t},\; T_{\text{sup,sp},k,t}\big), \quad T_{\text{mix},k,t} = u_{\text{rec},k,t}\, T_{\text{ret},k,t} + (1 - u_{\text{rec},k,t})\, T_{\text{out},t}, \quad T_{\text{ret},k,t} = \frac{\sum_{z \in \mathcal{Z}_k} \dot{m}_{z,t}\, T_{z,t}}{\sum_{z \in \mathcal{Z}_k} \dot{m}_{z,t}}$$
   *Insight cốt lõi:* AHU không bao giờ cấp gió ấm hơn $T_{\text{mix},k,t}$; toàn bộ nhiệt sưởi phải đi qua dàn sưởi lại `VAV Reheat Coil` khi $T_{\text{hw},t} > T_{\text{sup},k,t}$. Chọn $T_{\text{sup,sp}}$ quá thấp khi có phòng lạnh tạo xung đột vừa chạy chiller vừa đốt gas reheat trên cùng luồng gió.
2. **Hàm mục tiêu trọng số `0.6 / 0.2 / 0.2` (khớp `smart_buildings/baselines/pid_plus.py` & `transfer_policy.py`):**
   $$r_t = -\Big(0.6\,\mathcal{L}_{\text{cmf},t} + 0.2\,\mathcal{L}_{\text{eng},t} + 0.2\,\mathcal{L}_{\text{carb},t}\Big)$$
   - **Tiện nghi (`0.6`):** Hàm phạt không bị chặn trên, tăng tuyến tính trong khoảng `5.0 K` đầu tiên ngoài dải $[\underline{T}_{z,t}, \overline{T}_{z,t}]$ và tăng bậc hai không giới hạn khi vượt quá `5.0 K` (*lưu ý: không tự chế công thức ghép mảnh có điểm gãy đạo hàm tại `5.0 K`*).
   - **Biểu giá điện TOU (`0.2`):** Thấp điểm `1.000`, bán cao điểm (`08:30–12:00` & `18:00–21:30`) `1.213`, cao điểm (`12:00–18:00`) `1.675` mùa đông và nhảy lên **`2.455`** vào mùa hè (từ tháng 6).
   - **Phát thải Carbon (`0.2`):** Đường cong cường độ carbon lưới điện biến thiên theo giờ (đáy giữa trưa nhờ điện mặt trời, đỉnh chiều tối/đêm) + phát thải khí đốt.

### 1.2. Bốn Bản vá Vật lý Upstream & Ba Dị biệt Ẩn Cốt lõi
- **4 Bản vá Simulator bắt buộc:**
  1. `9567419` / `95cea5b` (`thinhngo-x`): Sửa ánh xạ `VAV occupancy sensor ID`.
  2. `a01e18c` (`Elias Shieh`): Bỏ các buồng kỹ thuật/hành lang $< 20\text{ m}^2$ khỏi điểm tiện nghi.
  3. `1a2ec6b` (`StnCsn`): Kích hoạt **`Boiler(energy_balance=True)`** — đóng hoàn toàn lỗ hổng xung nhiệt (*pulse-charging exploit* trong `EmptyDayConsistentPolicy` đời cũ).
  4. `1fb7560` (`StnCsn`): Tính gió hồi $T_{\text{ret},k,t}$ theo trung bình có trọng số lưu lượng thực tế $\dot{m}_{z,t}$.
- **Kiểm toán Ngân sách Tổn thất (`audit.py`, commit `4c5d38c`):** Khi giữ tiện nghi ổn định, **`97.1% – 97.3%`** tổng tổn thất là **Năng lượng + Carbon**, chỉ **`2.7% – 2.9%`** là tiện nghi vi mô; nhưng nếu lệch biên $>0.5\text{ K}$ ở 1–2 phòng góc lúc `comfort_mode = True`, trọng số `0.6` phạt bậc hai xóa sạch lợi ích tiết kiệm cả tuần.
- **Định luật Trễ Quan sát (`observation_delay = 1`, `5bde726`):** Tín hiệu `zone_occupancy` trễ đúng 1 bước (`5` phút). Chưa căn chỉnh: dấu vân tay nhiệt sinh học `70 W/người` bị chìm ở `SNR = -0.42`. Căn chỉnh lùi 1 bước: tương quan sự kiện rời phòng với bước nhảy cân bằng nhiệt đạt **`corr = 1.000`**, **`SNR = +30.01`**.
- **Dị biệt Nguồn Nhiệt Ẩn (`Boiler` vs. `ASHP`):**
  - `Boiler` có bồn chứa (`has_storage_tank = True`, cả `6` tòa dev): nguội chậm $\alpha_{\text{loss}} \approx 0.997$/bước, cho phép tích nhiệt trước giờ cao điểm.
  - `ASHP` bơm nhiệt không bồn (`has_storage_tank = False`, tái tạo trên `oodv4_ashp_s930`, `oodv4_ashp_s940`): tắt nguồn tụt ngay $\Delta T_{\text{hw}} < -0.55\text{ K}$/bước, tiêu thụ điện theo `COP(OAT)`.

---

## PHẦN 2: TOÀN BỘ 29 CỘT MỐC PHÁT TRIỂN & LỊCH SỬ BÀI NỘP (`M01–M29`)

*(Dùng trực tiếp để vẽ lộ trình phát triển, lập Table chính theo họ phương pháp và Appendix A)*

| Mã | Ngày | Nhánh | Phiên bản & Tác giả | File / Commit / Kaggle Ref | Giao thức & Điểm Nội bộ | Public LB ($J \downarrow$) | Ý nghĩa Khoa học / Insight Cốt lõi |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| **M01** | 11-18 | Baseline | Starter Heuristic (`Daniel Wu`) + 4 bản vá | `3bb6c32..1fb7560` | `Wave0`: `-5.1200` \| `30×7d`: `-12.7423` \| `6×30d`: `-74.5880` | `~0.01000` (`~0.01005` hậu vá) | Mốc tham chiếu sau bảo toàn năng lượng Boiler & trộn gió theo lưu lượng. |
| **M02** | 11-20 | Offline RL | Wave 1: `ThermalResNet (11D)` + `DeepSets Warp IQL` + Hard Shield (`tuandq2056, dphongn`) | `thermal_residual_net.py`, `warp_resip.py`, `bc624f8` | `3-Fold 7d`: `-4.9062` (thắng 3/3 Fold) | `0.00997` | Bài nộp Safe Offline RL đầu tiên vượt baseline; vá `SuperLU deepcopy`. |
| **M03** | 11-21 | Offline RL | Wave 0 Negative: `TD3+BC symlog` (`tuandq2056`) | `58824ae` | `3-Fold 7d`: **`-19.8996`** (sụp đổ `~4×`) | Not Submitted | RL trực tiếp trên `>150` chiều hành động lai gây ngoại suy Q sai. |
| **M04** | 11-23 | Offline RL | Wave 2b `Run 4a`: `SplineWarp + DAWN (No Actor LN) + Soft-Margin 0.05` (`meoluoi`) | `3639b0d`, `49030f6` | Pilot `7d`: `-4.9018` (biên RL `+0.0001 -> +0.0077`) | `0.00998` | Xác lập Pareto 4 điểm `Soft-Margin = 0.05` và bỏ Actor `LayerNorm`. |
| **M05** | 11-24 | Offline RL | Wave 3 `Run 6b`: `S1 + S2 MRO Verified` (`meoluoi`) | `df29b50` | `30×7d` OOF: `-4.8954` (`MRO diff = 0`) | `0.00997` | Đồng bộ hóa chuẩn hóa tuyệt đối giữa Stage 1 & Stage 2. |
| **M06** | 11-25 | Offline RL | Wave 4: `Counterfactual Δr` (`meoluoi, tuandq2056`) | `223d6f6`, `9bd1236` | `30×7d`: `-4.8891` | Not Submitted | Khử `99.58%` phương sai thời tiết; giảm rủi ro đuôi tốt hơn `5.8×` so với BC. |
| **M07** | 11-26 | Offline RL | Wave 5–6: `LOOCV-6 × 3-Seed + EPI` (`meoluoi`) | `d18c448` | `LOOCV-6 7d`: `-4.8834 ± 0.0005` | Not Submitted | Phương sai theo seed nhỏ; tắt `EPI` mất `-16.6%` độ lợi. |
| **M08** | 11-27 | Offline RL | Wave 7b: `wateronly_tau60` (`meoluoi`) | `6e3574a` | `30×7d`: **`-4.8778`** (`17W/13T/0L`); `6/6` thắng `30d` | Not Submitted | Đỉnh nhánh Residual Action IQL: khóa RL chỉ điều biến nước nóng. |
| **M09** | 11-28 | Bridge | `Smooth Base + 31D Causal Param-AWR` (`dphongn`) | `70373f1`, `2af222b` | `30×7d` (hậu vá): `-12.6006` (`27/30` thắng) | Not Submitted | Sửa lỗi cập nhật RLS kép & đưa RL lên không gian 31 tham số vật lý. |
| **M10** | 11-29 | Grey-Box | **`NextGen Arm 5`**: `91-pt`, `atan2`, `310K Free-Coast`, Hermite (`dphongn`) | `nextgen_physics_base.py`, `b7f9b87`, `2c8ad2f` | `30×7d`: `-12.2830` (`+0.4593`) \| `6×30d`: **`-72.0519`** (`6/6` W) | `0.00984` | Bước nhảy `-13 × 10^{-5}` LB từ gói 4 nâng cấp vật lý cơ sở. |
| **M11** | 11-30 | Hybrid | `NextGen Arm 5 + 35D Param-IQL` (`dphongn`) | `a807bc4..5e404d7` | `30×7d`: `-12.2673` (`+0.0157` vs Arm 5) | `0.00984` | Tăng nhẹ trên `7d` nhưng hòa `0.00984` trên Public LB `30d`. |
| **M12** | 12-01 | Grey-Box | `Poisson-Safe Apex v2` (`dphongn`) | `nextgen_apex_hybrid.py`, `01141b0`, `26b4fb2` | `30×7d`: **`-12.2322`** (`5/5` khí hậu +; `B7/phx +0.4565`) | Not Submitted | Cổng biên lạnh `OAT>=14°C` (`Fairbanks -0.0146 -> +0.1158`) + Poisson `5.0% -> 0.24%/ngày`. |
| **M13** | 12-02 | Grey-Box | **`NextGen Crown v4`** (`dphongn, meoluoi, tuandq2056`) | `nextgen_crown_v4.py`, `202829f`, `0bc926f` | Fold-1 `7d`: `-9.7226` (**`6.70 ms/step`**) | `0.00971` | Hợp nhất `Apex` + `Boost 1..4` (TOU/Carbon/Pump, `Boiler/ASHP`, `CtrlY` RLS, $C_{\text{tot}}$, `5-Step MPC`). |
| **M14** | 12-04 | SMDP | `Crown v4 + SMDP v4` (`γ_opt=0.20`) (`tuandq2056, dphongn`) | `src/smdp/`, `f8abb39`, `0dbf2ec` | Option `O2` âm dưới nền `Crown v4` | Not Submitted | Phát hiện **Nợ nhiệt liên-option**: `96.8%–99.8%` tổn thất `O2` từ `γ_opt=0.20` + `sigmoid(-3)`. |
| **M15** | 12-05 | Grey-Box | `NextGen Crown v5` (`H1b 05:55 AM <8°C`) (`dphongn`) | `nextgen_crown_v5.py`, `b6a6855` | Kịch bản lạnh `7d`: `+0.01036` (`4W/0L`) | Not Submitted | Căn chỉnh khởi động sáng sớm 1 bước khớp `observation_delay = 1`. |
| **M16** | 12-05 | Grey-Box | **`NextGen Crown v6`** (`Causal OccSense 70 W`) (`dphongn`) | `nextgen_crown_v6.py`, `c274ce9` | Fold-1 `7d`: **`-9.6974`** (`+0.0252`/scen, `9W/1T/0L`) | **`0.00958`** | Định vị người rời phòng qua xung giảm nhiệt `70 W` (`min_samples=8`, cầu chì `_occ_sense_dead`). |
| **M17** | 12-07 | SMDP | `Crown v6 + SMDP v5` (`INLINE_RL_WEIGHTS`) (`dphongn, tuandq2056`) | `run_hierarchical_ppo_crown_v6_kaggle.ipynb`, `1774495` | Fold-1 `7d` OOF kỷ lục: **`-9.6949`** (`8W/2L`, `worst=-0.00083`) | `0.00960` | Kỷ lục `7d` OOF nhưng LB tăng `+2 × 10^{-5}` vs `0.00958` (phù hợp giả thuyết quá khớp `7d->30d`). |
| **M18** | 12-08 | SMDP | `SMDP v5 GePPO + 7-pt Gauss-Hermite` (`meoluoi, tuandq2056`) | `efb3d53`, `e9a889d` | Mode 1 `30d +0.00359` \| Mode 2 3-Fold `+0.0086` | `0.00959` | Giảm khoảng cách LB so với `1774495`, vẫn chưa vượt `0.00958` của `Crown v6`. |
| **M19** | 12-09 | SMDP | `Crown v6 ModeStep` (`SMDP Mode 3`) (`meoluoi`) | `98cf847` | Hòa/nhỉnh nhẹ trên tập con dev | `0.00960` | Xác nhận trần hiệu năng của điều biến tham số bậc cao trên nền 1 nút. |
| **M20** | 12-09 | World Model | `ZoneWorldModel (Data V3) + Gnu-RL / DPC` (`tuandq2056`) | `wm_lab/REPORT_DATA_V3_AND_WM.md`, `f23a1df` | Mở vòng `12-step MAE=0.1958°C`, `R²=0.960` \| Đóng vòng **`-399.641`** | Not Submitted | Kết quả âm lớn: NN 1-step `0.114°C` lớn gấp `≈10×–29×` `2R2C` (`0.004–0.011°C`) + `mean-pool` che phòng góc. |
| **M21** | 12-10 | Grey-Box | `Crown v7 Exact Air` (`dphongn`) | `wave_crown_v7_physics/README.md`, `4589337` | Thắng `7d` nhưng đảo chiều thua `30d` | `0.00960` | Phát hiện đảo chiều `7d WIN -> 30d LOSS` $\rightarrow$ áp dụng kỷ luật `Gate 1` `30d CRN`. |
| **M22** | 12-10 | Grey-Box | `Crown v7 OccRelax6` (`3K -> 6K`) (`dphongn`) | `4589337` | `30×30d`: $J_{30\text{d}} = 0.0066601819$ (`-124.14 kWh` gas, `7W/23T/0L`) | Not Submitted | Làm nền `00_base6` cho thiết kế giai thừa $2^3$. |
| **M23** | 12-11 | Clean-Room | `CleanV3_Comp2` (`H1 + H3 + H4`) (`meoluoi`) | `53a5245`, Kaggle `ref 59697638` | `18×30d`: `+0.20419` (`15/18` W) \| `12×30d OOD`: `+0.32619` (`10/12` W) | `0.00959` | Xác lập `corr = 1.0`, `ood_v4` gồm 2 tòa `ASHP`; cung cấp `H1/H3/H4`. |
| **M24** | 12-11 | $2^3$ Factorial | `CleanV3 × Crown 04_h14` (`OccRelax6+H1+H4`) (`dphongn`) | `1bdc853`, `c77797a` | `30×30d`: `0.0066494193` (`+10.763e-6`, `8W/18T/4L`) | `0.00959` | Bài nộp đối chứng có chủ đích khi tắt `H3`. |
| **M25** | 12-11 | $2^3$ Factorial | `CleanV3 × Crown 08_full3` (`3.0K+H1+H3+H4`) (`dphongn`) | `1bdc853`, `c77797a` | `30×30d`: `0.0066499409` (`+10.241e-6`, `7W/16T/7L`) | `0.00959` | Đối chứng trực tiếp trên LB chứng minh `3.0 K` (`0.00959`) thua `6.0 K` (`0.00957`). |
| **M26** | 12-11 | $2^3$ Factorial | `CleanV3 × Crown 01_full6` (`6.0K+H1+H3+H4`) (`dphongn`) | `1bdc853`, `c77797a` | `30×30d`: `0.0066480194` (`+12.163e-6`, `9W/17T/4L`) | **`0.00957`** | Đạt mốc đỉnh nhánh `Crown` 1 nút trên LB. |
| **M27** | 12-11 | $2^3$ Factorial | **`CleanV3 × Crown 07_h34`** (`6.0K+H3+H4`) (`dphongn`) | `1bdc853`, `c77797a` | `30×30d`: **`0.0066471258`** (`+13.056e-6`, **`5W/25T/0L`**) | **`0.00957`** | Best `Crown` nội bộ: `H4` góp `95.5%` (`+12.465e-6`), tương tác `H3×H4` ước lượng `+1.507e-6`, `0` thua. |
| **M28** | 12-12 | Data SOTA | **`SOTA Proc 7d` (`10.13M` UED Samples)** (`tuandq2056`) | `collect_sota_data.py`, `audit_sota_data.py`, `733f05e` | **4/4 Gates PASS**: `0` leak, `VIF<=1.585`, `OOD MAE=0.0445°C`, `Q-rank=1.0` | Not Submitted | Chuẩn dữ liệu không rò rỉ hoàn thành sau cùng (dùng cho Future Work, chưa train RL trong bài). |
| **M29** | 12-12 | 2-Node 3D | **`TwoNodeDispatchPolicy`** (`meoluoi`) | `two_node_dispatch.py`, `bbe968d`, `02a4fba`, Kaggle `ref 59740050` | `18×30d`: **`+1.20860`** (`18/18` W, **`2.68 ms`**) \| `12×30d OOD`: **`+0.76694`** (`11/12` W, **`4.33 ms`**) | **`0.00931`** | **Kỷ lục toàn dự án (`-6.90%` vs starter, `-2.72%` vs `0.00957`, `-2.31%` phần tăng thêm vs `0.00953` của `nmindui`).** |

---

## PHẦN 3: KHO SỐ LIỆU, CÔNG THỨC & INSIGHT CHI TIẾT THEO 4 TRỤ CỘT

### 3.1. Trụ cột 1 — Tiến hóa 5 Thế hệ Dữ liệu & Kiểm định 4 Cổng (`Data V1 -> SOTA Proc 7d`)
- **Gen 1 (`Data V1`, `66250f2`):** `45,000` bước (`15×3,000`), nhiễu đồng thời $\rightarrow$ `VIF >> 5`, đặc trưng tĩnh `zone_ua_norm` gây ghi nhớ mã tòa nhà & sụp đổ OOD trên `minneapolis`.
- **Gen 2 (`Data V2`, `223d6f6`, `4e922d6`):** `180,900` RL / `6.5M` mẫu nhiệt phòng; kích thích **đơn trục trực giao** + nhánh `Counterfactual Δr` $\rightarrow$ **`VIF ≈ 1.002`**, **`SNR = 12.1×–16.9×`**, chứng minh bỏ đặc trưng tĩnh giúp `11f -> 17f` an toàn trên `minneapolis`.
- **Gen 3 (`Data V3`, `0d3c22c`):** `18` tòa (`6` gốc + `12` procedural), `42` kịch bản, `18f` động học thuần $\rightarrow$ giảm **`-32.22%` Val MAE** của `ThermalResidualResNet` trên tòa chưa thấy.
- **Gen 4 (`Near-Optimal V3`, `10dea55`):** Nhiễu **Ornstein-Uhlenbeck (`OU`, $\rho = 0.80$)** quanh `Crown` + vá lỗi `VAV_* vs room_*` (**`1.2470°C -> 1.19e-7°C`**) & `ep_last_state` (**`6.48°C -> 0.0°C`**) $\rightarrow$ `100%` sweet-spot (`mean Δτ = +0.0795`), Critic `H=24` tăng **`Pearson r = 0.7980 -> 0.8763`** (`denver_3 AWR = -15.763`).
- **Gen 5 (`SOTA Proc 7d`, `733f05e`):** **`10` tòa procedural hoàn toàn mới (`seed >= 500`) × `18` lát thời tiết chưa dùng = `10,128,384` mẫu**. Đạt **4/4 Audit Gates**: *(G1)* `0%` rò rỉ `6` tòa dev; *(G2)* `max VIF = 1.585 < 2.0`; *(G3)* `100%` quỹ đạo near-optimal; *(G4)* kiểm định mù trên `6` tòa gốc đạt **`Pure-OOD ΔT MAE = 0.0445°C`** và xếp hạng Bellman $Q$ đạt **`Spearman rank = 1.000`**.

### 3.2. Trụ cột 2 — Safe Offline RL (`Wave 1–7b`), Hierarchical `SMDP v4/v5` & `ZoneWorldModel + DPC`
- **Phương trình chính sách phần dư có lá chắn (`DeepSetsWarpResiPActor`):**
  $$a_t = \Pi_{\mathcal{S}_{\tau}}\!\Big(a_t^{\text{base}} + \alpha_{\text{res}}\, \mathcal{W}_{\theta}\big(\text{DeepSets}(\{s_{z,t}\}_{z=1}^V),\; s_{\text{plant},t}\big)\Big), \qquad \Delta r_t = r_t(\pi) - r_t(\pi_{\text{base}})$$
  - `Soft-Margin Shield` Pareto 4 mức `{1e-6, 0.05, 0.15, ∞}` $\rightarrow$ tối ưu tại `0.05`.
  - `DAWN` (`Wave 2b Run 3b` pilot): giữ chuẩn hóa ở Critic, bỏ `LayerNorm` ở Actor $\rightarrow$ biên đóng góp RL tăng từ `+0.0001` lên `+0.0077`.
  - `Counterfactual Δr` (`Wave 4`): loại bỏ `99.58%` phương sai thời tiết.
  - `Wave 7b wateronly_tau60`: `-4.8778` (`17W/13T/0L` `7d`, `6/6` thắng `30d`, chưa nộp LB).
- **Phương trình `SMDP Options PPO v5` (khử Nợ Nhiệt Liên-Option):**
  $$J_{\text{SMDP}}(\psi) = \mathbb{E}_{\pi_{\psi}}\!\left[\sum_{m=1}^{M} \gamma_{\text{opt}}^{\,m-1} \sum_{t=\tau_m}^{\tau_{m+1}-1} \Big(r_t\big(\vartheta^{\text{Crown}} + \Delta\vartheta_m\big) - r_t\big(\vartheta^{\text{Crown}}\big)\Big)\right]_{\gamma_{\text{opt}} = 1.0}, \qquad \Delta\vartheta_m\big|_{\psi=\psi_0} = \mathbf{0}$$
  - `SMDP v4` ($\gamma_{\text{opt}} = 0.20$, `sigmoid(-3) = 0.04743`): `96.8%–99.8%` tổn thất Option `O2` đến từ việc vay nợ nhiệt đẩy sang pha sau.
  - `SMDP v5` (`1,369` params Pure-NumPy `INLINE_RL_WEIGHTS`, $\gamma_{\text{opt}}=1.0$, `ARX Dynamic Barrier`, `Zero-Comfort-Debt Gate`, `7-pt Gauss-Hermite + GePPO`): kỷ lục `7d` OOF **`-9.6949`** (`+0.0025`, `8W/2L`, `worst=-0.00083`) nhưng Public LB là `0.00960` (`efb3d53`: `0.00959`) vs `0.00958` của `Crown v6`.
- **`ZoneWorldModel + DPC` (`wm_lab/`, `f23a1df`):** Mở vòng `12-step MAE = 0.1958°C`, `Energy R² = 0.960`, nhưng đóng vòng sụp xuống **`-399.641`** (vs `Crown -12.204`). Hai nguyên nhân chẩn đoán (chưa cô lập bằng ablation riêng): sai số 1 bước NN `0.114°C` lớn gấp **`≈10×–29×`** bộ lọc `2R2C/NLMS` (`0.004–0.011°C`), và `mean-pool` che mờ 1–2 phòng góc (*corner-zone masking*).

### 3.3. Trụ cột 3 — Grey-Box Vật lý 7 Tầng (`NextGen -> Crown v7`) & Ma trận Giai thừa $2^3$ `CleanV3 × Crown`
- **Các công thức cốt lõi:**
  - *Phòng trống Poisson (`Apex v2`):* $P_{\text{false\_vac}}(k, m) = (35/36)^{m \cdot k}$ (ngưỡng phân tầng kết hợp xác nhận đa cửa sổ hạ tỷ lệ cắt nhiệt nhầm thực nghiệm từ `5.0%/ngày` xuống `0.24%/ngày`, cứu `B7/phoenix_3 +0.4565`).
  - *Làm mát sớm Hermite (`NextGen Arm 5`):* $s(p) = 3p^2 - 2p^3,\; p \in [0, 1]$ (trong gói 4 thay đổi đạt `+0.4593` `7d`, `6/6` thắng `30d`, `0.00984` LB).
  - *Tiên nghiệm nhiệt dung hình học Ngày 1–2 (`Crown v4`):* $C_{\text{tot}} = \sum_{z=1}^V (3800\, A_z + 21000\sqrt{A_z})\;[\text{J/K}]$.
  - *Cảm biến rời phòng nhân quả `70 W` (`Crown v6`):* 5 chốt chặn: $|\delta Q|/\text{MAD} > 8$, `best > 3 * second_best`, `occ_min_samples = 8`, bảo toàn `sum(credit) == moved`, cầu chì bất khả hồi `_occ_sense_dead = True`.
- **Ma trận Giai thừa Đầy đủ $2^3$ trên `30×30d` (`259,200` bước/nhánh, quy chiếu thống nhất về `00_base6`):**

| Mã Nhánh | Tổ hợp (`00_base6 = Crown v7 6.0 K`) | Mean `30d` Cost ($J_{30\text{d}} \downarrow$) | $\Delta J_{\text{gain}}$ vs `00_base6` ($\times 10^{-6} \uparrow$) | `W / T / L` vs `00_base6` | Public LB ($J_{\text{LB}} \downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `00_base_crown_v6` | `Crown v6` (`3.0 K`) | `0.0066620636` | `-1.882` (`+124.14 kWh` gas) | `0W/23T/7L` | `0.00958` |
| `00_base6` | `Crown v7 OccRelax6` (`6.0 K`) | `0.0066601819` | `0.000` *(mốc chuẩn)* | — | Not Submitted |
| `02_h1` | `+ H1` (`moved >= 2`) | `0.0066611398` | `-0.958` | `4W/20T/6L` | Not Submitted |
| `05_h3` | `+ H3` (flow-weighted return) | `0.0066610975` | `-0.916` | `5W/18T/7L` | Not Submitted |
| `06_h4` | `+ H4` (`OAT < -5°C` precond) | `0.0066477174` | **`+12.465`** (`95.5%` tổng lợi ích) | `5W/25T/0L` | Not Submitted |
| `03_h13` | `+ H1 + H3` | `0.0066619866` | `-1.805` | `6W/14T/10L` | Not Submitted |
| `04_h14` | `+ H1 + H4` | `0.0066494193` | `+10.763` | `8W/18T/4L` | `0.00959` |
| `08_full3` | `+ H1 + H3 + H4` (`3.0 K`) | `0.0066499409` | `+10.241` | `7W/16T/7L` | `0.00959` |
| `01_full6` | `+ H1 + H3 + H4` (`6.0 K`) | `0.0066480194` | `+12.163` | `9W/17T/4L` | **`0.00957`** |
| **`07_h34`** | **`+ H3 + H4` (`6.0 K`)** | **`0.0066471258`** | **`+13.056`** *(+13.972 vs `05_h3`)* | **`5W/25T/0L`** | **`0.00957`** |

*Cách diễn giải chuẩn xác (đã qua kiểm toán `review_r1` C2):* `H4` đóng góp chủ đạo (`+12.465e-6`, `95.5%`); `H3` đứng lẻ hơi bất lợi (`-0.916e-6`); ghép `H3 + H4` đạt `+13.056e-6`, vượt dự đoán cộng tính (`+11.549e-6`) một lượng tương tác dương nhỏ là **`+1.507 × 10^{-6}`** ($\approx 0.023\%$ của $J_{30\text{d}}$, chưa có CI bootstrap trên $n=30$).

### 3.4. Trụ cột 4 — `TwoNodeDispatchPolicy` (`0.00931` Public LB) & Tách bạch Kế thừa vs. Nâng cấp
- **Hệ phương trình 2 nút Euler Ẩn (`Implicit Euler + Online NLMS`):**
  $$C_{a,z}\frac{T_{z,t+1} - T_{z,t}}{\Delta t} = G_{\text{out},z}(T_{\text{out},t} - T_{z,t+1}) + G_{m,z}(T_{m,z,t+1} - T_{z,t+1}) + \dot{m}_{z,t} c_p (T_{\text{in},z,t} - T_{z,t+1}) + Q_{\text{int},z,t}$$
  $$C_{m,z}\frac{T_{m,z,t+1} - T_{m,z,t}}{\Delta t} = G_{m,z}(T_{z,t+1} - T_{m,z,t+1})$$
- **Bài toán quy hoạch nghiệm đóng theo AHU trên lưới `9 × 14 × 4 = 504` điểm (Pure-NumPy, `2.68 ms/step` dev / `4.33 ms/step` OOD):**
  $$g_{k,t}^\star = \arg\min_{g \in \mathcal{G}_{504}} \Big(0.6\,\mathcal{L}_{\text{cmf},k}(\widehat{\mathbf{T}}_{t+1}(g); \kappa) + 0.2\,\mathcal{C}_{\text{eng},k}(g; w_{\text{TOU},t}, \eta_{\text{hw},t}) + 0.2\,\mathcal{C}_{\text{carb},k}(g; w_{\text{carb},t}) + \mathcal{R}_{\text{slew}}(g, g_{k,t-1})\Big)$$
- **Tách bạch Minh bạch Nguồn gốc (`review_r1` C3):**
  1. **Phần kế thừa từ `HeatBalanceDispatchPolicy` của `nmindui` (`0.00953` Public LB):** Khung quan sát 2 nút (`NLMS`) + cấu trúc lưới 3 chiều `(Pressure × SAT × Recirc)`. Trong chiến dịch `144` container LOO trên hệ cuối, tắt lưới áp suất 3D làm sụt **$\Delta R_{\text{ep}} = -54.48$** và tắt nút khối nhiệt thứ hai làm sụt **$\Delta R_{\text{ep}} = -9.65$** (đây là giá trị của các khối kế thừa bên trong hệ cuối).
  2. **Phần tăng thêm do Nhóm 16 thiết kế & tích hợp (`0.00953 -> 0.00931` LB, giảm `-22 × 10^{-5}` = `-2.31%`):** *(1)* Tỷ số giá điện TOU đông–hè (`1.675 / 2.455`) + Carbon theo giờ + Công suất bơm; *(2)* Bộ nhận diện trực tuyến `Boiler` vs `ASHP` + `COP(OAT)`; *(3)* Cổng hủy sưởi ngày nghỉ `comfort_mode_soon`; *(4)* Tiền nạp lạnh sâu `<-5.0°C` + hàm phạt cong `5.0 K`; *(5)* Mở rộng lưới mịn `14` mức SAT (`504-pt`); *(6)* Hiệu chuẩn rời phòng đa người `1..6` (`-7.0/+10.5 K`) + dẫn dắt `q90`.
  3. **Đối chứng với `Crown v6`:** Thắng **`18/18` (`+1.20860`/scen)** trên `18×30d Dev` và **`11/12` (`+0.76694`/scen)** trên `12×30d Unseen OOD` (`ood_v4`, gồm 2 tòa `ASHP`; kịch bản thua duy nhất là `oodv4_df_s950/denver_1` `-4.158` do đuôi `>10%` phòng góc). *(Lưu ý trung thực: chưa có bảng CRN trực tiếp giữa `TwoNodeDispatchPolicy` và notebook gốc của `nmindui`.)*

---

## PHẦN 4: SỐ LIỆU GỐC TỪ MODAL CRN CSV (`226` CROWN CONTAINERS) & KIỂM TOÁN THAM SỐ 4 NHÃN

### 4.1. Dữ liệu Thô Đã Tính Chính xác từ Hai File CSV Modal (`modal_ablation_crown.py`, `c5f5845`)
1. **`crown_v6_group_a_all_canary8.csv` (`136` containers = `17` nhánh × `8` kịch bản `7d-canary8`, `2,016` bước; `base mean = 0.0106785362`):**
   - `y_coldstart_min_lead_h` (`1.65 h`): `1.25h` $\rightarrow$ `-22.564e-6` (`0W/6T/2L`); `2.00h` $\rightarrow$ `-10.757e-6` (`0W/6T/2L`) *(đáy chữ V rõ)*.
   - `y_coldstart_plant_w` (`180 kW`): `140 kW` $\rightarrow$ `-19.913e-6` (`0W/6T/2L`); `220 kW` $\rightarrow$ `-9.391e-6` (`1W/5T/2L`) *(đáy chữ V rõ)*.
   - `y_safety` (`0.92`): `0.88` $\rightarrow$ `-1.267e-6` (`0W/7T/1L`); `0.96` $\rightarrow$ `-4.389e-6` (`0W/7T/1L`) *(đáy chữ V)*.
   - `y_max_lead_hours` (`3.5 h`): `3.0h` $\rightarrow$ `+0.106e-6` (`1W/6T/1L`); `4.5h` $\rightarrow$ `0.000e-6` (`0W/8T/0L`) *(cao nguyên phẳng)*.
   - `deepfreeze_precharge_oat_c` (`-5.0 °C`): `-10°C` $\rightarrow$ `-10.244e-6` (`0W/6T/2L`); `0°C` $\rightarrow$ `+0.031e-6` (`1W/7T/0L`).
   - `final_step_oat_c` (`8.0 °C`): `4°C` $\rightarrow$ `-2.688e-6` (`0W/6T/2L`); `12°C` $\rightarrow$ `-0.351e-6` (`1W/6T/1L`).
   - `occ_min_samples` (`8` vs `4` & `6`): `4` $\rightarrow$ **`+28.690e-6` (`7W/1T/0L`)** *(thắng rất lớn giả tạo trên `7d`!)*; `6` $\rightarrow$ `+2.429e-6` (`3W/4T/1L`).
2. **`crown_v6_p3_30d_confirm_full30.csv` (`90` containers = `3` nhánh × `30` kịch bản `30×30d`, `8,640` bước; `base mean = 0.0066624698`):**
   - `p3_occ_cold_8.0` (`8.0 K` vs `3.0 K`): **`+1.021e-6` (`6W/20T/4L`)** — kém hơn hẳn **`6.0 K`** (`+1.882e-6`, `7W/23T/0L`, `0` thua trong `wave_crown_v7_physics`) $\rightarrow$ **khóa cực trị chữ V 3 điểm trên `30×30d` tại `6.0 K`**!
   - `p3_occmin_4` (`4` vs `8` mẫu): độ lợi **co rút `25.4×`** từ `+28.690e-6` (`7d`) xuống chỉ còn **`+1.128e-6`** và phát sinh **`6` kịch bản thua (`18W/6T/6L`)** $\rightarrow$ **khóa lý do giữ `occ_min_samples = 8`**!

### 4.2. Phân loại 4 Nhãn Tham số Đã Chuẩn hóa (`review_r1` MA4)
- **`[Physics/Simulator]`:** `resting_water_setpoint = 310.0 K` (sàn `action_spec` nồi hơi tập dev), `05:55` (`observation_delay = 1`), `70.0 W/người`, `35/36` (Poisson), `5.0 K` & `0.6/0.2/0.2`, biểu giá TOU `1.0/1.213/1.675` (hè `2.455`) & $\Delta t = 300\text{ s}$.
- **`[Ablated]` (trên `30×30d`):** `occ_release_cold_k = 6.0 K`, `occ_min_samples = 8`, `H4 = -5.0 °C`, `pressure_grid_pts = 9` (LOO `-54.48`), `2-node mass` (LOO `-9.65`).
- **`[Ablated]` (giới hạn `7d-canary8`, cần ghi chú trong Limitations):** `1.65 h`, `180 kW`, `0.92`, `3.5 h`, `8.0 °C`.
- **`[Inherited]`:** tốc độ học `NLMS` & hằng số khởi tạo nền từ `HeatBalanceDispatchPolicy` (`nmindui`).
- **`[Heuristic - Needs Ablation]`:** `sat_grid_pts = 14`, `recirc_grid_pts = 4`, `vacant_heat/cool_relax = -7.0/+10.5 K`, `lead_quantile = q90` (đã đối chứng `cliff_tail` `90` containers nhưng chưa quét `q80/q90/q95`), `theta[:,5] = 0.80`, ngưỡng `ASHP -0.55 K/bước`, `δ_low ∈ [0.032, 0.080] K / OAT >= 14°C`, `|δQ|/MAD > 8`, `best > 3 * second_best`, `C_tot = (3800, 21000)`, `slew_penalty_weights`.

---

## PHẦN 5: 11 CẠM BẪY PHẢN BIỆN CẦN TRÁNH KHI TỰ VIẾT TAY (RÚT TỪ `review_r1.md`)

Khi 3 thành viên tự viết từng phần, hãy rà đúng 11 điểm này để báo cáo không bị giám khảo bắt bẻ:
1. **Không viết *"khớp 100% / đơn điệu tuyệt đối"* giữa điểm nội bộ và Public LB:** Thực tế có `CleanV3_Comp2` (thắng CRN nhưng LB `0.00959 > 0.00958`), `SMDP v5 Mode 1` (`+0.00359` trên `30d` nhưng LB `0.00959`), `Wave 2b` (`0.00998 > 0.00997`), và 2 cặp hòa trên bảng giai thừa ở độ phân giải $10^{-5}$.
2. **Không trộn 2 mốc tham chiếu cho `H3 × H4`:** Luôn quy về `00_base6` (`H4 = +12.465e-6` chiếm `95.5%`, `H3 = -0.916e-6`, `H3+H4 = +13.056e-6`, tương tác thật `+1.507e-6` nhỏ & chưa có CI).
3. **Không nhận nhầm công khung 2 nút + lưới 3D của `nmindui`:** Nói rõ LOO `-54.48` & `-9.65` đo giá trị các khối kế thừa trong hệ cuối; phần tăng thêm của nhóm là 6 nâng cấp kéo LB từ `0.00953 -> 0.00931` (`-2.31%`), và ghi vào Limitations việc chưa có CRN trực tiếp với notebook gốc `nmindui`.
4. **Không ghi các con số chưa đo trong repo:** Chỉ ghi `ms/step` cho `Crown v4` (`6.70 ms`), `Crown v6` (`~6.70 ms`), `07_h34` (`~6.75 ms`), `CleanV3_Comp2` (`~6.80 ms`), `TwoNodeDispatchPolicy` (`2.68 ms` dev / `4.33 ms` OOD). Không tự ước lượng cho Starter/Wave/Arm 5/nmindui.
5. **Không tự chế công thức mảnh gãy đạo hàm cho `Eq. (2)`:** Mô tả đúng theo `smart_buildings/baselines/pid_plus.py` (tuyến tính đến `5.0 K`, bậc hai không chặn trên khi vượt `5.0 K`).
6. **Không nói các chính sách RL trong bài được huấn luyện trên `SOTA Proc 7d`:** `SOTA Proc 7d` hoàn thành ngày `12/12` (`M28`) — chỉ dùng làm chuẩn dữ liệu không rò rỉ và hướng Future Work (`Value-Guided Terminal Cost`).
7. **Không khẳng định *"vượt trội mọi RL đầu-cuối"*:** Giới hạn đúng phạm vi *"trong các biến thể RL nhóm đã cài đặt (`TD3+BC`, residual `IQL`, `Param-RL`, `SMDP`, `DPC`), chưa có đối chứng RL đầu-cuối tinh chỉnh toàn diện trên `30d/OOD`"*.
8. **Không trộn hai tập kiểm thử hoặc hai thước đo trong cùng một cột bảng** (như `18×30d` vs `30×30d`), không dùng `bps` sai nghĩa, và sửa `10×–25×` thành **`≈10×–29×`** (`0.114/0.011 = 10.4×`, `0.114/0.004 = 28.5×`).
9. **Ghi đúng `111` commits** (`56 + 27 + 21 + 7 = 111`), không ghi `108` + `7`.
10. **Không gộp `226 + 144 = 370` thành một chiến dịch đồng nhất:** Nêu rõ `136` (`7d-canary8`) + `90` (`30×30d`) quét tham số `Crown`, tách biệt với `144` LOO `TwoNode` và `90` `cliff_tail`.
11. **Định nghĩa `Gate 1` chính xác:** Áp dụng sau `M21` (`Exact Air`), các bài nộp `M24`/`M25` là nhánh đối chứng có chủ đích trên LB.

---

## PHẦN 6: BỘ BIBTEX CHUẨN (`14` TÀI LIỆU ĐÃ XÁC MINH) & GỢI Ý CHIA VIẾT TAY CHO 3 THÀNH VIÊN

### 6.1. Gợi ý Phân công Tự Viết Tay (Khớp Đúng Sở trường Từng Người)
- **Đinh Quang Tuân (`24021654`):** Viết **Section 2** (Background & Related Work), **Section 4.2** (5 thế hệ dữ liệu `V1 -> SOTA Proc 7d`), **Section 5.4** (`ZoneWorldModel + DPC` & `SMDP` core) và **Section 6.3** (Future Work `Value-Guided Terminal Cost`).
- **Nguyễn Duy Phong (`24020269`):** Viết **Section 1** (Introduction & RQs), **Section 3.1–3.2** (Lag-aligned `OccSense 70 W`, Poisson, Grey-Box 7 tầng `NextGen -> Crown v7`), **Section 5.2** (RQ1 & ma trận giai thừa $2^3$) và **Section 5.5** (`226` Modal CRN Parameter Audit).
- **Hoàng Đức Nhuận (`24021590`):** Viết **Section 3.3–3.4** (`TwoNodeDispatchPolicy` 2-Node Euler + lưới `504-pt`, Safe Offline RL `Wave 2b–7b`), **Section 4.1** (`ood_v4` & `Per-Step CRN`), **Section 5.3** (RQ2 & `144` LOO) và **Section 6.1–6.2** (Discussion & Honest Limitations).
- **Ôn tập 15 câu hỏi vấn đáp 17/12:** Đọc trực tiếp Phần D trong [review_r1.md](../paper_harness/artifacts/review_r1.md) (5 câu xoáy sâu + gợi ý trả lời cho mỗi thành viên).

### 6.2. Bộ BibTeX Đã Xác minh 100% (Copy Thẳng vào Overleaf `references.bib`)

```bibtex
@inproceedings{kostrikov2022iql,
  title={Offline Reinforcement Learning with Implicit Q-Learning},
  author={Kostrikov, Ilya and Nair, Ashvin and Levine, Sergey},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2022}
}

@article{peng2019awr,
  title={Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning},
  author={Peng, Xue Bin and Kumar, Aviral and Zhang, Grace and Levine, Sergey},
  journal={arXiv preprint arXiv:1910.00177},
  year={2019}
}

@inproceedings{zaheer2017deepsets,
  title={Deep Sets},
  author={Zaheer, Manzil and Kottur, Satwik and Ravanbakhsh, Siamak and Poczos, Barnabas and Salakhutdinov, Ruslan R and Smola, Alexander J},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2017}
}

@inproceedings{durkan2019nsf,
  title={Neural Spline Flows},
  author={Durkan, Conor and Bekasov, Artur and Murray, Iain and Papamakarios, George},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2019}
}

@inproceedings{mysore2021caps,
  title={Regularizing Action Policies for Smooth Control with Reinforcement Learning},
  author={Mysore, Siddharth and Mabsout, Bassel and Mancuso, Renato and Saenko, Kate},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2021}
}

@article{sutton1999smdp,
  title={Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning},
  author={Sutton, Richard S and Precup, Doina and Singh, Satinder},
  journal={Artificial Intelligence},
  volume={112},
  number={1--2},
  pages={181--211},
  year={1999}
}

@article{schulman2017ppo,
  title={Proximal Policy Optimization Algorithms},
  author={Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  journal={arXiv preprint arXiv:1707.06347},
  year={2017}
}

@article{bacher2011identifying,
  title={Identifying Suitable Models for the Heat Dynamics of Buildings},
  author={Bacher, Peder and Madsen, Henrik},
  journal={Energy and Buildings},
  volume={43},
  number={7},
  pages={1511--1522},
  year={2011}
}

@article{drgona2020mpc,
  title={All You Need to Know About Model Predictive Control for Buildings},
  author={Drgo{\v{n}}a, J{\'a}n and Arroyo, Javier and Cupeiro Figueroa, Iago and Blum, David and Arendt, Krzysztof and Kim, Donghun and Oll{\'e}, Enric Perarnau and Oravec, Juraj and Wetter, Michael and Vrabie, Draguna L and Helsen, Lieve},
  journal={Annual Reviews in Control},
  volume={50},
  pages={190--232},
  year={2020}
}

@inproceedings{chen2019gnurl,
  title={Gnu-RL: A Precocial Reinforcement Learning Solution for Building HVAC Control Using a Differentiable MPC Policy},
  author={Chen, Bingqing and Cai, Zicheng and Berg{\'e}s, Mario},
  booktitle={Proceedings of the 6th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation (BuildSys)},
  year={2019}
}

@manual{ashrae2021,
  title={ANSI/ASHRAE Standard 55: Thermal Environmental Conditions for Human Occupancy and ASHRAE Guideline 36: High-Performance Sequences of Operation for HVAC Systems},
  organization={American Society of Heating, Refrigerating and Air-Conditioning Engineers},
  year={2021}
}

@article{goldfeder2024sbsim,
  title={The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability},
  author={Goldfeder, Judah and Dean, Sarah and Jiang, Zhengwei and Wang, Xuezheng and Dong, Bin and Lipson, Hod and Sipple, Joshua},
  journal={arXiv preprint arXiv:2410.03756},
  year={2024}
}

@article{galesloot2026shield,
  title={Robust Probabilistic Shielding for Safe Offline Reinforcement Learning},
  author={Galesloot, Maris F L and Rhemrev, Thomas and Jansen, Nils},
  journal={arXiv preprint arXiv:2605.10293},
  year={2026}
}

@article{ma2026dawn,
  title={What Makes Value Learning Efficient in Residual Reinforcement Learning?},
  author={Ma, Guozheng and Li, Lu and Wang, Haoyu and Liu, Zixuan and Bacon, Pierre-Luc and Tao, Dacheng},
  journal={arXiv preprint arXiv:2602.10539},
  year={2026}
}
```
