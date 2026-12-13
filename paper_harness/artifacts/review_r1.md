# Review R1 — Phản biện độc lập chuẩn NeurIPS & Chuẩn bị vấn đáp (Nhóm 16, `INT3405E2___ML_TNP`)

- **Đối tượng:** `drafts/sec_1_intro_related.md`, `sec_2_method.md`, `sec_3_experiments.md`, `sec_4_discussion_appendix.md`.
- **Đối chiếu với:** `evidence_ledger.md`, `submissions.csv`, `contributions.md`, `outline_rqs.md`, `academic_style.md`.
- **Quy ước vị trí:** `file:Lnn` là số dòng trong file bản thảo (dòng đoạn/bảng, không phải dòng hiển thị).
- **Tóm tắt:** 11 `[CRITICAL]`, 17 `[MAJOR]`, 14 `[MINOR]`.

**Đánh giá chung.** Bản thảo có cấu trúc RQ tốt và phần lớn số liệu khớp ledger. Tôi đã tự kiểm lại phép trừ trong bảng giai thừa 3.3: `00_base_crown_v6`, `02_h1`, `05_h3`, `06_h4`, `03_h13`, `04_h14`, `08_full3`, `01_full6`, `07_h34` đều đúng với `00_base6 = 0.0066601819`. Các tỷ lệ `-2.31%`, `-2.72%`, `-6.9%`, `5.9×`, `2.5×`, `-75.9%` và các tổng W/T/L = 30 cũng đúng.

Nguy cơ lớn nằm ở bốn chỗ:
1. Các phát biểu tuyệt đối ("khớp 100%", "tương thích tuyệt đối") bị chính dữ liệu của nhóm phản bác.
2. Diễn giải `H3×H4` trộn hai mốc tham chiếu.
3. Công trạng của `TwoNodeDispatchPolicy` chưa tách phần kế thừa từ `nmindui` khỏi phần nhóm tự thêm.
4. Một số con số, công thức và cơ chế không có trong ledger.

---

## PHẦN A — Kiểm toán khớp nối số liệu & quy ước dấu

### A.1. Các con số đã đối chiếu và khớp ledger
- Bảng 5 (sec_3:L88-99) khớp ledger 3.3.
- Bảng 6a, `+1.20860` (18/18), `+0.76694` (11/12), `2.68/4.33 ms`, LB `0.00931` đều khớp.
- Table A.1 (M01–M29) khớp `submissions.csv`.
- Số mốc `Not Submitted` là 11/29, đúng (M03, M06, M07, M08, M09, M12, M14, M15, M20, M22, M28).
- Bảng 9 khớp ledger 5.1/5.2 về giá trị tham số.
- Các số phép tính tôi tự kiểm lại đều đúng:
  - `(35/36)^18 = 60.2%`, `(35/36)^36 = 36.3%`.
  - `0.0077/0.0001 = 77×`, `5.0/0.24 ≈ 20.8×`.
  - `1.20860/0.20419 = 5.92×`, `6.70/2.68 = 2.5×`.

### A.2. Điểm không nhất quán trong chính ledger (cần sửa ledger trước, rồi sửa bản thảo)
1. **Tham chiếu hai mốc cho `+13.972e-6`.** Ledger 3.3 và mục B.2-7 trộn `+13.972e-6` (so với `05_h3`) với `+13.056e-6` (so với `00_base6`). Chi tiết ở C2.
2. **"Xếp hạng trùng khớp tuyệt đối 100%" (ghi chú ledger 3.3).** Bốn điểm LB chỉ có hai mức (`0.00959 ×2`, `0.00957 ×2`), nên hai cặp là hòa trên LB trong khi nội bộ khác nhau (`04_h14` tốt hơn `08_full3` 5.2e-7; `07_h34` tốt hơn `01_full6` 9.0e-7).
3. **Chiều của W/T/L.** `00_base_crown_v6`: `0W/23T/7L vs 00_base6` (Bảng 3.3) trong khi dòng B.2-6 và M22 viết `7W/23T/0L` (vai đổi chiều, không ghi rõ).
4. **Dấu của leave-one-out (Bảng 3.4b).** Câu dẫn nói "Tổng ΔR_loss **âm** càng lớn chứng tỏ module quan trọng", nhưng giá trị ghi `+54.48` và `+9.65` (dương). Đơn vị "tổng" (qua bao nhiêu kịch bản) không được định nghĩa.
5. **`10x–25x` (N3).** `0.114/0.011 = 10.4×` còn `0.114/0.004 = 28.5×`. Khoảng đúng là `≈10×–29×`; `submissions.csv` (M20) chỉ ghi `10x`.
6. **`(35/36)^{m·k}` (ledger) vs `(35/36)^{3N}` (`contributions.md`, `submissions.csv` M12).** Ký hiệu khác nhau cho cùng đại lượng.
7. **Số commit.** `contributions.md` ghi 56+25+27 = **108** và "7 commit khởi tạo còn lại" (tổng = 115 ≠ 108). Chi tiết ở C9.
8. **Đơn vị `bps`.** `-26 bps`, `-69 bps` thực ra là `-0.00026`, `-0.00069` điểm LB. `-69 bps` so với `-6.90%` (= 690 bps) là tự mâu thuẫn. Chi tiết ở MA10.
9. **Thang `J`.** `J_30d ≈ 0.00665` còn `J_LB ≈ 0.0093–0.0100`, nhưng không có hệ số quy đổi. Ký hiệu `J ∝ |R_ep|/N_steps` quá mơ hồ để suy ra LB từ `R_ep`.

### A.3. Danh sách lỗi dấu/thước đo (R_ep vs J, 7d vs 30d)
Xem C8 (sai dấu/thước đo), C1 (nội bộ vs LB), MA1, MA10, MI-liên quan. Đáng chú ý nhất là `ΔJ` bị dùng với hai nghĩa ngược nhau giữa `sec_2` và `sec_3`.

---

## PHẦN B — Đánh giá học thuật & rubric môn học

### B.1. Framing RQ
**Điểm tốt.** Thân bài đã xoay quanh RQ1–RQ4. Bảng chronological nằm ở Appendix A (đúng `academic_style.md` §3.1).

**Điểm yếu.**
- **RQ2** ("tại sao 2 nút + lưới 3D tạo bước nhảy") được trả lời bằng ablation của chính các thành phần kế thừa từ `nmindui`. Câu hỏi đúng cần trả lời là: nhóm cộng thêm bao nhiêu trên nền `HeatBalanceDispatchPolicy` (xem C3).
- **RQ3/RQ4** trả lời tốt phần kết quả âm. Nhưng các câu kết luận ("điều kiện cần và đủ", "triệt để", "không thể đạt được nếu tách rời hạ tầng kiểm định") vượt bằng chứng (xem MA7, C6, C7).
- **Table 4** (`sec_3:L52-62`) về bản chất là bảng thứ tự thời gian đặt trong thân bài (MI1).

### B.2. Kết quả âm & kiểm toán tham số
- **N1–N8 có số liệu**, nhưng cơ chế vật lý của N3 (hai nguyên nhân DPC) và N5/N6 (quá khớp chân trời) chưa được cô lập bằng thí nghiệm. Xem MA2, MA9.
- **Bảng 9 gắn nhãn sai/thiếu.** Xem MA3 và MA4.
- **Magic number còn trôi nổi, chưa gắn nhãn:**
  - `theta[:,5] = 0.80` (`sec_2:L89`) và hằng số `262 K` (ledger `Crown v4`, không giải thích).
  - Hệ số quên $\lambda_{\text{rls}}$ (không nêu giá trị).
  - Ngưỡng `ΔT_hw < -0.55 K/bước` của bộ phân loại ASHP: ngưỡng bằng đúng giá trị quan sát được của ASHP, không có biên an toàn.
  - `δ_low ∈ [0.032, 0.080] K` và ngưỡng `OAT ≥ 14 °C` (Apex v2).
  - `SNR > 8·MAD`, `best > 3·second_best`.
  - $\rho = 0.80$ (OU), $\tau = 60$ (`wateronly_tau60`), $\alpha_{\text{loss}} ≈ 0.997$.
  - Mốc `0.5 h`/`k = 6` của ngưỡng phòng trống, `1.65 h`, `91-pt` lưới của Arm 5.

### B.3. Cân bằng 3 thành viên & minh bạch kế thừa
**Điểm tốt.** `nmindui`/`HeatBalanceDispatchPolicy`, `smart_buildings`, `StnCsn`, `thinhngo-x`, `Elias Shieh`, `penguin069`, `jazivxt`, `Daniel Wu` đều được nêu tên trong B.2. Việc kế thừa khung 2 nút + lưới 3D được ghi rõ ở `sec_2:L106`, `sec_3:L113`, Table B.2.

**Điểm yếu.** Xem C3, C9, C10, MA14, MA15, MA16, MI13:
- Chưa tách rõ đóng góp tăng thêm so với `nmindui`.
- Số commit sai.
- Khai báo AI chưa đầy đủ.
- Thiếu URL/license của notebook `nmindui`.
- Ghi công trong B.1 lệch nhẹ giữa các thành viên.
- Tuyên bố "100% tự thiết kế" cho các khối dựng trên văn liệu.

---

## PHẦN C — Danh sách lỗi phân hạng

### [CRITICAL] — bắt buộc sửa 100% ở Pha 5

**C1. Tuyên bố "tương thích tuyệt đối / khớp 100% nội bộ ↔ Public LB" bị chính dữ liệu của nhóm phản bác.**
- *Vị trí:*
  - `sec_3:L66` ("sự tương thích tuyệt đối… mọi cải tiến vượt qua kiểm định… đều bảo toàn đúng thứ hạng và biên độ").
  - `sec_3:L104` ("khớp chính xác 100%").
  - `sec_3:L100-103` (Table 5 chú thích).
  - `sec_1:L92` ("trùng khớp 100%").
  - `sec_4:L101` (Ghi chú 2 Appendix A: "sự tương ứng đơn điệu chặt chẽ").
  - `sec_4:L132` (M26).
- *Phản chứng trong chính ledger/CSV:*
  - **`CleanV3_Comp2`** thắng Crown v6 trên CRN (`+0.20419`, 15/18; `+0.32619`, 10/12) nhưng LB `0.00959` > `0.00958` của Crown v6 (Bảng 6a, M23).
  - **SMDP v5 `efb3d53`** có `Mode 1 30d = +0.00359` (thắng trên 30d) nhưng LB `0.00959` > `0.00958` (M18).
  - **Wave 2b** (`-4.9018`) tốt hơn Wave 1 (`-4.9062`) nội bộ nhưng LB `0.00998` > `0.00997` (M04).
  - **`35D Param-IQL`** `+0.0157` nội bộ nhưng LB hòa (`0.00984`, M11).
  - Trong 4 điểm của bảng giai thừa có 2 cặp hòa trên LB (độ phân giải 5 chữ số = 1e-5), nên "100% khớp thứ hạng" là không có ý nghĩa thống kê. *Biên độ* LB (1e-5) cũng không tương xứng với biên độ nội bộ (1.2e-5 trên thang 0.00665).
- *Hướng sửa:* Thay bằng: "Trên 4 bài nộp của bảng giai thừa, thứ tự LB không mâu thuẫn với thứ tự CRN nội bộ (hai cặp hòa do độ phân giải LB 1e-5). Chúng tôi cũng ghi nhận các trường hợp không nhất quán: CleanV3_Comp2, SMDP v5 Mode 1, Wave 2b." Bỏ "100%", "tuyệt đối", "đơn điệu chặt chẽ", "biên độ". Thêm câu thừa nhận LB là một lần chạy trên tập ẩn và chênh lệch ≤ 2e-5 nằm trong dải nhiễu chưa được đo.

**C2. `H3×H4` — hai mốc tham chiếu bị trộn và hiệu ứng "phi cộng tính" bị thổi phồng.**
- *Vị trí:*
  - `sec_1:L14` (Abstract — không nêu số nhưng "cộng hưởng phi tuyến").
  - `sec_1:L34`, `sec_1:L92`.
  - `sec_2:L97` ("H3 đảo dấu… thành đóng góp cộng thêm dương").
  - `sec_3:L101-103`, `sec_3:L249` (Table 9: `+13.972e-6 khi đi cùng H3`).
  - `sec_4:L10` và `sec_4:L133` (M27).
  - Ledger B.2-7.
- *Lỗi:*
  - `-0.916e-6` (H3 đơn lẻ) là **so với `00_base6`**.
  - `+13.972e-6` là **`07_h34` so với `05_h3`**, không phải so với `00_base6`.
  - Đặt hai con số này cạnh nhau như "xấu đi rồi tăng vọt" là so táo với cam.
- *So với cùng mốc `00_base6`:*

  | Nhánh | Δ so với `00_base6` |
  |---|---|
  | H3 | `-0.916e-6` |
  | H4 | `+12.465e-6` (5W/25T/0L) |
  | H3+H4 | `+13.056e-6` (5W/25T/0L) |

  - Dự đoán cộng tính = `+11.549e-6`, nên tương tác thật chỉ `+1.507e-6` (≈ **0.023%** của `J = 0.00666`).
  - H4 một mình đã chiếm **95.5%** hiệu ứng và có cùng W/T/L (`5W/25T/0L`). "0 kịch bản thua" **không** phải đặc trưng của cộng hưởng.
  - Chưa có khoảng tin cậy/kiểm định cho `1.507e-6` với n = 30 kịch bản.
  - `sec_3:L103` đã nêu đúng `+1.507e-6` nhưng vẫn kết bằng "+13.972" và gọi là "phi cộng tính điển hình".
  - Cơ chế "H3 hút nhầm khí lạnh / là tín hiệu dẫn đường cho H4" (`sec_2:L97`, `sec_3:L103`) chưa có đo đạc (xem MA2).
- *Hướng sửa:*
  - Dùng **một** mốc (`00_base6`).
  - Viết: "H4 đóng góp chính (`+12.465e-6`); H3 một mình hơi bất lợi (`-0.916e-6`); H3 trên nền H4 cộng thêm `+0.591e-6`; tương tác ước lượng `+1.507e-6`, nhỏ và chưa có kiểm định".
  - Đổi "cộng hưởng phi cộng tính" thành "tương tác dương nhỏ (giả thuyết)" trừ khi bổ sung CI/bootstrap theo kịch bản.
  - Sửa tiêu đề mục 3.2, 5.2, RQ1 và Table 9 (`h4`: bỏ "`+13.972e-6` khi đi cùng H3" hoặc ghi rõ mốc).
  - Sửa cả ledger (B.2-7 và `submissions.csv` M27).

**C3. Công trạng của `TwoNodeDispatchPolicy` (RQ2) — chưa tách phần kế thừa từ `nmindui` khỏi phần tăng thêm của nhóm.**
- *Vị trí:*
  - `sec_1:L35`, `sec_1:L93`, `sec_1:L164`.
  - `sec_2:L106`, `sec_2:L117`, `sec_2:L120`.
  - `sec_3:L62`, `sec_3:L65`, `sec_3:L110-113`, `sec_3:L128-138`.
  - `sec_4:L10`, `sec_4:L185`.
  - Abstract.
- *Lỗi:*
  - Khối quan sát 2 nút (`NLMS`) và lưới `Pressure×SAT×Recirc` đã có trong `HeatBalanceDispatchPolicy` (`0.00953`, `[Inherited]` ở Bảng 9).
  - `+54.48` (lưới áp suất 3D) và `+9.65` (nút thứ 2) trong leave-one-out đo giá trị của các khối **kế thừa** bên trong hệ cuối. Chúng **không** phải đóng góp tăng thêm của nhóm.
  - Đóng góp tăng thêm duy nhất được đo trực tiếp là LB `0.00953 → 0.00931` (`-2.31%`). Không có CRN đối chứng `nmindui` vs `TwoNode` trên `18×30d`/`12×30d`; sáu nâng cấp chỉ được ablate gộp hoặc không có con số (Table 6b dòng 3–5).
  - `sec_3:L65` ("`-26 bps` nhờ chuyển từ 1 nút sang 2 nút") bỏ qua việc `nmindui` đã đạt `-4` trong 26 đơn vị này.
  - Đóng góp thật sự của nút khối nhiệt thứ hai (`+9.65`) nhỏ hơn lưới áp suất (`+54.48`) khoảng 5.6×. Điều này không khớp với luận điểm trung tâm "Two-Node".
  - Cộng gộp cải thiện so với Crown v6: `18×1.2086 + 12×0.76694 ≈ 30.95`, nhỏ hơn `+54.48`. Nghĩa là biến thể "áp suất cố định" tệ hơn Crown v6 một khoảng đáng kể.
- *Hướng sửa:*
  - Trả lời RQ2 theo hai phần.
    - (a) Giá trị của cấu trúc 2 nút + lưới 3D (LOO), nêu rõ phần này kế thừa.
    - (b) Phần tăng thêm của nhóm: bổ sung (hoặc, nếu không kịp, nêu rõ là chưa có) bảng CRN `HeatBalanceDispatchPolicy` vs `TwoNode` trên 18×30d + 12×30d, và ablation từng nâng cấp 1–6.
  - Đổi tiêu đề/abstract để không ngụ ý nhóm phát minh lưới 3D/2 nút.
  - Sửa `sec_3:L65`: tách `-4 bps` (nmindui, công khai) và `-22 bps` (nâng cấp nhóm).
  - Ghi rõ đơn vị của `+54.48`, `+9.65` (xem MA13).

**C4. Con số/biến không có trong ledger (vi phạm Zero-Hallucination).**
- `sec_3:L54-62` (Table 4, cột `ms/step`): `<1.00 ms` (Starter), `~4.50 ms` (Wave 1), `~3.80 ms` (Arm 5), `~6.85 ms` (SMDP v5), `~2.50 ms` (nmindui). Ledger chỉ có `6.70` (Crown v4/v6), `~6.80` (CleanV3_Comp2), `~6.75` (07_h34), `2.68/4.33` (TwoNode). → Điền `[TODO: MISSING_DATA: ms/step]` hoặc xóa.
- `sec_1:L144`: "xuống dưới `0.00935`" — không có trong ledger.
- `sec_3:L104`: "dấu vân tay **`+140 W`**" và kịch bản "phòng lạnh + phòng nắng hướng Tây" — bịa cơ chế.
- `sec_3:L137`: "cắt toàn bộ gas reheat ở **`50` phòng biên**".
- `sec_1:L163`: biến "**`p_exact`**" và "khóa một mức áp suất duy nhất".
- `sec_1:L114`/`sec_2:L134`: "$\dot m \propto \sqrt{p_{\text{st}}}$", "hàm hữu tỷ đơn điệu… loại bỏ **hoàn toàn** dao động số học" (`sec_2:L115`).
- `sec_2:L162`: Stage 1 "chỉ từ 18 đặc trưng… đạt Pure-OOD MAE 0.0445 °C" — số 0.0445 là chỉ số kiểm định bộ dữ liệu (G4), không phải kết quả của Stage 1 đã triển khai (xem MA12).
- `sec_4:L28`: "khởi động đồng loạt **> 100 van VAV**", "trễ bám **1–2 bước**".
- `sec_4:L25`: "~95% cấu trúc tòa nhà".
- *Hướng sửa:* xóa hoặc đánh dấu `[TODO: MISSING_DATA: …]`; mọi mệnh đề cơ chế không có số đo phải ghi là *giả thuyết*.

**C5. Eq. (2) — công thức do tác giả bản thảo tự đưa vào, không có trong ledger và mâu thuẫn mô tả.**
- *Vị trí:* `sec_1:L119-122`.
- *Lỗi:*
  - Ledger chỉ nêu "phạt bậc 1 chuyển mượt sang bậc 2, độ cong `5.0 K`". Bản thảo viết hàm từng khúc $\psi_\kappa(e) = e/\kappa$ (`e ≤ κ`), $1 + ((e-\kappa)/\kappa)^2$ (`e > κ`).
  - Hàm này liên tục nhưng **đạo hàm gãy**: độ dốc giảm từ `1/κ` xuống `0` tại `κ`, tức không "chuyển mượt" và không lồi. Không có bằng chứng đây là hàm thật trong `reward.py`.
  - Câu "`1.0 K` mất `20%` năng suất thay vì `4%`" là diễn giải riêng.
  - $\psi_\kappa$ không xuất hiện trong $r_t$ của Eq. (2): $\mathcal{L}_{\text{cmf}}$ không được định nghĩa qua $\psi_\kappa$.
  - Bảng 9/`sec_2:L129` gắn nhãn `[Physics/Simulator]` cho "Eq. (2) khớp chính xác tuyệt đối" — rủi ro nếu hàm thật khác.
- *Hướng sửa:* Chép đúng định nghĩa từ `reward.py`/`evaluate.py` (hoặc viết "phạt bậc 1 tới ngưỡng cong `κ = 5.0 K` rồi bậc 2, theo `[reward.py]`" không kèm công thức tự chế). Nếu giữ công thức, kiểm lại với mã nguồn và định nghĩa $\mathcal{L}_{\text{cmf}} = \sum_z w_z\,\psi_\kappa(e_{z,t})$.

**C6. Tuyên bố RL dùng `SOTA Proc 7d` mâu thuẫn về thời gian và bằng chứng.**
- *Vị trí:*
  - `sec_2:L158` ("Để khai thác tri thức từ `10,128,384` mẫu… chúng tôi thiết kế hai kiến trúc…").
  - `sec_1:L94` (RQ3 contribution 3).
  - `sec_4:L16` ("thành quả này không thể đạt được nếu tách rời hạ tầng… `SOTA Proc 7d`…").
  - `sec_3:L24`.
- *Lỗi:*
  - `SOTA Proc 7d` hoàn thành `2026-12-12` (M28, `Not Submitted`).
  - Wave 1–7b chạy `11-20 → 11-27`; SMDP v5 chạy `12-07/08`; Crown v6 `12-05`.
  - Không có kết quả nào trong ledger cho chính sách nào được huấn luyện trên `SOTA Proc 7d`.
  - Chính sách tốt nhất (`TwoNodeDispatchPolicy`) là NumPy vật lý thuần, không dùng dữ liệu này (`sec_4:L16` tự thừa nhận).
  - `sec_4:L40` (Future Work) cũng nói "sẽ nhúng Critic huấn luyện trên SOTA Proc 7d", nên hai chỗ tự mâu thuẫn.
- *Hướng sửa:* Viết đúng: "`SOTA Proc 7d` là tập dữ liệu + kiểm định 4 cổng, hoàn thành sau cùng; **chưa** dùng huấn luyện chính sách nào được báo cáo". Chuyển các câu "để khai thác…" sang Future Work. Sửa Abstract/RQ3/6.1 tương ứng. Nếu `Data V3`/`Near-Optimal V3` mới là dữ liệu thực sự dùng, nêu đúng thế hệ.

**C7. "Vượt trội RL đầu-cuối" không có đối chứng cùng điều kiện.**
- *Vị trí:*
  - `sec_4:L3`, `sec_4:L5`, `sec_4:L10` ("giải quyết triệt để").
  - `sec_1:L14` (Abstract: "RL hộp đen đầu-cuối dễ sụp đổ").
  - `sec_1:L26`.
  - Luận điểm `outline_rqs.md` §1.
- *Lỗi:*
  - Bằng chứng chống RL đầu-cuối chỉ là `TD3+BC symlog` `-19.8996` trên thang cũ `7d` (Wave 0, không có LB, không có 30d/OOD).
  - Các RL còn lại là *residual/tham số* chồng lên controller vật lý, không phải RL đầu-cuối.
  - Không có RL đầu-cuối nào được chạy trên simulator đã vá, chân trời `30d`, `12×30d` OOD, hay LB.
  - `SMDP v5` (`0.00959`–`0.00960`) và `Wave 1` (`0.00997`) được so với `TwoNode` (`0.00931`) khác nền controller.
- *Hướng sửa:* Hạ xuống: "Trong phạm vi các biến thể RL mà nhóm thử (TD3+BC thô; residual IQL; tham số hóa; SMDP), không biến thể nào vượt các controller vật lý; chúng tôi không có đối chứng đầu-cuối đã tinh chỉnh đầy đủ." Bỏ "vượt trội", "triệt để", "không thể giải quyết hiệu quả".

**C8. Nhầm dấu/thước đo giữa `R_ep` và `J`, và `ΔJ` có hai nghĩa ngược nhau.**
- *Vị trí:*
  - `sec_2:L95-97`: `ΔJ = -0.916×10⁻⁶` (xấu đi) và `+13.056×10⁻⁶` (tốt lên). Nhưng theo `J↓`, `ΔJ = J_cand − J_ref = -0.916e-6` sẽ là **tốt hơn**. `sec_3:L18` mới định nghĩa $\Delta J_{\text{gain}} = J_{\text{ref}} - J_{\text{cand}}$.
  - `sec_4:L10`: `ΔJ = -0.916` "làm tăng nhẹ chi phí".
  - `sec_3:L123` (Bảng 6a): ô `-0.22% cost` nằm trong cột `ΔR_ep ↑`.
    - `-0.22%` là so với `00_base_crown_v6` trên `30×30d` (14.938e-6/0.0066621 = 0.224%), *không* phải trên `18×30d Dev`.
    - `5W/25T/0L` là so với `00_base6`, không phải so với Crown v6.
    - Một cột, hai tập đánh giá, hai mốc, hai thước đo.
  - `sec_3:L128-134` (Bảng 6b): `+54.48 "tổng điểm thưởng bị mất"` — dấu mơ hồ. Dưới quy ước `R_ep ≤ 0`, mất điểm thưởng là $\Delta R_{\text{ep}} = -54.48$.
  - `sec_3:L52` (Table 4) cột "R_ep↑ hoặc J↓", `sec_1:L151` (Table 1): hai thước đo ngược chiều trong cùng một cột.
- *Hướng sửa:*
  - Dùng duy nhất `ΔJ_gain` (dương = tốt) cho mọi bảng 30d.
  - Tách Bảng 6a thành hai cột/bảng: ΔR_ep so với Crown v6 và ΔJ_gain so với Crown v6, mỗi cột ghi rõ tập đánh giá.
  - Viết Bảng 6b dưới dạng $\Delta R_{\text{ep}}(\text{variant} - \text{full}) = -54.48$, ghi rõ cộng gộp trên bao nhiêu kịch bản (30 = 18+12?).
  - Thêm cột "thước đo" cho Table 1/4.

**C9. Số commit sai và tuyên bố "đóng góp ngang nhau" thiếu cơ sở.**
- *Vị trí:*
  - `sec_4:L145-149` (B.1); `contributions.md` §1.
  - `sec_1:L5` ("33.3%/33.3%/33.3%"); `sec_4:L143`, `sec_4:L151`.
- *Lỗi:*
  - `56 + 25 + 27 = 108` đã bằng tổng `108` commit, nên "7 commit khởi tạo/bản vá còn lại" cộng thành `115`. Hoặc tổng sai hoặc số commit thành viên sai.
  - Trong các commit "chính", Tuân chiếm 52%, Nhuận 23%, Phong 25%. Với số liệu này, "33.3% ×3" cần một thước đo khác (tác động khoa học, LB) và phải nói rõ.
- *Hướng sửa:* Chạy lại `git shortlog -sn` (người dùng thực hiện, tôi không chạy git) và sửa số; hoặc bỏ cột commit và thay bằng mô tả đóng góp. Nếu giữ "ngang nhau", ghi một câu về cơ sở đánh giá (do nhóm thỏa thuận, không dựa số commit).

**C10. Khai báo AI & tuyên bố trách nhiệm không phản ánh đầy đủ và có phát biểu sai.**
- *Vị trí:* `sec_4:L186`, `sec_4:L188`; `contributions.md` hàng cuối.
- *Lỗi:*
  - Phạm vi AI chỉ nêu "refactor mã, sinh khung script, kiểm tra cú pháp, chuẩn hóa bảng". Bản thảo này được soạn bởi quy trình đa-tác-tử LLM (auditor/architect/writer/reviewer, `paper_harness/`). Nếu đúng thế, việc soạn thảo văn bản học thuật bằng AI phải được khai báo, kèm xác nhận nhóm đã kiểm chứng.
  - "Tuyên bố Trách nhiệm" khẳng định "tuyệt đối không chứa số liệu ước lượng hay trích dẫn chưa xác thực". Điều này **sai** nếu không sửa C4, C5, C11 và MA11.
  - Tuyên bố "hàng loạt gợi ý của AI đã bị 3 thành viên bác bỏ" (TD3+BC, `zone_ua_norm`, `gamma_opt=0.20`…) không có trong evidence ledger; nên là phát biểu của nhóm có thể chứng minh (log/commit), hoặc bỏ.
- *Hướng sửa:* Viết lại AI Disclosure: phạm vi AI (kể cả soạn thảo), quy trình kiểm chứng số liệu (ledger), và giữ tuyên bố trách nhiệm ở mức nhóm *đã đối chiếu* với ledger sau khi sửa. Chỉ giữ các câu nhóm có thể xác minh.

**C11. "Gate 1 — không nộp thử-sai" mâu thuẫn với chính các bài nộp.**
- *Vị trí:*
  - `sec_3:L11` ("tuyệt đối không nộp thử–sai").
  - `sec_3:L226`, `sec_3:L210`.
  - `sec_4:L16`, `sec_4:L101`.
  - `sec_4:L163` (B.1: "Gate 1 0-submit").
- *Lỗi:*
  - `M24` (`04_h14`: `8W/18T/4L`), `M25` (`08_full3`: `7W/16T/7L`), `M26` (`01_full6`: `9W/17T/4L`) đã được nộp dù có 4–7 kịch bản thua. Cổng được định nghĩa là "thắng ròng *và an toàn đuôi*".
  - `M19` (ModeStep, "hòa/nhỉnh nhẹ", LB `0.00960`) và `M21` (Exact Air, thua 30d, LB `0.00960`) cũng được nộp.
- *Hướng sửa:* Định nghĩa cổng chính xác (ví dụ "thắng trung bình trên 30×30d và không thua đáng kể trên OOD"), nêu thời điểm áp dụng (sau M21), và giải thích các bài nộp M24/M25 là nhánh đối chứng có chủ đích cho ablation LB. Bỏ "tuyệt đối".

### [MAJOR] — bắt buộc sửa 100% ở Pha 5

**MA1. Bảng 6a trộn mốc và tập đánh giá** — xem C8 (phần Bảng 6a); giữ ở đây để Reviser kiểm tra hai thứ: chuyển hàng `CleanV3×Crown 07_h34` sang bảng riêng (30×30d, vs `00_base6`), hoặc tính lại so với Crown v6 trên cùng `18×30d` + `12×30d`.

**MA2. Cơ chế vật lý nêu như sự thật nhưng không có phép đo/ablation trực tiếp.**
- *Vị trí:*
  - `sec_2:L95-97`, `sec_3:L103` (cơ chế H3: "lớp đệm giảm chấn giả", "hút nhầm khí lạnh").
  - `sec_3:L104` (H1, `+140 W`).
  - `sec_3:L137` ("điểm yên ngựa", "cooling-and-reheat fighting").
  - `sec_3:L167`, `sec_2:L183`, `sec_4:L13` (hai nguyên nhân DPC).
  - `sec_3:L262` (`occ_min_samples = 4`: "mây che nắng, gió lùa", "gần 2 ngày").
  - `sec_2:L87`, `sec_3:L166` ("đắt gấp bội").
- *Lỗi:* Ledger chỉ cung cấp kết quả (ΔJ, W/T/L, kWh gas tổng) và giải thích sơ lược. Thêm chi tiết là suy diễn. Hai nguyên nhân của sụp đổ DPC (`0.114 °C` vs `0.004–0.011 °C`; `mean-pool`) không được cô lập bằng thí nghiệm (ví dụ DPC dùng model 2R2C, hoặc loss theo phòng góc, hoặc không `mean-pool`).
- *Hướng sửa:* Đánh dấu "giả thuyết" (kèm thực nghiệm đề xuất) hoặc thêm bảng tách kWh gas/điện/chiller/reheat cho các cặp so sánh then chốt; với DPC, nói thẳng "chưa cô lập nguyên nhân, đề xuất ablation".

**MA3. Chân trời và độ phủ của quét tham số — rủi ro tự mâu thuẫn luận điểm 7d→30d.**
- *Vị trí:* `sec_3:L231-258` (Bảng 9), `sec_2:L74-97`, `sec_2:L89`; ledger 5.1.
- *Lỗi:*
  - `136 = 8 × 17`: có vẻ là 8 kịch bản "canary8" × 17 biến thể `7d`. `90 = 3 × 30`: 3 biến thể × 30 kịch bản `30d`.
  - Nếu đúng, các tham số `preheat_lead_cap_h`, `boiler_max_power_est_kw`, `mpc_discount_gamma`, `precool_window_h`, `h4_subzero_oat_gate_c`, `h1b_morning_align_oat_gate_c` chỉ được quét ở **`7d` trên 8 kịch bản** — chính điều mà bài báo chứng minh là không đáng tin (N5/N6).
  - Bản thảo chỉ ghi "Modal CRN" mà không nêu chân trời/số kịch bản.
  - 90 container `30d` chỉ đủ cho **một** quét 3 mức × 30 kịch bản, nhưng bản thảo khẳng định **cả** `occ_release_cold_k {3,6,8}` **và** `occ_min_samples {4,8,12}` được quét trên `30×30d`.
  - Mức `8.0 K` không có số liệu nào (chỉ có lời mô tả "chữ V").
- *Hướng sửa:* Thêm cột "chân trời/số kịch bản/số container" vào Bảng 9. Nếu quét chỉ ở `7d-canary8`, hạ nhãn hoặc nêu hạn chế. Thêm số liệu `8.0 K` (hoặc bỏ nhận định chữ V). Làm rõ 226 = 136 + 90 gồm các quét nào, và 144 (LOO) gồm bao nhiêu biến thể × kịch bản; cho biết `cliff_tail` (90) nằm trong hay ngoài 144.

**MA4. Gắn nhãn 4-Tag sai hoặc thiếu.**
- *Vị trí:* `sec_3:L253-255` (Bảng 9), `sec_2:L129-132`.
- *Lỗi:*
  - `[Ablated]` yêu cầu ≥2 mức/LOO có số. Nhưng:
    - `sat_grid_pts`/`recirc_grid_pts`: chỉ có "mở rộng từ lưới thô" + tốc độ, không có ΔR.
    - `vacant_heat/cool_relax = -7.0/+10.5`: bằng chứng là cả gói nâng cấp `+1.2086/+0.76694`, không phải quét tham số.
    - `lead_quantile = q90`: bằng chứng là `cliff_tail` (cơ chế khác), không có quét `q80/q90/q95`.
  - Danh sách magic number chưa gắn nhãn: xem B.2.
  - `resting_water_setpoint = 310 K` gắn `[Physics/Simulator]` "sàn phần cứng" trong khi action spec có dải `[303, 350] K` (`sec_2:L106`; ledger 1.1). Với thiết bị sàn 303 K, 310 K không phải sàn.
- *Hướng sửa:* Hạ về `[Heuristic - Needs Ablation]` hoặc bổ sung số liệu; thêm hàng cho các tham số chưa gắn nhãn (kể cả `theta[:,5]=0.80`, λ_rls, `-0.55 K/bước`, `δ_low`, `OAT ≥ 14 °C`, `8·MAD`, `3×second_best`, `262 K`); sửa mô tả `310 K` ("sàn của action spec nồi hơi trong tập dev", nêu rõ).

**MA5. Quy kết lợi ích của Arm 5 cho đường cong Hermite.**
- *Vị trí:* `sec_2:L80`; `sec_3:L76`.
- *Lỗi:* `+0.4593` là gói gồm lưới `91-pt` SAT/Econ + `atan2 clock` + `310 K` Free-Coast + Hermite (ledger 3.2). Chưa có ablation riêng Hermite.
- *Hướng sửa:* Viết "Arm 5 (gói bốn thay đổi) đạt `+0.4593`; chưa tách riêng đóng góp của Hermite".

**MA6. Phòng trống Poisson: khoảng trống suy diễn giữa Eq. (4) và `0.24%/ngày`.**
- *Vị trí:* `sec_2:L53`; `sec_1:L27`; ledger B.2-3.
- *Lỗi:* Với $\hat m \ge 6$, $k = 6$: $P_{\text{false\_vac}} = 36.3\%$ **mỗi cửa sổ** (mức rất cao). Hạ từ `5.0%/ngày` xuống `0.24%/ngày` cần cơ chế khác (xác nhận nhiều cửa sổ, thanh toán sau 2–3 lần…). Bản thảo ghi "tích lũy theo chu kỳ kiểm định" mà không có công thức. So sánh `(35/36)^{18} = 60.2%` (m=1) với `(35/36)^{36} = 36.3%` (m=6, k=6) cũng khác `m`.
- *Hướng sửa:* Nêu thủ tục xác nhận cụ thể và công thức dẫn đến `0.24%/ngày`; nếu số đó đo thực nghiệm, ghi "đo trên mô phỏng", nêu kịch bản. Đồng bộ `(35/36)^{m·k}` với `contributions.md`/`submissions.csv` (`3N`).

**MA7. Phát biểu về RL (`Wave 1–7b`) quá đà.**
- *Vị trí:* `sec_3:L165` ("điều kiện **cần và đủ**"), `sec_2:L170` ("bảo toàn **tuyệt đối** cân bằng năng lượng"), `sec_1:L136`, `sec_3:L152`/`sec_2:L170` (`77×`), `sec_3:L165` ("an toàn hơn 5.8×").
- *Lỗi:*
  - "Cần và đủ" cần thí nghiệm loại trừ từng yếu tố; ledger chỉ có một ablation (`EPI` `-16.6%`).
  - `W/T/L` không chứng minh "bảo toàn tuyệt đối".
  - `77×` là tỷ số của hai số rất nhỏ (`+0.0001 → +0.0077`) trong một pilot (`-4.9018` so với `-4.9062`, chưa có seed/CI).
  - "An toàn hơn 5.8×": thước đo "an toàn" chưa được định nghĩa.
  - Wave 7b (`-4.8778`) **chưa nộp**, và các wave dùng thang sớm (`-5.12`), chưa kiểm trên simulator đã vá/OOD/`ASHP`.
  - Lợi ích LB của RL chỉ `-3` đơn vị (`0.00997`).
- *Hướng sửa:* Bỏ "cần và đủ", "tuyệt đối"; thay `77×` bằng giá trị tuyệt đối và ghi pilot/1 seed; định nghĩa "an toàn 5.8×" (metric nào, trên tập nào); ghi rõ phạm vi chưa kiểm.

**MA8. "Quá khớp chân trời" suy từ chênh lệch LB `2e-5` của một lần nộp.**
- *Vị trí:* `sec_1:L28`, `sec_3:L66`, `sec_3:L166`, `sec_3:L225` (N5), `sec_4:L123` (M17).
- *Lỗi:*
  - `0.00958 → 0.00960` là `+2e-5` (≈ 0.2%), một lần nộp, chưa biết nhiễu.
  - M18 (`Mode 1 30d = +0.00359`, tức thắng trên 30d) lại có LB tệ hơn Crown v6 — không khớp với kể chuyện "30d CRN bảo vệ khỏi quá khớp".
  - `+0.0025 (8W/2L)` trên Fold-1 `10` kịch bản cũng nhỏ (worst `-0.00083`).
  - Không có CRN `30×30d` của đúng bản `1774495` vs Crown v6.
- *Hướng sửa:* Chạy (hoặc trích) CRN `30×30d` cho `1774495`/`efb3d53` vs Crown v6; nếu chưa có, đổi "chứng minh quá khớp" thành "phù hợp với giả thuyết quá khớp chân trời, chưa kiểm định". Ghi đơn vị/mốc cho `+0.00359`, `+0.0086`.

**MA9. Thiếu nhất quán và cô lập giữa các sai số mạng nơ-ron.**
- *Vị trí:* `sec_2:L162` (`0.0445 °C`), `sec_3:L40`, `sec_3:L167` (`0.114 °C`, `0.1958 °C`).
- *Lỗi:* Ba con số (`0.0445` 1 bước Pure-OOD của kiểm định dữ liệu; `0.114` 1 bước của `ZoneWorldModel`; `0.1958` 12 bước mở vòng) thuộc mô hình/tập khác nhau nhưng được đặt cạnh nhau, dễ gây hiểu rằng "Stage 1 đạt 0.0445" trong khi "NN 1 bước 0.114". Mô hình dùng để đo G4 không được nêu.
- *Hướng sửa:* Gắn mỗi số với mô hình, tập dữ liệu và chân trời; sửa `10x–25x` thành `≈10×–29×` (hoặc ghi đúng `0.114/0.011` và `0.114/0.004`).

**MA10. Đơn vị `bps` và ký hiệu phần trăm lệch.**
- *Vị trí:* `sec_3:L55-62` (Table 4), `sec_3:L65`, `sec_3:L166` ("`2 bps`"), `sec_4:L116`, `L122`, `L135`; `submissions.csv`.
- *Lỗi:* `0.00026` điểm LB không phải `26 bps`; `-6.90% (-69 bps)` tự mâu thuẫn (6.9% = 690 bps). "Lệch pha `2 bps`" thực ra `+2e-5 ≈ 21 bps` tương đối.
- *Hướng sửa:* Dùng "điểm LB (×10⁻⁵)" hoặc "%" nhất quán; sửa toàn bộ.

**MA11. Trích dẫn sai/thiếu.**
- *Vị trí:*
  - `sec_1:L35`, `sec_1:L147`, `sec_1:L153-159`, `sec_1:L164`, `sec_4:L84`: `[12]` được dùng cho `Daniel Wu`/`nmindui`/`penguin069` (các notebook Kaggle), không phải bài báo Goldfeder et al. Ledger gộp cả hai vào [12].
  - `sec_1:L28` ("DPC [10]") và `sec_2:L183` ("`[9, 10]`"): [10] là Gnu-RL, [9] là tổng quan MPC; DPC (Drgoňa et al.) không có trong danh mục.
  - `sec_2:L183`: `GePPO` gắn `[7]` (PPO gốc); GePPO là bài khác.
  - Không có trích dẫn cho: TD3+BC, Common Random Numbers, UED, Ornstein–Uhlenbeck, NLMS, cầu phương Gauss–Hermite.
  - `[11]` gộp hai tài liệu (Standard 55 và Guideline 36).
  - `[13]`, `[14]` (arXiv 2026): đánh dấu cần xác minh trước khi nộp.
  - `sec_3:L58` (Table 4, Crown v6): "`Eq. (5)`" cho OccSense; Eq. (5) là `C_tot`. OccSense không có phương trình đánh số.
- *Hướng sửa:* Tách [12] thành [12a] Goldfeder, [12b] repo/vá, [12c] notebook Kaggle (nêu URL, tác giả, ngày truy cập, licence). Thêm các tài liệu thiếu hoặc bỏ tên kỹ thuật. Sửa tham chiếu Eq. Nếu chưa xác minh được [13]/[14], gắn `[TODO: MISSING_DATA: verify]`.

**MA12. Thiếu minh bạch nguồn `nmindui`.**
- *Vị trí:* `sec_1:L155`, `sec_3:L113`, `sec_4:L185`, `contributions.md` §3.
- *Lỗi:* Không có URL/ID Kaggle, ngày, giấy phép, phiên bản (commit) của notebook `HeatBalanceDispatchPolicy` mà nhóm kế thừa; không nêu bao nhiêu mã (theo dòng/hàm) giữ nguyên.
- *Hướng sửa:* Thêm `[TODO: MISSING_DATA: URL/license/phiên bản nmindui]` hoặc điền; thêm bảng "kế thừa vs viết mới" theo hàm/lớp trong `two_node_dispatch.py`.

**MA13. Bảng 6b: định nghĩa đơn vị và quy mô thí nghiệm không rõ; con số `370` gộp loại khác nhau.**
- *Vị trí:* `sec_3:L126-134`, `sec_3:L230-233`, Abstract (`sec_1:L14`), `sec_1:L37`, `sec_1:L95`.
- *Lỗi:*
  - "`+54.48 tổng điểm thưởng`" không nói tổng qua bao nhiêu kịch bản/dev+OOD (30?), trung bình hay tổng; `144` container phân bổ thế nào (số biến thể × kịch bản).
  - `370 = 226 + 144` cộng các container khác chân trời (`7d` và `30d`) và khác mục đích (quét tham số vs leave-one-out thành phần). "Kiểm toán siêu tham số bằng 370 container" không đúng với 144 container LOO.
  - Không rõ `cliff_tail` (90) có nằm trong 144.
- *Hướng sửa:* Bảng nêu "kịch bản × biến thể = container" cho từng chiến dịch; viết `370` thành "226 (quét tham số Crown) + 144 (LOO TwoNode)"; không cộng thành "bằng chứng hợp nhất".

**MA14. Mục Limitations thiếu và có chỗ không có bằng chứng.**
- *Vị trí:* `sec_4:L20-31`.
- *Lỗi:*
  - Giới hạn 2 (tuyến tính hóa từng bước; ">100 van VAV"; "trễ 1–2 bước") và giới hạn 3 (`occ_min_samples = 8` áp dụng cho `TwoNodeDispatchPolicy`) không có bằng chứng; ledger chỉ gắn `occ_min_samples = 8` với `Crown v6` (Bảng 5.1), còn `TwoNode` dùng "calibration đa người 1..6".
  - Thiếu: không có CI/độ lệch chuẩn theo hạt giống cho các ΔJ ~1e-6; LB một lần/nhánh; mô phỏng thuần túy (không triển khai thực); phụ thuộc hằng số simulator (`70 W`, `1/36`); không có CRN trực tiếp với `nmindui`; quét tham số `7d-canary8` (MA3); RL không cải thiện LB; "ASHP có trong tập ẩn LB" (`sec_2:L44`) không rõ nguồn.
- *Hướng sửa:* Thêm các giới hạn trên; gắn "chưa định lượng" cho mục 2–3 hoặc có số đo.

**MA15. Cân bằng ghi công trong B.1 và thân bài.**
- *Vị trí:* `sec_4:L149`, `sec_4:L145-147`, `sec_3:L226-228`.
- *Lỗi:*
  - Đoạn kể ghi `0.00997 → 0.00957` cho Phong, `0.00957 → 0.00931` cho Nhuận, bỏ qua bước `0.00971` (hợp nhất `Crown v4` bởi Nhuận, kèm `5-Step MPC` của Tuân) và việc `H1/H3/H4` trong mốc `0.00957` đến từ `CleanV3` của Nhuận (`contributions.md` §2.2 hàng Clean-Room).
  - Công việc của Tuân (`SOTA Proc 7d`, `wm_lab`, `SMDP`) không đóng góp vào chính sách tốt nhất và nằm ở RQ3 (kết quả âm). Điều này cần được trình bày công bằng là *công trình hạ tầng/kết quả âm có giá trị*, không phải thổi phồng (xem C6).
  - Thân bài (Sections 1–6) hầu như không gắn thành viên với kết quả; ghi công chỉ ở Appendix B.
- *Hướng sửa:* Viết lại đoạn kể theo các bước LB, ghi tất cả người tham gia mỗi bước; trong thân bài, thêm một câu gắn mỗi RQ với các thành viên phụ trách.

**MA16. Mệnh đề "Tự thiết kế gốc 100%" trong Table B.2.**
- *Vị trí:* `sec_4:L183-184`; `contributions.md` §3.
- *Lỗi:* `Warp-IQL` dựng trên IQL/AWR/DeepSets/NSF/CAPS/DAWN; `Gnu-RL imitation + DPC` theo [10]; `Crown` chịu ảnh hưởng từ các baseline đã nêu. "100% bởi Nhóm 16" quá mạnh.
- *Hướng sửa:* "Cài đặt và thiết kế của nhóm, dựa trên [1–7, 10, 13, 14]"; tránh "100%".

**MA17. Cơ chế ASHP/Boiler và độ phủ OOD chỉ kiểm bằng hai tòa `ASHP` tổng hợp.**
- *Vị trí:* `sec_2:L44-46`, `sec_3:L9`, `sec_1:L27`.
- *Lỗi:*
  - Bộ phân loại ASHP dùng ngưỡng `-0.55 K/bước` bằng đúng giá trị quan sát được; không có phân tích nhầm lẫn (false positive/negative) trên 6 tòa Boiler dev và 2 tòa ASHP (độ chính xác phân loại, thời gian phát hiện).
  - Kết luận "chống sụp đổ OOD khi gặp ASHP" chỉ dựa trên hai tòa tổng hợp.
- *Hướng sửa:* Nêu độ chính xác phân loại và số ngày phát hiện; thêm vào Limitations.

### [MINOR]

- **MI1.** `sec_3:L52-62` (Table 4) trùng nội dung với Appendix A; tiêu đề nên là "thang LB theo họ phương pháp". Bỏ cột ms/step không có dữ liệu (C4). Bỏ cột "-x%" hoặc chuyển sang điểm LB.
- **MI2.** Thứ tự phương trình: `sec_2` đặt Eq. (4) (`L51`) trước Eq. (3) (`L78`), và Eq. (5) ở giữa. Sắp xếp lại hoặc đánh số theo thứ tự xuất hiện; hoặc chuyển Hermite lên trước.
- **MI3.** Xung đột ký hiệu: $e_{z,t}$ (độ lệch tiện nghi, `sec_1:L122`) và $e_{z,t}$ (sai số dự báo 1 bước, `sec_2:L117`); $\kappa$ và $\kappa_c$ (`sec_2:L124`, `L129`); $\mathcal{L}_{\text{cmf}}$ (Eq. 2) vs $\mathcal{L}_{\text{comf}}$ (Eq. 8); `α_res` chưa nằm trong bảng ký hiệu khóa (`sec_2:L165`); `SNR` dùng cho hai đại lượng (`-0.42 → +30.01` và `SNR > 8·MAD`).
- **MI4.** `sec_2:L58-59`: "`SNR > 8·MAD`" thực chất là $|\delta Q| / \text{MAD} > 8$; viết lại để tránh nhầm với SNR đo ở `+30.01`.
- **MI5.** "sụt công suất nhiệt `+70 W`" (`sec_2:L37`): dấu mơ hồ; viết "xung giảm tải nhiệt 70 W khi một người rời phòng".
- **MI6.** `sec_3:L66`: "mọi cải tiến… bảo toàn biên độ" — xem C1; thêm một câu về LB một lần chạy.
- **MI7.** `sec_3:L243`/`L262`: "chữ V ngược" (cho điểm thưởng) vs "đáy chữ V" (cho chi phí) — thống nhất theo `J`.
- **MI8.** `sec_2:L71`/`outline`: "7 tầng" nhưng các tầng nằm ở cả Mục 3.1 và 3.2; thêm một sơ đồ/danh sách đánh số 1–7 để người đọc đếm được.
- **MI9.** `sec_3:L40`: "không vi phạm biên cứng" (G3) thêm so với ledger (chỉ "100% quỹ đạo near-optimal"); `sec_3:L24` "chứ không phải bởi dung lượng mạng" chưa có ablation dung lượng.
- **MI10.** `sec_3:L138`/`sec_3:L223`: "Per-Zone Closed-Form Dispatch" trong khi lưới 504 điểm chọn **theo AHU**, không theo phòng. Sửa lại cho chính xác.
- **MI11.** "OOD ẩn" (Abstract, `sec_1:L14`) dễ bị hiểu là tập ẩn của Kaggle; thực chất là `ood_v4` tổng hợp của nhóm. Viết "OOD nội bộ chưa thấy".
- **MI12.** Table 1 hàng Wave (`sec_1:L156`): LB `0.00997` thuộc Wave 1/3; Wave 7b chưa nộp. Thêm chú thích; hàng Starter (`L153`) trộn `-5.12` (thang cũ) và `-12.74/-74.59` (đã vá): ghi rõ "Starter đã vá" cho hai số sau.
- **MI13.** `sec_4:L149`: câu "ba trụ cột liên kết" dùng "tương đương nhau" cùng đoạn với số commit chênh lệch (C9) — xem sửa ở C9.
- **MI14.** Mermaid Figure 1–3: nhãn dài, chứa ký tự đặc biệt/mũi tên; kiểm tra render. Tên "Hình 3" vs "Figure 3" và "Bảng/Table" dùng song song (Table 3–9); chọn một cách gọi cho toàn bài (ví dụ "Table 3"). Không có trùng/thiếu số Eq./Table/Figure (Eq. 1–10, Table 1–9, A.1, B.1, B.2, Figure 1–3).

---

## PHẦN D — 15 câu hỏi vấn đáp khó nhất (ngày 17/12)

### Đinh Quang Tuân (`24021654`)

**T1. `SOTA Proc 7d` (10.13M mẫu) đã được dùng để huấn luyện chính sách nào, và nó cải thiện LB bao nhiêu?**
*Gợi ý:* Chưa có chính sách nào trong bài được huấn luyện trên tập này. Nó hoàn thành `12-12` (M28), sau Wave 1–7b và SMDP v5. Giá trị hiện tại là chuẩn dữ liệu: `10,128,384` mẫu, `0%` trùng tòa dev, `max VIF = 1.585 < 2`, Pure-OOD `ΔT MAE = 0.0445 °C`, Spearman `Q-rank = 1.000` (4/4 cổng). Hướng sử dụng: Critic làm chi phí biên cuối chân trời cho bộ giải 504 điểm (Future Work). Không nhận kết quả LB nào cho tập này.

**T2. Tại sao chia fold "cân bằng vật liệu" và `1.175 → 0.283` có nghĩa gì? Chỉ có 3 fold thì kết luận đáng tin tới đâu?**
*Gợi ý:* Fold `[1,7] | [2,5] | [4,8]` cân bằng quán tính nhiệt (gỗ/kính nhẹ, trung bình, bê tông nặng) nên độ lệch chuẩn điểm giữa các fold giảm `-75.9%` (`1.175 → 0.283`). Với 3 fold × 10 kịch bản, ước lượng vẫn thô; vì vậy chúng tôi bổ sung LOOCV-6 × 3 seed (`-4.8834 ± 0.0005`) và CRN 30d/OOD. Thừa nhận: `±0.0005` chỉ là biến thiên theo seed, chưa phải khoảng tin cậy theo kịch bản.

**T3. DPC sụp đổ `-399.641` vs `-12.204`: làm sao biết nguyên nhân là `0.114 °C` và `mean-pool`?**
*Gợi ý:* Dữ kiện: sai số 1 bước NN `0.114 °C` lớn hơn bộ lọc `2R2C/NLMS` `0.004–0.011 °C` khoảng `10×–29×`; mở vòng `12-step MAE = 0.1958 °C`, `Energy R² = 0.960`. Thành thật: hai nguyên nhân là chẩn đoán từ phân tích sai số và gradient, chưa có thí nghiệm cô lập (DPC với model vật lý; loss theo phòng góc). Đề xuất ablation đó là bước tiếp theo.

**T4. Vì sao loại đặc trưng tĩnh `zone_ua_norm`, và `VIF ≈ 1.002` ở Data V2 đạt được bằng cách nào?**
*Gợi ý:* Với 6 tòa, đặc trưng hình học tĩnh trở thành định danh tòa nhà → sụp đổ OOD trên `minneapolis` (N2, `4e922d6`). Data V1 có `VIF >> 5`; Data V2 kích thích đơn trục trực giao + nhánh đối chứng `Δr`, đạt `VIF ≈ 1.002` và `SNR` phần thưởng `12.1×–16.9×`; `Data V3` (18 tòa, 18f) giảm `-32.22%` validation MAE.

**T5. `SMDP v4` có `γ_opt = 0.20`: giải thích "nợ nhiệt liên-option" và vì sao `γ_opt = 1.0` đúng; tại sao `SMDP v5` vẫn không cải thiện LB?**
*Gợi ý:* Với `γ_opt = 0.20` và neo `sigmoid(-3) = 0.04743`, `O2` hưởng thưởng tiết kiệm tức thời còn phạt ở option sau bị chiết khấu `80%`; `96.8%–99.8%` tổn thất của `O2` đến từ đó. `γ_opt = 1.0` làm tổng lồng thành tổng `Δr` cả ngày. Nhưng OOF 7d chỉ `+0.0025` (8W/2L, worst `-0.00083`) và LB `0.00960` vs `0.00958` (bản `efb3d53`: `0.00959`). Thừa nhận: chênh LB `2e-5` một lần nộp; giả thuyết quá khớp chân trời chưa được kiểm định 30d trực tiếp.

### Hoàng Đức Nhuận (`24021590`)

**N1. Phần nào của `TwoNodeDispatchPolicy` là của nhóm, phần nào là của `nmindui`? Bằng chứng định lượng?**
*Gợi ý:* Kế thừa: khung quan sát 2 nút (`NLMS`) và lưới `Pressure×SAT×Recirc` (nền `0.00953`). Nhóm thêm 6 nâng cấp: tỷ số TOU/Carbon/Bơm, nhận diện `Boiler/ASHP` + `COP(OAT)`, hủy ngày nghỉ, tiền nạp lạnh `< -5 °C` + phạt cong `5 K`, lưới `14` mức SAT, đa người `1..6` (`-7/+10.5 K`) + `q90`. Bằng chứng trực tiếp duy nhất: LB `0.00953 → 0.00931` (`-2.31%`). Thừa nhận: chưa có CRN đối chứng với `nmindui` trên dev/OOD và chưa ablate riêng từng nâng cấp.

**N2. Leave-one-out cho `+54.48` (áp suất 3D) và `+9.65` (nút thứ 2). Ý nghĩa đơn vị, và có phải đóng góp của nhóm không?**
*Gợi ý:* Đó là tổng điểm thưởng mất đi khi tắt từng thành phần (cộng gộp trên `18×30d Dev + 12×30d OOD`, cần nêu số kịch bản). Cả hai thành phần là cấu trúc kế thừa; chúng cho biết thành phần nào quan trọng trong hệ cuối, không đo mức tăng thêm so với `nmindui`. Nút thứ 2 (`+9.65`) nhỏ hơn lưới áp suất (`+54.48`) khoảng `5.6×`, nên "Two-Node" không phải nguồn chính; áp suất 3D cùng quản lý quạt bậc ba và lưu lượng VAV.

**N3. Tại sao `CleanV3_Comp2` thắng Crown v6 trên CRN (`+0.20419`, 15/18; `+0.32619`, 10/12) mà LB lại `0.00959 > 0.00958`?**
*Gợi ý:* Thừa nhận đây là trường hợp không nhất quán giữa CRN nội bộ và LB. Có thể do khác biệt tập ẩn (kể cả cấu hình `ASHP`), nhiễu LB 1e-5, hoặc `ood_v4` không đại diện LB. Bằng chứng ủng hộ giao thức: bảng giai thừa không mâu thuẫn thứ tự (4 điểm, 2 cặp hòa). Không tuyên bố "khớp 100%".

**N4. Kịch bản thua duy nhất `oodv4_df_s950/denver_1` (`-4.158`) và nhánh `cliff_tail`. Đảm bảo gì cho tòa nhà thật nhiều phòng góc?**
*Gợi ý:* `q90` (`lead_quantile = 0.90`) bỏ sót `10%` phòng góc mất nhiệt trong đêm băng giá `Denver`; `cliff_tail` (90 container) vá được ca này nhưng gây tốn ròng trên `29/30` kịch bản còn lại nên bị loại (N8). Không đảm bảo trên tòa có `>10%` phòng góc; đề xuất `q` thích nghi theo tô-pô là Future Work (chưa thử).

**N5. `Wave 2b–7b` (DAWN `+0.0001 → +0.0077`, `Counterfactual Δr` `99.58%`, `wateronly_tau60 = -4.8778`): vì sao LB chỉ `0.00997–0.00998` và Wave 7b không nộp?**
*Gợi ý:* Các số này trên thang sớm (`-5.12 → -4.8778`, `~4.7%`), chưa chuyển sang simulator đã vá. `77×` là tỷ số của hai số nhỏ trong pilot; `99.58%` là phương sai nhiễu thời tiết bị khử, `5.8×` an toàn hơn BC. LB của Wave 1/3 chỉ cải thiện `0.30%` so với baseline. Wave 7b (`17W/13T/0L`, `6/6` thắng `30d`) bị giữ ở Gate vì không có kiểm định OOD/ASHP; đây là hạn chế của nhánh RL.

### Nguyễn Duy Phong (`24020269`)

**P1. Vì sao `310 K` là "sàn phần cứng" khi action spec có dải `[303, 350] K`? Hermite đóng góp bao nhiêu trong `+0.4593`?**
*Gợi ý:* Đối với nồi hơi trong tập dev, `310 K` là cận dưới của `action_spec` của nồi hơi; với thiết bị có spec `[303, 350] K` thì `310 K` là lựa chọn, không phải sàn — cần diễn đạt đúng. Từ `315 K` xuống `310 K` loại đốt bù thất thoát vỏ bồn. `+0.4593` (`-12.2830` so với `-12.7423`; `6/6` thắng 30d: `-72.0519` vs `-74.5880`) là gói 4 thay đổi (91-pt, `atan2`, `310 K`, Hermite); chưa ablate riêng Hermite.

**P2. `P_false_vac = (35/36)^{m·k}` cho `36.3%` mỗi cửa sổ; làm sao ra `0.24%/ngày`?**
*Gợi ý:* `(35/36)^{18} = 60.2%` (m=1, 1.5 h) và `(35/36)^{36} = 36.3%` (m≥6, 0.5 h). Con số `5.0% → 0.24%/ngày` đến từ chuỗi xác nhận nhiều cửa sổ và tầng ngưỡng theo $\hat m$; cần trình bày công thức tích lũy hoặc ghi rõ là đo trên mô phỏng. Kết quả: `building_7/phoenix_3` `+0.4565`, dương trên `5/5` khí hậu (`-12.2322`).

**P3. `Causal OccSense`: `corr = 1.000`, `SNR -0.42 → +30.01`; nếu hằng số `70 W` hoặc xác suất `1/36` khác thì sao? `occ_min_samples = 8` được chọn thế nào?**
*Gợi ý:* Căn chỉnh lùi 1 bước (do `observation_delay = 1`) đưa `corr` lên `1.000` và `SNR` từ `-0.42` lên `+30.01`; `70 W` và `1/36` là hằng số của simulator (`[Physics/Simulator]`), không chắc đúng ngoài đời thực (hạn chế). Chặn an toàn: `8·MAD`, `best > 3×second`, `sum(credit) = moved`, `_occ_sense_dead`. Quét `{4, 8, 12}`: mức `4` thắng ở `7d` nhưng co `25×` và `7` kịch bản thua ở `30×30d`; mức `8` chọn vì không có thua.

**P4. Bảng giai thừa `2³`: `H3` đơn lẻ `-0.916e-6`, `H4` `+12.465e-6`, `H3+H4` `+13.056e-6`. Có "phi cộng tính" thật không?**
*Gợi ý:* So với `00_base6`: dự đoán cộng tính `+11.549e-6`, thực tế `+13.056e-6`, tương tác `+1.507e-6` (≈ 0.023% của `J`). `H4` đã chiếm `95.5%`, và cả hai có `5W/25T/0L`. Chưa có CI; do đó nên gọi là "tương tác dương nhỏ, cần kiểm định". Con số `+13.972e-6` là so với `05_h3`, không phải so với base.

**P5. `Exact Air` và `BranchA tau_rev = 0.45` thắng 7d nhưng thua 30d; còn các tham số `preheat_lead_cap_h`, `γ = 0.92`… quét ở chân trời nào? Có tự mâu thuẫn không?**
*Gợi ý:* `occ_release_cold_k` quét `{3.0, 6.0, 8.0}` trên `90` container `30×30d` (`3.0 K` thua `-1.882e-6`, `0W/23T/7L`, `+124.14 kWh` gas; LB `01_full6 = 0.00957` vs `08_full3 = 0.00959`). Các tham số còn lại quét bằng `136` container `7d` (`crown_v6_group_a_all_canary8.csv`); phải thừa nhận nếu đó là 8 kịch bản `7d`, thì đây là hạn chế đúng loại đã bị N5/N6 chỉ ra, và đề xuất kiểm lại trên `30×30d`.

---
*Hết review R1. Chỉ file này được tạo/ghi; không sửa file khác, không chạy git.*
