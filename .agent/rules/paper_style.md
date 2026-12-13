# NeurIPS Academic Style & Anti-Hallucination Rules (`INT3405E2___ML_TNP` — Group 16)

Tài liệu này là **hiến pháp bắt buộc** cho toàn bộ quy trình viết, biên tập và phản biện báo cáo học thuật chuẩn NeurIPS của **Nhóm 16 (`INT3405E2___ML_TNP`)**:
- **Đinh Quang Tuân** (`24021654` — GitHub: `tuandq2056`)
- **Hoàng Đức Nhuận** (`24021590` — GitHub: `meoluoi`)
- **Nguyễn Duy Phong** (`24020269` — GitHub: `dphongn`)

Mọi phiên Agent (`01_auditor`, `02_architect`, `03_writer`, `04_reviewer`) **bắt buộc** tuân thủ tuyệt đối các quy tắc dưới đây.

---

## 1. Quy tắc Grounding Tuyệt Đối (Zero-Hallucination Policy)

1. **Nguồn sự thật duy nhất (`Single Source of Truth`):**
   - Mọi con số thực nghiệm (`Episodic Reward`, `Normalized Cost`, $\Delta$, tỷ lệ `W/T/L`, `worst_d`, điểm `Public LB`, độ trễ `ms/step`, số lượng mẫu/container, `MAE`, `R²`, `VIF`), tên file/class/method, mã commit và tài liệu tham khảo **bắt buộc** xuất phát từ `paper_harness/artifacts/evidence_ledger.md` và `paper_harness/artifacts/submissions.csv`.
   - **Cấm tuyệt đối** tự ước lượng, nội suy, làm tròn làm sai bản chất hoặc tự bịa số liệu/trích dẫn.
2. **Thẻ đánh dấu dữ liệu khuyết (`[TODO:]`):**
   - Nếu một phiên bản chưa từng nộp lên Kaggle hoặc chưa ghi nhận điểm Public LB trong log: ghi chính xác `[TODO: LB]`.
   - Nếu thiếu thông tin xuất bản đầy đủ (venue/năm/tác giả) hoặc số liệu đối chứng cụ thể: ghi chính xác `[TODO: MISSING_DATA: <mô tả ngắn>]`.
   - Không bao giờ che giấu dữ liệu thiếu bằng câu chữ mơ hồ.

---

## 2. Quy ước Dấu và Thước đo (Metric & Sign Convention Lock)

Trong bài toán Smart Buildings Control (SBC), có **hai hệ quy chiếu điểm số** song hành trong repo. Mọi bảng và nhận định trong báo cáo **phải ghi rõ đơn vị/thước đo** để tránh đảo dấu:

1. **Tổng phần thưởng Episode (`Episodic Cumulative Reward`, $R_{\text{ep}} \le 0$):**
   - Giá trị âm, **càng lớn (càng gần $0$) càng tốt** (ví dụ: `-12.2322` tốt hơn `-12.7423`; `-72.05` trên 30 ngày tốt hơn `-74.59`).
   - Độ cải thiện $\Delta R = R_{\text{cand}} - R_{\text{ref}} > 0$ nghĩa là **thắng (`WIN`)**.
   - Bắt buộc ghi kèm độ dài chân trời đánh giá: `7d (2,016 steps)` hoặc `30d (8,640 steps)`.
2. **Chi phí chuẩn hóa mỗi bước / Điểm Kaggle Leaderboard (`Normalized Step Cost / Public LB`, $J > 0$):**
   - Định nghĩa: $J = |R_{\text{ep}}| / N_{\text{steps}}$ (trên Kaggle LB nhân hệ số chuẩn hóa của ban tổ chức, nằm quanh vùng `0.00931` – `0.01005`; trong log local `30d` như `CleanV3 × Crown` ghi nhận quanh `0.006647` trên tập `30` kịch bản dev).
   - Giá trị dương, **càng nhỏ (càng gần $0$) càng tốt** (`0.00931` tốt hơn `0.00957`, tốt hơn `0.00997`).
   - Khi báo cáo $\Delta J$, phải ghi rõ chiều: ví dụ `giảm chi phí từ 0.00958 xuống 0.00931 (-2.82%)` hoặc $\Delta J_{\text{gain}} = J_{\text{ref}} - J_{\text{cand}} > 0$.
3. **Thống kê ghép cặp CRN (`Common Random Numbers`):**
   - Khi trích dẫn `W/T/L` (Wins / Ties / Losses), phải nêu rõ quy mô tập kiểm thử (ví dụ: `30 kịch bản = 6 buildings × 5 climates`, `18×30d dev`, hoặc `12×30d OOD`) và ngưỡng `tie` nếu có (`|Δ| <= 1e-4` hoặc `1e-7`).

---

## 3. Cấu trúc Học thuật Chuẩn NeurIPS (RQ-Driven Framing)

1. **Cấm viết kiểu nhật ký tuần tự ("Notebook 1 $\rightarrow$ Notebook 2 $\rightarrow$ Notebook 3"):**
   - Phần thân bài chính (Sections 1–6) **bắt buộc** tổ chức xoay quanh **3–4 Câu hỏi Nghiên cứu (Research Questions — RQs)** sắc bén, có cấu trúc: *Giả thuyết khoa học $\rightarrow$ Thiết kế cơ chế/toán học $\rightarrow$ Kiểm chứng thực nghiệm đối chứng (CRN/OOF/OOD) $\rightarrow$ Giải thích cơ chế vật lý*.
   - Toàn bộ bảng tiến hóa lịch sử các phiên bản notebook/submission theo thời gian phải đưa xuống **Appendix A (Chronological Notebook & Submission Evolution)**.
2. **Phủ đều đóng góp của cả 3 thành viên ở tầm hệ thống:**
   - Các RQ trong thân bài phải phản ánh trọn vẹn 3 trụ cột kỹ thuật của nhóm:
     - *(i)* Kỹ thuật dữ liệu chống rò rỉ/đa cộng tuyến (`Data V1 -> V2 -> V3 -> Near-Optimal V3 -> SOTA Proc 7d`), kiểm định OOD 4-Gate, Neural World Model (`ZoneWorldModel`) & Kiến trúc phân tầng `SMDP Options PPO`;
     - *(ii)* Chuỗi điều khiển Grey-Box Vật lý thích nghi 7 tầng (`NextGen Physics -> Apex Poisson-Safe -> Crown v4–v7 -> CleanV3×Crown 2^3 Factorial` & kiểm toán tham số `226` container Modal CRN);
     - *(iii)* Safe Offline RL (`Wave 2b–7b`: Soft-Margin Shield Pareto, DAWN, Counterfactual $\Delta r$), kiểm chứng Clean-Room chống sụp đổ tuần 2–4 (`CleanV3`) & Quy hoạch lưới đóng 3 chiều 2 nút nhiệt (`TwoNodeDispatchPolicy` `9×14×4 = 504-pt`, `0.00931` Public LB, `144` container Leave-One-Out ablation).
3. **Bắt buộc có mục Phân tích Kết quả Âm & Cơ chế Thất bại (Negative Results & Failure Mode Analysis):**
   - Phải phân tích định lượng và giải thích nguyên nhân vật lý/thống kê cho các hướng thất bại hoặc đảo chiều `7d WIN -> 30d LOSS` (ví dụ: `TD3+BC symlog` sụp đổ `-19.8996`; `ZoneWorldModel + DPC` `-399.641` do sai số tích lũy `0.114°C` so với `2R2C` `0.004–0.011°C` và `mean-pool` che khuất phòng góc; `SMDP v4` nợ nhiệt liên-option do $\gamma_{\text{opt}}=0.20$; `SMDP v5` overfit `7d -> 30d` từ `0.00958` lên `0.00960`; `Exact Air` / `BranchA tau_rev=0.45` thắng `7d` nhưng sụp đổ tuần `2–4` trên `30d`; điểm mù `q90` ở tòa nhiều phòng góc `oodv4_df_s950/denver_1`).
4. **Bắt buộc có Bảng Kiểm toán Cơ sở Tham số 4 Nhãn (4-Tag Parameter Rationale & Ablation Audit):**
   - Mọi siêu tham số quan trọng trình bày trong bài phải được gắn đúng 1 trong 4 nhãn chuẩn:
     - `[Physics/Simulator]`: Suy ra trực tiếp từ phương trình nhiệt động lực học, cấu hình phần cứng AHU/Boiler/ASHP, độ trễ cảm biến `corr = 1.0`, hoặc cấu trúc hàm phạt bậc 1–bậc 2 của trình mô phỏng.
     - `[Ablated]`: Đã có thực nghiệm đối chứng từ $\ge 2$ mức giá trị hoặc Leave-One-Out trên CRN (trích dẫn rõ số liệu chênh lệch).
     - `[Inherited]`: Kế thừa giữ nguyên từ bộ điều khiển nền/public baseline, không tinh chỉnh tay.
     - `[Heuristic - Needs Ablation]`: Đặt theo kinh nghiệm kỹ thuật và chưa chạy quét đa mức riêng lẻ (phải công khai minh bạch và giải thích biên an toàn).

---

## 4. Minh bạch Kế thừa Tài nguyên & Đạo đức Học thuật (Provenance & Attribution Hygiene)

1. **Phân định rạch ròi Kế thừa vs. Đóng góp gốc:**
   - Phải ghi công chính xác các nền tảng công khai mà nhóm kế thừa hoặc tham khảo:
     - Trình mô phỏng `smart_buildings` (Google Research) & các bản vá vật lý upstream (`thinhngo-x` VAV occupancy ID, `Elias Shieh` lọc phòng `<20 m²`, `StnCsn` `Boiler(energy_balance=True)` đóng lỗ hổng xung nhiệt và trộn gió hồi theo lưu lượng).
     - Các public baseline ban đầu: `Daniel Wu` (heuristic baseline), `jazivxt` (occupancy detection), `penguin069` (`EmptyDayConsistentPolicy` — phần khung tiền-exploit trước khi có bản vá bảo toàn năng lượng).
     - Nền tảng `HeatBalanceDispatchPolicy` công khai của `nmindui` (`0.00953` Public LB): phải nêu minh bạch rằng `TwoNodeDispatchPolicy` (`0.00931` Public LB) kế thừa cấu trúc khung quan sát 2 nút nhiệt + quy hoạch lưới 3 chiều `(Pressure × SAT × Recirc)` từ `HeatBalanceDispatchPolicy`, sau đó nhóm nâng cấp toàn diện mô hình giá điện TOU/Carbon/Bơm chuẩn, bộ nhận diện trực tuyến `Boiler` vs `ASHP` (`COP`), cơ chế hủy sưởi sớm ngày nghỉ (`comfort_mode_soon`), tiền nạp lạnh sâu `<-5°C`, hàm phạt tiện nghi phi tuyến `5 K`, lưới mịn `14` mức SAT, cảm biến rời phòng đa người `1..6` (`-7.0/+10.5 K`), dẫn dắt thích nghi `q90`, và kiểm chứng độc lập bằng `144` container Leave-One-Out ablation trên `18×30d dev` + `12×30d OOD`.
2. **Minh bạch sử dụng AI (`AI Disclosure`):**
   - Khai báo rõ vai trò của công cụ AI (hỗ trợ refactor mã nguồn, sinh khung script chạy song song Modal/Kaggle, rà soát lỗi cú pháp và biên tập văn phong học thuật) và khẳng định mọi giả thuyết vật lý, thiết kế thực nghiệm CRN/OOD, quyết định giữ/loại mô-đun và kiểm chứng số liệu đều do 3 thành viên trực tiếp thực hiện và chịu trách nhiệm.

---

## 5. Văn phong, Ký hiệu Toán học & Trình bày

1. **Ngôn ngữ:** Tiếng Việt học thuật trang trọng, súc tích, kết hợp thuật ngữ chuyên ngành tiếng Anh chuẩn xác ở lần xuất hiện đầu tiên. Tránh dùng từ ngữ cảm thán hoặc cường điệu (*"siêu việt"*, *"hoàn hảo tuyệt đối"*, *"thần kỳ"*).
2. **Ký hiệu Toán học Thống nhất:**
   - Khi viết ở Pha 3, tất cả các Writer bắt buộc tuân theo bảng ký hiệu chung do `02_architect.md` khóa trong `paper_harness/artifacts/outline_rqs.md` (ví dụ: nhiệt độ không khí phòng $T_{z,t}$, nhiệt độ khối nhiệt ẩn $T_{m,z,t}$, nhiệt độ ngoài trời $T_{\text{out},t}$, dải tiện nghi $[\underline{T}_t, \overline{T}_t]$, nhiệt độ gió cấp $T_{\text{sup},t}$, áp suất tĩnh ống gió $p_{\text{st},t}$, tỷ lệ gió hồi $u_{\text{rec},t}$, nhiệt độ nước nồi hơi $T_{\text{hw},t}$).
3. **Định dạng Bảng & Công thức:**
   - Sử dụng bảng Markdown chuẩn GFM và công thức LaTeX (`$...$` cho inline, `$$...$$` trên dòng riêng cho display math). In đậm số tốt nhất trong bảng đối chứng và ghi chú rõ chiều tối ưu ($\uparrow$ hoặc $\downarrow$).
