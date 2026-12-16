# Tóm Tắt Tiến Hóa 5 Thế Hệ Dữ Liệu (Dễ Nhớ Khi Bảo Vệ)

## 1. Bảng Tiến Hóa 5 Thế Hệ Dữ Liệu (Từ Log Thô $\to$ Benchmark Sạch 4 Cổng)

| Phiên bản & File | Cách làm chính | Giải quyết được gì (Điểm tốt) | Còn vướng gì (Lý do đẻ ra đời sau) |
| :--- | :--- | :--- | :--- |
| **1. Data V1**<br/>*(45,000 bước)* | Chạy trên **30 kịch bản cũ**, vặn **nhiều nút cùng lúc**, giữ biến cách nhiệt cố định của từng phòng. | Thử nghiệm bước đầu việc tạo thêm log đa dạng quanh bộ gốc. | • Vặn nhiều nút cùng lúc $\to$ dính chùm (`VIF >> 5`), không biết nút nào gây tác dụng.<br/>• Học vẹt 6 tòa nhà cũ qua biến tĩnh $\to$ gặp tòa lạ là sập điểm. |
| **2. Data V2**<br/>(`collect_data_v2.py`)<br/>*(180.9k / 6.5M mẫu)* | **Mỗi lần chỉ vặn 1 nút** (`VIF ≈ 1.002`); chạy cặp **gốc vs thử** trên cùng thời tiết lấy chênh lệch điểm; chạy đủ **7 ngày**; tách 3 chỉ số (thoải mái, điện, khí thải); trộn thêm bộ nước `PID`. | • Tách bạch tác dụng từng nút, tín hiệu rõ gấp `12–17×` nhiễu.<br/>• Đủ sạch để train chuỗi RL `Wave 2b–7b` vượt mốc gốc (`0.00997`). | • Vẫn chỉ 30 kịch bản cũ $\to$ tụt **58%** khi test mù trên `minneapolis`.<br/>• Bộ nước `PID` chạy lệch hẳn bộ gốc.<br/>• Dự báo nhiệt & RL chỉ thu chung file chứ chưa nối thành một hệ thống. |
| **3. Data V3**<br/>(`collect_data_v3.py`)<br/>*(42 kịch bản)* | **Tự đẻ thêm 12 tòa nhà mới** + 12 thời tiết dự phòng; thêm biến đổi nhiệt `15 phút` & chênh nhiệt với **phòng chung tường**; bỏ bộ nước `PID`; thêm nút chỉnh giờ mở/đóng & biên nhiệt; mở khóa nước 1 giờ. | • Mô hình dự báo nhiệt bỏ biến tĩnh, dùng 18 biến động $\to$ **giảm `32.22%` sai số trên tòa nhà lạ**. | • Vẫn bám bộ gốc cũ yếu (`arm0`), `90.5%` dính sát gốc, chỉ `4.8%` vào vùng tốt.<br/>• Quên khóa ban đêm khi rung nước nóng $\to$ **nổ điểm ban đêm (`+127,926`)**.<br/>• Nhìn trước `30 phút` quá ngắn. |
| **4. Near-Optimal V3**<br/>(`wm_lab/collect_near_optimal.py`)<br/>*(1.40M mẫu · Pilot-6)* | Đổi bộ gốc lên **`Crown v6` (`0.00958`)**; khóa thời tiết giống hệt từng bước; **rung tay lái êm** (nhớ 80% bước trước, trôi `~25 phút`); đóng gói lại theo từng phòng (nhìn `2 giờ`); **sửa 3 lỗi ghi sổ** (tên phòng `room_*`, ảnh bước cuối, nút áp suất bơm). | • **100%** lượt chạy nằm trong vùng giỏi, **0%** sụp đổ.<br/>• Sổ sách chuẩn xác tuyệt đối (sai số tính phạt `1.19e-7`, bước cuối `0.0°C`). | • Vẫn chạy trên **6 tòa dev** (lộ đề) và dùng nhánh `relax` đã chỉnh theo dev.<br/>• Chỉ bám quanh 1 họ `Crown v6` & rung đồng loạt nhiều máy lạnh cùng lúc. |
| **5. Proc 7d**<br/>(`wm_lab/collect_sota_data.py`)<br/>*(10.13M mẫu · 80 lượt)* | Tự đẻ **10 tòa mới hoàn toàn** + **18 thời tiết ngoài tập đề** (`0%` lộ đề); trộn **2 bộ điều khiển nguyên bản** (`Crown v6` + `PIDWaterReset`); **tắt rung ban đêm**; mỗi 30p chỉ rung **đúng 1 máy `AHU`**; kiểm tra qua **4 cửa tự động**. | • **4/4 cửa PASS**: không dính chùm (`VIF_max = 1.585`), `0%` lộ đề, `0%` sụp đổ, đoán nhiệt tòa lạ lệch chỉ **`0.0445°C`**. | • Làm xong sau các đợt RL cũ nên đóng vai **bộ benchmark chuẩn sạch** cho World Model / học dài hạn tương lai.<br/>• *Câu hỏi mở trung thực:* Chưa chạy test xem nếu đổi sang `base` mới (`0.00931`) thì mô hình RL học từ đây có bị lệch pha nữa không. |

---

## 2. Sơ đồ tư duy 4 câu hỏi cốt lõi (Giải quyết gì · Dựa vào đâu · Còn vướng gì · Đời sau sửa gì)

```mermaid
flowchart TD
    W0["NỀN BAN ĐẦU (DỮ LIỆU CŨ)\n• Cách làm: Chạy có 3 ngày (từ Chủ nhật 6h sáng), chỉ dùng 1 cách điều khiển\n• Vấn đề: Thiếu ngày làm việc bình thường & không có tình huống thử nghiệm khác"]
    -->|"Đời sau sửa: Thử vặn thêm các nút điều khiển để lấy thêm tình huống mới"| V1

    V1["DATA V1 (45,000 bước)\n• Giải quyết: Lần đầu thử gây nhiễu các nút vặn để tạo dữ liệu đa dạng hơn\n• Dựa vào: Ý tưởng nhân bản dữ liệu bằng cách thử sai trên 30 kịch bản có sẵn\n• Vẫn gặp vấn đề:\n  1. Vặn nhiều nút cùng lúc -> các nút dính chùm, không biết nút nào gây ra thay đổi\n  2. Đưa chỉ số cách nhiệt cố định của từng phòng vào -> AI học vẹt 6 tòa nhà cũ,\n     gặp tòa nhà lạ là sập điểm hoàn toàn\n  3. Bị nhiễu thời tiết che mất tác dụng thật của nút vặn"]
    -->|"Đời sau sửa: Mỗi lần chỉ vặn 1 nút + Chạy cặp đối chứng + Kéo dài đủ 7 ngày"| V2

    V2["DATA V2 (180.9k / 6.5 triệu mẫu · Đủ 7 ngày)\n• Giải quyết:\n  1. Mỗi lần chỉ vặn 1 nút -> tách bạch được tác dụng riêng từng nút\n  2. Chạy song song bản gốc & bản thử trên cùng thời tiết -> lấy chênh lệch điểm\n     (tín hiệu rõ gấp 12-17 lần nhiễu), train được các bản RL đầu vượt mốc gốc (0.00997)\n  3. Đủ 7 ngày, tách riêng 3 loại điểm: độ thoải mái, tiền điện, khí thải\n• Dựa vào: Nghiên cứu về học từ dữ liệu có sẵn trong tòa nhà (Wang 2024),\n  chuẩn tách 3 chỉ số năng lượng tòa nhà, và nguyên lý tách biến điều khiển\n• Vẫn gặp vấn đề:\n  1. Vẫn chỉ quanh quẩn 6 tòa nhà cũ -> gặp tòa nhà lạ ở Minneapolis bị tụt 58% điểm\n  2. Trộn thêm bộ điều khiển nước khác nhưng cách chạy lệch hẳn bản gốc -> khó học\n  3. Dự báo nhiệt và học điều khiển thu chung 1 file nhưng chưa nối thành một hệ thống"]
    -->|"Đời sau sửa: Đẻ thêm 12 tòa mới + Dùng biến thay đổi theo giờ + Bỏ bộ nước lệch pha"| V3

    V3["DATA V3 (42 kịch bản = 30 cũ + 12 tòa nhà mới tự sinh)\n• Giải quyết:\n  1. Tự đẻ thêm 12 tòa nhà mới & 12 thời tiết dự phòng (né tập đề thi)\n  2. Thay chỉ số cố định bằng độ thay đổi nhiệt độ 15 phút & chênh lệch với phòng chung tường\n     -> mô hình dự báo nhiệt giảm 32.22% sai số trên tòa nhà lạ\n  3. Mở rộng thêm nút chỉnh giờ bật sớm, giờ tắt phòng trống, biên nhiệt; mở khóa nước 1h\n• Dựa vào: Kết quả kiểm tra từ V2 (thấy tụt 58% trên tòa lạ & mất gần nửa điểm ở pha sáng/phòng trống)\n• Vẫn gặp vấn đề:\n  1. Vẫn bám theo bộ điều khiển gốc đời cũ (yếu), 90.5% dữ liệu dính quá sát bản gốc\n  2. Lỗi quên kiểm tra ban đêm khi chỉnh nước nóng -> làm nổ điểm ban đêm (+127,926)\n  3. Chỉ nhìn trước 30 phút -> quá ngắn so với độ trễ 4-8 giờ của tòa nhà"]
    -->|"Đời sau sửa: Đổi sang bộ gốc giỏi nhất + Rung tay lái êm + Sửa 3 lỗi ghi chép + Nhìn 2 giờ"| NO

    NO["NEAR-OPTIMAL V3 (1.40 triệu mẫu)\n• Giải quyết:\n  1. Đổi sang bộ điều khiển giỏi Crown v6 (0.00958) & khóa thời tiết giống hệt nhau từng bước\n  2. Thay rung giật cục bằng rung êm (nhớ 80% bước trước, trôi ~25 phút) -> 100% đạt chuẩn, 0% sập\n  3. Đóng gói lại toàn bộ dữ liệu theo từng phòng (nhìn trước 2 giờ) & sửa 3 lỗi ghi sổ:\n     nhầm tên phòng khi tính phạt, quên lưu ảnh bước cuối (từ 6.48°C về 0°C), thiếu nút áp suất bơm\n• Dựa vào: Nghiên cứu giữ dữ liệu gần mức tối ưu & nhìn lịch sử 2 giờ (Wang 2024),\n  chia nhỏ theo từng phòng để chạy mọi tòa nhà (Xue 2025)\n• Vẫn gặp vấn đề:\n  1. Vẫn chạy trên 6 tòa nhà dùng để chấm điểm -> bị lộ đề\n  2. Chỉ bám quanh 1 kiểu điều khiển (Crown v6) & rung nhiều máy lạnh cùng lúc"]
    -->|"Đời sau sửa: Xóa sạch lộ đề + Trộn 2 bộ điều khiển + Tắt rung đêm + Rung từng máy lạnh"| P7

    P7["PROC 7d (10.13 triệu mẫu · 80 lượt chạy)\n• Giải quyết:\n  1. Tự sinh 10 tòa nhà mới hoàn toàn + 18 thời tiết chưa từng dùng (0% lộ đề)\n  2. Trộn 2 bộ điều khiển giỏi khác phong cách nhau để tránh bị đóng khung\n  3. Tắt rung hoàn toàn vào ban đêm; mỗi lần chỉ rung đúng 1 máy lạnh -> tách rõ tác dụng từng máy\n  4. Qua đủ 4 bài kiểm tra tự động (đúng sổ sách, không dính chùm, 0% lộ đề, đoán tòa lạ lệch 0.0445°C)\n• Dựa vào: Phương pháp tự sinh môi trường khó (UED), trộn đa chính sách không thiên lệch,\n  và chỉ rung vào khung giờ quyết định trên từng máy riêng lẻ\n• Giới hạn hiện tại:\n  Làm xong sau các đợt train chính nên đóng vai bộ dữ liệu chuẩn sạch để dành cho nghiên cứu sau"]
```

---

## 3. 3 câu chốt hạ để nhớ nhanh khi bảo vệ
1. **V1 $\to$ V2:** Sửa cách gây nhiễu (*mỗi lần 1 nút + chạy cặp gốc/thử lấy chênh lệch*).
2. **V2 $\to$ V3:** Sửa bệnh học vẹt tòa nhà (*đẻ thêm 12 tòa mới + dùng biến động thay biến tĩnh*).
3. **V3 $\to$ Near-Optimal V3 $\to$ Proc 7d:** Đổi sang hướng **World Model theo từng phòng**, thay rung giật cục bằng **rung êm + tắt rung đêm + cô lập từng máy `AHU`**, sửa sạch lỗi sổ sách, và tách **100% không lộ đề** qua 4 cửa kiểm định.

---

## 4. Mã giả (Pseudocode) Cách Sinh Tòa Nhà & Thu Dữ Liệu Thủ Tục `Proc 7d` (`wm_lab/collect_sota_data.py`)

Quy trình sinh `Proc 7d` (`10.13 triệu` mẫu, `80` tập) gồm **2 giai đoạn nối tiếp**: (A) Sinh kịch bản tòa nhà + thời tiết mới hoàn toàn không đụng tập Dev, và (B) Chạy thu thập đa hành vi có kích thích nhân quả từng cụm `AHU`.

### Giai đoạn A: Sinh Tòa Nhà Thủ Tục & Ghép Thời Tiết Khắc Nghiệt (`prepare_procedural_scenarios`)

```text
THUẬT TOÁN 1: SINH KỊCH BẢN THỦ TỤC KHÔNG LỘ ĐỀ (Zero-Leakage Procedural UED)
Đầu vào:
  - n_buildings = 10        (số tòa nhà mới cần giữ lại)
  - weathers_per_bldg = 2   (mỗi tòa ghép 2 dải thời tiết khác nhau -> 20 kịch bản)
  - start_seed = 500        (dải seed tách biệt hoàn toàn khỏi tập Dev)
  - max_zones = 90          (trần số phòng để kiểm soát bộ nhớ & thời gian mô phỏng)

Bước 1 — Tách bể thời tiết chưa từng dùng (Zero Weather Overlap):
  unused_weathers = Tất_cả_thời_tiết (48 file) \ Thời_tiết_đã_dùng_ở_Dev (30 file)  # Còn đúng 18 file
  Xếp hàng ưu tiên (UED Curriculum — cố định, không ngẫu nhiên):
    Đưa nhóm cực đoan (Fairbanks cực lạnh, Phoenix cực nóng, Minneapolis, Singapore) lên đầu danh sách `pool`.

Bước 2 — Sinh dư hạt giống & vật liệu vỏ tòa nhà:
  Tạo danh sách 50 hạt giống ứng viên: seeds = [500, 501, ..., 549]
  Rút thông số vật liệu tường/sàn (độ dẫn nhiệt, mật độ, nhiệt dung) cố định theo mã băm SHA-256 của `seeds`.

Bước 3 — Lọc qua 2 CỬA KIỂM ĐỊNH VẬT LÝ cho tới khi đủ 10 tòa hợp lệ:
  kept_scenarios = []
  Lặp qua từng cặp (seed, material):
    Nếu đã đủ 10 tòa -> Dừng.
    1. Sinh bản vẽ mặt bằng & cấu hình HVAC: cfg = build_config(seed, material)

    2. [CỬA LỌC 1 — Chống nổ nhiệt phòng siêu hẹp]:
       Kiểm tra diện tích sàn mọi phòng trong `cfg`:
       Nếu có BẤT KỲ phòng nào < 20 m² -> LOẠI BỎ seed này, nhảy sang seed kế tiếp!
       (Lý do: phòng hẹp < 20 m² có nhiệt dung quá bé, van sưởi thổi vào sẽ nổ nhiệt lên > 100°C như lỗi tòa 8 cũ).

    3. [CỬA LỌC 2 — Kiểm soát ngân sách số phòng thực tế]:
       Ghép tòa nhà với thời tiết đầu tiên trong `pool` -> biên dịch ra file `config.gin`.
       Đếm số phòng thực tế `n_zones` sinh ra trong `config.gin`:
       Nếu `n_zones > 90` -> XÓA file vừa sinh, LOẠI BỎ seed này!

    4. Nếu vượt qua cả 2 cửa:
       Giữ lại kịch bản thứ nhất, rồi ghép tiếp tòa nhà đó với thời tiết kế tiếp trong `pool`
       cho đủ `weathers_per_bldg = 2` kịch bản / tòa.

Trả về: 20 kịch bản (10 tòa mới x 2 thời tiết ngoài đề) -> Giao cắt với tập Dev = RỖNG (0%).
```

### Giai đoạn B: Thu Thập Đa Hành Vi + Kích Thích Từng Máy Lạnh Ban Ngày (`CoDAVaGraMWrapper`)

```text
THUẬT TOÁN 2: THU DỮ LIỆU ĐA HÀNH VI & KÍCH THÍCH NHÂN QUẢ ĐƠN AHU (Multi-Behavior CoDA)
Với mỗi kịch bản trong 20 kịch bản mới sinh, chạy 4 lượt (tổng 80 episodes x 7 ngày = 2016 bước):
  - 2 họ bộ điều khiển nền khác bản chất: `Crown v6` (vật lý tối ưu lưới) VÀ `PIDWaterReset` (phản hồi PID cổ điển)
  - Mỗi bộ chạy 1 bản Gốc (Anchor, tắt nhiễu) và 1 bản Thăm dò (CoDA Explore) trên CÙNG hạt giống gió CRN từng bước.

Tại mỗi bước 5 phút `st` của bản Thăm dò:
  1. Lấy lệnh chuẩn từ bộ nền: act = base_policy.get_action(obs)
  2. Phân loại khung giờ hiện tại `win_tag`:
     - 0 (Ban đêm / Nghỉ): KHÔNG BƠM NHIỄU -> trả nguyên `act` gốc! (Tránh rác ban đêm & lệch ngày/đêm 90x)
     - 1 (Sáng sớm trước giờ mở cửa) | 2 (Giờ làm ban ngày) | 3 (Buổi chiều sau 6.5 tiếng mở cửa - người về dần)

  3. Cập nhật nhiễu mượt có nhớ Ornstein-Uhlenbeck (chu kỳ nhớ ~25 phút, tránh giật cục hỏng máy):
     ou_noise = 0.80 * ou_noise_trước + sqrt(1 - 0.80²) * 0.06 * Normal(0, 1)

  4. [CÔ LẬP NHÂN QUẢ CoDA — Mỗi 30 phút chỉ rung ĐÚNG 1 cụm máy lạnh AHU]:
     target_ahu = (st // 6) mod Số_lượng_AHU
     Chỉ bật mặt nạ cho phép nhiễu (`act_mask`) trên:
       - 3 nút của riêng `target_ahu` (nhiệt gió cấp, áp suất quạt, tỷ lệ gió hồi)
       - Các van gió & van sưởi của những phòng thuộc `target_ahu`
       - (Thêm nút nhiệt độ nước nóng nếu đang ở khung 1 - khởi động sáng)
     Các cụm AHU khác giữ nguyên 100% lệnh gốc -> Nhiệt phòng nào đổi là biết chắc do AHU đó (VIF_max = 1.585 < 2.0)!

  5. Nếu đang ở khung 3 (Chiều vãn người): cộng thêm xu hướng giảm tải nhẹ (-0.04 van gió/áp suất, -0.05 van sưởi).
  6. Với xác suất 65%, cộng `ou_noise + bias` vào các kênh trong `act_mask` (kẹp an toàn trong [-1, 1]);
     xác suất lật thử công tắc bật/tắt của `target_ahu` cực nhỏ (1.5%, giữ 2 bước), tuyệt đối không tắt bừa bơm tổng.
  7. Khóa hạt giống Numba CRN `1000 + st` rồi bước qua simulator, ghi lại đủ 27 biến trạng thái, 9 biến hành động,
     công suất, phạt comfort đúng khóa `room_*` và ảnh trạng thái bước cuối cùng `ep_last_state`.
```
