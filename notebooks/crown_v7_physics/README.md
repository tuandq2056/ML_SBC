# Crown v7 · Notebook Kaggle thuần vật lý

[Đọc kết quả và giới hạn](../../experiment_logs/wave_crown_v7_physics/README.md) · [Xem các thay đổi trong chính sách](crown_v7.py)

Dùng **[01_crown_occ6.ipynb](01_crown_occ6.ipynb)** để chạy lại ứng viên tốt nhất trong đợt này. Nếu chỉ cần suy luận, [submit_occ6__occ6.ipynb](submit_occ6__occ6.ipynb) là file xuất từ chính lượt chạy đủ 30 ngày. Việc tạo file này không tự gửi bài lên Kaggle.

## Chạy trên Kaggle

Gắn dữ liệu cuộc thi NeurIPS 2026 Smart Buildings. Chọn CPU, tắt Internet và chạy Run All. Mỗi notebook tự mang theo mã nguồn. Không cần trọng số hay cài thêm thư viện từ mạng.

| Notebook | Mục đích |
| --- | --- |
| [01](01_crown_occ6.ipynb) | So sánh ngưỡng nới sưởi 6 K và 3 K ở vùng được suy ra đã trống |
| [02](02_crown_weather.ipynb) | Kiểm tra điều chỉnh ngưỡng kích hoạt CtrlY trong rét sâu |
| [03](03_crown_combined.ipynb) | Kết hợp 01 và 02, chưa có kết quả lưu trong repo |
| [04](04_compare.ipynb) | Gắn output các lượt chạy dưới dạng JSON hoặc ZIP để so sánh. Không cần simulator |
| [Energy Flow](verify_crown_v6_energy_flow.ipynb) | Thử nghiệm ban đầu trên hai kịch bản, 2.016 bước |
| [Exact Air và Horizon](run_crown_v6_six_buildings.ipynb) | Ba chính sách trên 30 kịch bản. Đổi `STEPS` từ 2.016 thành `8640` để chạy cấu hình 30 ngày đã ghim |

Mỗi bản 01–03 chạy 60 lượt, gồm 30 đối chứng và 30 ứng viên. Giữ `STEPS = 8640` để xuất notebook submit. Tải `report_<tag>.json`, `phase_energy_<tag>.csv` và `submit_<tag>__<winner>.ipynb`. Nếu gain không vượt 1e-12 thì chọn đối chứng. Notebook 04 chỉ xếp hạng các báo cáo có sẵn.

## Xác minh trên máy

Chạy từ thư mục gốc của repo bằng Python 3.12. Hai lệnh dưới đây chỉ dùng thư viện chuẩn, không chạy lại mô phỏng.

```bash
python notebooks/crown_v7_physics/verify_archive.py
python notebooks/crown_v7_physics/compare_local.py
```

`verify_archive.py` tính lại điểm từ reward theo giai đoạn, kiểm tra 30 cặp kịch bản, số bước, mã nguồn đã nhúng, cấu hình gin và lớp chính sách trong file submit. `compare_local.py` đọc hai báo cáo đã lưu và tạo `ranking.csv`, `scenarios.csv` và `buildings.csv` trong `results/crown_v7_physics/`. Để gộp kết quả mới, truyền thư mục chứa các báo cáo hoặc ZIP làm đối số đầu tiên. Chọn thư mục đích bằng `--output`.

## Phiên bản mã nguồn

SHA-256 của `nextgen_crown_v6.py` nhúng trong 01–03 và file submit là `6cbabdf4fe9e9974a250fdfea453430ffe923191c21f6038cc7e125681931fa0`. Mã này khác [module ở gốc repo](../../nextgen_crown_v6.py). Các notebook giữ nguyên snapshot, không ghi đè module của nhóm. `crown_v7.py` là bản dễ đọc của lớp mở rộng nhúng trong notebook. Sửa file rời không tự cập nhật các notebook.

`OccRelax6` đổi `occ_release_cold_k`. Lớp `CrownV6_OccMin6` đã có trong repo đổi số mẫu tối thiểu dùng để hiệu chuẩn cảm biến. Hai tham số tác động ở các bước khác nhau.
