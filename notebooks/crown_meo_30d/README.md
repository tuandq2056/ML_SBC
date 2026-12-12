# CleanV3 × Crown trên 6 tòa nhà

Dùng CPU, tắt Internet và gắn dữ liệu cuộc thi NeurIPS 2026 Smart Buildings. Mở notebook mang số của ứng viên rồi Run All. Mỗi notebook chạy một policy trên 30 kịch bản, 8.640 bước/kịch bản, kiểm tra cấu hình, lưu kết quả theo kịch bản và xuất `submit_<tag>.ipynb` từ chính mã vừa chạy. Các file `submit_*.ipynb` ở đây được lấy từ các lượt đã chạy đủ 30 ngày.

| Bản | Thay đổi | Bản nộp / trạng thái |
|---|---|---|
| 01 | H1 + H3 + H4, mức nới 6 K | [Full6](submit_01_full6.ipynb) |
| 02 | H1 | [H1](submit_02_h1.ipynb) |
| 03 | H4 | [H4](submit_03_h4.ipynb) |
| 04 | H1 + H4 | [H1 + H4](submit_04_h14.ipynb) |
| 05 | H3 | [H3](submit_05_h3.ipynb) |
| 06 | H1 + H3 | [H1 + H3](submit_06_h13.ipynb) |
| 07 | H3 + H4 | [H3 + H4](submit_07_h34.ipynb) |
| 09 | Full6 với trọng số H3 theo tải sưởi | [Verify](09_h3_load.ipynb), đã có kết quả 7 ngày |
| 10 | Full6 với cờ ngày thường của boiler lấy từ plan_mode | [Verify](10_gas_plan_mode.ipynb), đã có kết quả 7 ngày |

Các bản 01–07 dùng điểm Crown v6 và OccRelax6 đã lưu. Bản 09 và 10 dùng mốc 01 Full6 cùng 30 kịch bản. Phần vật lý H1/H3/H4 lấy từ [CleanV3 của Mèo Lười](../../experiment_logs/exp_score_drop_20261211/code/clean_v3_hypotheses.py). Notebook nhúng bản Crown v6 có SHA-256 `6cbabdf4fe9e9974a250fdfea453430ffe923191c21f6038cc7e125681931fa0`. Hai file [audit.py](audit.py) và [single_policy_30d.py](single_policy_30d.py) là bản đọc độc lập của mã đánh giá được notebook nạp thành module khi chạy.

## Tái lập từ thư mục gốc của repo

```sh
python notebooks/crown_meo_30d/compare_local.py experiment_logs/wave_crown_meo/30d
python notebooks/crown_meo_30d/build_full6_pair.py
python notebooks/crown_meo_30d/run_full6_week.py --workers 4
python notebooks/crown_meo_30d/report_full6_week.py
```

Lệnh đầu tổng hợp bảy báo cáo 30 ngày. Lệnh thứ hai tái tạo 09 và 10 từ bản nộp 01 và báo cáo trong repo. Hai lệnh cuối dùng môi trường simulator của dự án để chạy 01, 09, 10 trong 7 ngày với cùng seed và xuất kết quả vào `results/crown_full6_ab_7d/`. Bản số liệu dùng trong báo cáo nằm ở [experiment_logs/wave_crown_meo](../../experiment_logs/wave_crown_meo). Mỗi dòng bảng phase là một tổ hợp policy, kịch bản và giai đoạn vận hành. Gain dương biểu thị điểm giảm.
