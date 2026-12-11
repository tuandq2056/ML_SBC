# Báo cáo thực nghiệm `CleanV3_Comp2` (`INT3405E 2`)

## Tóm tắt

`CleanV3_Comp2` là bản mở rộng gọn của `NextGenCrownV6Policy`, chỉ thêm 6 siêu tham số toàn cục mới, không dùng PyTorch và không `import sklearn` lúc chạy inference. Phương pháp này giữ nguyên lõi mô hình nhiệt hộp xám `2R2C` học online bằng RLS và bộ lọc chiếm dụng Bayes của `Crown v6`, đồng thời sửa 3 điểm nghẽn vật lý: mở khóa nhận diện khi nhiều người rời phòng cùng lúc (`moved >= 2`) đúng pha trễ 1 bước (`corr = 1.0`, `SNR = +30.01`), tính nhiệt độ gió hồi lưu AHU theo lưu lượng gió (`airflow`) thay vì diện tích phòng ở các bước có sưởi (`np.any(heat > 1e-6)`), và điều chỉnh thời gian sưởi sớm buổi sáng theo nhiệt độ ngoài trời (`OAT`) kèm sửa kiểm tra ngày thường `is_weekday`.

So với `CrownV6_Base_0RL` (`0.00959` Public LB), `CleanV3_Comp2` đạt mức lợi trung bình `+0.20419` điểm mỗi kịch bản trên 18 kịch bản 30 ngày của 6 tòa train (thắng 13/18 kịch bản, bỏ kịch bản thắng lớn nhất còn `+0.12827`, tổng phạt tiện nghi giảm `+1.12112`, cả 3 Fold đều dương trên `+0.10`, cả 4 tuần đều dương). Trên 12 kịch bản 30 ngày của 6 tòa tự sinh chưa từng thấy (có 2 hệ thống `AirSourceHeatPump`), bản này đạt `+0.32619` điểm mỗi kịch bản (thắng 9/12, bỏ kịch bản lớn nhất còn `+0.22006`, tổng phạt tiện nghi giảm `+0.95813`, cả 6 kịch bản lạnh đều dương `+0.65144`, 4 kịch bản tòa lớn `DEFAULT_RANGES` đều dương `+0.08303`, và cả 4 tuần đều dương). Ở khí hậu nóng trên tập tòa mới, kết quả gần như hòa (`+0.00095`), còn `building_train_1/phoenix_5` vẫn âm nhẹ (`-0.0965`).

## Bối cảnh và bằng chứng kiểm định ML ngoài mẫu (3/3 Fold)

Kaggle Public LB chấm theo `|mean_reward_per_step|` trên chuỗi 30 ngày (`8,640` bước), tức `+0.0864` điểm lũy tích 30 ngày tương ứng giảm `0.00001` điểm LB. Trên `CrownV6_Base_0RL`, chi phí điện và carbon chiếm khoảng `97.14%` tổng hóa đơn, còn phạt tiện nghi chiếm khoảng `2.86%`. Tám bản sửa nhỏ trước đó của nhóm đều kẹt trong khoảng `0.00959-0.00960` do biên độ cải thiện nhỏ hơn nhiễu hoặc bị tụt từ tuần 2 đến tuần 4.

Khi kiểm định độc lập trên bộ quỹ đạo `oof_traj_7d.npz` (3/3 Fold):
- Mô hình nhiệt `Lag-Aligned 2R2C` giảm sai số dự báo nhiệt độ 1 bước và 3 bước trên cả 12/12 kịch bản (giảm tới `-41.2%` ở 3-step MAE trên `B8/fairbanks_8`).
- Bộ lọc chiếm dụng Bayes đúng pha (`applied[-2] + prev - older`, `corr(counts[2:], gt_sum[:-2]) = 1.0`, `SNR = +30.01`) vượt baseline `legacy_uniform` về F1 trên cả 3/3 Fold (`0.7856` so với `0.7821`, `0.7163` so với `0.7068`, `0.7905` so với `0.7835`).

## Sàng lọc tách từng yếu tố trên 8 kịch bản 7 ngày

Mỗi giả thuyết được bật riêng lẻ trên 8 kịch bản Canary 7 ngày (và kiểm tra chẩn đoán thêm trên 4 kịch bản nóng) để loại các thay đổi vô tác dụng hoặc phản tác dụng trước khi ghép lại:

| Cấu hình thử nghiệm | Lợi trung bình | Bỏ ca thắng nhất | Thắng / Thua / Hòa | Giảm phạt tiện nghi | Kết luận |
|---|---:|---:|---:|---:|---|
| `OFAT_H2_TankWater` | `+0.01002` | `-0.01769` | `3/3/2` | `+0.2855` | Loại (làm âm `B2` và `B8`, bỏ ca lớn nhất bị âm) |
| `OFAT_H1_SafeFix` | `+0.06941` | `+0.03512` | `8/0/0` | `+0.7157` | Giữ (thắng 8/8, `min_dCmf = -0.0005`) |
| `OFAT_H3_FlowReturn` | `+0.05939` | `+0.02265` | `5/3/0` | `+0.7262` | Giữ có điều kiện (chỉ bật khi có tải sưởi `heat > 0`) |
| `OFAT_H3b_Pass2Fix` | `+0.02511` | `-0.02686` | `5/3/0` | `-0.3237` | Loại (làm tụt `B8/fb8 -0.615` và `B7/phx3`) |
| `OFAT_H4_Precond` | `+0.03053` | `+0.00990` | `2/0/6` | `+0.3997` | Giữ (không thua ca nào, `B1/fb1 +0.175`, `B2/fb2 +0.069`) |

## Kết quả tổ hợp và kiểm thử 30 ngày (`CleanV3_Comp2`, 6 siêu tham số)

| Tập kiểm thử | Quy mô và seeding | Lợi trung bình | Bỏ ca thắng nhất | Thắng / Thua | Giảm phạt tiện nghi | Tuần 1 / 2 / 3 / 4 | Ghi chú |
|---|---|---:|---:|---:|---:|---|---|
| 30 kịch bản 7 ngày (`Comp1`) | 30 scen, `crn_7d` | `+0.04503` | `+0.03034` | `24/6` | `+0.7615` | (chỉ đo 7d) | 3/3 Fold và 6/6 tòa đều dương |
| 18 kịch bản 30 ngày (`Comp1`) | 18 scen, `gateway` | `+0.19781` | `+0.12799` | `11/7` | `+0.9845` | `+0.066 / +0.051 / +0.033 / +0.047` | Chưa đạt tỷ lệ thắng do `h1_cool_scale=0.35` và `H3b` |
| 18 kịch bản 30 ngày (`Comp2`) | 18 scen, `gateway` | `+0.20419` | `+0.12827` | `13/5` | `+1.1211` | `+0.047 / +0.079 / +0.032 / +0.047` | Đạt (3/3 Fold `> +0.10`, ước tính `-0.0000236` LB) |
| 12 kịch bản OOD 30 ngày (`Comp2`) | 12 scen lạ (`2` `ASHP`), `gateway` | `+0.32619` | `+0.22006` | `9/3` | `+0.9581` | `+0.071 / +0.106 / +0.054 / +0.096` | Đạt (Lạnh `+0.6514`, Nóng `+0.0010`, `ASHP >= -0.0004`) |

Chi tiết kiểm thử đóng gói và an toàn chạy trên Kaggle:
- Notebook 11 cell [submit_clean_v3_comp2.ipynb](file:///e:/UET/Bài%20tập%20cuối%20kì%20ML/01_Repo_ML_SBC/experiment_logs/exp_score_drop_20261211/notebooks/submit_clean_v3_comp2.ipynb) không lưu output sẵn, ghi 8 module vào `/tmp/sbc_mods/` và kiểm tra `SHA-256`.
- Chạy thử `nbclient` 288 bước tạo `submission.parquet` (`1,030` bytes), kiểm tra không nạp PyTorch và không `import sklearn` trong module mới.
- Chạy thử 4 ngày liên tục trên 1 tiến trình: `B2/fb2` (`1152` bước) hết `3.899 ms/step`, `B7/fb7` (`1152` bước) hết `2.363 ms/step`, `ASHP ood_tr_s702/atlanta_4` (`288` bước) hết `1.672 ms/step`, và test tiêm `NaN` (`B1/phx5`, `288` bước) bắt được 1 lần `NaN` ở `1.415 ms/step` mà không crash.
- Thư mục tham khảo `/tmp/public_ref` đã được xóa trước khi viết code Phase 2, và toàn bộ file gốc của repo vẫn nguyên vẹn (`0` file gốc bị sửa).

## Giới hạn hiện tại

1. Phần cải thiện của `CleanV3_Comp2` tập trung chủ yếu ở chế độ sưởi và khí hậu lạnh (`+0.4907` trên 18 kịch bản Lạnh, `+0.6514` trên OOD Lạnh). Trên khí hậu nóng OOD, kết quả gần mức hòa (`+0.00095`, thắng 3 thua 3), và kịch bản `B1/phoenix_5` vẫn âm nhẹ `-0.0965`.
2. Giá gas thay đổi theo từng tháng (~34.8%) không xuất hiện trực tiếp trong `obs` hay `meta`, tạo ra giới hạn nhiễu tự nhiên ở các bước sưởi nhẹ.
