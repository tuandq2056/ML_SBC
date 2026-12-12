# TwoNodeDispatchPolicy (Kaggle ref 59740050)

Thư mục này lưu toàn bộ mã nguồn sạch, notebook 3 cell đã nộp Kaggle, bảng kết quả kiểm chứng 30 ngày trên tập train và tập OOD độc lập, cùng báo cáo kỹ thuật cho bộ điều khiển `TwoNodeDispatchPolicy`.

## Thành phần chính

- Mã nguồn lõi: [code/two_node_dispatch.py](./code/two_node_dispatch.py) (`795` dòng, `1` lớp `TwoNodeDispatchPolicy`, `23` tham số `DEFAULTS`, thuần Python/NumPy và `scipy.ndimage` tùy chọn).
- Notebook nộp Kaggle: [notebooks/submit_two_node_dispatch.ipynb](./notebooks/submit_two_node_dispatch.ipynb) (`3` cell, `0` output, đã nộp tại `https://www.kaggle.com/code/meoluoi3/submit-two-node-dispatch`, `Submission ref 59740050`, **Public LB = `0.00931`**).
- Kiểm chứng đóng gói: [code/build_and_verify_two_node.py](./code/build_and_verify_two_node.py) và log kiểm tra [results/two_node_dispatch_audit.json](./results/two_node_dispatch_audit.json) (`ALL_GATES_PASS = True`, `nbclient` 288 bước `20.0s`, khớp bit `0.0`).
- Tóm tắt điều hành (1 trang): [reports/TOM_TAT_TWO_NODE_DISPATCH.md](./reports/TOM_TAT_TWO_NODE_DISPATCH.md).
- Báo cáo kỹ thuật và đối chứng đầy đủ: [reports/BAO_CAO_CHI_TIET_TWO_NODE_DISPATCH.md](./reports/BAO_CAO_CHI_TIET_TWO_NODE_DISPATCH.md).
- Giải trình toàn bộ tham số, test buổi sáng và Ablation 144 container: [reports/GIAI_TRINH_THAM_SO_VA_ABLATION.md](./reports/GIAI_TRINH_THAM_SO_VA_ABLATION.md).
- Tổng hợp Insight `TwoNodeDispatchPolicy` và xuyên suốt các Wave: [reports/TONG_HOP_INSIGHT_VA_LICH_SU_WAVE.md](./reports/TONG_HOP_INSIGHT_VA_LICH_SU_WAVE.md).

## Kết quả đối chứng chính

| Bộ đánh giá | So với `CrownV6` | So với `CleanV3_Comp2` (`0.00959`) | Tỉ lệ thắng | Tốc độ trung bình |
|---|---:|---:|---|---:|
| Train 30 ngày (`18x30d`) | `+1.20860` | `+1.00441` | `18/18` vs V6 (`17/18` vs V3) | `2.678 ms/bước` |
| OOD độc lập (`ood_v4`, `12x30d`) | `+0.76694` | `+0.47583` | `11/12` vs V6 (`11/12` vs V3) | `4.332 ms/bước` |

Dữ liệu thô của toàn bộ các lần chạy đối chứng nằm trong thư mục [results/](./results/).
