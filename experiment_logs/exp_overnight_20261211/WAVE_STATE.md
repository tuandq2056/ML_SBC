# Trạng thái đợt chạy đêm 10-11/12/2026 (`exp_overnight_20261211`)

- Thời gian bắt đầu: `2026-12-11 00:17:31 +07`
- Thời gian kết thúc: `~04:40 +07` (dừng trước mốc `05:45 +07`, không nộp Kaggle)
- Mốc git gốc trước khi chạy: `285f552` (`0` file gốc của repo bị sửa)
- Mốc Kaggle hiện tại của nhóm: `0.00958` (`ref 59472870`, `Crown v5 PPO v2`); `Crown v6 Base` = `0.00959`
- Số slot Kaggle đã dùng trong phiên: `0/2` (giữ nguyên 2 slot còn lại trước mốc reset `07:00 +07`; bộ OOD `12x30d` chưa mở)

## Tiến độ từng bước

- [x] Step 0: Kiểm tra môi trường, Kaggle CLI (`2` slot UTC còn lại), test Opus/Fable, tạo bộ OOD `12x30d` (`6` tòa, `2` ASHP)
- [x] Step 1: Chạy thăm dò `7d` (`results/discovery_metrics.json`, `oof_traj_7d.npz`) và đo độ trễ cảm biến (`corr(counts[2:], gt_sum[:-2]) == 1.0`, `SNR = +30.01`)
- [x] Step 2: Cache sẵn `18/18` kịch bản `30d` cho `CrownV6_Base_0RL` (`gateway.py` seeding) và chốt thiết kế kiến trúc
- [x] Step 3: Chạy đối chứng (`BranchB_CleanSlate_v1` bị loại; `BranchA_WM_v1..v8` thành `BranchA_Final_v1`, rớt Gate 1 trên `30x7d` với `mean_dR=+0.00005`, `sum_dCmf=+0.61204`, Fold 1 và 2 âm nhẹ)
- [x] Step 4: Chạy ablation và sensitivity `+/-10%` (`BranchA_Abl_noRev` đạt `8W/0L +0.09169` trên Canary `8x7d`) kèm Stress `3x30d` (`B7/fb7` Tuần 1 `+0.2261` nhưng Tuần 2-4 `-0.7660`)
- [x] Step 5: Chạy kiểm thử đóng gói (`nbclient 288` bước `25.5s` `1030B`, Day-4 harness `1.68-4.22 ms/step`, `sha256`, `0` PyTorch/sklearn, `7` tham số); bỏ qua Gate 2 và giữ nguyên OOD `12x30d`
- [x] Step 6: Hoàn thành bộ báo cáo (`FINAL_CLEAN_V2_REPORT.md`, `INTERVIEW_CHEATSHEET.md`, `PROVENANCE_AND_CITATIONS.md`) và push lên `main` (`5bde726`)
