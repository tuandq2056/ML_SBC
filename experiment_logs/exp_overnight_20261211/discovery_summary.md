# Tóm tắt đo đạc Bước 1 trên WSL (`7d` và `5d`, `code/run_discovery_7d.py`)

- Đo trần cơ hội buổi chiều (`>= 13:00`, 5 ngày = 1,440 bước, so với `CrownV6_Base_0RL`):
  - `B1/fairbanks_1`: `+0.7321` (`dCmf=+0.1937`), OccSense cũ `prec=0.972, rec=0.035` (`tp=273, fp=8, fn=7498`), chi phí `13_19` = `-23.571` (`prod=-0.269`).
  - `B2/fairbanks_2`: `+0.5992` (`dCmf=-0.0633`), OccSense cũ `prec=0.000, rec=0.000` (`tp=0, fp=0, fn=13184`), chi phí `13_19` = `-5.510`.
  - `B7/fairbanks_7`: `+0.8597` (`dCmf=+0.4423`), OccSense cũ `prec=0.972, rec=0.125` (`tp=1023, fp=29, fn=7178`), `13_19` `prod=-0.427`.
  - `B5/denver_3`: `+0.3032` (`dCmf=-0.0051`), OccSense cũ `prec=1.000, rec=0.119`.
  - `B8/fairbanks_8`: `+0.5841` (`dCmf=-0.0267`), OccSense cũ `prec=1.000, rec=0.038`.
  - `B4/denver_2`: `+0.1879` (`dCmf=-0.0113`), OccSense cũ `prec=1.000, rec=0.283`.
- Thử tắt sưởi sớm (`arrival_lead_hours=0.0`, 7 ngày): `B2/fb2` đạt `dR=+0.2401, dCmf=-0.0487`; `B1/fb1` và `B7/fb7` ra `0.0000` do `CtrlY` ghi đè.
- Đo độ trễ nhân quả (`action_t` so với `action_{t-1}` trên sai số `dT` 1 bước): dùng `action_t` cho MAE thấp hơn trên 11/12 kịch bản (ví dụ `B1/fb1` `0.01057` so với `0.01218`, `B8/fb8` `0.00758` so với `0.00925`, `B5/sg4` `0.00256` so với `0.00312`).
- Thăm dò `AirSourceHeatPump` (48h): `first_3k_gap_step=0`, `v6_ashp_detected_step=1`.
- Tập dữ liệu OOF đã lưu tại `/home/meoluoi/sbc_persist/exp_overnight_20261211/discovery/oof_traj_7d.npz` (`12x7d`, 3 Fold x 4 kịch bản, chứa nhãn `zone_avg_occ` chỉ dùng để chấm F1/Brier và `T_{t+k}` MAE offline).
