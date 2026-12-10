# Step 1 Discovery Summary (Verified on WSL `7d` / `5d`)

- **Afternoon-Only Oracle (`>= 13:00`, `5d=1440` steps vs `CrownV6_Base_0RL`):**
  - `B1/fairbanks_1`: `+0.7321` (`dCmf=+0.1937`), Base OccSense `prec=0.972, rec=0.035` (`tp=273, fp=8, fn=7498`), `13_19` cost=`-23.571` (`prod=-0.269`)
  - `B2/fairbanks_2`: `+0.5992` (`dCmf=-0.0633`), Base OccSense `prec=0.000, rec=0.000` (`tp=0, fp=0, fn=13184`), `13_19` cost=`-5.510`
  - `B7/fairbanks_7`: `+0.8597` (`dCmf=+0.4423`), Base OccSense `prec=0.972, rec=0.125` (`tp=1023, fp=29, fn=7178`), `13_19` `prod=-0.427`
  - `B5/denver_3`: `+0.3032` (`dCmf=-0.0051`), Base OccSense `prec=1.000, rec=0.119`
  - `B8/fairbanks_8`: `+0.5841` (`dCmf=-0.0267`), Base OccSense `prec=1.000, rec=0.038`
  - `B4/denver_2`: `+0.1879` (`dCmf=-0.0113`), Base OccSense `prec=1.000, rec=0.283`
- **Cold-start (`arrival_lead_hours=0.0`, `7d`):** `B2/fb2` `dR=+0.2401, dCmf=-0.0487`; `B1/fb1` & `B7/fb7` `0.0000` (`CtrlY` overrides).
- **Causal Lag (`action_t` vs `action_{t-1}` 1-step `dT` MAE):** Lower MAE with `action_t` on `11/12` scenarios (e.g. `B1/fb1` `0.01057 vs 0.01218`, `B8/fb8` `0.00758 vs 0.00925`, `B5/sg4` `0.00256 vs 0.00312`).
- **ASHP Probe (`48h`):** `first_3k_gap_step=0`, `v6_ashp_detected_step=1`.
- **Saved OOF Dataset:** `/home/meoluoi/sbc_persist/exp_overnight_20261211/discovery/oof_traj_7d.npz` (`12x7d`, 3 Folds x 4 scenarios, with ground-truth `zone_avg_occ` strictly for offline OOF F1/Brier & `T_{t+k}` MAE).
