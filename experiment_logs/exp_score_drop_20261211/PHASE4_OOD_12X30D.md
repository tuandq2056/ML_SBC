# Phase 4: One-Shot Locked OOD `12x30d` Evaluation (`CleanV3_Comp2` vs `CrownV6_Base_0RL`)

> **One-Shot Protocol Compliance:** Zero edits were made to `CleanV3_Comp2` (`enable_h1_multi_occ=True`, `h1_cool_scale=1.0`, `enable_h3_flow_return=True`, `enable_h3b_multi_pressure=False`, `enable_h4_adaptive_precond=True`, `6` active global hyperparameters) after unlocking `/home/meoluoi/sbc_persist/exp_overnight_20261211/ood/`.

## 1. Aggregate Gate 3 Audit (`n = 12`, `gateway.py` Seeding, `8,640` Steps)

| Gate 3 Criterion | Threshold | `CleanV3_Comp2` OOD Result | Status |
|---|---|---:|---|
| `mean_dR` | `> 0.0` | **`+0.32619`** (`~-0.0000378` LB vs `0.00959`) | **PASS** |
| `trim_best1_mean_dR` | `> 0.0` | **`+0.22006`** | **PASS** |
| `median_dR` | `> 0.0` | `+0.02750` | **PASS** |
| `W / L / T` | — | **`9 / 3 / 0`** (`75.0%` win rate) | **PASS** |
| `sum_dCmf` | `>= 0.0` | **`+0.95813`** | **PASS** |
| `cold_mean_dR` (`n = 6`) | `>= 0.0` | **`+0.65144`** (`6W / 0L`) | **PASS** |
| `warm_mean_dR` (`n = 6`) | `>= 0.0` | **`+0.00095`** (`3W / 3L`) | **PASS** |
| `ashp_min_dR` (`n = 2`) | `>= -0.01` | **`-0.00036`** (`denver_1 +0.1097`, `atlanta_4 -0.0004`) | **PASS** |
| `default_ranges_mean_dR` (`n = 4`) | `> 0.0` | **`+0.08303`** (`4W / 0L`) | **PASS** |
| `weekly_mean_dR` (`W1..W4`) | all `>= 0.0` | **`+0.07060 / +0.10628 / +0.05368 / +0.09564`** | **PASS** |

## 2. Full 12-Row OOD Breakdown

| OOD Scenario | Scale | Climate | Heat Source | `dR` | `dCmf` | `W1 / W2 / W3 / W4` |
|---|---|---|---|---:|---:|---|
| `ood_tr_s700/minneapolis_1` | `train_scale` | `cold` | `Boiler` | `+1.4936` | `-0.1422` | `+0.005 / +0.551 / +0.172 / +0.766` |
| `ood_tr_s701/minneapolis_2` | `train_scale` | `cold` | `Boiler` | `+1.0441` | `+0.2131` | `+0.459 / +0.313 / +0.147 / +0.125` |
| `ood_tr_s704/fairbanks_3` | `train_scale` | `cold` | `Boiler` | `+1.0406` | `+0.7665` | `+0.230 / +0.392 / +0.262 / +0.157` |
| `ood_df_s802/minneapolis_3` | `default_ranges` | `cold` | `Boiler` | `+0.1921` | `+0.0057` | `+0.030 / +0.001 / +0.065 / +0.096` |
| `ood_df_s801/denver_1` | `default_ranges` | `cold` | `AirSourceHeatPump` | `+0.1097` | `+0.0626` | `+0.057 / +0.019 / +0.033 / +0.000` |
| `ood_tr_s702/minneapolis_8` | `train_scale` | `cold` | `Boiler` | `+0.0286` | `+0.0013` | `-0.009 / +0.010 / +0.014 / +0.014` |
| `ood_df_s802/denver_4` | `default_ranges` | `warm` | `Boiler` | `+0.0264` | `+0.0040` | `+0.019 / +0.008 / +0.001 / -0.001` |
| `ood_tr_s704/phoenix_7` | `train_scale` | `warm` | `Boiler` | `+0.0218` | `-0.0150` | `+0.013 / +0.013 / -0.004 / -0.000` |
| `ood_df_s801/minneapolis_5` | `default_ranges` | `warm` | `Boiler` | `+0.0039` | `+0.0130` | `+0.017 / -0.010 / -0.004 / +0.001` |
| `ood_tr_s702/atlanta_4` | `train_scale` | `warm` | `AirSourceHeatPump` | `-0.0004` | `+0.0015` | `-0.005 / -0.004 / -0.000 / +0.009` |
| `ood_tr_s700/singapore_2` | `train_scale` | `warm` | `Boiler` | `-0.0061` | `+0.0018` | `+0.022 / +0.001 / -0.014 / -0.015` |
| `ood_tr_s701/singapore_5` | `train_scale` | `warm` | `Boiler` | `-0.0400` | `+0.0458` | `+0.011 / -0.018 / -0.028 / -0.004` |
