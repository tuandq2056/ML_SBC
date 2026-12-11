# Phase 2: Controlled Single-Factor Ablations (OFAT) & Tier 1 `30x7d` Validation

## 1. Initial OFAT Screening (`Canary 8x7d` vs `CrownV6_Base_0RL`)

| Policy | `mean_dR` | `trim_best1` | `median_dR` | `W/L/T` | `sum_dCmf` | `min_dCmf` | `ms/step` | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `OFAT_H1_MultiOcc` | `+0.10350` | `+0.01092` | `+0.02819` | `7/1/0` | `-0.5767` | `-0.6487` | `5.15` | Bug diagnosed (`occ_min_samples` not passed to `super()`, loose partial check on `B7/fb7`) |
| `OFAT_H2_TankWater` | `+0.01002` | `-0.01769` | `0.00000` | `3/3/2` | `+0.2855` | `-0.0092` | `5.05` | **REJECTED** (negative `trim_best1`, hurts `B2` & `B8`) |
| `OFAT_H3_FlowReturn` | `+0.05939` | `+0.02265` | `+0.01690` | `5/3/0` | `+0.7262` | `-0.0108` | `5.93` | Retained (airflow return-air physics) |
| `OFAT_H3b_FlowMP` | `+0.07258` | `+0.02766` | `+0.01571` | `5/3/0` | `+0.7539` | `-0.0105` | `6.06` | Retained (unlocks `B2/fb2 +0.0412`) |
| `OFAT_H4_Precond` | `+0.03053` | `+0.00990` | `0.00000` | `2/0/6` | `+0.3997` | `-0.0116` | `5.54` | Retained (`0` losses, `B1/fb1 +0.1749`, `B2/fb2 +0.0693`) |

## 2. Patched Canary `8x7d` Verification (`comp_canary_8x7d.csv`)

| Policy | `mean_dR` | `trim_best1` | `median_dR` | `W/L/T` | `sum_dCmf` | `min_dCmf` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `OFAT_H1_SafeFix` | `+0.06941` | `+0.03512` | `+0.01276` | `8/0/0` | `+0.71573` | `-0.00049` | Zero losses, `B7/fb7 +0.3094`, `B1/fb1 +0.1959` |
| `OFAT_H3b_Pass2Fix` | `+0.02511` | `-0.02686` | `+0.00780` | `5/3/0` | `-0.32370` | `-1.10558` | Pass-2 pressure drop hurt `B8/fb8` (`-0.6153`) |
| **`CleanV3_Comp1`** (`H1+H3+H3b+H4`) | **`+0.12807`** | **`+0.07905`** | **`+0.03105`** | **`8/0/0`** | **`+0.84009`** | `-0.01741` | All `8/8` scenarios positive (`min_dR = +0.00505`), `B2/fb2 +0.11745` |

## 3. Full Tier 1 `30x7d` Evaluation (`CleanV3_Comp1` vs `CrownV6_Base_0RL`)
- **Aggregate (`n = 30`):** `mean_dR = +0.04503`, `trim_best1 = +0.03034`, `median_dR = +0.01110`, `W/L/T = 24/6/0` (`80.0%` win rate), `min_dR = -0.01955`, `sum_dCmf = +0.76154`, `min_dCmf = -0.03804` (`B4/phoenix_8`).
- **Per-Fold Means (`3/3` Positive):** `Fold 0 = +0.10386`, `Fold 1 = +0.01848`, `Fold 2 = +0.01276`.
- **Per-Building Means (`6/6` Buildings Positive):**
  - `building_train_1`: `+0.10408` (`sum_dCmf = +0.41871`, `fb1: +0.47118`, `dv7: +0.03256`, `phx5: +0.00899`, `at2: +0.00851`)
  - `building_train_2`: `+0.02919` (`sum_dCmf = -0.01148`, `fb2: +0.11745`, `at3: +0.02626`, `dv8: +0.01528`, `phx6: +0.00649`, `sg1: -0.01955`)
  - `building_train_4`: `+0.01475` (`sum_dCmf = -0.03414`, `dv2: +0.02936`, `phx8: +0.01757`, `fb4: +0.01424`, `sg3: +0.01154`)
  - `building_train_5`: `+0.00778` (`sum_dCmf = -0.00859`, `phx1: +0.02565`, `dv3: +0.01058`, `sg4: +0.00900`, `fb5: +0.00780`, `at6: -0.01414`)
  - `building_train_7`: `+0.10364` (`sum_dCmf = +0.39277`, `fb7: +0.35078`, `at8: +0.12135`, `sg6: +0.05146`, `dv5: +0.01066`, `phx3: -0.01606`)
  - `building_train_8`: `+0.01077` (`sum_dCmf = +0.00427`, `fb8: +0.03273`, `phx4: +0.01991`, `at1: +0.00505`)
