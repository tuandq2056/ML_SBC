# Phase 3: Balanced Tier 2 `18x30d` (`gateway.py` Seeding) — `CleanV3_Comp1`

## 1. Aggregate Gate 2 Audit (`n = 18`, vs `CrownV6_Base_0RL`)

| Gate 2 Criterion | Threshold | `CleanV3_Comp1` (`h1_cool_scale=0.35`) | Status |
|---|---|---:|---|
| `mean_dR` | `>= +0.2000` | `+0.19781` (`~-0.0000229` LB) | **MARGINAL FAIL** (`-0.00219`) |
| `trim_best1_mean_dR` | `>= +0.0800` | `+0.12799` | **PASS** |
| `median_dR` | `> 0.0` | `+0.07347` | **PASS** |
| `win_rate_WL` | `>= 0.7000` | `0.6111` (`11W / 7L`) | **FAIL** (`7` warm losses) |
| `min_dR` | `>= -0.0500` | `-0.09905` (`B7/phoenix_3`) | **FAIL** |
| `sum_dCmf` | `>= 0.0` | `+0.98448` | **PASS** |
| `Fold 0 / 1 / 2` | all `> 0` | `+0.34668 / +0.11193 / +0.13481` | **PASS** |
| `weekly_mean_dR` (`W1..W4`) | all `>= 0.0` | `+0.06600 / +0.05144 / +0.03316 / +0.04720` | **PASS** |
| `max_scen_W3W4_drop` | `>= -0.0300` | `-0.04014` (`B1/phoenix_5 W3`) | **FAIL** |

## 2. Climate-Stratified Breakdown
- **Cold (`n = 7`, `fairbanks` + `denver`):** **`7W / 0L`**, **`mean_dR = +0.49836`** (`~-0.000058` LB), `sum_dCmf = +0.9675`.
- **Warm (`n = 11`, `singapore` + `phoenix` + `atlanta`):** `4W / 7L`, `mean_dR = +0.00655`, `sum_dCmf = +0.0170`.
- **Root Cause:** `h1_cool_scale = 0.35` triggered when `OAT > 20 C` clamped released empty-room upper cooling limit from `+10.0 K` to `+3.5 K`, forcing unnecessary chiller energy over 30 days in `Phoenix`, `Atlanta`, and `Singapore` (even though comfort on those scenarios was already positive).

## 3. Full 18-Row Per-Scenario Table (`30d`, `8,640` Steps)

| Scenario | Fold | `dR` | `dCmf` | `dW1` | `dW2` | `dW3` | `dW4` | `ms/step` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `building_train_1/fairbanks_1` | 0 | `+1.3847` | `-0.0341` | `+0.4519` | `+0.1739` | `+0.4134` | `+0.3454` | `5.38` |
| `building_train_8/fairbanks_8` | 2 | `+0.7316` | `+0.3221` | `-0.0466` | `+0.4585` | `+0.1273` | `+0.1924` | `3.92` |
| `building_train_2/fairbanks_2` | 1 | `+0.5364` | `+0.1748` | `+0.0892` | `+0.2286` | `+0.0861` | `+0.1324` | `8.06` |
| `building_train_7/fairbanks_7` | 0 | `+0.4606` | `+0.4418` | `+0.4234` | `+0.0236` | `-0.0209` | `+0.0345` | `5.08` |
| `building_train_7/atlanta_8` | 0 | `+0.2415` | `+0.0121` | `+0.1253` | `+0.0574` | `+0.0119` | `+0.0469` | `5.49` |
| `building_train_5/phoenix_1` | 1 | `+0.1612` | `-0.0052` | `+0.0313` | `+0.0437` | `+0.0534` | `+0.0328` | `6.73` |
| `building_train_1/denver_7` | 0 | `+0.1543` | `+0.0144` | `+0.0330` | `+0.0228` | `+0.0485` | `+0.0500` | `5.10` |
| `building_train_4/denver_2` | 2 | `+0.1345` | `+0.0625` | `+0.0294` | `+0.0265` | `-0.0007` | `+0.0793` | `5.49` |
| `building_train_5/denver_3` | 1 | `+0.0865` | `-0.0140` | `+0.0109` | `+0.0178` | `+0.0175` | `+0.0404` | `7.09` |
| `building_train_8/atlanta_1` | 2 | `+0.0604` | `-0.0062` | `+0.0051` | `+0.0425` | `+0.0150` | `-0.0022` | `3.85` |
| `building_train_5/singapore_4` | 1 | `+0.0001` | `+0.0068` | `+0.0086` | `-0.0106` | `+0.0004` | `+0.0017` | `6.78` |
| `building_train_4/singapore_3` | 2 | `-0.0240` | `-0.0070` | `+0.0236` | `-0.0250` | `-0.0012` | `-0.0214` | `4.82` |
| `building_train_4/atlanta_5` | 2 | `-0.0428` | `+0.0214` | `-0.0004` | `-0.0109` | `-0.0108` | `-0.0207` | `5.26` |
| `building_train_8/singapore_7` | 2 | `-0.0509` | `-0.0091` | `-0.0029` | `-0.0109` | `-0.0187` | `-0.0183` | `3.63` |
| `building_train_2/singapore_1` | 1 | `-0.0521` | `+0.0112` | `-0.0115` | `-0.0005` | `-0.0192` | `-0.0208` | `7.66` |
| `building_train_2/atlanta_3` | 1 | `-0.0605` | `+0.0019` | `+0.0252` | `-0.0270` | `-0.0357` | `-0.0230` | `8.09` |
| `building_train_1/phoenix_5` | 0 | `-0.0619` | `+0.0149` | `+0.0090` | `-0.0664` | `-0.0401` | `+0.0356` | `5.12` |
| `building_train_7/phoenix_3` | 0 | `-0.0990` | `-0.0237` | `-0.0163` | `-0.0181` | `-0.0292` | `-0.0355` | `5.47` |

---

## 4. Bounded Diagnostic Revision (`diag_warm_4x4` + `CleanV3_Comp2`)

### 4.1 4x4 Warm-Climate Diagnostic Probe (`7d`)
- `Diag_A_noCoolClamp` (`h1_cool_scale=1.0`, keep `H3+H3b`): `warm_mean = -0.0033` (`phx3: -0.0161`, `phx5: +0.0091`, `sg7: -0.0029`, `fb1: +0.4712`)
- `Diag_B_noMP` (disable `H3b`): `warm_mean = +0.0009` (`phx3: +0.0049`, `phx5: +0.0090`, `sg7: -0.0110`, `fb1: +0.4713`)
- `Diag_C_noClamp_noMP`: `warm_mean = +0.0010` (`phx3: +0.0049`, `phx5: +0.0091`, `sg7: -0.0110`, `fb1: +0.4713`)
- `Diag_D_H1_H4_only` (disable `H3` & `H3b`): `warm_mean = +0.0058` (`phx3: +0.0018`, `phx5: +0.0098`, `sg7: +0.0060`, `fb1: +0.2847`)
- **Finding:** `H3b` multi-pressure hurt `phoenix_3` without helping `fairbanks_1`; `H3` airflow-weighted return air added `+0.1866` on heating (`fairbanks_1`) while slightly hurting cooling-only `singapore_7`. Solution (`0` extra params): disable `H3b` (`False`), set `h1_cool_scale = 1.0`, and gate `H3` strictly to heating steps (`np.any(heat > 1e-6)`).

### 4.2 `CleanV3_Comp2` on Full Tier 2 `18x30d` (`gateway.py` Seeding)
- **Aggregate (`n = 18`):** `mean_dR = +0.20419` (`~-0.0000236` LB vs `0.00959`), `trim_best1_mean_dR = +0.12827`, `median_dR = +0.04742`, **`13W / 5L` (`72.22%` win rate)**, `min_dR = -0.09655` (`B1/phx5`), **`sum_dCmf = +1.12112`**, `min_dCmf = -0.02768`.
- **Per-Fold Means (`3/3` Positive):** `Fold 0 = +0.37061`, `Fold 1 = +0.10785`, `Fold 2 = +0.13411`.
- **Weekly Stationarity (`4/4` Weeks Positive):** `W1 = +0.04656`, `W2 = +0.07901`, `W3 = +0.03164`, `W4 = +0.04699`, `max_scen_W3W4_drop = -0.05936` (`B4/sg3 W3`).
- **Climate Split:**
  - **Cold (`n = 7`):** **`7W / 0L`**, **`mean_dR = +0.49071`**, `sum_dCmf = +1.1224` (`B1/fb1 +1.4950`, `B8/fb8 +0.7020`, `B2/fb2 +0.5562`, `B7/fb7 +0.3860`, `B4/dv2 +0.1409`, `B1/dv7 +0.0957`, `B5/dv3 +0.0592`).
  - **Warm (`n = 11`):** **`6W / 5L`**, **`mean_dR = +0.02186`** (`3.3x` `Comp1`), `sum_dCmf = -0.0013` (`B7/at8 +0.3199`, `B5/phx1 +0.0759`, `B8/at1 +0.0356`, `B7/phx3 +0.0237`, `B5/sg4 +0.0083`, `B8/sg7 +0.0066`).
