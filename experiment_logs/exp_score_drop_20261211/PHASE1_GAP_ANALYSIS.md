# Phase 1 Clean-Room Gap Analysis (`exp_score_drop_20261211`)

> **Clean-Room Compliance:** `/tmp/public_ref/` was used strictly for high-level conceptual comparison and permanently deleted (`rm -rf /tmp/public_ref` -> `CLEAN_OK`) prior to any code design. Zero opponent code, class structures, or empirical magic constants are retained.

## 1. Conceptual 5-Subsystem Comparison vs `NextGenCrownV6Policy`

| Subsystem | Current `NextGenCrownV6Policy` Behavior | Identified Physical / Control Gap | Expected Persistence (30d & Cold/Warm) |
|---|---|---|---|
| **(i) Hydronic Plant (`water_target`)** | `NextGenApexV3CleanBasePolicy` clamps `TANK_MIN_HEATING_TARGET_K = 318.0 K` whenever active heating occurs on Tank Boiler (`nextgen_apex_hybrid.py:124`). | Excessive tank water temperature increases standby jacket/piping heat loss; minimum feasible water temperature satisfying valve capacity + headroom reduces gas consumption. | High (every heating step, Weeks 1–4, cold/mild). |
| **(ii) AHU Airflow, Return Air & Fan Power** | `nextgen_crown_v4.py:303` & `nextgen_crown_v6.py:298` compute AHU return air `inside` weighted by **`zone_area`**, and `enable_v6_multi_pressure = False`. | Simulator mixes return air weighted by **zone airflow** (since Nov 18 update). Area-weighted return air misestimates mixed-air temperature, cooling/heating coil load, and optimal static pressure ($P \propto \dot{m}^3$). Two-pass airflow-weighted return air + multi-pressure search fixes this physics mismatch. | High (every active step across BOTH cold & warm climates, Weeks 1–4). |
| **(iii) Morning Preconditioning & Night Floor (`00:00–06:00`)** | `standby_minimum = 262.0 K` fixed, `arrival_lead_hours = 0.5` (30 min early arrival), `y_coldstart_min_lead_h = 1.65` discontinuous threshold. | `0.5h` early arrival wastes pre-opening holding gas; `1.65h` jump is discontinuous; on deep-cold nights, a gentle long warm-up ramp reduces cold outside air intake vs late high-flow blast, whereas mild nights benefit from minimal lead. | Medium-High (every morning across Weeks 1–4, especially cold/heavy buildings). |
| **(iv) Causal Multi-Occupant Inference & Asymmetric Risk Gate** | `NextGenCrownV6Policy` requires `moved == 1`, `occ_min_samples = 8`, and aborts entire step on any single gray-zone room -> `0.0%` recall on `B2/fb2` (`85` zones). | Need multi-departure (`moved >= 1`) likelihood calibration paired with verified `applied[-2] + prev - older` lag (`SNR = +30.01`) + asymmetric break-even confidence gating (heating vs cooling risk under `1/total_occupancy` scaling). | High on large buildings (`B2/fb2` Weeks 1–4) if precision stays `>= 97%`. |
| **(v) Holiday / Schedule Detection** | `_dynamic_empty_confirm_hours()` uses `0.25h` / `0.50h` threshold on `num_occupants == 0`. | Align confirmation threshold analytically with Binomial arrival probability $(1 - 1/36)^{k \cdot N}$ and verify weekday vs weekend from `dow_sin/cos`. | Low-Medium (only on US holiday days). |

## 2. Empirical Baseline Check: `BranchA_Abl_noRev` (`30x7d`)
- **Aggregate (`n = 30`, vs `CrownV6_Base_0RL`):**
  - `mean_dR = +0.03209`, `trim_best1_mean_dR = +0.02145`, `median_dR = +0.00260`, `W/L/T = 20/5/5`, `min_dR = -0.00256`
  - `sum_dCmf = +0.65525`, `min_dCmf = -0.00929` (passes Tier 1 Comfort-Debt Cap `>= -0.015`)
  - **Per-Fold Means:** `Fold 0 (B1, B7) = +0.08166`, `Fold 1 (B2, B5) = +0.00108`, `Fold 2 (B4, B8) = +0.01354`
  - **Per-Building Breakdown:**
    - `building_train_1`: `mean_dR = +0.07247`, `sum_dCmf = +0.27376` (`fairbanks_1: +0.34059`, `phoenix_5: +0.02362`, `denver_7: -0.00183`)
    - `building_train_2`: `mean_dR = +0.00093`, `sum_dCmf = +0.00381` (`fairbanks_2: +0.00014`, `singapore_1: +0.00355`, `phoenix_6: +0.00095`)
    - `building_train_4`: `mean_dR = +0.00701`, `sum_dCmf = -0.02430` (`singapore_3: +0.02529`, `denver_2: +0.01247`, `atlanta_5: -0.00256`)
    - `building_train_5`: `mean_dR = +0.00123`, `sum_dCmf = -0.00233` (`singapore_4: +0.00802`, `denver_3: +0.00005`, `atlanta_6: -0.00182`)
    - `building_train_7`: `mean_dR = +0.09084`, `sum_dCmf = +0.41255` (`fairbanks_7: +0.32770`, `singapore_6: +0.04389`, `atlanta_8: +0.04365`, `phoenix_3: +0.02716`, `denver_5: +0.01178`)
    - `building_train_8`: `mean_dR = +0.02007`, `sum_dCmf = -0.00825` (`denver_6: +0.05430`, `phoenix_4: +0.02023`, `fairbanks_8: +0.01937`)
- **Key Diagnostic Takeaway:** All `3/3` Folds are positive, but Fold 1 (`B2/B5`) gains almost nothing (`+0.00108`, `B2/fb2 = +0.00014`) due to the `moved == 1` bottleneck, and part of `B1/fb1` & `B7/fb7` comes from earlier Day 1–3 calibration (`occ_min_samples = 4` vs `8`) which can dilute over 30 days.

## 3. Opus 5.5 Analytical Review & Pre-Registered Hypotheses (`H1..H4`, 9 Global Hyperparameters Total)
1. **Principal Confounders Identified:** (a) 7d-to-30d warm-up dilution on Days 1–3, (b) Week 3–4 state/filter drift, (c) Cold-vs-Warm climate trade-offs.
2. **Pre-Registered Falsifiable Hypotheses (Ranked by Expected Persistent 30d Effect):**
   - **`H1` (Rank 1, 3 params) — Causal Multi-Occupant Confidence Gating:** Use causal phase-aligned attribution (`applied[-2] + prev - older`) with multi-occupant (`moved >= 1`) calibration and asymmetric heating/cooling confidence thresholds scaled by late-day `1/total_occupancy` to unlock `B2/fb2` without Week 3–4 reversals.
   - **`H2` (Rank 2, 2 params) — Load-Proportional Hydronic Tank Target:** Replace the fixed `318.0 K` active-heating tank clamp with a load-dependent lower floor + slope to cut standing jacket/piping losses across part-load steps in Weeks 1–4.
   - **`H3` (Rank 3, 1 param) — Airflow-Consistent AHU Return-Air Aggregation:** Aggregate AHU return-air temperature weighted by zone airflow (matching simulator physics) instead of `zone_area` (optionally paired with multi-pressure fan scaling $P \propto \dot{m}^3$) across both cold and warm climates.
   - **`H4` (Rank 4, 3 params) — Continuous Climate-Adaptive Preconditioning:** Replace fixed standby floor (`262 K`) and discontinuous `0.5h` / `1.65h` cold-start thresholds with an OAT-adaptive continuous ramp grounded in `Lag-Aligned 2R2C` dynamics.

