# Overnight Execution Wave State (`exp_overnight_20261211`)

- **Start Time:** `2026-12-11 00:17:31 +07`
- **Completion Time:** `~04:40 +07` (Disciplined Zero-Submit Pivot before `05:45 +07` deadline)
- **Repo Anchor:** `285f552` (0 original tracked files modified)
- **Kaggle Anchor:** `0.00958` (`ref 59472870`, `Crown v5 PPO v2`); `Crown v6 Base` = `0.00959`
- **UTC Slots Used Tonight:** `0/2` (preserved `2` remaining slots before `07:00 +07` reset; locked `12x30d` OOD kept 100% unseen)

## Phase Progress
- [x] Step 0: Env, Kaggle CLI (`2` UTC slots left), Opus/Fable smoke-tests, `12x30d` locked OOD (`6` buildings, `2` ASHP)
- [x] Step 1: 7d Discovery Loop (`discovery_metrics.json`, `oof_traj_7d.npz`) + live sensor-delay probe (`corr(counts[2:], gt_sum[:-2]) == 1.0`, `SNR = +30.01`)
- [x] Step 2: `18/18` Tier 2 Base `30d` pre-warm (`gateway.py` seeding) + Opus/Fable Architecture Council
- [x] Step 3: Tournament (`BranchB_CleanSlate_v1` dropped; `BranchA_WM_v1..v8` -> `BranchA_Final_v1` failed Gate 1 on `30x7d` with `mean_dR=+0.00005`, `sum_dCmf=+0.61204`, `F1/F2` slightly negative)
- [x] Step 4: Ablation & `±10%` Sensitivity (`BranchA_Abl_noRev` `8W/0L +0.09169` on Canary `8x7d`) + Stress `3x30d` (`B7/fb7` Week 1 `+0.2261` vs Weeks 2-4 `-0.7660`)
- [x] Step 5: Gate 4 E2E (`nbclient 288` steps `25.5s` `1030B`, Day-4 harness `1.68–4.22 ms/step`, `sha256`, `0` PyTorch/sklearn) + Gate 5 (`7` global params) PASS; Gate 2 skipped & Gate 3 OOD kept 100% unseen
- [ ] Step 6: NeurIPS Reports (`FINAL_CLEAN_V2_REPORT.md`, `INTERVIEW_CHEATSHEET.md`, `PROVENANCE_AND_CITATIONS.md`) + Clean Windows Git Push
