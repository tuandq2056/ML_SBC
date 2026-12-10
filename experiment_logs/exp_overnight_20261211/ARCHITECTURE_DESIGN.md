# Architecture Design: Branch A vs Branch B (`<= 8` Global Hyperparameters)

## 1. Two Clean-Room ML / World Model Pillars
1. **Pillar 1 — Causal Bayesian/HMM Zone Occupancy Filter + Self-Healing Revocation (`CausalBayesianOccFilter`):**
   - Fixes `observation_delay=1` causal mismatch: aligns $\Delta T_{z,t} = T_{z,t+1} - T_{z,t}$ with `action_t` and $\Delta N_t = N_{t+1} - N_t$.
   - Eliminates `moved == 1` & `occ_min_samples = 8` bottlenecks via mass-conserving Bayesian soft attribution across all zones ($\sum_z \hat{n}_{z,t} = N_t$, supporting multi-person departures $m \ge 1$).
   - **Self-Healing Revocation:** If a released zone ($h \ge 13:00$) exhibits sustained positive residual $\text{EMA}(\tilde{q}_{z,t}/70) > \tau_{\text{rev}}$ or afternoon $N_t$ rise, immediately revoke release ($p_{z,t} \leftarrow \max(p_{z,t}, \rho_{\text{rev}})$).
   - **3-Line Proof:** Bayes filter minimizes expected log-loss under the causal generative model; zero-mean thermal innovation ensures false-release triggers revocation at threshold $\tau_{\text{rev}}$; exponential reset $(1-\rho)^n$ guarantees rapid recovery.
   - **Standalone OOF Metric:** `OOF Zone Empty Precision / Recall / F1 / Brier` vs ground-truth `zone_avg_occ == 0` across `3/3` Folds on `oof_traj_7d.npz`.

2. **Pillar 2 — Lag-Aligned Compact `2R2C` World Model + `1/total_occ` & `K`-AHU Dispatch:**
   - Discrete `2R2C` state-space aligned to `action_t`, zero solar features, continuous cold-start (no `1.65h` cliff), and `1 / max(N_t, N_0)` risk-aware comfort scaling.
   - **Standalone OOF Metric:** `OOF 1-step & multi-step T_{t+k} MAE` across `3/3` Folds on `oof_traj_7d.npz`.

## 2. Global Hyperparameters Inventory (`8 <= 10`, Excluding Online Per-Zone States `C_z, R_z, p_z`)
1. `alpha_occ`: Bayesian likelihood sharpness for `+70 W` thermal surprise
2. `tau_rel`: Empty probability threshold ($1 - p_z \ge \tau_{\text{rel}}$) for afternoon release (`h >= 13:00`)
3. `tau_rev`: Self-healing revocation residual threshold (in person-equivalents)
4. `eta_ema`: Forgetting/EMA factor for thermal residual & `2R2C` online adaptation
5. `rho_rev`: Posterior reset floor upon revocation
6. `lambda_c`: Risk-aware comfort weight scaling with `1 / max(N_t, N_0)` and `K`-AHU
7. `occ_floor_n0`: Occupancy denominator floor $N_0$ preventing late-afternoon instability
8. `rel_margin_k`: Released empty-zone temperature band relaxation margin (K)

## 3. Two Competing Clean-Room Branches
- **Branch A (`branch_a_wm_occ_policy.py`):** Targeted Clean-Room ML/WM module replacing legacy `OccSense` + `observation_delay=1` thermal observer + `1/total_occ` band scaling on top of frozen `NextGenCrownV6Policy` low-level actuator solver.
- **Branch B (`branch_b_cleanslate_policy.py`):** Clean-Slate unified ~450-line 3-layer controller (Causal Parser + Lag-Aligned `2R2C` & Bayesian Occ + Closed-Form Heat-Balance Dispatch), zero inheritance from `NextGenCrownV4/V5/V6`.
