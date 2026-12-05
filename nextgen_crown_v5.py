"""NextGen Crown v5 Production Policy & Experimental Ablation Suite.

Extends `NextGenCrownV4Policy` (with full `SMDP Options v4` `rl_precond_delta_h`,
`rl_tank_bias_k`, `rl_ahu_band_shift_k`, and `rl_ahu_relax_k` hooks) by adding
verified OAT-gated morning arrival phase alignment (`H1b`: `final_step_lead_n=1`,
`final_step_oat_c=8.0`) alongside independently ablatable H1-H4 switches:

- H1 (`morning_phase_lead_h`): Shifts `05:00-06:00 AM` heating-only Hermite Smoothstep by 1-2 steps
  (5-10 min) so `input_q` applied at `05:50/05:55` reaches `comfort_low + margin` BY `06:00:00`
  (when `Simulator.execute_step_sim()` ticks to `06:00` and charges comfort regret).
- H1b (`final_step_lead_n`, `final_step_oat_c`): Production default (`lead_n=1`, `oat_c=8.0`)
  aligns only the final `05:55 AM` step (`observation_delay = 1`) toward `comfort_low + margin`
  when `OAT < 8.0 C` and `T >= comfort_low - 1.5`, without inflating earlier `05:00-05:50` gas.
- H2a (`ctrly_min_blend`): Blends group minimum zone temperature into `CtrlY` trigger check so a
  freezing corner room inside a mostly warm AHU is not starved until `05:00 AM`.
- H2b (`enable_cool_active_precharge`, `cool_precharge_oat_c`, `cool_precharge_gap_k`): Extends
  tank-boiler `05:00-06:00` active precharge to sub-10 C mornings with large thermal gap.
- H3 (`disable_mpc`): Ablation switch isolating 5-step MPC impact on warm/mild scenarios.
- H4 (`occ_guard_hours`, `occ_guard_margin_k`): Protects `06:00-06:30 AM` cold-slab transition
  when `mode` jumps `0 -> 1` and `slow_temperature < comfort_low - 0.5 K`.
"""
from __future__ import annotations

import importlib
import numpy as np

from nextgen_crown_v4 import NextGenCrownV4Policy
from nextgen_physics_base import NextGenSymmetricPhysicsPolicy


class NextGenCrownV5Candidate(NextGenCrownV4Policy):
    """NextGen Crown v4 with independent switches for H1-H4 experimental verification."""

    name = "nextgen_crown_v5_cand"

    DEFAULTS = dict(
        NextGenCrownV4Policy.DEFAULTS,
        # H1: Heating-only morning smoothstep phase alignment (0.0 = off, 1/12 = 5m, 2/12 = 10m)
        morning_phase_lead_h=0.0,
        # H2a: Corner-zone blend in CtrlY early-start trigger (0.0 = pure area-weighted mean)
        ctrly_min_blend=0.0,
        ctrly_min_blend_oat_c=5.0,
        # H2b: Gap-proportional active tank precharge on cool/cold mornings (OAT < 10 C)
        enable_cool_active_precharge=False,
        cool_precharge_oat_c=10.0,
        cool_precharge_gap_k=2.0,
        cool_precharge_slope=2.2,
        # H3: Ablation switch to test 5-step MPC impact on warm/mild scenarios
        disable_mpc=False,
        # H4: Early-morning cold-slab comfort guard after 06:00 AM mode=0->1 jump
        occ_guard_hours=0.0,
        occ_guard_margin_k=0.03,
        occ_guard_oat_c=16.0,
        # H1b: Final-step (05:55) targeted arrival bump without shifting full 05:00-06:00 ramp
        final_step_lead_n=0,
        final_step_full_range=False,
        final_step_cool=False,
        final_step_oat_c=999.0,
    )

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        if bool(self.parameters.get("disable_mpc", False)):
            return NextGenSymmetricPhysicsPolicy._plain_choice(
                self, group, temperature, drift, low, high, max_flow, outside, water
            )
        return super()._plain_choice(group, temperature, drift, low, high, max_flow, outside, water)

    def _apply_ctrly_morning_start(self, obs_arr, temperature, low, high, soon):
        blend = float(self.parameters.get("ctrly_min_blend", 0.0))
        if blend <= 1e-6 or float(self._cur_oat_c) >= float(self.parameters.get("ctrly_min_blend_oat_c", 5.0)):
            return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)

        # Evaluate trigger using blended (1-b)*mean + b*min per group while keeping Crown v4 cold-safe margin
        hr = float(self.plan_hour)
        if not np.isfinite(hr):
            self._ctrly_any_started = False
            return low
        remaining = (self.start_hour - hr) % 24.0
        window = float(self.parameters.get("y_window_hours", 4.5))
        is_weekday = self._is_confirmed_weekday(obs_arr)
        if (
            remaining > window
            or remaining <= 1e-6
            or not (is_weekday or soon)
            or (self.comfort_soon_index is not None and remaining <= 1.0 + 1e-3 and not soon)
        ):
            self._y_started = None
            self._ctrly_any_started = False
            return low

        if self._y_started is None:
            n_g = len(self.groups)
            self._y_started = np.zeros(n_g, dtype=bool)
            self._y_t0 = np.zeros(n_g, dtype=float)
            self._y_h = np.ones(n_g, dtype=float)

        out_g = self._group_outside_temps(obs_arr)
        margin = float(self.parameters.get("comfort_margin", 0.08))
        target_scalar = self.comfort_band[0] + margin
        max_lead_h = float(self.parameters.get("y_max_lead_hours", 3.5))
        cap = int(max_lead_h * 12.0) + 1
        y_safety = float(self.parameters.get("y_safety", 0.92))
        y_slack = float(self.parameters.get("y_slack_hours", 0.05)) + float(self.rl_precond_delta_h)
        arr_lead = max(0.0, float(self.parameters.get("arrival_lead_hours", 0.5)))
        use_hermite = bool(self.parameters.get("y_use_hermite", False))
        use_fallback = bool(self.parameters.get("y_coldstart_fallback", True))
        recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))

        if self._c3_enabled:
            w_arr = np.maximum(self._size_w_margin, 1.0) if self._cur_oat_c < 14.0 else self._size_w_margin
        else:
            w_arr = np.ones(self.n_zones, dtype=float)
        full = self.comfort_band[0] + margin * w_arr
        clamp = np.minimum(full, temperature + np.maximum((full - temperature) / recovery, 0.0))

        result = low.copy()
        for i, grp in enumerate(self.groups):
            if not grp.size:
                continue
            tg = self._gmean(temperature, i)
            if not np.isfinite(tg):
                continue
            tmin = float(np.nanmin(temperature[grp]))
            tg_trig = (1.0 - blend) * tg + blend * tmin if np.isfinite(tmin) else tg

            if not self._y_started[i]:
                if self._ctrly_ready(i):
                    lead_h = self._ctrly_lead_steps(i, tg_trig, out_g[i], target_scalar, cap) / 12.0
                    if (not soon) and lead_h <= 1.0:
                        lead_h = 0.0
                    eff_req = min(max_lead_h, max(0.0, y_safety * lead_h + y_slack))
                    if lead_h > 0.0 and eff_req > 1.0 and remaining <= eff_req:
                        self._y_started[i] = True
                        self._y_t0[i] = tg
                        self._y_h[i] = max(remaining - arr_lead, 1.0 / 12.0)
                elif use_fallback and is_weekday:
                    fb_lead_h = self._ctrly_coldstart_lead_hours(tg_trig, out_g[i], target_scalar)
                    if fb_lead_h > 0.0:
                        eff_req = min(max_lead_h, max(0.0, y_safety * fb_lead_h + y_slack))
                        if eff_req > 1.0 and remaining <= eff_req:
                            self._y_started[i] = True
                            self._y_t0[i] = tg
                            self._y_h[i] = max(remaining - arr_lead, 1.0 / 12.0)

            r = low[grp].copy()
            if self._y_started[i]:
                prog = float(np.clip(1.0 - (remaining - arr_lead) / max(self._y_h[i], 1.0 / 12.0), 0.0, 1.0))
                shaped = (3.0 * prog ** 2 - 2.0 * prog ** 3) if use_hermite else prog
                want = self._y_t0[i] + shaped * (full[grp] - self._y_t0[i])
                want = np.minimum(want, temperature[grp] + np.maximum((want - temperature[grp]) / recovery, 0.0))
                r = np.maximum(r, want)
                if arr_lead > 0.0:
                    lead_zone = remaining <= arr_lead * self._size_w_lead[grp]
                    r = np.where(lead_zone, np.maximum(r, clamp[grp]), r)

            result[grp] = np.minimum(high[grp] - 0.05, r)

        self._ctrly_any_started = bool(np.any(self._y_started))
        return result

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)

        # H1: Shift heating-only 05:00-06:00 AM Hermite smoothstep earlier by morning_phase_lead_h
        phase_lead = float(self.parameters.get("morning_phase_lead_h", 0.0))
        if phase_lead > 1e-6 and (not mode) and bool(self.plan_soon):
            hr = float(self.plan_hour)
            horizon = float(self.parameters.get("precondition_hours", 1.0))
            remaining = (self.start_hour - hr) % 24.0
            if np.isfinite(remaining) and horizon > 0.0 and (1e-6 < remaining <= horizon + 1e-6):
                eff_rem = max(0.0, remaining - phase_lead)
                prog = float(np.clip(1.0 - eff_rem / horizon, 0.0, 1.0))
                shaped = 3.0 * prog ** 2 - 2.0 * prog ** 3
                margin = float(self.parameters.get("comfort_margin", 0.08))
                desired = self.eco_band[0] + shaped * (self.comfort_band[0] - self.eco_band[0]) + margin
                recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))
                cold_zones = (
                    np.isfinite(temperature)
                    & np.isfinite(self.model_error)
                    & (self.model_error < 0.08)
                    & (temperature < self.comfort_band[0] + 0.08)
                    & (self.slow_temperature < self.comfort_band[0])
                )
                if np.any(cold_zones):
                    low = low.copy()
                    req = np.minimum(desired, temperature[cold_zones] + np.maximum((desired - temperature[cold_zones]) / recovery, 0.0))
                    low[cold_zones] = np.minimum(high[cold_zones] - 0.05, np.maximum(low[cold_zones], req))

        # H1b: Final-N-step arrival alignment at 05:55 so 06:00:00 tick does not penalize near-band zones
        lead_n = int(self.parameters.get("final_step_lead_n", 0))
        if (
            lead_n > 0
            and (not mode)
            and bool(self.plan_soon)
            and float(self._cur_oat_c) < float(self.parameters.get("final_step_oat_c", 999.0))
        ):
            hr = float(self.plan_hour)
            remaining = (self.start_hour - hr) % 24.0
            if np.isfinite(remaining) and 1e-6 < remaining <= float(lead_n) / 12.0 + 1e-4:
                margin = float(self.parameters.get("comfort_margin", 0.08))
                desired = self.comfort_band[0] + margin
                recovery = max(1.0, float(self.parameters.get("recovery_steps", 1.0)))
                full_rng = bool(self.parameters.get("final_step_full_range", False))
                floor_k = -100.0 if full_rng else (self.comfort_band[0] - 1.5)
                near_cold = (
                    np.isfinite(temperature)
                    & np.isfinite(self.model_error)
                    & (self.model_error < 0.08)
                    & (temperature >= floor_k)
                    & (temperature < desired)
                )
                if np.any(near_cold):
                    low = low.copy()
                    req = np.minimum(desired, temperature[near_cold] + np.maximum((desired - temperature[near_cold]) / recovery, 0.0))
                    low[near_cold] = np.minimum(high[near_cold] - 0.05, np.maximum(low[near_cold], req))
                if bool(self.parameters.get("final_step_cool", False)):
                    desired_hi = self.comfort_band[1] - margin
                    near_hot = (
                        np.isfinite(temperature)
                        & np.isfinite(self.model_error)
                        & (self.model_error < 0.08)
                        & (temperature > desired_hi)
                    )
                    if np.any(near_hot):
                        high = high.copy()
                        req_hi = np.maximum(desired_hi, temperature[near_hot] - np.maximum((temperature[near_hot] - desired_hi) / recovery, 0.0))
                        high[near_hot] = np.maximum(low[near_hot] + 0.05, np.minimum(high[near_hot], req_hi))

        # H4: Early-morning cold-slab guard right after 06:00 AM mode=0->1 jump
        guard_h = float(self.parameters.get("occ_guard_hours", 0.0))
        if (
            guard_h > 1e-6
            and mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and float(self._cur_oat_c) < float(self.parameters.get("occ_guard_oat_c", 16.0))
        ):
            elapsed = (float(self.plan_hour) - self.start_hour) % 24.0
            if np.isfinite(elapsed) and 0.0 <= elapsed < guard_h:
                gm = float(self.parameters.get("occ_guard_margin_k", 0.03))
                cold_slab = (
                    np.isfinite(temperature)
                    & np.isfinite(self.slow_temperature)
                    & (self.slow_temperature < self.comfort_band[0] - 0.5)
                    & (temperature < self.comfort_band[0] + 0.35)
                )
                if np.any(cold_slab):
                    low = low.copy()
                    low[cold_slab] = np.minimum(high[cold_slab] - 0.10, low[cold_slab] + gm)

        return low, high, mode

    def _water_target(self):
        target = float(super()._water_target())
        if (
            bool(self.parameters.get("enable_cool_active_precharge", False))
            and self.plan_soon
            and not self.plan_mode
            and self._is_tank_boiler is not False
            and self._cur_oat_c < float(self.parameters.get("cool_precharge_oat_c", 10.0))
        ):
            gap = float(self.comfort_band[0] - self._cur_min_zone_k)
            if gap > float(self.parameters.get("cool_precharge_gap_k", 2.0)):
                slope = float(self.parameters.get("cool_precharge_slope", 2.2))
                precharge_k = float(np.clip(318.0 + slope * gap, 320.0, 345.0))
                if precharge_k > target:
                    target = precharge_k
                    self.held_water_target = target
                    self._prev_water_cmd = target
        return target


class NextGenCrownV5Policy(NextGenCrownV5Candidate):
    """Production NextGen Crown v5 (`Crown v4` + OAT-gated `H1b` 05:55 phase alignment & `SMDP v4` hooks)."""

    name = "nextgen_crown_v5"
    DEFAULTS = dict(
        NextGenCrownV5Candidate.DEFAULTS,
        final_step_lead_n=1,
        final_step_oat_c=8.0,
    )


class CrownV5_H1Phase5m(NextGenCrownV5Candidate):
    name = "crown_v5_h1_phase5m"
    DEFAULTS = dict(NextGenCrownV5Candidate.DEFAULTS, morning_phase_lead_h=1.0 / 12.0)


class CrownV5_PlusH2bCoolPrecharge(NextGenCrownV5Policy):
    name = "crown_v5_h1b_plus_h2b"
    DEFAULTS = dict(
        NextGenCrownV5Policy.DEFAULTS,
        enable_cool_active_precharge=True,
        cool_precharge_oat_c=10.0,
        cool_precharge_gap_k=2.0,
    )


class CrownV5_PlusH4OccGuard(NextGenCrownV5Policy):
    name = "crown_v5_h1b_plus_h4"
    DEFAULTS = dict(
        NextGenCrownV5Policy.DEFAULTS,
        occ_guard_hours=0.5,
        occ_guard_margin_k=0.03,
        occ_guard_oat_c=12.0,
    )


CROWN_V5_REGISTRY = {
    "crown_v4_anchor": NextGenCrownV4Policy,
    "nextgen_crown_v5": NextGenCrownV5Policy,
    "crown_v5_h1_phase5m": CrownV5_H1Phase5m,
    "crown_v5_h1b_plus_h2b": CrownV5_PlusH2bCoolPrecharge,
    "crown_v5_h1b_plus_h4": CrownV5_PlusH4OccGuard,
}


def __getattr__(name: str):
    """Lazily expose `CrownV5HierarchicalRLPolicy` / `NextGenCrownV5PPOCandidate` without circular import."""
    if name in ("CrownV5HierarchicalRLPolicy", "NextGenCrownV5PPOCandidate"):
        mod = importlib.import_module("hierarchical_residual_ppo")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
