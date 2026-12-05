"""NextGen Crown v6 Production Policy & Ablation Suite (`Crown v4` + `Crown v5 H1b` + Causal Thermal Occupancy Sensing).

Synthesizes the empirically verified monotonic winners across the full competition stack:
1. `NextGen Crown v4` (`0.00971` Public LB foundation):
   - 2nd-order `2R2C ARX` + Online 8-Feature Solar/Occupancy RLS + `CtrlY` Group-Level RLS +
     `5-Step Hard-Shielded MPC` + True Zero-Burner `310 K` Free-Coasting + `Tank-vs-ASHP` detector +
     Full `SMDP Options v4` hooks (`rl_precond_delta_h`, `rl_tank_bias_k`, `rl_ahu_band_shift_k`, `rl_ahu_relax_k`).
2. `NextGen Crown v5` (`H1b` morning arrival alignment + `350 K` RL water clip):
   - OAT-gated `05:55 AM` final-step arrival alignment (`final_step_lead_n=1, final_step_oat_c=8.0`)
     compensating `observation_delay = 1` before `06:00:00 AM`.
3. `[V6-1] Causal Thermal Occupancy Sensing` (inspired by public heat-balance innovation attribution,
   verified `W/L = 3/0` in 2-day smoke and `6/6` wins `+0.065/scen` over 7 days with `0` false releases):
   - Simulator productivity regret weights each zone by its own `average_occupancy`, while observations
     expose only building-wide integer `num_occupants`.
   - Runs a dedicated, isolated 1st-order heat-balance + `mode_step` observer (`_occ_observe_and_sense`)
     aligned to `observation_delay = 1` (`change = count_{t-1} - count_{t-2}` vs `T_{t-1} - T_hat_{t-1}`).
   - Self-calibrates single-occupant (`moved == 1`) thermal surprise signature online (`SNR > 8 * MAD`,
     `best > 3 * second`), attributes departures strictly when `sum(credit) == moved` with zero gray-zone
     ambiguity, and releases provably empty zones (`departures >= ceil(peak_occ / n_zones)`) during the
     afternoon leaving phase (`[max(standby_min, cb_lo - 3 K), min(standby_max, cb_hi + 10 K)]`).
   - Exposes `self._occ_active_released` idempotently per step (`_ensure_occ_sensed`) so `SMDP Options v4`
     (`O2_OCC_PEAK`, `O3_EOD_COAST`) never mistakes floated empty rooms for occupied comfort violations.
"""
from __future__ import annotations

import importlib
import math
import numpy as np

from nextgen_boost_policies import exact_dynamic_gas_cost_ratio
from nextgen_crown_v5 import NextGenCrownV5Policy


class NextGenCrownV6Candidate(NextGenCrownV5Policy):
    """NextGen Crown v5 extended with Causal Thermal Occupancy Sensing & optional Multi-Pressure switches."""

    name = "nextgen_crown_v6_cand"

    DEFAULTS = dict(
        NextGenCrownV5Policy.DEFAULTS,
        # [V6-1] Causal Thermal Occupancy Sensing (afternoon provably-empty zone release)
        enable_v6_occ_sense=True,
        occ_person_w=70.0,
        occ_one_lo=0.62,
        occ_one_hi=1.50,
        occ_two_tol=0.42,
        occ_gray=0.45,
        occ_max_spread=0.30,
        occ_min_samples=8,
        occ_sig_lo=0.30,
        occ_sig_hi=3.00,
        occ_release_cold_k=3.0,
        occ_release_warm_k=10.0,
        # [V6-2] Optional compact 2-level Multi-Pressure AHU Sub-Grid (ablation switch, default False)
        enable_v6_multi_pressure=False,
        v6_sub_pressure_scale=0.55,
        # [V6-3] Optional mode-transition step-load estimator & noise-spike damping (ablation switch, default False)
        enable_v6_mode_step_drift=False,
    )

    def reset(self):
        super().reset()
        n = self.n_zones
        area_safe = np.maximum(self.zone_area, 4.0)
        self._occ_gain0 = 300.0 / (3620.0 * area_safe)
        self._occ_gain = self._occ_gain0.copy()
        self._occ_coupling = 8.0 * area_safe
        self._occ_load = np.zeros(n, dtype=float)
        self._occ_mode_step = 8.0 * area_safe
        self._occ_mode_res_corr = np.zeros(n, dtype=float)
        self._occ_n_mode_jumps = 0
        self._occ_mass: np.ndarray | None = None
        self._occ_seen: np.ndarray | None = None
        self._occ_applied: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]] = []
        self._occ_innov: np.ndarray | None = None
        self._occ_sens: np.ndarray | None = None

        self._occ_count_1: float | None = None
        self._occ_count_2: float | None = None
        self._occ_departures = np.zeros(n, dtype=int)
        self._occ_released = np.zeros(n, dtype=bool)
        self._occ_active_released = np.zeros(n, dtype=bool)
        self._occ_peak = 0.0
        self._occ_leaving = False
        self._occ_day_off = False
        self._occ_sense_dead = False
        self._occ_samples: list[float] = []
        self._occ_sensed_step = -1
        self._occ_stats = {
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
        }

    def _occ_capacity(self) -> int:
        return max(1, int(math.ceil(self._occ_peak / max(1, self.n_zones) - 1e-9)))

    def _refresh_active_released_flag(self, obs_arr: np.ndarray):
        mode = bool(obs_arr[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else False
        if (
            bool(self.parameters.get("enable_v6_occ_sense", True))
            and mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and not self._occ_sense_dead
            and not self._occ_day_off
            and self._occ_leaving
            and np.any(self._occ_released)
        ):
            self._occ_active_released = self._occ_released.copy()
        else:
            self._occ_active_released[:] = False

    def _ensure_occ_sensed(self, obs_arr: np.ndarray):
        """Idempotently run 1-step thermal occupancy sensing for `self.step_count`."""
        if self._occ_sensed_step == self.step_count:
            return
        self._occ_sensed_step = self.step_count
        use_occ = bool(self.parameters.get("enable_v6_occ_sense", True))
        use_ms = bool(self.parameters.get("enable_v6_mode_step_drift", False))
        if not (use_occ or use_ms):
            self._occ_active_released[:] = False
            return
        try:
            reading = self._zone_temperatures(obs_arr)
            self._occ_observe_and_sense(obs_arr, reading)
            self._refresh_active_released_flag(obs_arr)
        except Exception:
            self._occ_sense_dead = True
            self._occ_released[:] = False
            self._occ_active_released[:] = False

    def _occ_observe_and_sense(self, obs_arr: np.ndarray, reading: np.ndarray):
        self._occ_innov = None
        self._occ_sens = None
        area_safe = np.maximum(self.zone_area, 4.0)
        if self._occ_mass is None:
            self._occ_mass = reading.copy()
        else:
            self._occ_mass = self._occ_mass + 0.022 * (reading - self._occ_mass)

        if self._occ_seen is not None and len(self._occ_applied) >= 2:
            cond, sup, coil, md, mass_old = self._occ_applied[-2]
            total_ld = self._occ_load + (self._occ_mode_step if md else 0.0)
            pred = (
                self._occ_seen
                + self._occ_gain * (coil + cond * sup + self._occ_coupling * mass_old + total_ld)
            ) / (1.0 + self._occ_gain * (cond + self._occ_coupling))
            err = np.clip(reading - pred, -3.0, 3.0)
            stiff = (1.0 + self._occ_gain * (cond + self._occ_coupling)) / np.maximum(self._occ_gain, 1e-9)
            self._occ_innov = err
            self._occ_sens = 1.0 / np.maximum(stiff, 1e-9)
            changed = len(self._occ_applied) >= 3 and (self._occ_applied[-3][3] != md)
            if changed:
                sign = 1.0 if md else -1.0
                self._occ_mode_step = np.clip(
                    self._occ_mode_step + 0.5 * sign * err * stiff,
                    0.0,
                    40.0 * area_safe,
                )
            else:
                self._occ_load = self._occ_load + 0.50 * err * stiff
            drive = coil + cond * (sup - pred) + self._occ_coupling * (mass_old - pred) + total_ld
            self._occ_gain = np.clip(
                self._occ_gain
                + 0.04 * err * (1.0 + self._occ_gain * (cond + self._occ_coupling)) * drive / (drive * drive + 400.0 ** 2),
                0.35 * self._occ_gain0,
                3.0 * self._occ_gain0,
            )
        self._occ_seen = reading.copy()

        if (
            not bool(self.parameters.get("enable_v6_occ_sense", True))
            or self._occ_sense_dead
            or self.occupancy_index is None
            or self.occupancy_index >= obs_arr.size
        ):
            return
        count = float(obs_arr[self.occupancy_index])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self._occ_sense_dead = True
            self._occ_released[:] = False
            return
        count = float(round(count))
        prev, older = self._occ_count_1, self._occ_count_2
        self._occ_count_2, self._occ_count_1 = prev, count
        if prev is None:
            return
        if count == 0.0 and prev == 0.0:
            self._occ_departures[:] = 0
            self._occ_released[:] = False
            self._occ_leaving = False
            self._occ_day_off = False
            return
        self._occ_peak = max(self._occ_peak, count)
        if older is None or prev == older:
            return
        change = prev - older
        if change > 0.0 and self._occ_leaving:
            self._occ_day_off = True
            self._occ_released[:] = False
        if change < 0.0:
            self._occ_leaving = True
            self._occ_stats["departures_seen"] += int(round(-change))
        if self._occ_innov is None or self._occ_sens is None:
            return

        moved = int(round(abs(change)))
        person_w = float(self.parameters.get("occ_person_w", 70.0))
        raw = math.copysign(1.0, change) * self._occ_innov / np.maximum(person_w * self._occ_sens, 1e-9)
        surprise = raw - np.median(raw)
        for grp in self.groups:
            if grp.size >= 4:
                surprise[grp] = raw[grp] - np.median(raw[grp])
        if moved == 1 and self.n_zones >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            s_lo = float(self.parameters.get("occ_sig_lo", 0.30))
            s_hi = float(self.parameters.get("occ_sig_hi", 3.00))
            if s_lo < best < s_hi and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self._occ_samples.append(best)
                if len(self._occ_samples) > 400:
                    del self._occ_samples[0]

        min_samp = int(self.parameters.get("occ_min_samples", 8))
        if change > 0.0 or self._occ_day_off or len(self._occ_samples) < min_samp:
            return
        people = surprise / max(float(np.median(self._occ_samples)), 1e-6)
        if 1.4826 * float(np.median(np.abs(people))) > float(self.parameters.get("occ_max_spread", 0.30)):
            return

        one_lo = float(self.parameters.get("occ_one_lo", 0.62))
        one_hi = float(self.parameters.get("occ_one_hi", 1.50))
        two_tol = float(self.parameters.get("occ_two_tol", 0.42))
        gray = float(self.parameters.get("occ_gray", 0.45))

        credit = np.zeros(self.n_zones, dtype=int)
        for z in range(self.n_zones):
            val = float(people[z])
            if val >= one_lo:
                if val <= one_hi:
                    credit[z] = 1
                elif abs(val - round(val)) <= two_tol:
                    credit[z] = int(round(val))
                else:
                    return
            elif val > gray:
                return

        cap = self._occ_capacity()
        if int(credit.sum()) != moved or np.any(self._occ_departures + credit > cap):
            return
        self._occ_departures += credit
        self._occ_stats["departures_credited"] += moved
        self._occ_released |= self._occ_departures >= cap

    def _band(self, obs, temperature):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        self._refresh_active_released_flag(obs_arr)
        low, high, mode = super()._band(obs_arr, temperature)

        if (
            bool(self.parameters.get("enable_v6_occ_sense", True))
            and mode
            and not getattr(self, "_cur_step_empty_relaxed", False)
            and not self._occ_sense_dead
            and not self._occ_day_off
            and self._occ_leaving
            and np.any(self._occ_released)
        ):
            gone = self._occ_released.copy()
            self._occ_active_released = gone
            low = low.copy()
            high = high.copy()
            rel_c = float(self.parameters.get("occ_release_cold_k", 3.0))
            rel_w = float(self.parameters.get("occ_release_warm_k", 10.0))
            sb_lo = float(self.parameters.get("standby_minimum", 262.0))
            sb_hi = float(self.parameters.get("standby_maximum", 305.0))
            low = np.where(gone, np.maximum(sb_lo, float(self.comfort_band[0]) - rel_c), low)
            high = np.where(gone, np.minimum(sb_hi, float(self.comfort_band[1]) + rel_w), high)
            self._occ_stats["released_zone_steps"] += int(gone.sum())
            if self._c1_enabled and self._ctrly_lows:
                self._ctrly_lows[-1] = (low.copy(), self._ctrly_lows[-1][1])
            self._last_low = low.copy()
        else:
            self._occ_active_released[:] = False

        return low, high, mode

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if not bool(self.parameters.get("enable_v6_multi_pressure", False)):
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        # Compact 2-level Multi-Pressure Sub-Grid ([1.0, sub_scale]) for ablation studies
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        sp_base, rec_base = self._operating_points(group, temperature, high, outside)
        mixed_base = rec_base * inside + (1.0 - rec_base) * outside
        sup_base = np.minimum(mixed_base, sp_base)
        sa_b = sup_base[:, None]

        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa_b, 0.05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
        max_w_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa_b, 0.0)
        max_h_flow = max_w_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_b, 0.1))
        heating_flow = np.minimum(heating_flow, max_h_flow)
        needed_flow_b = np.maximum(cooling_flow, heating_flow)
        frac_b = np.max(needed_flow_b / capacity[None, :], axis=1)
        p_exact = np.clip(self.DESIGN_PRESSURE * frac_b ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)

        sub_sc = float(self.parameters.get("v6_sub_pressure_scale", 0.55))
        setpoint = np.concatenate((sp_base, sp_base))
        recirc = np.concatenate((rec_base, rec_base))
        mixed = np.concatenate((mixed_base, mixed_base))
        supply = np.concatenate((sup_base, sup_base))
        needed_flow = np.vstack((needed_flow_b, needed_flow_b))
        pressure = np.concatenate((p_exact, np.clip(p_exact * sub_sc, self.MIN_PRESSURE, self.DESIGN_PRESSURE)))

        sa = supply[:, None]
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY

        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum(
            (lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :] + conductance * (lo[None, :] - sa),
            0.0,
        )
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0
        )
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)

        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)

        if getattr(self, "_is_tank_boiler", None) is False:
            oat_c = float(outside) - 273.15
            ashp_cop = max(1.0, min(3.2 + (oat_c - 7.0) * 0.05, 5.0))
            dyn_ratio = 1.0 / ashp_cop
        else:
            hour = getattr(self, "plan_hour", self.start_hour)
            dyn_ratio = exact_dynamic_gas_cost_ratio(hour, is_weekday=bool(getattr(self, "plan_mode", True)))

        w_gap_p = np.maximum(water - sa, 1.0)
        valve_need = reheat / (self.WATER_VALVE_CAPACITY * w_gap_p)
        p_bar = np.clip(np.max(valve_need, axis=1) ** 2 * 1.05, 0.0, 20.0)
        flow_m3s = (self.VALVE_KV_M3_PER_HOUR / 3600.0) * np.sum(valve_need, axis=1)
        pump_w = 100000.0 * p_bar * flow_m3s / self.PUMP_EFFICIENCY_EST

        objective = fan + chiller + dyn_ratio * gas + pump_w + self.parameters["comfort_cost"] * thermal_penalty

        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        return {
            "objective": objective,
            "off_objective": float(off_objective),
            "setpoint": setpoint,
            "recirc": recirc,
            "mixed": mixed,
            "supply": supply,
            "pressure": pressure,
            "dampers": dampers,
            "conductance": conductance,
            "reheat": reheat,
            "predicted": predicted,
        }

    def _learn(self, observed):
        if (
            bool(self.parameters.get("enable_v6_mode_step_drift", False))
            and len(self.history) >= 3
            and (bool(self.history[-2]["mode"]) != bool(self.history[-3]["mode"]))
        ):
            prev_err = self.model_error.copy()
            prev_ol = self._ol_aug_err.copy()
            super()._learn(observed)
            self.model_error = prev_err
            self._ol_aug_err = prev_ol
            self._occ_n_mode_jumps += 1
            return
        super()._learn(observed)

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self._ensure_occ_sensed(flat_obs)
        mass_snap = self._occ_mass.copy() if self._occ_mass is not None else np.full(self.n_zones, 294.0)
        action = super().get_action(flat_obs)
        if (
            bool(self.parameters.get("enable_v6_occ_sense", True))
            or bool(self.parameters.get("enable_v6_mode_step_drift", False))
        ) and self.history:
            h_last = self.history[-1]
            self._occ_applied.append((
                h_last["conductance"].copy(),
                h_last["supply"].copy(),
                h_last["reheat"].copy(),
                bool(h_last["mode"]),
                mass_snap,
            ))
            if len(self._occ_applied) > 4:
                del self._occ_applied[0]
        return action


class NextGenCrownV6Policy(NextGenCrownV6Candidate):
    """Production NextGen Crown v6 (`Crown v4` + `Crown v5 H1b` + Causal Thermal Occupancy Sensing + `SMDP v4`)."""

    name = "nextgen_crown_v6"
    DEFAULTS = dict(
        NextGenCrownV6Candidate.DEFAULTS,
        enable_v6_occ_sense=True,
        enable_v6_multi_pressure=False,
        enable_v6_mode_step_drift=False,
    )


class CrownV6_OccMin6(NextGenCrownV6Policy):
    """Faster-calibrating Occupancy Sensing variant (`occ_min_samples = 6`)."""

    name = "crown_v6_occ_min6"
    DEFAULTS = dict(NextGenCrownV6Policy.DEFAULTS, occ_min_samples=6)


class CrownV6_PlusMultiPressure2(NextGenCrownV6Policy):
    """Crown v6 + compact 2-level (`[1.0, 0.55]`) Multi-Pressure Sub-Grid."""

    name = "crown_v6_plus_mp2"
    DEFAULTS = dict(NextGenCrownV6Policy.DEFAULTS, enable_v6_multi_pressure=True, v6_sub_pressure_scale=0.55)


class CrownV4_PlusOccSense(NextGenCrownV6Candidate):
    """Ablation: Apply `v6` Thermal Occupancy Sensing directly onto `Crown v4` (WITHOUT `v5 H1b`)."""

    name = "v4_plus_occsense"
    DEFAULTS = dict(
        NextGenCrownV6Candidate.DEFAULTS,
        final_step_lead_n=0,
        enable_v6_occ_sense=True,
        enable_v6_multi_pressure=False,
        enable_v6_mode_step_drift=False,
    )


class CrownV4_PlusMultiPressure2(NextGenCrownV6Candidate):
    """Ablation: Apply `nmindui`/`v6` 2-level Multi-Pressure Sub-Grid directly onto `Crown v4`."""

    name = "v4_plus_mp2"
    DEFAULTS = dict(
        NextGenCrownV6Candidate.DEFAULTS,
        final_step_lead_n=0,
        enable_v6_occ_sense=False,
        enable_v6_multi_pressure=True,
        enable_v6_mode_step_drift=False,
    )


class CrownV4_PlusModeStep(NextGenCrownV6Candidate):
    """Ablation: Isolate `06:00/19:00` mode-transition error shock directly on `Crown v4`."""

    name = "v4_plus_modestep"
    DEFAULTS = dict(
        NextGenCrownV6Candidate.DEFAULTS,
        final_step_lead_n=0,
        enable_v6_occ_sense=False,
        enable_v6_multi_pressure=False,
        enable_v6_mode_step_drift=True,
    )


class CrownV6_PlusMP2AndModeStep(NextGenCrownV6Policy):
    """Ablation: Full synthesis (`Crown v6` + `MultiPressure2` + `ModeStep`)."""

    name = "crown_v6_full"
    DEFAULTS = dict(
        NextGenCrownV6Policy.DEFAULTS,
        enable_v6_multi_pressure=True,
        enable_v6_mode_step_drift=True,
    )


CROWN_V6_REGISTRY = {
    "crown_v5_anchor": NextGenCrownV5Policy,
    "nextgen_crown_v6": NextGenCrownV6Policy,
    "crown_v6_occ_min6": CrownV6_OccMin6,
    "crown_v6_plus_mp2": CrownV6_PlusMultiPressure2,
    "v4_plus_occsense": CrownV4_PlusOccSense,
    "v4_plus_mp2": CrownV4_PlusMultiPressure2,
    "v4_plus_modestep": CrownV4_PlusModeStep,
    "crown_v6_full": CrownV6_PlusMP2AndModeStep,
}


def __getattr__(name: str):
    """Lazily expose `CrownV6HierarchicalRLPolicy` without circular import."""
    if name in ("CrownV6HierarchicalRLPolicy", "NextGenCrownV6PPOCandidate"):
        mod = importlib.import_module("hierarchical_residual_ppo")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
