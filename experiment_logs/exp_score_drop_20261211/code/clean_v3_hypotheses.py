"""CleanV3Policy: three targeted physics extensions on top of NextGenCrownV6Policy."""
from __future__ import annotations

import math
import numpy as np

from nextgen_boost_policies import exact_dynamic_gas_cost_ratio
from nextgen_crown_v6 import NextGenCrownV6Policy


class CleanV3Policy(NextGenCrownV6Policy):
    """Extends Crown v6 with multi-person occupancy sensing, heating airflow return, and OAT preconditioning."""

    name = "clean_v3_hypotheses"
    DEFAULTS = dict(
        NextGenCrownV6Policy.DEFAULTS,
        enable_h1_multi_occ=False,
        h1_occ_min_samples=4,
        h1_multi_sep=2.2,
        enable_h3_flow_return=False,
        h3_flow_weight=1.0,
        enable_h4_adaptive_precond=False,
        h4_lead_warm_h=0.15,
        h4_lead_cold_h=0.35,
        h4_coldstart_min_h=1.05,
    )

    def __init__(self, building_meta_data, action_spec, **kwargs):
        extra = {}
        base_kw = {}
        for k, v in kwargs.items():
            if k in self.DEFAULTS and k not in NextGenCrownV6Policy.DEFAULTS:
                extra[k] = v
            else:
                base_kw[k] = v
        super().__init__(building_meta_data=building_meta_data, action_spec=action_spec, **base_kw)
        self.parameters.update(extra)

    def _occ_observe_and_sense(self, obs_arr, reading):
        """H1: allow 4-sample warmup and calibrate/credit multi-person moves (2..8 people)."""
        enabled = bool(self.parameters.get("enable_h1_multi_occ", False))
        before = int(self._occ_stats["departures_credited"])
        prev, older = self._occ_count_1, self._occ_count_2
        old_min = self.parameters.get("occ_min_samples")
        if enabled:
            self.parameters["occ_min_samples"] = int(self.parameters.get("h1_occ_min_samples", 4))
        try:
            super()._occ_observe_and_sense(obs_arr, reading)
        finally:
            if enabled:
                if old_min is None:
                    self.parameters.pop("occ_min_samples", None)
                else:
                    self.parameters["occ_min_samples"] = old_min

        if not enabled or self._occ_innov is None or self._occ_sens is None or self._occ_sense_dead or self._occ_day_off:
            return
        if prev is None or older is None or prev == older:
            return

        change = prev - older
        moved = int(round(abs(change)))
        person_w = float(self.parameters.get("occ_person_w", 70.0))
        raw = math.copysign(1.0, change) * self._occ_innov / np.maximum(person_w * self._occ_sens, 1e-9)
        surprise = raw - np.median(raw)
        for grp in self.groups:
            if grp.size >= 4:
                surprise[grp] = raw[grp] - np.median(raw[grp])
        spread = 1.4826 * float(np.median(np.abs(surprise)))

        # Learn per-person thermal signature from clean multi-person transitions.
        n = self.n_zones
        if 2 <= moved <= min(8, max(2, n // 4)):
            order = np.argsort(surprise)
            top = surprise[order[-moved:]]
            runner = surprise[order[-moved - 1]]
            sig_lo = float(self.parameters.get("occ_sig_lo", 0.30))
            sig_hi = float(self.parameters.get("occ_sig_hi", 3.0))
            sep = float(self.parameters.get("h1_multi_sep", 2.2))
            if np.all((top > sig_lo) & (top < sig_hi)) and np.min(top) > max(5.0 * spread, sep * max(float(runner), 0.0)):
                self._occ_samples.append(float(np.median(top)))
                del self._occ_samples[:-400]

        min_samples = int(self.parameters.get("h1_occ_min_samples", 4))
        if change >= 0 or moved < 2 or int(self._occ_stats["departures_credited"]) != before or len(self._occ_samples) < min_samples:
            return

        people = surprise / max(float(np.median(self._occ_samples)), 1e-6)
        mad_p = 1.4826 * float(np.median(np.abs(people)))
        cap = self._occ_capacity()
        if mad_p > 0.22 or bool(np.any(people > 1.45)):
            return

        lo_thr = 0.88 if cap == 1 else 0.80
        sep_mult = 2.6 if cap == 1 else 2.0
        clear = (people >= lo_thr) & (people <= 1.38) & (self._occ_departures < cap)
        selected = people[clear]
        unselected = people[~clear]
        max_unsel = float(np.max(unselected)) if unselected.size else 0.0
        if 1 <= selected.size <= moved and float(np.min(selected)) > max(lo_thr, sep_mult * max(max_unsel, 0.0)):
            self._occ_departures[clear] += 1
            self._occ_stats["departures_credited"] += int(selected.size)
            self._occ_released |= self._occ_departures >= cap

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        """H3: weight AHU return-air temperature by airflow on heating steps; H4: fix weekday gas check."""
        h3 = bool(self.parameters.get("enable_h3_flow_return", False))
        if not h3:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        t = temperature[group]
        d = free[group]
        lo = low[group]
        hi = high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        cool = np.maximum(t + d - hi, 0) * 1000.0 / response
        heat = np.maximum(lo - t - d, 0) * 1000.0 / response
        if not bool(np.any(heat > 1e-6)):
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        area = self.zone_area[group]
        inside_area = float(np.dot(area, t) / max(float(area.sum()), 1e-9))
        setpoint, recirc = self._operating_points(group, temperature, high, outside, inside=inside_area)
        sa0 = np.minimum(recirc * inside_area + (1.0 - recirc) * outside, setpoint)[:, None]
        water_gap0 = np.maximum(water - sa0, 0.0)
        max_heat = self._max_water_cap * water_gap0
        heating_flow = np.minimum(
            heat[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5)),
            max_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa0, 0.1)),
        )
        needed = np.maximum(
            cool[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa0, 0.05)),
            heating_flow,
        )
        pressure = np.clip(
            self.DESIGN_PRESSURE * np.max(needed / capacity[None, :], axis=1) ** 2,
            self.MIN_PRESSURE,
            self.DESIGN_PRESSURE,
        )

        # Pass 2: recompute mixed return air using provisional zone airflows.
        w = float(self.parameters.get("h3_flow_weight", 1.0))
        provisional = np.sqrt(pressure / self.DESIGN_PRESSURE)[:, None] * capacity[None, :]
        damp = np.clip(needed / np.maximum(provisional, 1e-9), self.MIN_DAMPER, 1.0)
        fl = damp * provisional
        inside_flow = (fl @ t) / np.maximum(fl.sum(axis=1), 1e-9)
        inside_eff = (1 - w) * inside_area + w * inside_flow
        mixed = recirc * inside_eff + (1 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        water_gap = np.maximum(water - sa, 0)
        max_water_heat = self._max_water_cap * water_gap
        heating_flow2 = np.minimum(
            heat[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5)),
            max_water_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)),
        )
        needed = np.maximum(
            cool[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05)),
            heating_flow2,
        )
        pressure = np.clip(
            self.DESIGN_PRESSURE * np.max(needed / capacity[None, :], axis=1) ** 2,
            self.MIN_PRESSURE,
            self.DESIGN_PRESSURE,
        )

        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        cap_pr = capacity[None, :] * pressure_ratio[:, None]
        dampers = np.clip(needed / np.maximum(cap_pr, 1e-9), self.MIN_DAMPER, 1.0)
        flow = dampers * cap_pr
        conductance = flow * self.AIR_CAPACITY
        wanted = np.maximum(
            (lo[None, :] - (t + d)[None, :]) * 1000 / response[None, :] + conductance * (lo[None, :] - sa),
            0,
        )
        reheat = np.minimum(
            wanted,
            np.minimum(conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0), max_water_heat),
        )
        rm = response[None, :] * 0.001
        predicted = ((t + d)[None, :] + rm * (conductance * sa + reheat)) / (1 + rm * conductance)
        violation = np.maximum(lo[None, :] - predicted, 0) + np.maximum(predicted - hi[None, :], 0)
        thermal_penalty = np.sum(violation + 2 * violation ** 2, axis=1)

        total = flow.sum(axis=1)
        fan = total * pressure * (2 - recirc) / 0.9
        chiller = total * self.AIR_CAPACITY * np.maximum(mixed - supply, 0) / 3.5
        gas = reheat.sum(axis=1)
        if getattr(self, "_is_tank_boiler", None) is False:
            oat = float(outside) - 273.15
            dyn_ratio = 1 / max(1.0, min(3.2 + (oat - 7) * 0.05, 5.0))
        else:
            if bool(self.parameters.get("enable_h4_adaptive_precond", False)):
                weekday = bool(
                    self._is_confirmed_weekday(getattr(self, "_last_obs_arr", None))
                    and not getattr(self, "_cur_step_empty_relaxed", False)
                )
            else:
                weekday = bool(getattr(self, "plan_mode", True))
            dyn_ratio = exact_dynamic_gas_cost_ratio(getattr(self, "plan_hour", self.start_hour), is_weekday=weekday)

        valve = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_gap, 1))
        pbar = np.clip(np.max(valve, axis=1) ** 2 * 1.05, 0, 20)
        pump_w = self._pump_power_scale * pbar * valve.sum(axis=1)
        cc = float(self.parameters["comfort_cost"])
        objective = fan + chiller + dyn_ratio * gas + pump_w + cc * thermal_penalty
        off = np.maximum(lo - (t + d), 0) + np.maximum((t + d) - hi, 0)
        off_objective = cc * float(np.sum(off + 2 * off ** 2))
        return {
            "objective": objective,
            "off_objective": off_objective,
            "setpoint": setpoint,
            "recirc": recirc,
            "mixed": mixed,
            "supply": supply,
            "pressure": pressure,
            "dampers": dampers,
            "flow": flow,
            "conductance": conductance,
            "reheat": reheat,
            "predicted": predicted,
            "thermal_penalty": thermal_penalty,
            "fan": fan,
            "chiller": chiller,
            "gas": gas,
            "pump_w": pump_w,
        }

    def _apply_ctrly_morning_start(self, obs_arr, temperature, low, high, soon):
        """H4: scale morning preconditioning lead time smoothly with outside air temperature."""
        if not bool(self.parameters.get("enable_h4_adaptive_precond", False)):
            return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)

        alpha = float(np.clip((5.0 - float(self._cur_oat_c)) / 20.0, 0.0, 1.0))
        lead = (1 - alpha) * float(self.parameters.get("h4_lead_warm_h", 0.15)) + alpha * float(
            self.parameters.get("h4_lead_cold_h", 0.35)
        )
        old_lead = self.parameters.get("arrival_lead_hours")
        old_cold = self.parameters.get("y_coldstart_min_lead_h")
        self.parameters["arrival_lead_hours"] = lead
        self.parameters["y_coldstart_min_lead_h"] = float(self.parameters.get("h4_coldstart_min_h", 1.05))
        try:
            return super()._apply_ctrly_morning_start(obs_arr, temperature, low, high, soon)
        finally:
            if old_lead is None:
                self.parameters.pop("arrival_lead_hours", None)
            else:
                self.parameters["arrival_lead_hours"] = old_lead
            if old_cold is None:
                self.parameters.pop("y_coldstart_min_lead_h", None)
            else:
                self.parameters["y_coldstart_min_lead_h"] = old_cold

    def get_action(self, obs):
        flat = np.asarray(obs, dtype=float).reshape(-1)
        assert np.all(np.isfinite(flat))
        self._last_obs_arr = flat
        action = super().get_action(flat)
        spec = self.action_spec["continuous_action"]
        cont = np.asarray(action["continuous_action"], dtype=np.float32)
        assert np.all(np.isfinite(cont))
        lo = np.asarray(getattr(spec, "low", getattr(spec, "minimum", cont)), dtype=np.float32)
        hi = np.asarray(getattr(spec, "high", getattr(spec, "maximum", cont)), dtype=np.float32)
        action["continuous_action"] = np.clip(cont, lo, hi).astype(np.float32)
        return action
