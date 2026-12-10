"""Clean-slate causal world-model HVAC dispatch policy.

Uses only NumPy and deterministic analytical updates; no inherited policy code.
"""
from __future__ import annotations

import math
import re
import numpy as np


# Compact global tuning surface (eight parameters).
_ALPHA_OCC = 0.35
_TAU_REL = 0.88
_TAU_REV = 0.35
_ETA = 0.08
_LAMBDA_C = 0.25
_OCC_FLOOR = 0.25
_REL_MARGIN = 1.0
_AIR_C = 1207.2


class CleanSlateWMDispatchPolicy:
    """Causal thermal model, Bayesian room-occupancy belief, closed-form dispatch."""

    name = "clean_slate_wm_dispatch"

    def __init__(self, building_meta_data, action_spec, **kwargs):
        self.metadata = dict(building_meta_data or {})
        self.action_spec = action_spec
        self.kwargs = dict(kwargs)
        self.field_index = dict(self.metadata.get("observation_index_map", {}))
        if not self.field_index:
            self.field_index = dict(self.metadata.get("field_index", {}))
        names = self.metadata.get("observation_field_names", [])
        for i, name in enumerate(names):
            self.field_index.setdefault(str(name), i)
        self.n_continuous = self._shape_size("continuous_action", self.metadata.get("n_continuous_action", 0))
        self.n_discrete = self._shape_size("discrete_action", self.metadata.get("n_discrete_action", 0))
        self._build_layout()
        self.reset()

    def _shape_size(self, key, fallback):
        try:
            return int(self.action_spec[key].shape[0])
        except Exception:
            return int(fallback or 0)

    @staticmethod
    def _natural(value):
        return tuple(int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(value)))

    def _build_layout(self):
        md = self.metadata
        self.zone_temp_indices = list(md.get("zone_temp_indices", md.get("temp_obs_indices", [])))
        self.zone_action = md.get("zone_action_indices", {})
        self.ahu_assignments = md.get("ahu_zone_assignments", md.get("aha_zone_assignments", {}))
        self.field_index.update({str(k): int(v) for k, v in md.get("observation_index_map", {}).items()})
        self.field_index.update({str(k): int(v) for k, v in md.get("field_index", {}).items()})
        self.zone_names = sorted(self.zone_action, key=self._natural) if self.zone_action else []
        if not self.zone_names:
            for name, idx in self.field_index.items():
                if "zone_air_temperature" in name:
                    self.zone_names.append(name.split("_zone_air_temperature")[0])
            self.zone_names = sorted(set(self.zone_names), key=self._natural)
        self.n_zones = len(self.zone_names) or len(self.zone_temp_indices)
        if not self.zone_temp_indices:
            self.zone_temp_indices = [self._idx(f"{z}_zone_air_temperature_sensor") for z in self.zone_names]
        self.zone_temp_indices = (self.zone_temp_indices + [-1] * self.n_zones)[:self.n_zones]
        self.zone_obs = np.asarray(self.zone_temp_indices, dtype=int)
        self.ahu_ids = sorted(self.ahu_assignments, key=self._natural)
        self.temp_actions = list(md.get("temp_indices", []))
        self.pressure_actions = list(md.get("pressure_indices", []))
        self.recirculation_actions = list(md.get("recirculation_indices", []))
        self.water_actions = list(md.get("water_indices", []))
        self.damper_actions, self.valve_actions = [], []
        for z in self.zone_names:
            actions = self.zone_action.get(z, {})
            self.damper_actions.append(int(actions.get("supply_air_damper_percentage_command", -1)))
            self.valve_actions.append(int(actions.get("reheat_valve_percentage_command", -1)))
        if self.n_zones and not self.damper_actions:
            self.damper_actions = [-1] * self.n_zones
            self.valve_actions = [-1] * self.n_zones
        self.outside_indices = []
        for ahu in self.ahu_ids:
            self.outside_indices.append(self._find_suffix(f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor"))
        if not self.outside_indices:
            self.outside_indices = [self._find_suffix("", "outside_air_temperature_sensor")]
        self.water_sensor = self._find_suffix("", "supply_water_temperature_sensor")
        self.occupancy_index = self._idx("num_occupants")
        self.comfort_now_index = self._idx("comfort_mode_now")
        self.comfort_soon_index = self._idx("comfort_mode_soon")
        self.hod_sin, self.hod_cos = self._idx("hod_sin_000"), self._idx("hod_cos_000")
        self.dow_sin, self.dow_cos = self._idx("dow_sin_000"), self._idx("dow_cos_000")
        self.comfort_band = tuple(md.get("comfort_temp_window", (293.15, 297.15)))
        self.comfort_band = tuple(float(x) for x in self.comfort_band)
        self.n_ahus = max(len(self.temp_actions), len(self.ahu_ids), 1)
        self.cont_low, self.cont_high = self._bounds("continuous_action", self.n_continuous, 0., 1.)
        self.disc_low, self.disc_high = self._bounds("discrete_action", self.n_discrete, 0, 1)

    def _idx(self, key):
        val = self.field_index.get(key)
        return int(val) if val is not None else -1

    def _find_suffix(self, exact, suffix):
        if exact and exact in self.field_index:
            return int(self.field_index[exact])
        return next((int(i) for name, i in self.field_index.items() if name.endswith(suffix)), -1)

    def _bounds(self, key, size, lo, hi):
        try:
            spec = self.action_spec[key]
            s_lo = getattr(spec, "low", getattr(spec, "minimum", lo))
            s_hi = getattr(spec, "high", getattr(spec, "maximum", hi))
            return np.broadcast_to(np.asarray(s_lo), (size,)).astype(float), np.broadcast_to(np.asarray(s_hi), (size,)).astype(float)
        except Exception:
            return np.full(size, lo, dtype=float), np.full(size, hi, dtype=float)

    def reset(self):
        n = max(0, self.n_zones)
        self.p_z = np.ones(n, dtype=float)
        self.thermal_residual = np.zeros(n, dtype=float)
        self.model_temp = np.full(n, 295.15, dtype=float)
        self.prev_temp = None
        self.prev_count = None
        self.prev_action = None
        self.prev_water_cmd = None
        self.prev_water_obs = None
        self.plant_votes = {"ashp": 0, "boiler": 0}
        self.plant_type = None
        self.step_count = 0
        self.last_hod = 12.0
        self.is_holiday_empty = False
        return None

    def _read(self, obs, idx, default=np.nan):
        if idx < 0 or idx >= obs.size:
            return default
        value = float(obs[idx])
        return value if math.isfinite(value) else default

    def _time_context(self, obs):
        hod = self.last_hod
        if self.hod_sin >= 0 and self.hod_cos >= 0:
            s, c = self._read(obs, self.hod_sin), self._read(obs, self.hod_cos)
            if math.isfinite(s) and math.isfinite(c):
                hod = (math.atan2(s, c) / (2 * math.pi) % 1.0) * 24.0
        weekday = True
        if self.dow_sin >= 0 and self.dow_cos >= 0:
            s, c = self._read(obs, self.dow_sin), self._read(obs, self.dow_cos)
            if math.isfinite(s) and math.isfinite(c):
                weekday = math.cos(math.atan2(s, c)) > 0.0
        self.last_hod = hod
        count = self._read(obs, self.occupancy_index, 0.0)
        if 6.5 <= hod < 12 and count <= 0.0 and weekday:
            self.is_holiday_empty = True
        if count > 0:
            self.is_holiday_empty = False
        return hod, weekday, max(0.0, count)

    def _parse(self, obs):
        temps = np.asarray([self._read(obs, int(i), 295.15) for i in self.zone_obs], dtype=float)
        temps = np.nan_to_num(temps, nan=295.15, posinf=295.15, neginf=295.15)
        outside = np.asarray([self._read(obs, i, 283.15) for i in self.outside_indices], dtype=float)
        outside = np.nan_to_num(outside, nan=283.15)
        water = self._read(obs, self.water_sensor, 310.0)
        now = self._read(obs, self.comfort_now_index, 0.0) > .5
        soon = self._read(obs, self.comfort_soon_index, 0.0) > .5
        hod, weekday, count = self._time_context(obs)
        return temps, outside, water, count, now, soon, hod, weekday

    def _plant_update(self, water):
        if self.prev_water_cmd is not None and self.prev_water_obs is not None:
            cmd_delta = self.prev_water_cmd - self.prev_water_obs
            obs_delta = water - self.prev_water_obs
            if abs(cmd_delta) >= 3.0:
                if abs(water - self.prev_water_cmd) <= .6:
                    self.plant_votes["ashp"] += 1
                elif abs(obs_delta) < .65 * abs(cmd_delta):
                    self.plant_votes["boiler"] += 1
                if self.plant_votes["ashp"] > self.plant_votes["boiler"]:
                    self.plant_type = "AirSourceHeatPump"
                elif self.plant_votes["boiler"] > self.plant_votes["ashp"]:
                    self.plant_type = "Boiler"

    def _causal_update(self, temps, count, hod, action):
        if self.prev_temp is not None:
            # action saved from the immediately preceding decision caused this transition.
            delta_t = temps - self.prev_temp
            drive = np.zeros(self.n_zones)
            if self.prev_action is not None and self.n_zones:
                drive[:] = float(np.mean(self.prev_action))
            residual = delta_t - _LAMBDA_C * drive
            self.thermal_residual = (1.0 - _ETA) * self.thermal_residual + _ETA * residual
            self.model_temp = self.model_temp + .08 * (temps - self.model_temp)
            if self.prev_count is not None:
                moved_out = max(0.0, self.prev_count - count)
                if moved_out > 0 and hod >= 13.0:
                    evidence = np.maximum(0.0, -self.thermal_residual)
                    scale = max(1e-4, float(np.median(np.abs(evidence))) + 1e-4)
                    likelihood = np.exp(np.clip(-_ALPHA_OCC * evidence / scale, -10.0, 10.0))
                    self.p_z = np.clip(self.p_z * likelihood, 0.0, 1.0)
                    self._normalize_occupancy(self.prev_count)
                    self._release_empty(hod)
                elif count > self.prev_count or (hod >= 13.0 and np.max(self.thermal_residual, initial=0.0) > 70.0 * _TAU_REV):
                    self.p_z[:] = 1.0
                    self.is_holiday_empty = False
        self.prev_temp = temps.copy()
        self.prev_count = count
        self.prev_action = action.copy() if action is not None else None

    def _normalize_occupancy(self, total):
        if not self.p_z.size:
            return
        target = min(float(self.p_z.size), max(0.0, float(total)))
        mass = float(self.p_z.sum())
        if mass > 1e-12:
            self.p_z *= target / mass
        else:
            self.p_z[:] = min(1.0, target / self.p_z.size)
        np.clip(self.p_z, 0.0, 1.0, out=self.p_z)

    def _release_empty(self, hod):
        if hod < 13.0:
            return
        self._released = (1.0 - self.p_z >= _TAU_REL)

    def _dispatch(self, parsed):
        temps, outside, water, count, now, soon, hod, weekday = parsed
        low, high = self.comfort_band
        if self.is_holiday_empty:
            low, high = 282.0, 302.0
        elif not now and not soon:
            low, high = 282.0, 304.0
        occ_factor = max(count, _OCC_FLOOR)
        margin = _REL_MARGIN / occ_factor
        if hasattr(self, "_released") and now:
            low_arr = np.full(self.n_zones, low)
            high_arr = np.full(self.n_zones, high)
            low_arr[self._released] = np.maximum(282.0, low_arr[self._released] - margin)
            high_arr[self._released] = np.minimum(304.0, high_arr[self._released] + margin)
        else:
            low_arr, high_arr = np.full(self.n_zones, low), np.full(self.n_zones, high)
        cont = np.zeros(self.n_continuous, dtype=float)
        # Default to each spec's lower bound, then fill recognized action coordinates.
        if self.n_continuous:
            cont[:] = self.cont_low
        heating = bool(np.any(temps < low_arr - .05))
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        if self.n_discrete:
            discrete[:] = np.clip(1 if (now or soon or heating) else 0, self.disc_low, self.disc_high).astype(np.int32)
        ahu_count = min(self.n_ahus, self.n_continuous)
        for a in range(ahu_count):
            group = np.arange(self.n_zones) if not self.ahu_ids else np.asarray([j for j,z in enumerate(self.zone_names) if z in self.ahu_assignments.get(self.ahu_ids[min(a,len(self.ahu_ids)-1)], []) or z.replace('VAV_','room_') in self.ahu_assignments.get(self.ahu_ids[min(a,len(self.ahu_ids)-1)], [])], dtype=int)
            avg = float(np.mean(temps[group])) if group.size else float(np.mean(temps)) if temps.size else 295.15
            oat = float(outside[min(a, len(outside)-1)])
            error = float(np.mean(np.maximum(low_arr[group] - temps[group], 0.0) - np.maximum(temps[group] - high_arr[group], 0.0))) if group.size else 0.0
            supply = float(np.clip(avg + np.clip(error * 2.0, -8.0, 8.0), 285.15, 303.15))
            recirc = float(np.clip(.65 if abs(avg-oat) < 8 else .4, 0.0, .7))
            pressure = float(np.clip(200.0 + 1800.0 * min(1.0, abs(error)/3.0), 200.0, 2000.0))
            self._set(cont, self.temp_actions, a, supply)
            self._set(cont, self.recirculation_actions, a, recirc)
            self._set(cont, self.pressure_actions, a, pressure)
        for z in range(self.n_zones):
            cold = max(0.0, low_arr[z] - temps[z])
            self._set(cont, self.damper_actions, z, float(np.clip(.18 + cold*.12, .1, 1.0)))
            self._set(cont, self.valve_actions, z, float(np.clip(cold*.25, 0.0, 1.0)))
        heating = bool(np.any(temps < low_arr - .05))
        target_water = 310.0 if not heating else float(np.clip(max(318.0, low + 15.0), 310.0, 350.0))
        if self.plant_type == "Boiler" and heating:
            target_water = float(np.clip(max(316.0, low + 15.0), 310.0, 350.0))
        if self.plant_type == "AirSourceHeatPump" and heating:
            target_water = float(np.clip(max(320.0, low + 15.0), 310.0, 350.0))
        self._set(cont, self.water_actions, 0, target_water)
        cont = np.clip(cont, self.cont_low, self.cont_high).astype(np.float32)
        discrete = np.clip(discrete, self.disc_low, self.disc_high).astype(np.int32)
        assert np.all(np.isfinite(cont)) and np.all(np.isfinite(discrete))
        return {"continuous_action": cont, "discrete_action": discrete}

    @staticmethod
    def _set(array, indices, pos, value):
        if pos < len(indices):
            idx = int(indices[pos])
            if 0 <= idx < array.size:
                array[idx] = value

    def get_action(self, obs):
        arr = np.asarray(obs, dtype=float).reshape(-1)
        parsed = self._parse(arr)
        temps, outside, water, count, now, soon, hod, weekday = parsed
        self._plant_update(water)
        action = self._dispatch(parsed)
        self._causal_update(temps, count, hod, action["continuous_action"])
        self.prev_water_cmd = float(action["continuous_action"][self.water_actions[0]]) if self.water_actions and 0 <= self.water_actions[0] < self.n_continuous else 310.0
        self.prev_water_obs = water
        self.step_count += 1
        assert np.all(np.isfinite(action["continuous_action"]))
        assert np.all(np.isfinite(action["discrete_action"]))
        return action
