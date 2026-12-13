"""Clean-room NumPy-only Two-Node Heat Balance Dispatch (Track B V2).

Derived directly from smart_buildings physics equations (no Crown inheritance,
zero PyTorch, zero sklearn at runtime). Combines:
1. Two-node implicit air + slab thermal mass observer with 1-step delay replay.
2. Vectorized closed-form damper & coil inversion over (P, SAT, recirc) grid.
3. Exact simulator TOU/carbon energy-ratio weighting and ASHP adaptation.
4. Feedback-adaptive morning lead scaling, noise-adaptive comfort margin,
   multi-departure occupancy crediting (1..8 simultaneous departures), and
   demand-boosted boiler loop temperature control.
"""
from __future__ import annotations

from collections import deque
import math
import re
import sys

import numpy as np

try:
    from scipy import ndimage as _ndimage
except ImportError:  # pragma: no cover
    _ndimage = None

AIR_CP = 1207.2  # rho * c_p = 1.2 * 1006.0 W*s/(m3*K)
WATER_VALVE_CAP = 4180.0 * 1000.0 * 0.108 / 3600.0  # 125.4 W/K at 1 bar
DISCHARGE_LIMIT_K = 308.15
DESIGN_PRESSURE_PA = 2000.0
MIN_PRESSURE_PA = 200.0
MIN_DAMPER = 0.10
MAX_RECIRC = 0.70
FAN_EFF = 0.90
COOLING_COP = 3.5
PUMP_EFF = 0.70
STEP_SECONDS = 300.0
PERSON_W = 70.0

_ELEC_WEEKDAY_CENTS = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    20.0, 16.0, 16.0, 16.0, 16.0, 16.0,
)
_CARBON_BY_HOUR = (
    88.2, 87.8, 87.9, 87.8, 88.0, 88.2, 89.7, 94.0,
    98.9, 100.8, 101.4, 101.8, 102.6, 103.4, 104.1, 104.7,
    102.1, 97.0, 93.6, 92.5, 91.7, 90.7, 89.8, 89.0,
)
_GAS_CENTS_KWH = 2.661
_GAS_CARBON_KG_MWH = 181.25
_GAS_TO_ELEC_DENOM = 205.0 / 80.0

PRESSURES = np.array(
    [200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0],
    dtype=float,
)
SETPOINTS = np.array(
    [285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0],
    dtype=float,
)
RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0], dtype=float)


def _natural_key(text: str) -> list[int | str]:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", str(text))]


def _exact_elec_to_gas_ratio(hour: float, is_weekday: bool) -> float:
    """Exact marginal reward weight (1 W electricity / 1 W gas) from simulator reward."""
    h = int(math.floor(hour)) % 24 if np.isfinite(hour) else 12
    ep = _ELEC_WEEKDAY_CENTS[h] if is_weekday else 16.0
    ec = _CARBON_BY_HOUR[h]
    cost_denom = ep + _GAS_TO_ELEC_DENOM * _GAS_CENTS_KWH
    carb_denom = ec + _GAS_TO_ELEC_DENOM * _GAS_CARBON_KG_MWH
    elec_w = ep / cost_denom + ec / carb_denom
    gas_w = _GAS_CENTS_KWH / cost_denom + _GAS_CARBON_KG_MWH / carb_denom
    return float(np.clip(elec_w / max(gas_w, 1e-12), 1.6, 2.6))


class CleanHBDV2Policy:
    """Standalone Two-Node Air+Slab Heat-Balance Dispatch Policy (NumPy-only)."""

    name = "clean_hbd_v2"

    DEFAULTS = {
        "zone_j_per_m2k": 3800.0,
        "mass_w_per_m2k": 11.5,
        "mass_rate": 0.025,
        "gain_step_w_per_m2": 7.0,
        "disturbance_rate": 0.78,
        "gain_rate": 0.042,
        "base_margin": 0.015,
        "margin_sigma": 1.40,
        "max_margin": 0.38,
        "setback_cold": 13.0,
        "setback_warm": 12.0,
        "lead_base_h": 0.16,
        "lead_h_per_k": 0.11,
        "lead_min_h": 0.55,
        "lead_max_h": 3.80,
        "empty_confirm_h": 0.25,
        "hot_water_active": 320.0,
        "hot_water_idle": 313.5,
        "hot_water_boost": 349.5,
        "boost_pressure_bar": 9.0,
        "enable_multi_occ": True,
        "occ_max_learn_moved": 6,
        "occ_release_cold": 7.0,
        "occ_release_warm": 10.5,
        "dynamic_tou_weight": True,
        "static_elec_weight": 2.20,
        "comfort_base_w": 34000.0,
        "scale_comfort_by_building": False,
        "shortfall_shape": True,
        "include_pump_w": True,
        "enable_warm_precool": False,
        "warm_precool_start_h": 6.0,
        "warm_precool_k": 0.45,
        "warm_precool_weekday_only": False,
        "enable_free_cool_mix": False,
        "finer_sat_grid": False,
        "ashp_water_target": 316.0,
        "enforce_idle_guard": False,
        "cold_boiler_precharge": False,
        "robust_lead": False,
        "ahu_lead": False,
        "fix_precharge": False,
        "reachable_ramp": False,
        "warm_idle_water": False,
        "occ_holiday_guard": False,
    }

    def __init__(self, building_meta_data, action_spec=None, **kwargs):
        self.meta = building_meta_data or {}
        self.action_spec = action_spec or {}
        self.p = dict(self.DEFAULTS)
        self.p.update({k: v for k, v in kwargs.items() if k in self.p})

        self.fields = [str(x) for x in self.meta.get("observation_field_names", [])]
        self.field_to_idx = {name: i for i, name in enumerate(self.fields)}
        self.obs_norm = self.meta.get("observation_normalization_metadata", {})
        self.action_norm = self.meta.get("action_normalization_metadata", {})

        assigns = self.meta.get(
            "ahu_zone_assignments", self.meta.get("aha_zone_assignments", {})
        )
        self.ahu_names = sorted(assigns, key=_natural_key)
        self.ahu_zones = [assigns[n] for n in self.ahu_names]
        self.zone_action_indices = self.meta.get("zone_action_indices", {})
        self.zone_ids = self._ordered_zones()
        self.n_zones = len(self.zone_ids)
        self.n_ahu = len(self.ahu_names)
        self.zone_number = {name: i for i, name in enumerate(self.zone_ids)}

        self.zone_ahu = self._assign_zone_ahu()
        self.members = [np.flatnonzero(self.zone_ahu == a) for a in range(self.n_ahu)]

        shape = self.action_spec.get("continuous_action", {})
        shape = getattr(shape, "shape", shape.get("shape") if isinstance(shape, dict) else None)
        self.n_cont = int(self.meta.get("n_continuous_action", 0)) or (
            int(shape[0])
            if shape
            else max(
                [3 * self.n_ahu + 2]
                + [int(i) + 1 for item in self.zone_action_indices.values() for i in item.values()]
            )
        )
        self.n_disc = int(self.meta.get("n_discrete_action", 0)) or (self.n_ahu + 1)

        self.comfort_band = tuple(map(float, self.meta.get("comfort_temp_window", (294.0, 297.0))))
        self.eco_band = tuple(map(float, self.meta.get("eco_temp_window", (289.0, 298.0))))
        self.start_hour = float(self.meta.get("morning_start_hour", 6.0))
        self.end_hour = float(self.meta.get("evening_start_hour", 19.0))

        self._cache_indices()
        self.area = self._geometry_areas(self.meta.get("zone_map"))
        self.gain0 = STEP_SECONDS / (float(self.p["zone_j_per_m2k"]) * self.area)
        self.coupling = float(self.p["mass_w_per_m2k"]) * self.area

        sats = (
            np.array([285.0, 286.5, 288.0, 290.0, 292.0, 293.0, 294.0, 295.0, 296.0, 297.0, 298.0, 300.0, 302.5, 305.0], dtype=float)
            if self.p["finer_sat_grid"]
            else SETPOINTS
        )
        self.sats = sats
        P, S, R = np.meshgrid(PRESSURES, sats, RECIRCULATIONS, indexing="ij")
        self.grid_p = P.ravel()
        self.grid_s = S.ravel()
        self.grid_r = R.ravel()
        self.reset()

    def _ordered_zones(self) -> list[str]:
        if self.zone_action_indices:
            return sorted(self.zone_action_indices, key=_natural_key)
        found = {}
        for name in self.fields:
            m = re.search(r"VAV_(\d+)_zone_air_temperature_sensor", name)
            if m:
                found[int(m.group(1))] = "VAV_" + m.group(1)
        if found:
            return [found[k] for k in sorted(found)]
        return [f"zone_{i + 1}" for i in range(len(self.meta.get("zone_temp_indices", [])))]

    def _temp_idx(self, zone: str, fallback: int) -> int:
        exact = f"{zone}_zone_air_temperature_sensor"
        if exact in self.field_to_idx:
            return self.field_to_idx[exact]
        m = re.search(r"\d+", str(zone))
        num = m.group(0) if m else str(fallback + 1)
        pat = re.compile(rf"(?:VAV|room|zone)_?{num}(?:_|\b)", re.I)
        for i, name in enumerate(self.fields):
            if "zone_air_temperature_sensor" in name and pat.search(name):
                return i
        ix = self.meta.get("zone_temp_indices", [])
        return int(ix[fallback]) if fallback < len(ix) else -1

    def _assign_zone_ahu(self) -> np.ndarray:
        owners = np.zeros(self.n_zones, dtype=int)
        for ai, group in enumerate(self.ahu_zones):
            for room in group:
                key = str(room).replace("room_", "VAV_")
                if key in self.zone_number:
                    owners[self.zone_number[key]] = ai
                    continue
                m = re.search(r"\d+", str(room))
                if m and ("VAV_" + m.group(0)) in self.zone_number:
                    owners[self.zone_number["VAV_" + m.group(0)]] = ai
        return owners

    def _find(self, *exact: str, suffix: str = "") -> int:
        for name in exact:
            if name in self.field_to_idx:
                return self.field_to_idx[name]
        if suffix:
            for name, idx in self.field_to_idx.items():
                if name.endswith(suffix):
                    return idx
        return -1

    def _norm_tuple(self, key: str, default: tuple[float, float]) -> tuple[float, float, float, float]:
        m = self.action_norm.get(key)
        if m is None:
            m = next((v for k, v in self.action_norm.items() if str(k).endswith(key)), {})
        lo = float(m.get("min_native_value", default[0]))
        hi = float(m.get("max_native_value", default[1]))
        nlo = float(m.get("min_normalized_value", -1.0))
        nhi = float(m.get("max_normalized_value", 1.0))
        return (lo, hi, nlo, nhi)

    def _cache_indices(self) -> None:
        n_ahu = self.n_ahu
        self.temp_indices = list(self.meta.get("temp_indices", [3 * i for i in range(n_ahu)]))
        self.pressure_indices = list(
            self.meta.get("pressure_indices", [3 * i + 1 for i in range(n_ahu)] + [3 * n_ahu + 1])
        )
        self.recirculation_indices = list(
            self.meta.get("recirculation_indices", [3 * i + 2 for i in range(n_ahu)])
        )
        self.water_indices = list(self.meta.get("water_indices", [3 * n_ahu]))

        self.zone_obs = np.asarray(
            [self._temp_idx(z, i) for i, z in enumerate(self.zone_ids)], dtype=int
        )
        self.zone_low_obs = np.asarray(
            [self.field_to_idx.get(f"{z}_zone_air_heating_temperature_setpoint_sensor", -1) for z in self.zone_ids],
            dtype=int,
        )
        self.zone_high_obs = np.asarray(
            [self.field_to_idx.get(f"{z}_zone_air_cooling_temperature_setpoint_sensor", -1) for z in self.zone_ids],
            dtype=int,
        )
        self.zone_flow_obs = np.asarray(
            [self.field_to_idx.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zone_ids],
            dtype=int,
        )
        self.outside_obs = [
            self._find(
                f"ahs_{a}_outside_air_temperature_sensor",
                f"{a}_outside_air_temperature_sensor",
                suffix="outside_air_temperature_sensor",
            )
            for a in self.ahu_names
        ]
        self.count_idx = self._find("num_occupants", suffix="num_occupants")
        self.water_obs_idx = self._find(suffix="supply_water_temperature_sensor")
        self.now_idx = self.field_to_idx.get("comfort_mode_now", -1)
        self.soon_idx = self.field_to_idx.get("comfort_mode_soon", -1)
        self.hod_sin = self.field_to_idx.get("hod_sin_000", -1)
        self.hod_cos = self.field_to_idx.get("hod_cos_000", -1)
        self.dow_sin = self.field_to_idx.get("dow_sin_000", -1)
        self.dow_cos = self.field_to_idx.get("dow_cos_000", -1)

        tm = self.obs_norm.get("zone_air_temperature_sensor", {})
        self.t_mean = float(tm.get("sample_mean", 295.0))
        self.t_std = float(tm.get("sample_std", math.sqrt(tm.get("sample_variance", 25.0))))
        om = self.obs_norm.get("outside_air_temperature_sensor", {})
        self.o_mean = float(om.get("sample_mean", 290.0))
        self.o_std = float(om.get("sample_std", math.sqrt(om.get("sample_variance", 100.0))))
        wm = self.obs_norm.get("supply_water_temperature_sensor", self.obs_norm.get("supply_water_setpoint", {}))
        self.w_mean = float(wm.get("sample_mean", 330.0))
        self.w_std = float(wm.get("sample_std", math.sqrt(wm.get("sample_variance", 400.0))))

        self.sat_norm = [self._norm_tuple(f"{n}_supply_air_temperature_setpoint", (285.0, 305.0)) for n in self.ahu_names]
        self.prs_norm = [self._norm_tuple(f"{n}_supply_air_static_pressure_setpoint", (0.0, 2000.0)) for n in self.ahu_names]
        self.rec_norm = [self._norm_tuple(f"{n}_recirculation_percentage_command", (0.0, 1.0)) for n in self.ahu_names]
        self.wat_norm = self._norm_tuple("supply_water_temperature_setpoint", (310.0, 350.0))
        self.dp_norm = self._norm_tuple("differential_pressure_setpoint", (0.0, 20.0))
        self.damper_norm = self._norm_tuple("supply_air_damper_percentage_command", (0.0, 1.0))
        self.valve_norm = self._norm_tuple("reheat_valve_percentage_command", (0.0, 1.0))

        d_idx = np.full(self.n_zones, -1, dtype=int)
        v_idx = np.full(self.n_zones, -1, dtype=int)
        for z, zone in enumerate(self.zone_ids):
            item = self.zone_action_indices.get(zone)
            if item is None:
                m = re.search(r"\d+", str(zone))
                item = self.zone_action_indices.get("VAV_" + m.group() if m else "")
            if item:
                if "supply_air_damper_percentage_command" in item:
                    d_idx[z] = int(item["supply_air_damper_percentage_command"])
                if "reheat_valve_percentage_command" in item:
                    v_idx[z] = int(item["reheat_valve_percentage_command"])
        self.damper_idx = d_idx
        self.valve_idx = v_idx

    def _geometry_areas(self, zone_map) -> np.ndarray:
        areas = np.full(self.n_zones, 55.0, dtype=float)
        if zone_map is None:
            return np.maximum(areas, 4.0)
        grid = np.asarray(zone_map)
        if grid.ndim != 2 or grid.size > 5_000_000:
            return np.maximum(areas, 4.0)
        inside = grid == 0
        if _ndimage is not None:
            lbl, n_comp = _ndimage.label(inside)
            if n_comp != self.n_zones:
                return np.maximum(areas, 4.0)
            counts = np.bincount(lbl.ravel())[1:]
        else:
            return np.maximum(areas, 4.0)
        for j, name in enumerate(self.zone_ids):
            m = re.search(r"(\d+)$", name)
            idx = int(m.group(1)) - 1 if m else j
            if 0 <= idx < len(counts):
                areas[j] = max(4.0, 0.04 * float(counts[idx]))
        return areas

    def reset(self) -> None:
        n = max(self.n_zones, 1)
        self.k = 0
        self.seen = None
        self.mass = None
        self.gain = self.gain0.copy()
        self.load = np.zeros(n, dtype=float)
        self.mode_step = float(self.p["gain_step_w_per_m2"]) * self.area
        self.noise = np.zeros(n, dtype=float)
        self.applied = deque(maxlen=4)
        self.last_flow = np.ones(n, dtype=float)
        self.innovation = None
        self.sensitivity = None

        self.prev_count = None
        self.older_count = None
        self.sense_dead = False
        self.leaving = False
        self.day_off = False
        self.peak = 0.0
        self.samples = []
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.empty_start_h = None

        self.lead_scale = 1.0
        self.ahu_lead_scale = np.ones(max(1, self.n_ahu), dtype=float)
        self._pending_late = None
        self._pending_ahu_late = None
        self.morning_checked = False
        self.heat_clock = 999
        self.boost_until = -1
        self._last_water_cmd = None
        self._prev_water_obs = None
        self._tank_votes = 0
        self._ashp_votes = 0
        self.is_ashp = False
        self.outside_ema = None
        self.last_action = None

    @staticmethod
    def _encode(val, norm: tuple[float, float, float, float]):
        lo, hi, nlo, nhi = norm
        return np.clip(nlo + (val - lo) * (nhi - nlo) / max(hi - lo, 1e-12), nlo, nhi)

    def _decode_scalar(self, obs: np.ndarray, idx: int, mean: float, std: float, fb: float) -> float:
        if idx < 0 or idx >= len(obs):
            return fb
        v = float(obs[idx])
        if 150.0 < v < 450.0:
            return v
        d = v * std + mean
        return d if (np.isfinite(d) and 150.0 < d < 450.0) else fb

    def _zone_temps(self, obs: np.ndarray) -> np.ndarray:
        raw = obs[np.clip(self.zone_obs, 0, max(len(obs) - 1, 0))].astype(float)
        raw = np.where(self.zone_obs >= 0, raw, np.nan)
        val = np.where((raw > 150.0) & (raw < 450.0), raw, raw * self.t_std + self.t_mean)
        fb = self.seen if self.seen is not None else self.t_mean
        return np.where(np.isfinite(val) & (val > 150.0) & (val < 450.0), val, fb)

    def _clock(self, obs: np.ndarray) -> tuple[float, int]:
        hs = float(obs[self.hod_sin]) if self.hod_sin >= 0 else 0.0
        hc = float(obs[self.hod_cos]) if self.hod_cos >= 0 else 1.0
        ds = float(obs[self.dow_sin]) if self.dow_sin >= 0 else 0.0
        dc = float(obs[self.dow_cos]) if self.dow_cos >= 0 else 1.0
        hr = (math.atan2(hs, hc) % (2.0 * math.pi)) * 12.0 / math.pi
        day = int(round((math.atan2(ds, dc) * 7.0 / (2.0 * math.pi)) % 7.0)) % 7
        return hr, day

    def _hours_to_start(self, hour: float, day: int, soon_obs: bool) -> float:
        if day < 5 and hour < self.start_hour:
            wait = self.start_hour - hour
            if wait <= 1.0 + 1e-3 and (self.soon_idx >= 0) and (not soon_obs):
                return 24.0
            return wait
        days_ahead = (7 - day) if day >= 4 else 1
        return days_ahead * 24.0 + self.start_hour - hour

    def _step_model(self, temp: np.ndarray, cond: np.ndarray, sup: np.ndarray, coil: np.ndarray, mass_snap: np.ndarray, load_tot: np.ndarray) -> np.ndarray:
        return (temp + self.gain * (coil + cond * sup + self.coupling * mass_snap + load_tot)) / (
            1.0 + self.gain * (cond + self.coupling)
        )

    def _observe(self, reading: np.ndarray) -> None:
        self.innovation = None
        self.sensitivity = None
        mr = float(self.p["mass_rate"])
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + mr * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            cond, sup, coil, md, mass_snap = self.applied[-2]
            tot = self.load + (self.mode_step if md else 0.0)
            pred = self._step_model(self.seen, cond, sup, coil, mass_snap, tot)
            err = np.clip(reading - pred, -3.0, 3.0)
            stiff = (1.0 + self.gain * (cond + self.coupling)) / np.maximum(self.gain, 1e-12)
            self.innovation = err
            self.sensitivity = 1.0 / stiff
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(err), 1.0)
            changed = len(self.applied) >= 3 and (self.applied[-3][3] != md)
            if changed:
                sign = 1.0 if md else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * err * stiff, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + float(self.p["disturbance_rate"]) * err * stiff
            drive = coil + cond * (sup - pred) + self.coupling * (mass_snap - pred) + tot
            self.gain = np.clip(
                self.gain + float(self.p["gain_rate"]) * err * (1.0 + self.gain * (cond + self.coupling)) * drive / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
        self.seen = reading.copy()

    def _sense(self, obs: np.ndarray) -> None:
        if self.sense_dead or self.count_idx < 0:
            return
        count = float(obs[self.count_idx])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        prev, older = self.prev_count, self.older_count
        self.older_count, self.prev_count = prev, count
        if prev is None or older is None or prev == older:
            return
        change = prev - older
        if older == 0.0 and prev > 0.0:
            self.peak = max(self.peak, count)
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
        if prev > 0.0:
            self.peak = max(self.peak, prev)
        if prev == 0.0:
            if not self.released.any():
                self.day_off = True
            self.departures[:] = 0
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
        if self.innovation is None or self.sensitivity is None:
            return

        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / np.maximum(PERSON_W * self.sensitivity, 1e-12)
        surprise = raw - float(np.median(raw))
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - float(np.median(raw[group]))

        max_learn = int(self.p["occ_max_learn_moved"]) if self.p["enable_multi_occ"] else 1
        if 1 <= moved <= max_learn and self.n_zones >= moved + 2:
            order = np.argsort(surprise)
            kth = float(surprise[order[-moved]])
            runner = float(surprise[order[-(moved + 1)]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            if 0.30 < kth < 3.0 and kth > 6.5 * spread and kth > 2.4 * max(runner, 0.0):
                self.samples.extend([float(surprise[idx]) for idx in order[-moved:]])
                if len(self.samples) > 400:
                    del self.samples[: len(self.samples) - 400]

        min_samples = 5 if self.p["enable_multi_occ"] else 8
        if change > 0.0 or self.day_off or len(self.samples) < min_samples:
            return
        scale = max(float(np.median(self.samples)), 1e-6)
        people = surprise / scale
        if 1.4826 * float(np.median(np.abs(people))) > 0.32:
            return
        credit = np.zeros(self.n_zones, dtype=int)
        for z in range(self.n_zones):
            val = float(people[z])
            if val >= 0.60:
                if val <= 1.50:
                    credit[z] = 1
                elif abs(val - round(val)) <= 0.42:
                    credit[z] = int(round(val))
                else:
                    return
            elif val > 0.45:
                return
        cap = max(1, int(math.ceil(self.peak / max(1, self.n_zones) - 1e-9)))
        if int(credit.sum()) != moved or np.any(self.departures + credit > cap):
            return
        self.departures += credit
        self.released |= self.departures >= cap

    def _targets(self, obs: np.ndarray, est: np.ndarray, hr: float, day: int, oat_mean: float):
        now = bool(obs[self.now_idx] > 0.5) if self.now_idx >= 0 else (day < 5 and self.start_hour <= hr < self.end_hour)
        soon = bool(obs[self.soon_idx] > 0.5) if self.soon_idx >= 0 else False
        count = float(obs[self.count_idx]) if self.count_idx >= 0 else 1.0

        margin = np.clip(float(self.p["base_margin"]) + float(self.p["margin_sigma"]) * self.noise,
                         float(self.p["base_margin"]), float(self.p["max_margin"]))
        c_lo = self.comfort_band[0] + margin
        c_hi = self.comfort_band[1] - margin
        idle_lo = np.full(self.n_zones, self.comfort_band[0] - float(self.p["setback_cold"]))
        idle_hi = np.full(self.n_zones, self.comfort_band[1] + float(self.p["setback_warm"]))

        if now:
            elapsed = (hr - self.start_hour) % 24.0
            occ_ok = (not self.p["occ_holiday_guard"]) or (not np.isfinite(count)) or (count > 0.0)
            if not self.morning_checked and elapsed < 0.5:
                zone_late = np.maximum(self.comfort_band[0] - est, est - self.comfort_band[1])
                if self.p["ahu_lead"]:
                    late_vec = np.array(
                        [float(np.quantile(np.maximum(zone_late[g], 0.0), 0.85)) if g.size else 0.0 for g in self.members],
                        dtype=float,
                    )
                    if occ_ok:
                        up_v = np.where(late_vec > 0.35, 1.15, np.where(late_vec < 0.08, 0.95, 1.0))
                        self.ahu_lead_scale = np.clip(self.ahu_lead_scale * up_v, 0.70, 2.20)
                        self.morning_checked = True
                    else:
                        self._pending_ahu_late = late_vec
                elif self.p["robust_lead"]:
                    late = float(np.quantile(np.maximum(zone_late, 0.0), 0.90))
                    if occ_ok:
                        up = 1.15 if late > 0.35 else (0.95 if late < 0.08 else 1.0)
                        self.lead_scale = float(np.clip(self.lead_scale * up, 0.70, 2.00))
                        self.morning_checked = True
                    else:
                        self._pending_late = late
                else:
                    late = float(np.max(zone_late))
                    if occ_ok:
                        self.lead_scale = float(np.clip(self.lead_scale * (1.30 if late > 0.25 else 0.96), 0.5, 4.0))
                        self.morning_checked = True
                    else:
                        self._pending_late = late
            elif not self.morning_checked and elapsed >= 0.5 and occ_ok:
                if self.p["ahu_lead"] and self._pending_ahu_late is not None:
                    up_v = np.where(self._pending_ahu_late > 0.35, 1.15, np.where(self._pending_ahu_late < 0.08, 0.95, 1.0))
                    self.ahu_lead_scale = np.clip(self.ahu_lead_scale * up_v, 0.70, 2.20)
                elif self._pending_late is not None:
                    if self.p["robust_lead"]:
                        up = 1.15 if self._pending_late > 0.35 else (0.95 if self._pending_late < 0.08 else 1.0)
                        self.lead_scale = float(np.clip(self.lead_scale * up, 0.70, 2.00))
                    else:
                        self.lead_scale = float(np.clip(self.lead_scale * (1.30 if self._pending_late > 0.25 else 0.96), 0.5, 4.0))
                self._pending_late = None
                self._pending_ahu_late = None
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= float(self.p["empty_confirm_h"])
            if empty:
                self._pending_late = None
                self._pending_ahu_late = None
                eng_ret = np.zeros(max(1, self.n_ahu), dtype=bool) if self.p["ahu_lead"] else False
                return idle_lo, idle_hi, True, eng_ret
            low, high = c_lo.copy(), c_hi.copy()
            released = np.zeros(self.n_zones, dtype=bool)
            if (not self.sense_dead) and (not self.day_off) and self.leaving and self.released.any():
                released = self.released
                low = np.where(released, self.comfort_band[0] - float(self.p["occ_release_cold"]), low)
                high = np.where(released, self.comfort_band[1] + float(self.p["occ_release_warm"]), high)
            if self.p["enable_warm_precool"]:
                if (not self.p["warm_precool_weekday_only"] or day < 5) and (float(self.p["warm_precool_start_h"]) <= hr < 12.0):
                    oat_c = oat_mean - 273.15
                    if oat_c > 18.0:
                        sig = float(np.clip((oat_c - 18.0) / 10.0, 0.0, 1.0))
                        pc_hi = np.maximum(low + 0.35, high - float(self.p["warm_precool_k"]) * sig)
                        high = np.where(released, high, pc_hi)
            eng_ret = np.ones(max(1, self.n_ahu), dtype=bool) if self.p["ahu_lead"] else True
            return low, high, True, eng_ret

        wait = self._hours_to_start(hr, day, soon)
        if self.p["ahu_lead"]:
            low, high = idle_lo.copy(), idle_hi.copy()
            eng_ahu = np.zeros(max(1, self.n_ahu), dtype=bool)
            zone_gap = np.maximum(c_lo - est, est - c_hi)
            for a, g in enumerate(self.members):
                if not g.size:
                    continue
                gap_a = float(np.quantile(np.maximum(zone_gap[g], 0.0), 0.90))
                lead_a = float(np.clip((float(self.p["lead_base_h"]) + float(self.p["lead_h_per_k"]) * max(gap_a, 0.0)) * float(self.ahu_lead_scale[a]),
                                       float(self.p["lead_min_h"]), float(self.p["lead_max_h"])))
                if wait <= lead_a:
                    self.morning_checked = False
                    self._pending_ahu_late = None
                    eng_ahu[a] = True
                    if self.p["reachable_ramp"]:
                        tau = np.clip(16.0 + 6.0 * np.maximum(c_lo[g] - est[g], 0.0), 10.0, 36.0)
                        alpha = np.clip(1.0 / tau, 0.028, 0.25)
                        if wait <= 1.5:
                            alpha = np.maximum(alpha, 1.0 / max(1.0, wait * 12.0 - 2.0))
                        ramp_lo = np.where(est[g] < c_lo[g], est[g] + alpha * (c_lo[g] - est[g]), c_lo[g])
                        ramp_hi = np.where(est[g] > c_hi[g], est[g] - alpha * (est[g] - c_hi[g]), c_hi[g])
                    else:
                        steps_left = max(1.0, wait * 12.0 - 3.0)
                        ramp_lo = np.where(est[g] < c_lo[g], est[g] + (c_lo[g] - est[g]) / steps_left, c_lo[g])
                        ramp_hi = np.where(est[g] > c_hi[g], est[g] - (est[g] - c_hi[g]) / steps_left, c_hi[g])
                    low[g] = np.minimum(ramp_lo, c_lo[g])
                    high[g] = np.maximum(ramp_hi, c_hi[g])
            return low, high, False, eng_ahu

        zone_gap = np.maximum(c_lo - est, est - c_hi)
        gap = float(np.quantile(np.maximum(zone_gap, 0.0), 0.90)) if self.p["robust_lead"] else float(np.max(zone_gap))
        lead = float(np.clip((float(self.p["lead_base_h"]) + float(self.p["lead_h_per_k"]) * max(gap, 0.0)) * self.lead_scale,
                             float(self.p["lead_min_h"]), float(self.p["lead_max_h"])))
        if wait <= lead:
            self.morning_checked = False
            self._pending_late = None
            if self.p["reachable_ramp"]:
                tau = np.clip(16.0 + 6.0 * np.maximum(c_lo - est, 0.0), 10.0, 36.0)
                alpha = np.clip(1.0 / tau, 0.028, 0.25)
                if wait <= 1.5:
                    alpha = np.maximum(alpha, 1.0 / max(1.0, wait * 12.0 - 2.0))
                low = np.where(est < c_lo, est + alpha * (c_lo - est), c_lo)
                high = np.where(est > c_hi, est - alpha * (est - c_hi), c_hi)
            else:
                steps_left = max(1.0, wait * 12.0 - 3.0)
                low = np.where(est < c_lo, est + (c_lo - est) / steps_left, c_lo)
                high = np.where(est > c_hi, est - (est - c_hi) / steps_left, c_hi)
            return np.minimum(low, c_lo), np.maximum(high, c_hi), False, True
        return idle_lo, idle_hi, False, False

    def _eval_dispatch(self, group, est, low, high, load_tot, mass_now, outside, water, max_flow, engaged, hr, weekday):
        g = self.gain[group]
        tie = self.coupling[group]
        pull = load_tot[group] + tie * mass_now[group]
        need_lo = (low[group] - est[group]) / g + tie * low[group] - pull
        need_hi = (high[group] - est[group]) / g + tie * high[group] - pull

        floating = (est[group] + g * pull) / (1.0 + g * tie)
        miss_off = np.maximum(low[group] - floating, 0.0) + np.maximum(floating - high[group], 0.0)

        comfort_w = float(self.p["comfort_base_w"])
        if self.p["scale_comfort_by_building"]:
            comfort_w *= float(np.clip((self.n_ahu / max(self.n_zones, 1)) / 0.20, 0.50, 2.0))

        shape_off = np.where(miss_off <= 5.0, miss_off, 5.0 + 5.0 * ((miss_off - 5.0) / 5.0 + ((miss_off - 5.0) / 5.0) ** 2)) if self.p["shortfall_shape"] else miss_off
        cost_off = comfort_w * float(np.sum(shape_off))

        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": MAX_RECIRC,
            "damper": np.full(group.size, MIN_DAMPER), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
        }
        if cost_off <= 0.0 or (not engaged and not self.p["enforce_idle_guard"]):
            return off

        weights = self.last_flow[group]
        t_ret = float(np.sum(weights * est[group]) / max(float(np.sum(weights)), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        if self.p["enable_free_cool_mix"] and outside < t_ret - 0.3:
            r_opt = np.clip((self.sats - outside) / (t_ret - outside), 0.0, MAX_RECIRC)
            Pf, Sf = np.meshgrid(PRESSURES, self.sats, indexing="ij")
            Rf = np.broadcast_to(r_opt[None, :], Pf.shape)
            p = np.concatenate((p, Pf.ravel()))
            s = np.concatenate((s, Sf.ravel()))
            r = np.concatenate((r, Rf.ravel()))
        mixed = r * t_ret + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]

        full = AIR_CP * max_flow[None, :] * np.sqrt(p / DESIGN_PRESSURE_PA)[:, None]
        least = MIN_DAMPER * full
        hot = min(DISCHARGE_LIMIT_K, water)
        lo, hi = low[group][None, :], high[group][None, :]
        nl, nh = need_lo[None, :], need_hi[None, :]

        heat = least * (supply - lo) < nl
        water_cap = WATER_VALVE_CAP * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / np.maximum(hot - lo, 0.5)), least, np.minimum(full, useful))
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(supply > lo + 0.5, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0, np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < est[group][None, :], full, least),
        )
        cond = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)

        after = (est[group][None, :] + g[None, :] * (coil + cond * supply + pull[None, :])) / (
            1.0 + g[None, :] * (cond + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        shape = np.where(miss <= 5.0, miss, 5.0 + 5.0 * ((miss - 5.0) / 5.0 + ((miss - 5.0) / 5.0) ** 2)) if self.p["shortfall_shape"] else miss

        air = cond.sum(axis=1)
        fan = air / AIR_CP * np.maximum(p, MIN_PRESSURE_PA) / FAN_EFF * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / COOLING_COP

        e_weight = _exact_elec_to_gas_ratio(hr, weekday) if self.p["dynamic_tou_weight"] else float(self.p["static_elec_weight"])
        if self.is_ashp:
            oat_c = float(outside) - 273.15
            ashp_cop = max(1.0, min(3.2 + (oat_c - 7.0) * 0.05, 5.0))
            elec_part = fan + chiller + coil.sum(axis=1) / ashp_cop
            fuel_part = 0.0
            e_scale = e_weight / max(_exact_elec_to_gas_ratio(hr, weekday), 1e-6)
        else:
            elec_part = fan + chiller
            fuel_part = coil.sum(axis=1)
            e_scale = e_weight

        pump_cost = 0.0
        if self.p["include_pump_w"]:
            w_want = coil / (WATER_VALVE_CAP * np.maximum(water - supply, 1.0))
            p_bar = np.clip(np.max(w_want, axis=1) ** 2 * 1.03, 0.0, 20.0)
            q_m3s = (0.108 / 3600.0) * np.sum(w_want, axis=1)
            pump_w = 100000.0 * p_bar * q_m3s / PUMP_EFF
            pump_cost = (1.0 if self.is_ashp else e_weight) * pump_w

        cost = e_scale * elec_part + fuel_part + pump_cost + comfort_w * np.sum(shape, axis=1)
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1,
            "pressure": float(p[best]),
            "setpoint": float(s[best]),
            "recirc": float(r[best]),
            "damper": np.clip(cond[best] / np.maximum(full[best], 1e-9), MIN_DAMPER, 1.0),
            "conductance": cond[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
        }

    def _safe_action(self, continuous: np.ndarray, discrete: np.ndarray) -> dict:
        c = np.asarray(continuous, dtype=np.float32).reshape(-1)
        d = np.asarray(discrete, dtype=np.int32).reshape(-1)
        if len(c) != self.n_cont:
            c = np.resize(c, self.n_cont).astype(np.float32)
        if len(d) != self.n_disc:
            d = np.resize(d, self.n_disc).astype(np.int32)
        return {
            "continuous_action": np.clip(np.nan_to_num(c, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(np.nan_to_num(d, nan=0), 0, 1).astype(np.int32),
        }

    def get_action(self, obs) -> dict:
        try:
            arr = np.asarray(obs, dtype=float).reshape(-1)
            reading = self._zone_temps(arr)
            self._observe(reading)
            try:
                self._sense(arr)
            except Exception:
                self.sense_dead = True
                self.released[:] = False

            hr, day = self._clock(arr)
            weekday = day < 5
            now_flag = bool(arr[self.now_idx] > 0.5) if self.now_idx >= 0 else (weekday and self.start_hour <= hr < self.end_hour)

            est = reading
            if self.applied:
                c1, s1, q1, md1, _ = self.applied[-1]
                tot1 = self.load + (self.mode_step if md1 else 0.0)
                est = np.clip(self._step_model(reading, c1, s1, q1, self.mass, tot1), reading - 6.0, reading + 6.0)
            mass_now = self.mass + float(self.p["mass_rate"]) * (est - self.mass)

            outside_ahu = np.array(
                [self._decode_scalar(arr, idx, self.o_mean, self.o_std, 290.0) for idx in self.outside_obs],
                dtype=float,
            )
            oat_mean = float(np.mean(outside_ahu)) if outside_ahu.size else 290.0
            if self.outside_ema is None:
                self.outside_ema = oat_mean
            else:
                self.outside_ema += (oat_mean - self.outside_ema) / 288.0

            water_obs = self._decode_scalar(arr, self.water_obs_idx, self.w_mean, self.w_std, 330.0)
            if self._last_water_cmd is not None and self._prev_water_obs is not None:
                cmd_d = self._last_water_cmd - self._prev_water_obs
                obs_d = water_obs - self._prev_water_obs
                if abs(cmd_d) >= 3.0:
                    if abs(water_obs - self._last_water_cmd) <= 0.6:
                        self._ashp_votes += 1
                    elif abs(obs_d) < 0.65 * abs(cmd_d):
                        self._tank_votes += 1
                    if self._ashp_votes >= 2 and self._ashp_votes > self._tank_votes:
                        self.is_ashp = True
                    elif self._tank_votes >= 2 and self._tank_votes > self._ashp_votes:
                        self.is_ashp = False
            self._prev_water_obs = water_obs

            low, high, _, engaged = self._targets(arr, est, hr, day, oat_mean)
            load_tot = self.load + (self.mode_step if now_flag else 0.0)

            max_flow = np.full(self.n_zones, 2.0, dtype=float)
            vf = self.zone_flow_obs >= 0
            if np.any(vf):
                fl = arr[self.zone_flow_obs[vf]]
                max_flow[vf] = np.where(np.isfinite(fl) & (fl > 0.01) & (fl < 100.0), fl, 2.0)

            continuous = np.full(self.n_cont, -1.0, dtype=np.float32)
            discrete = np.zeros(self.n_disc, dtype=np.int32)
            conductance = np.zeros(self.n_zones, dtype=float)
            supply = np.full(self.n_zones, oat_mean, dtype=float)
            coil = np.zeros(self.n_zones, dtype=float)

            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                eng_a = bool(engaged[a]) if isinstance(engaged, np.ndarray) else bool(engaged)
                plan = self._eval_dispatch(
                    group, est, low, high, load_tot, mass_now,
                    float(outside_ahu[a]), water_obs, max_flow[group], eng_a, hr, weekday,
                )
                discrete[a] = plan["run"]
                continuous[self.temp_indices[a]] = self._encode(plan["setpoint"], self.sat_norm[a])
                continuous[self.pressure_indices[a]] = self._encode(plan["pressure"], self.prs_norm[a])
                continuous[self.recirculation_indices[a]] = self._encode(plan["recirc"], self.rec_norm[a])
                vd = self.damper_idx[group] >= 0
                if np.any(vd):
                    continuous[self.damper_idx[group][vd]] = self._encode(plan["damper"][vd], self.damper_norm)
                conductance[group] = plan["conductance"]
                supply[group] = plan["supply"]
                coil[group] = plan["coil"]

            lift = np.maximum(water_obs - supply, 1.0)
            want = coil / (WATER_VALVE_CAP * lift)
            pump_bar = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
            if pump_bar > 0.0:
                valve = np.clip(want / math.sqrt(pump_bar), 0.0, 1.0)
                discrete[-1] = 1
                self.heat_clock = 0
            else:
                valve = np.zeros(self.n_zones, dtype=float)
                self.heat_clock += 1

            vv = self.valve_idx >= 0
            if np.any(vv):
                continuous[self.valve_idx[vv]] = self._encode(valve[vv], self.valve_norm)

            if pump_bar > float(self.p["boost_pressure_bar"]):
                self.boost_until = self.k + 36
            target_w = float(self.p["hot_water_idle"])
            if self.p["warm_idle_water"] and self.outside_ema > 286.15 and np.min(est) >= self.comfort_band[0] - 0.3:
                target_w = 310.0
            soon_pre = bool(arr[self.soon_idx] > 0.5) if self.soon_idx >= 0 else False
            w_hrs = self._hours_to_start(hr, day, soon_pre)
            cold_pre = (
                self.p["cold_boiler_precharge"]
                and (not self.is_ashp)
                and (self.outside_ema < 268.15)
                and (w_hrs <= 1.75)
                and (float(np.min(est)) < self.comfort_band[0] - 0.5)
            )
            if self.p["fix_precharge"] and cold_pre:
                target_w = max(target_w, float(self.p["hot_water_boost"]))
            elif self.heat_clock < 24:
                if self.is_ashp and float(self.p["ashp_water_target"]) > float(self.p["hot_water_active"]):
                    target_w = float(self.p["ashp_water_target"])
                else:
                    target_w = float(self.p["hot_water_boost"]) if self.k < self.boost_until else float(self.p["hot_water_active"])
            elif cold_pre:
                target_w = max(target_w, float(self.p["hot_water_boost"]))
            if self.water_indices:
                continuous[self.water_indices[0]] = self._encode(target_w, self.wat_norm)
            if len(self.pressure_indices) > self.n_ahu:
                continuous[self.pressure_indices[-1]] = self._encode(pump_bar, self.dp_norm)

            delivered = np.minimum(
                WATER_VALVE_CAP * math.sqrt(pump_bar) * valve * np.maximum(water_obs - supply, 0.0),
                conductance * np.maximum(DISCHARGE_LIMIT_K - supply, 0.0),
            )
            self.applied.append((conductance, supply, delivered, now_flag, mass_now.copy()))
            moving = conductance / AIR_CP
            if np.any(moving > 0.0):
                self.last_flow = np.where(moving > 0.0, moving, 1e-3)
            self._last_water_cmd = target_w
            self.k += 1

            result = self._safe_action(continuous, discrete)
            self.last_action = result
            return result
        except Exception:
            self.k += 1
            if self.last_action is not None:
                return {k: v.copy() for k, v in self.last_action.items()}
            return self._safe_action(np.zeros(self.n_cont), np.zeros(self.n_disc))


if __name__ == "__main__":
    assert "torch" not in sys.modules
    assert "sklearn" not in sys.modules
    print("CleanHBDV2Policy syntax & import hygiene OK")
