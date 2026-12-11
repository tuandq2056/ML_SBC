"""Building-agnostic Per-Zone & Per-AHU schema adapter (v2: Physics-Informed & Inter-Zone).

Converts variable-length environment observations/actions into fixed-width
per-zone matrices with neighbor/AHU thermal coupling so one single World Model
and DPC policy generalize across any building topology (K AHUs, V zones).
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import numpy as np

ZONE_STATE_NAMES = (
    "zone_temp_c",           # 0: Nhiet do phong hien tai (do C)
    "dist_to_low_c",         # 1: T_phong - T_low_band
    "dist_to_high_c",        # 2: T_high_band - T_phong
    "temp_minus_ahu_mean",   # 3: T_phong - T_trung_binh_AHU_cha (truyen nhiet cung nhom)
    "temp_minus_bldg_mean",  # 4: T_phong - T_trung_binh_toa_nha (truyen nhiet lien phong)
    "damper_obs",            # 5: Do mo van gio thuc te [-1, 1]
    "reheat_obs",            # 6: Do mo van suoi thuc te [-1, 1]
    "airflow_obs",           # 7: Luu luong gio setpoint quan sat
    "log_area",              # 8: log1p(dien tich phong)
    "log_ua",                # 9: log1p(do tiep xuc tuong ngoai)
    "ahu_sup_c",             # 10: Nhiet do gio cap tu AHU cha (do C)
    "oat_c",                 # 11: Nhiet do ngoai troi (do C)
    "water_sup_c",           # 12: Nhiet do nuoc nong tong (do C)
    "water_press_obs",       # 13: Ap suat chenh lech bom nuoc nong
    "hod_sin",               # 14: sin(gio trong ngay)
    "hod_cos",               # 15: cos(gio trong ngay)
    "comfort_now",           # 16: Trong gio lam viec (0/1)
    "comfort_soon",          # 17: Pha chuan bi truoc gio lam viec (0/1)
    "occ_per_zone",          # 18: Tong so nguoi / V phong
)

ZONE_ACT_NAMES = (
    "damper_cmd",            # 0: Van gio VAV [-1, 1]
    "reheat_cmd",            # 1: Van suoi VAV [-1, 1]
    "ahu_temp_cmd",          # 2: Setpoint nhiet do AHU cha [-1, 1] -> [11.85, 31.85 C]
    "ahu_press_cmd",         # 3: Setpoint ap suat AHU cha [-1, 1]
    "ahu_recirc_cmd",        # 4: Ti le tuan hoan AHU cha [-1, 1]
    "ahu_on_cmd",            # 5: Trang thai bat/tat AHU cha {0, 1}
    "water_temp_cmd",        # 6: Setpoint nuoc nong [-1, 1] -> [36.85, 76.85 C]
    "pump_on_cmd",           # 7: Trang thai bat/tat bom nuoc nong {0, 1}
)

ZONE_STATE_V3_NAMES = ZONE_STATE_NAMES + (
    "dow_sin",               # 19: sin(ngay trong tuan)
    "dow_cos",               # 20: cos(ngay trong tuan)
    "ahu_flow_per_zone",     # 21: Luu luong gio cap AHU / so phong thuoc AHU
    "ahu_oa_flow_per_zone",  # 22: Luu luong gio tuoi OA / so phong thuoc AHU
    "ahu_press_obs",         # 23: Ap suat tinh AHU cha quan sat
    "ahu_cool_req_frac",     # 24: Ti le yeu cau lam lanh AHU cha
    "hws_heat_req_frac",     # 25: Ti le yeu cau suoi toan toa nha
    "hws_run_status",        # 26: Trang thai chay bom/boiler quan sat
)

ZONE_ACT_V3_NAMES = ZONE_ACT_NAMES + (
    "water_press_cmd",       # 8: Setpoint chenh ap bom nuoc nong [-1, 1]
)


def _natural_key(value: str):
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(value)))


def _denorm_kelvin(raw: np.ndarray | float, norm_meta: Mapping[str, Any], key: str, fallback: float) -> np.ndarray | float:
    meta = norm_meta.get(key, {})
    mean = float(meta.get("sample_mean", fallback))
    std = float(meta.get("sample_std", math.sqrt(float(meta.get("sample_variance", 1.0)))))
    arr = np.asarray(raw, dtype=np.float64)
    val = np.where((arr > 150.0) & (arr < 450.0), arr, arr * std + mean)
    return float(val) if np.ndim(raw) == 0 else val


def _zone_geometry(zone_map: np.ndarray | None, zone_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = len(zone_ids)
    areas = np.full(n, 55.0, dtype=np.float64)
    ua = np.full(n, 18.0, dtype=np.float64)
    if zone_map is None:
        return areas, ua
    grid = np.asarray(zone_map)
    if grid.ndim != 2 or grid.size > 5_000_000:
        return areas, ua
    h, w = grid.shape
    inside = (grid == 0).ravel()
    visited = np.zeros(grid.size, dtype=bool)
    flat = grid.ravel()
    counts, edges = [], []
    for start in np.flatnonzero(inside):
        if visited[start]:
            continue
        stack = [int(start)]
        visited[start] = True
        cnt, ed = 0, 0
        while stack:
            p = stack.pop()
            cnt += 1
            r, c = divmod(p, w)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                q = nr * w + nc
                if inside[q] and not visited[q]:
                    visited[q] = True
                    stack.append(q)
                elif flat[q] == 2:
                    ed += 1
                elif flat[q] == 1:
                    rr, cc = r + 2 * dr, c + 2 * dc
                    if 0 <= rr < h and 0 <= cc < w and grid[rr, cc] == 2:
                        ed += 1
        counts.append(cnt)
        edges.append(ed)
    if len(counts) != n:
        return areas, ua
    for j, name in enumerate(zone_ids):
        m = re.search(r"(\d+)$", name)
        lbl = int(m.group(1)) - 1 if m else j
        if 0 <= lbl < len(counts):
            areas[j] = max(1.0, 0.04 * counts[lbl])
            ua[j] = max(0.5, edges[lbl] * 0.2 * 3.0 * 1.3)
    return areas, ua


class BuildingSchema:
    """Maps variable building metadata into fixed-width per-zone tensors."""

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])

        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.n_ahu = len(self.temp_indices)

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_press_idx = self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        self.water_discrete_idx = self.n_discrete - 1

        self.field_names = list(building_meta_data["observation_field_names"])
        self.fidx = {name: i for i, name in enumerate(self.field_names)}
        self.obs_norm = building_meta_data.get("observation_normalization_metadata", {})

        zone_actions = building_meta_data["zone_action_indices"]
        self.zone_ids = sorted(zone_actions, key=_natural_key)
        self.n_zones = len(self.zone_ids)
        zmap = {name: i for i, name in enumerate(self.zone_ids)}

        self.damper_act_idx = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zone_ids], dtype=int)
        self.reheat_act_idx = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zone_ids], dtype=int)

        self.z_temp_idx = np.array([self.fidx.get(f"{z}_zone_air_temperature_sensor", -1) for z in self.zone_ids], dtype=int)
        self.z_damper_idx = np.array([self.fidx.get(f"{z}_supply_air_damper_percentage_command", -1) for z in self.zone_ids], dtype=int)
        self.z_reheat_idx = np.array([self.fidx.get(f"{z}_reheat_valve_percentage_command", -1) for z in self.zone_ids], dtype=int)
        self.z_flow_idx = np.array([self.fidx.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zone_ids], dtype=int)

        assignments = building_meta_data.get("ahu_zone_assignments", {})
        self.ahu_ids = sorted(assignments, key=_natural_key)[: self.n_ahu]
        self.zone_ahu = np.zeros(self.n_zones, dtype=np.int32)
        self.ahu_sup_obs = []
        self.ahu_oat_obs = []
        self.ahu_flow_obs = []
        self.ahu_oa_flow_obs = []
        self.ahu_press_obs = []
        self.ahu_cool_req_obs = []
        self.ahu_zone_counts = np.zeros(self.n_ahu, dtype=np.float64)
        for a_i, ahu in enumerate(self.ahu_ids):
            for room in assignments[ahu]:
                vav = str(room).replace("room_", "VAV_")
                if vav in zmap:
                    self.zone_ahu[zmap[vav]] = a_i
                    self.ahu_zone_counts[a_i] += 1.0
            self.ahu_sup_obs.append(self.fidx.get(f"ahs_{ahu}_supply_air_temperature_sensor", -1))
            self.ahu_oat_obs.append(self.fidx.get(f"ahs_{ahu}_outside_air_temperature_sensor", -1))
            self.ahu_flow_obs.append(self.fidx.get(f"ahs_{ahu}_supply_air_flowrate_sensor", -1))
            self.ahu_oa_flow_obs.append(self.fidx.get(f"ahs_{ahu}_outside_air_flowrate_sensor", -1))
            self.ahu_press_obs.append(self.fidx.get(f"ahs_{ahu}_supply_air_static_pressure_sensor", -1))
            self.ahu_cool_req_obs.append(self.fidx.get(f"ahs_{ahu}_cooling_request_count", -1))

        self.water_sup_obs = self.fidx.get("hws_supply_water_temperature_sensor", -1)
        self.water_press_obs = self.fidx.get("hws_differential_pressure_sensor", -1)
        self.hws_heat_req_obs = self.fidx.get("hws_heating_request_count", -1)
        self.hws_run_status_obs = self.fidx.get("hws_run_status", -1)
        self.hod_sin_idx = self.fidx.get("hod_sin_000", -1)
        self.hod_cos_idx = self.fidx.get("hod_cos_000", -1)
        self.dow_sin_idx = self.fidx.get("dow_sin_000", -1)
        self.dow_cos_idx = self.fidx.get("dow_cos_000", -1)
        self.cmf_now_idx = self.fidx.get("comfort_mode_now", -1)
        self.cmf_soon_idx = self.fidx.get("comfort_mode_soon", -1)
        self.occ_idx = self.fidx.get("num_occupants", -1)

        self.comfort_band_k = tuple(map(float, building_meta_data["comfort_temp_window"]))
        self.eco_band_k = tuple(map(float, building_meta_data["eco_temp_window"]))
        self.zone_area, self.zone_ua = _zone_geometry(building_meta_data.get("zone_map"), self.zone_ids)
        self.log_area = np.log1p(self.zone_area)
        self.log_ua = np.log1p(self.zone_ua)

    def zone_temps_c(self, obs: np.ndarray) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        t_k = _denorm_kelvin(obs_arr[self.z_temp_idx], self.obs_norm, "zone_air_temperature_sensor", 295.0)
        return np.asarray(t_k, dtype=np.float64) - 273.15

    def extract_zone_state(self, obs: np.ndarray) -> np.ndarray:
        """Return (V, 19) array in clean physical units."""
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        temp_c = self.zone_temps_c(obs_arr)

        bldg_mean = float(np.mean(temp_c))
        ahu_mean_per_zone = np.empty(self.n_zones, dtype=np.float64)
        for a_i in range(self.n_ahu):
            m = self.zone_ahu == a_i
            if np.any(m):
                ahu_mean_per_zone[m] = float(np.mean(temp_c[m]))

        is_now = float(obs_arr[self.cmf_now_idx] > 0.5) if self.cmf_now_idx >= 0 else 0.0
        is_soon = float(obs_arr[self.cmf_soon_idx] > 0.5) if self.cmf_soon_idx >= 0 else 0.0
        band_k = self.comfort_band_k if is_now > 0.5 else self.eco_band_k
        low_c, high_c = band_k[0] - 273.15, band_k[1] - 273.15

        damper = np.where(self.z_damper_idx >= 0, obs_arr[np.maximum(0, self.z_damper_idx)], 0.0)
        reheat = np.where(self.z_reheat_idx >= 0, obs_arr[np.maximum(0, self.z_reheat_idx)], 0.0)
        flow = np.where(self.z_flow_idx >= 0, obs_arr[np.maximum(0, self.z_flow_idx)], 0.0)

        ahu_sup_c = np.zeros(self.n_ahu, dtype=np.float64)
        ahu_oat_c = np.zeros(self.n_ahu, dtype=np.float64)
        for a_i in range(self.n_ahu):
            si = self.ahu_sup_obs[a_i]
            oi = self.ahu_oat_obs[a_i]
            ahu_sup_c[a_i] = (_denorm_kelvin(obs_arr[si], self.obs_norm, "supply_air_temperature_sensor", 293.0) - 273.15) if si >= 0 else 20.0
            ahu_oat_c[a_i] = (_denorm_kelvin(obs_arr[oi], self.obs_norm, "outside_air_temperature_sensor", 290.0) - 273.15) if oi >= 0 else 17.0

        water_c = (_denorm_kelvin(obs_arr[self.water_sup_obs], self.obs_norm, "supply_water_temperature_sensor", 330.0) - 273.15) if self.water_sup_obs >= 0 else 55.0
        water_p = float(obs_arr[self.water_press_obs]) if self.water_press_obs >= 0 else 0.0
        hod_sin = float(obs_arr[self.hod_sin_idx]) if self.hod_sin_idx >= 0 else 0.0
        hod_cos = float(obs_arr[self.hod_cos_idx]) if self.hod_cos_idx >= 0 else 1.0
        occ_per_zone = (float(obs_arr[self.occ_idx]) / max(1, self.n_zones)) if self.occ_idx >= 0 else 0.0

        mat = np.column_stack([
            temp_c,
            temp_c - low_c,
            high_c - temp_c,
            temp_c - ahu_mean_per_zone,
            temp_c - bldg_mean,
            damper,
            reheat,
            flow,
            self.log_area,
            self.log_ua,
            ahu_sup_c[self.zone_ahu],
            ahu_oat_c[self.zone_ahu],
            np.full(self.n_zones, water_c),
            np.full(self.n_zones, water_p),
            np.full(self.n_zones, hod_sin),
            np.full(self.n_zones, hod_cos),
            np.full(self.n_zones, is_now),
            np.full(self.n_zones, is_soon),
            np.full(self.n_zones, occ_per_zone),
        ])
        return mat.astype(np.float32)

    def extract_zone_state_v3(self, obs: np.ndarray) -> np.ndarray:
        """Return (V, 27) building-agnostic state including calendar (dow) and AHU/boiler sensors."""
        base19 = self.extract_zone_state(obs)
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        z_cnt = np.maximum(self.ahu_zone_counts, 1.0)

        ahu_flow_pz = np.zeros(self.n_ahu, dtype=np.float64)
        ahu_oa_pz = np.zeros(self.n_ahu, dtype=np.float64)
        ahu_press = np.zeros(self.n_ahu, dtype=np.float64)
        ahu_creq = np.zeros(self.n_ahu, dtype=np.float64)
        for a_i in range(self.n_ahu):
            fi = self.ahu_flow_obs[a_i]
            oi = self.ahu_oa_flow_obs[a_i]
            pi = self.ahu_press_obs[a_i]
            ci = self.ahu_cool_req_obs[a_i]
            ahu_flow_pz[a_i] = (float(obs_arr[fi]) / z_cnt[a_i]) if fi >= 0 else 0.0
            ahu_oa_pz[a_i] = (float(obs_arr[oi]) / z_cnt[a_i]) if oi >= 0 else 0.0
            ahu_press[a_i] = (float(obs_arr[pi]) / 1000.0) if pi >= 0 else 0.0
            ahu_creq[a_i] = (float(obs_arr[ci]) / z_cnt[a_i]) if ci >= 0 else 0.0

        dow_sin = float(obs_arr[self.dow_sin_idx]) if self.dow_sin_idx >= 0 else 0.0
        dow_cos = float(obs_arr[self.dow_cos_idx]) if self.dow_cos_idx >= 0 else 1.0
        hws_hreq = (float(obs_arr[self.hws_heat_req_obs]) / max(1, self.n_zones)) if self.hws_heat_req_obs >= 0 else 0.0
        hws_run = float(obs_arr[self.hws_run_status_obs]) if self.hws_run_status_obs >= 0 else -1.0

        extra = np.column_stack([
            np.full(self.n_zones, dow_sin),
            np.full(self.n_zones, dow_cos),
            ahu_flow_pz[self.zone_ahu],
            ahu_oa_pz[self.zone_ahu],
            ahu_press[self.zone_ahu],
            ahu_creq[self.zone_ahu],
            np.full(self.n_zones, hws_hreq),
            np.full(self.n_zones, hws_run),
        ]).astype(np.float32)
        return np.concatenate([base19, extra], axis=1)

    def action_to_zone_matrix(self, action: Mapping[str, np.ndarray]) -> np.ndarray:
        cont = np.asarray(action["continuous_action"], dtype=np.float32)
        disc = np.asarray(action["discrete_action"], dtype=np.float32)

        ahu_t = cont[self.temp_indices]
        ahu_p = cont[self.pressure_indices[: self.n_ahu]]
        ahu_r = cont[self.recirc_indices]
        ahu_on = disc[: self.n_ahu]

        water_t = float(cont[self.water_temp_idx]) if self.water_temp_idx is not None else -1.0
        pump_on = float(disc[self.water_discrete_idx]) if 0 <= self.water_discrete_idx < self.n_discrete else 0.0

        mat = np.column_stack([
            cont[self.damper_act_idx],
            cont[self.reheat_act_idx],
            ahu_t[self.zone_ahu],
            ahu_p[self.zone_ahu],
            ahu_r[self.zone_ahu],
            ahu_on[self.zone_ahu],
            np.full(self.n_zones, water_t, dtype=np.float32),
            np.full(self.n_zones, pump_on, dtype=np.float32),
        ])
        return mat.astype(np.float32)

    def action_to_zone_matrix_v3(self, action: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return (V, 9) lossless per-zone action matrix including boiler water_press_cmd."""
        base8 = self.action_to_zone_matrix(action)
        cont = np.asarray(action["continuous_action"], dtype=np.float32)
        water_p = float(cont[self.water_press_idx]) if self.water_press_idx is not None else -1.0
        return np.concatenate([base8, np.full((self.n_zones, 1), water_p, dtype=np.float32)], axis=1)

    def extract_zone_comfort_regret(self, reward_info: Any, ref_dev_k: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly-offline ground-truth (z_occ, z_cmf_regret) matching simulator sum."""
        z_occ = np.zeros(self.n_zones, dtype=np.float32)
        z_shortfall = np.zeros(self.n_zones, dtype=np.float64)
        ri_map = reward_info.zone_reward_infos
        for i, zid in enumerate(self.zone_ids):
            rk = zid if zid in ri_map else zid.replace("VAV_", "room_")
            if rk not in ri_map:
                continue
            zi = ri_map[rk]
            occ = float(zi.average_occupancy)
            tz = float(zi.zone_air_temperature)
            h_sp = float(zi.heating_setpoint_temperature)
            c_sp = float(zi.cooling_setpoint_temperature)
            dev = max(0.0, tz - c_sp, h_sp - tz)
            sf = (dev / ref_dev_k) if dev <= ref_dev_k else (1.0 + ((dev - ref_dev_k) / ref_dev_k) ** 2)
            z_occ[i] = occ
            z_shortfall[i] = occ * sf
        tot_occ = float(np.sum(z_occ))
        if tot_occ > 0.0:
            z_regret = -(z_shortfall / tot_occ).astype(np.float32)
        else:
            z_regret = np.zeros(self.n_zones, dtype=np.float32)
        return z_occ, z_regret

    def pack_action(
        self,
        ahu_temp: np.ndarray,
        ahu_press: np.ndarray,
        ahu_recirc: np.ndarray,
        ahu_on: np.ndarray,
        water_temp: float,
        pump_on: int,
        damper: np.ndarray,
        reheat: np.ndarray,
        water_press: float | None = None,
    ) -> dict[str, np.ndarray]:
        cont = np.zeros(self.n_continuous, dtype=np.float32)
        disc = np.zeros(self.n_discrete, dtype=np.int32)

        cont[self.temp_indices] = np.clip(ahu_temp, -1.0, 1.0)
        cont[self.pressure_indices[: self.n_ahu]] = np.clip(ahu_press, -1.0, 1.0)
        cont[self.recirc_indices] = np.clip(ahu_recirc, -1.0, 1.0)
        disc[: self.n_ahu] = np.asarray(ahu_on, dtype=np.int32)

        if self.water_temp_idx is not None:
            cont[self.water_temp_idx] = float(np.clip(water_temp, -1.0, 1.0))
        if self.water_press_idx is not None:
            cont[self.water_press_idx] = float(np.clip(water_press, -1.0, 1.0)) if water_press is not None else (1.0 if pump_on else -1.0)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            disc[self.water_discrete_idx] = int(bool(pump_on))

        cont[self.damper_act_idx] = np.clip(damper, -1.0, 1.0)
        cont[self.reheat_act_idx] = np.clip(reheat, -1.0, 1.0)
        return {"continuous_action": cont, "discrete_action": disc}

