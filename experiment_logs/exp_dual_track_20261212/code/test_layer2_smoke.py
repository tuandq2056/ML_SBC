"""Local smoke & latency test for RiskSensitiveMPC2NodePolicy (120-zone building)."""
from __future__ import annotations

import pathlib
import py_compile
import sys
import time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from two_node_dispatch import TwoNodeDispatchPolicy
from two_node_mpc_layer2 import (
    Layer2_B_TailOnly,
    Layer2_C_Tail_MPC6_NoGate,
    Layer2_D_Full_Shielded_MPC6,
)


def make_meta(n_zones: int = 120):
    fields = [
        "hod_cos", "hod_sin", "dow_cos", "dow_sin",
        "outside_air_temperature_sensor", "zone_occupancy_now", "zone_occupancy_soon", "num_occupants",
        "hot_water_supply_temperature_sensor", "hot_water_return_temperature_sensor",
        "supply_air_flowrate_sensor",
    ]
    z_ids = [f"VAV_{i}" for i in range(n_zones)]
    for zid in z_ids:
        fields.append(f"{zid}_zone_air_temperature_sensor")
    zone_action_indices = {zid: {"damper": 5 + i} for i, zid in enumerate(z_ids)}
    return {
        "observation_field_names": fields,
        "observation_normalization_metadata": {},
        "action_normalization_metadata": {},
        "ahu_zone_assignments": {"AHU_0": z_ids},
        "zone_action_indices": zone_action_indices,
        "comfort_temp_window": [294.15, 297.15],
        "morning_start_hour": 6.0,
        "evening_start_hour": 19.0,
        "zone_areas": {zid: 50.0 for zid in z_ids},
    }


def make_obs(n_zones: int, temp_k: float, cold_corner_k: float | None = None, hour: float = 8.0, occ: float = 1.0):
    ang_h = 2.0 * np.pi * hour / 24.0
    obs = [np.cos(ang_h), np.sin(ang_h), 1.0, 0.0, 270.15, occ, 1.0, 20.0 * occ, 320.0, 315.0, 1.0]
    temps = [temp_k] * n_zones
    if cold_corner_k is not None:
        for i in range(max(1, n_zones // 10)):
            temps[i] = cold_corner_k
    obs.extend(temps)
    return np.asarray(obs, dtype=np.float32)


def bench_policy(cls, n_zones: int = 120, n_steps: int = 120):
    meta = make_meta(n_zones)
    pol = cls(meta)
    group = np.arange(pol.n_zones, dtype=np.int32)
    est = np.full(pol.n_zones, 293.0, dtype=np.float64)
    est[: max(1, pol.n_zones // 10)] = 264.5
    low = np.full(pol.n_zones, 294.15, dtype=np.float64)
    high = np.full(pol.n_zones, 297.15, dtype=np.float64)
    load = np.full(pol.n_zones, -400.0, dtype=np.float64)
    mass = est.copy()
    max_flow = np.full(pol.n_zones, 0.45, dtype=np.float64)

    # Warmup tail_mask if available
    if hasattr(pol, "tail_mask"):
        obs_cold = make_obs(n_zones, 293.0, cold_corner_k=264.5, hour=5.5, occ=0.0)
        for _ in range(10):
            pol._targets(obs_cold, est, 5.5, 0)

    times = []
    for k in range(n_steps):
        hr = 5.5 + (k % 24) * 0.25
        t0 = time.perf_counter()
        out = pol._eval_dispatch(group, est, low, high, load, mass, 270.15, 320.0, max_flow, True, hr, 0)
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)
        assert np.isfinite(out["pressure"]) and np.isfinite(out["setpoint"]) and np.isfinite(out["coil"]).all()
    arr = np.asarray(times)
    return float(arr.mean()), float(np.percentile(arr, 95)), pol


def main():
    py_compile.compile(str(HERE / "two_node_mpc_layer2.py"), doraise=True)
    py_compile.compile(str(HERE / "test_layer2_smoke.py"), doraise=True)

    # 1. Tail guard activation test (cold corner) vs false-positive test (healthy)
    meta = make_meta(120)
    b = Layer2_B_TailOnly(meta)
    obs_cold = make_obs(120, 295.0, cold_corner_k=264.5, hour=5.5, occ=0.0)
    est_cold = np.full(b.n_zones, 295.0)
    est_cold[:12] = 264.5
    for _ in range(10):
        lo, hi, eng = b._targets(obs_cold, est_cold, 5.5, 0)
    assert b.tail_mask[:12].all() and (not b.tail_mask[12:].any()), f"Tail mask wrong: {b.tail_mask.sum()}"
    assert eng is True and np.all(lo[:12] > 264.5), "Deep tail guard did not engage or raise tail floor"

    b2 = Layer2_B_TailOnly(meta)
    obs_ok = make_obs(120, 295.0, cold_corner_k=None, hour=9.0, occ=1.0)
    est_ok = np.full(b2.n_zones, 295.0)
    for _ in range(12):
        b2._targets(obs_ok, est_ok, 9.0, 1)
    assert not b2.tail_mask.any(), f"False positive tail trigger: {b2.tail_mask.sum()}"

    # 2. Latency & validity benchmark on 120 zones
    for name, cls in [
        ("A_Base", TwoNodeDispatchPolicy),
        ("B_TailOnly", Layer2_B_TailOnly),
        ("C_Tail_MPC6_NoGate", Layer2_C_Tail_MPC6_NoGate),
        ("D_Full_Shielded_MPC6", Layer2_D_Full_Shielded_MPC6),
    ]:
        mean_ms, p95_ms, pol = bench_policy(cls, n_zones=120, n_steps=60)
        extra = ""
        if hasattr(pol, "gate_total_steps"):
            extra = (
                f" | gate={pol.gate_accepted_steps}/{pol.gate_total_steps}"
                f" rej(cmf={pol.gate_rejected_cmf},debt={pol.gate_rejected_debt},gain={pol.gate_rejected_gain})"
            )
        print(f"{name:22s}: mean={mean_ms:.3f} ms | p95={p95_ms:.3f} ms{extra}")

    print("SMOKE_OK")


if __name__ == "__main__":
    main()
