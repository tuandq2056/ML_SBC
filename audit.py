import os
from pathlib import Path
import gin
import numpy as np

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng
from nextgen_crown_v6 import NextGenCrownV6Policy

def run_xray(scen_dir: Path, policy_cls, params=None, n_steps: int = 2016):
    gin.clear_config()
    env = load_hybrid_environment(scen_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    # CRN: cố định hạt giống để so A/B cùng 1 thời tiết/nhiễu y hệt nhau
    np.random.seed(42)
    _seed_kernel_rng(42)
    obs, _ = env.reset()

    meta = create_building_meta_data(env, scen_dir)
    pol = policy_cls(meta, env.action_spec(), parameters=params)

    stats = {
        "OCC":     {"steps": 0, "r": 0.0, "cmf": 0.0, "fan_kwh": 0.0, "cool_kwh": 0.0, "gas_kwh": 0.0, "hp_kwh": 0.0, "conflict": 0},
        "PRECOND": {"steps": 0, "r": 0.0, "cmf": 0.0, "fan_kwh": 0.0, "cool_kwh": 0.0, "gas_kwh": 0.0, "hp_kwh": 0.0, "conflict": 0},
        "NIGHT":   {"steps": 0, "r": 0.0, "cmf": 0.0, "fan_kwh": 0.0, "cool_kwh": 0.0, "gas_kwh": 0.0, "hp_kwh": 0.0, "conflict": 0},
    }
    w_to_kwh = 300.0 / 3_600_000.0  # 1 step = 300 giây
    occ_temps = []
    occ_rel_fracs = []
    for st in range(n_steps):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        is_occ = bool(pol.comfort_now_index is not None and obs_arr[pol.comfort_now_index] > 0.5)
        is_soon = bool(pol.comfort_soon_index is not None and obs_arr[pol.comfort_soon_index] > 0.5)
        phase = "OCC" if is_occ else ("PRECOND" if is_soon else "NIGHT")

        act = pol.get_action(obs_arr)
        zt_c = pol._zone_temperatures(obs_arr) - 273.15
        rel_z = getattr(pol, "_occ_active_released", None)
        if is_occ:
            occ_temps.append(float(np.mean(zt_c)))
            if rel_z is not None:
                occ_rel_fracs.append(float(np.mean(rel_z)))
        np.random.seed(1000 + st)
        _seed_kernel_rng(1000 + st)
        obs, r, _, _, _ = env.step(act)

        info = env.building.reward_info
        rr = env.reward_function.compute_reward(info)
        cmf_step = float(rr.normalized_productivity_regret)
        if (not is_occ and cmf_step < -1e-4) or cmf_step < -0.02:
            hr = float(pol._hour(obs_arr))
            occ_cnt = float(obs_arr[pol.occupancy_index]) if pol.occupancy_index is not None else -1.0
            print(f"    [CMF_HIT st={st:4d} hr={hr:5.2f} phase={phase:7s} occ={occ_cnt:4.0f}] cmf={cmf_step:+.4f} min_zt={np.min(zt_c):.2f}C")

        fan_w = sum(a.blower_electrical_energy_rate for a in info.air_handler_reward_infos.values())
        cool_w = sum(abs(a.air_conditioning_electrical_energy_rate) for a in info.air_handler_reward_infos.values())
        gas_w = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
        hp_w = sum(abs(h.electricity_heating_energy_rate) for h in info.heat_pump_reward_infos.values())
        reheat_w = float(np.sum(pol.history[-1]["reheat"])) if pol.history else 0.0

        if st <= 600 and ((phase == "PRECOND" and st % 3 == 0) or (phase == "NIGHT" and st >= 228 and st % 6 == 0)):
            hr = float(pol._hour(obs_arr))
            cond_sum = float(np.sum(pol.history[-1]["conductance"])) if pol.history else 0.0
            reh_kw = float(np.sum(pol.history[-1]["reheat"])) * 0.001 if pol.history else 0.0
            print(
                f"    [{phase:7s} st={st:3d} hr={hr:5.2f}] zt(min/mean/max)="
                f"{np.min(zt_c):.2f}/{np.mean(zt_c):.2f}/{np.max(zt_c):.2f}C "
                f"| cool_w={cool_w:.0f} fan_w={fan_w:.0f} gas_kw={gas_w*0.001:.1f} reheat_kw={reh_kw:.1f}"
            )

        d = stats[phase]
        d["steps"] += 1
        d["r"] += float(r)
        d["cmf"] += float(rr.normalized_productivity_regret)
        d["fan_kwh"] += fan_w * w_to_kwh
        d["cool_kwh"] += cool_w * w_to_kwh
        d["gas_kwh"] += gas_w * w_to_kwh
        d["hp_kwh"] += hp_w * w_to_kwh
        if cool_w > 100.0 and reheat_w > 100.0:
            d["conflict"] += 1  # Vừa làm lạnh AHU vừa bật sưởi VAV!

    mean_zt = float(np.mean(occ_temps)) if occ_temps else float("nan")
    mean_rel = 100.0 * float(np.mean(occ_rel_fracs)) if occ_rel_fracs else 0.0
    print(
        f"  [{scen_dir.name}] mean_zt_occ={mean_zt:.2f}C "
        f"(band={pol.comfort_band[0]-273.15:.1f}..{pol.comfort_band[1]-273.15:.1f}C) "
        f"| occ_released={mean_rel:.1f}%"
    )
    return stats

if __name__ == "__main__":
    for scen_str in (
        "smart_buildings/training_scenarios/building_train_2/phoenix_6",
        "smart_buildings/training_scenarios/building_train_2/fairbanks_2",
    ):
        scen = Path(scen_str)
        print(f"\n================ {scen.name} ================")
        s_base = run_xray(scen, NextGenCrownV6Policy, params=None, n_steps=600)
        print(f"\n=== Crown_v6_Base ({scen.name}) ===")
        for ph, d in s_base.items():
            print(ph, {k: round(v, 3) for k, v in d.items()})