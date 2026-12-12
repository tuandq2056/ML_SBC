import hashlib
import random
import time
import os
from contextlib import chdir
from collections import defaultdict
import numpy as np
import pandas as pd
import gin
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng




def meters(info):
    air = list(info.air_handler_reward_infos.values())
    boilers = list(info.boiler_reward_infos.values())
    pumps = list(info.heat_pump_reward_infos.values())
    return {
        "fan_kWh": sum(a.blower_electrical_energy_rate for a in air),
        "cooling_kWh": sum(abs(a.air_conditioning_electrical_energy_rate) for a in air),
        "pump_kWh": sum(b.pump_electrical_energy_rate for b in boilers)
                    + sum(abs(h.pump_electrical_energy_rate) for h in pumps),
        "ashp_heat_kWh": sum(abs(h.electricity_heating_energy_rate) for h in pumps),
        "gas_kWh": sum(b.natural_gas_heating_energy_rate for b in boilers),
    }


def seed_step(scenario, step):
    seed = int.from_bytes(hashlib.blake2s(f"{scenario}:{step}".encode(), digest_size=4).digest(), "little")
    np.random.seed(seed)
    random.seed(seed)
    _seed_kernel_rng(seed)


def rollout(root, config, cls, steps):
    scenario = config.parent.relative_to(root / "smart_buildings/training_scenarios").as_posix()
    with chdir(root):
        seed_step(scenario, -2)
        gin.clear_config()
        env = load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        try:
            seed_step(scenario, -1)
            obs, _ = env.reset()
            policy = cls(create_building_meta_data(env, config.parent), env.action_spec())
            buckets = defaultdict(lambda: defaultdict(float))
            hvac = getattr(getattr(env.building, "simulator", None), "hvac", None)
            get_rooms = getattr(hvac, "get_zones_for_vav", None)
            served = [tuple(get_rooms(z)) if get_rooms else (z.replace("VAV_", "room_"),)
                      for z in policy.zone_ids]
            for step in range(steps):
                credited = policy._occ_stats["departures_credited"]
                started = time.perf_counter()
                action = policy.get_action(obs)
                elapsed = time.perf_counter() - started
                if not all(np.isfinite(a).all() for a in action.values()):
                    raise ValueError("Policy produced a non-finite action")
                phase = "occupied" if policy.plan_mode else ("pre_start" if policy.plan_soon else "standby")
                seed_step(scenario, step)
                obs, reward, terminated, truncated, _ = env.step(action)
                info = env.building.reward_info
                metrics = env.reward_function.compute_reward(info)
                row = buckets[phase]
                row["action_ms_sum"] += 1000 * elapsed
                row["released_zone_steps"] += int(np.sum(policy._occ_active_released))
                row["occ_sensor_disabled_steps"] += int(policy._occ_sense_dead)
                row["credited_departures"] += policy._occ_stats["departures_credited"] - credited
                # Diagnostics only, after the action. No reward metadata enters the policy.
                zones = info.zone_reward_infos
                for idx in np.flatnonzero(policy._occ_active_released):
                    keys = served[idx]
                    if not keys or any(key not in zones for key in keys):
                        row["unmapped_zone_steps"] += 1
                    else:
                        row["checked_zone_steps"] += 1
                        row["occupied_release_zone_steps"] += int(any(
                            zones[key].average_occupancy > 1e-6 for key in keys))
                for key in ("checked_zone_steps", "occupied_release_zone_steps", "unmapped_zone_steps"):
                    row[key] += 0
                row["ctrly_group_steps"] += int(np.sum(policy._y_started)) if policy._y_started is not None else 0
                row["steps"] += 1
                row["reward"] += float(reward)
                row["comfort_regret"] += float(metrics.normalized_productivity_regret)
                row["energy_cost"] += float(metrics.normalized_energy_cost)
                row["carbon"] += float(metrics.normalized_carbon_emission)
                for key, watts in meters(info).items():
                    row[key] += watts / 12000.0  # W x 5 min -> kWh
                if terminated or truncated:
                    break
            return [dict(scenario=scenario, policy=cls.name, phase=phase, **totals)
                    for phase, totals in buckets.items()]
        finally:
            if hasattr(env, "close"):
                env.close()
