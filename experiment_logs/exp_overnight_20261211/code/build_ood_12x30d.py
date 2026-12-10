"""Build locked 12x30d OOD evaluation suite (6 synthetic buildings x 12 balanced climates, 2 ASHP)."""
from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
DATA_DIR = Path("/home/meoluoi/sbc_persist/data")
EXP_OOD_ROOT = Path("/home/meoluoi/sbc_persist/exp_overnight_20261211")
BLDG_OUT = EXP_OOD_ROOT / "ood_buildings"
SCEN_OUT = EXP_OOD_ROOT / "ood_scenarios"
MANIFEST_PATH = EXP_OOD_ROOT / "ood" / "ood_manifest.json"

for p in (str(DATA_DIR), str(REPO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(str(DATA_DIR))

from smart_buildings.evaluate import load_hybrid_environment
from smart_buildings.run_floor_generator import draw_materials, generate_config, save_config
from smart_buildings.smart_control.utils.scenario_generator import (
    check_zone_floor_areas,
    generate_scenario_from_config,
    load_scenario_from_parts,
    scenario_config_from_dict,
)

COLD_WEATHERS = [
    "minneapolis_1",
    "minneapolis_2",
    "minneapolis_8",
    "fairbanks_3",
    "denver_1",
    "minneapolis_3",
]
WARM_WEATHERS = [
    "singapore_2",
    "singapore_5",
    "atlanta_4",
    "phoenix_7",
    "minneapolis_5",
    "denver_4",
]
ASHP_WEATHERS = {"denver_1", "atlanta_4"}


def _sample_valid_buildings(
    seeds: range,
    target_count: int,
    prefix: str,
    kwargs: dict,
    rng_mat: random.Random,
) -> list[tuple[Path, dict]]:
    picked: list[tuple[Path, dict]] = []
    mats = draw_materials(rng_mat, max(target_count * 3, 12))
    mat_idx = 0
    for sd in seeds:
        name = f"{prefix}_s{sd}"
        cfg = generate_config(name=name, seed=sd, building_shape="composite", **kwargs)
        cfg["materials"] = mats[mat_idx % len(mats)]
        mat_idx += 1
        try:
            sc_cfg = scenario_config_from_dict(cfg)
            check_zone_floor_areas(sc_cfg)
        except Exception:
            continue
        written = save_config(cfg, BLDG_OUT, save_pdf=False, show=False)
        picked.append((written[0], cfg))
        if len(picked) >= target_count:
            break
    return picked


def _patch_gin_to_ashp(gin_path: Path) -> None:
    text = gin_path.read_text(encoding="utf-8")
    boiler_pat = re.compile(
        r"hvac/Boiler:\s*\n(?:[ \t]+.*\n)*",
        flags=re.MULTILINE,
    )
    replacement = (
        "hvac/AirSourceHeatPump:\n"
        "  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n"
    )
    new_text, n_sub = boiler_pat.subn(replacement, text, count=1)
    if n_sub != 1:
        raise RuntimeError(f"Expected 1 hvac/Boiler block in {gin_path}, found {n_sub}")
    if "heat_source = @hvac/Boiler()" not in new_text:
        raise RuntimeError(f"Missing heat_source = @hvac/Boiler() in {gin_path}")
    new_text = new_text.replace("heat_source = @hvac/Boiler()", "heat_source = @hvac/AirSourceHeatPump()")
    gin_path.write_text(new_text, encoding="utf-8")


def main() -> None:
    BLDG_OUT.mkdir(parents=True, exist_ok=True)
    SCEN_OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_scale_kwargs = dict(
        width=(320, 430),
        height=(190, 300),
        num_floors=(2, 4),
        min_room_size=(25, 35),
        room_size_span=(11, 16),
        shape_ratio=(0.28, 0.40),
        composite_coverage=(0.65, 0.85),
        composite_style="architectural",
        num_ahus=(3, 7),
        occupants_per_zone=(1, 2),
        num_days_in_episode=30,
    )
    default_scale_kwargs = dict(
        width=(450, 650),
        height=(320, 460),
        num_floors=(2, 4),
        min_room_size=(30, 50),
        room_size_span=(11, 16),
        shape_ratio=(0.28, 0.40),
        composite_coverage=(0.65, 0.85),
        composite_style="architectural",
        num_ahus=(3, 7),
        occupants_per_zone=(1, 2),
        num_days_in_episode=30,
    )

    train_bldgs = _sample_valid_buildings(range(700, 740), 4, "ood_tr", train_scale_kwargs, random.Random(7001))
    default_bldgs = _sample_valid_buildings(range(800, 840), 2, "ood_df", default_scale_kwargs, random.Random(8001))
    all_bldgs = train_bldgs + default_bldgs
    if len(all_bldgs) != 6:
        raise RuntimeError(f"Failed to sample 6 valid OOD buildings: got {len(all_bldgs)}")

    # Pair 6 buildings x 2 climates each (1 cold, 1 warm/mild) -> 12 locked OOD scenarios.
    weather_dir = DATA_DIR / "smart_buildings" / "weather"
    manifest_items = []
    for idx, (b_yaml, b_cfg) in enumerate(all_bldgs):
        b_name = b_yaml.stem
        scale_tag = "default_ranges" if b_name.startswith("ood_df") else "train_scale"
        for climate_grp, w_name in [("cold", COLD_WEATHERS[idx]), ("warm", WARM_WEATHERS[idx])]:
            w_yaml = weather_dir / f"{w_name}.yaml"
            if not w_yaml.exists():
                raise FileNotFoundError(f"Missing weather preset: {w_yaml}")
            sc_cfg = load_scenario_from_parts(str(b_yaml), str(w_yaml), output_base_dir=str(SCEN_OUT))
            res = generate_scenario_from_config(sc_cfg)
            out_dir = Path(res["output_dir"])
            gin_path = out_dir / "config.gin"
            is_ashp = w_name in ASHP_WEATHERS
            if is_ashp:
                _patch_gin_to_ashp(gin_path)

            # Smoke-test environment load + reset + 2 steps
            import gin
            gin.clear_config()
            env = load_hybrid_environment(gin_path)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            env.reset()
            aspec = env.action_spec()
            act = {
                "continuous_action": np.asarray(aspec["continuous_action"].low, dtype=np.float32).copy(),
                "discrete_action": np.asarray(aspec["discrete_action"].low, dtype=np.int32).copy(),
            }
            for _ in range(2):
                env.step(act)
            n_zones = len(env.building.simulator._hvac.vavs)
            del env

            item = {
                "scenario": f"{b_name}/{w_name}",
                "building": b_name,
                "weather": w_name,
                "scale": scale_tag,
                "climate_group": climate_grp,
                "heat_source": "AirSourceHeatPump" if is_ashp else "Boiler",
                "n_zones": int(n_zones),
                "scenario_dir": str(out_dir),
            }
            manifest_items.append(item)
            print(f"[OOD OK] {item['scenario']} scale={scale_tag} grp={climate_grp} hvac={item['heat_source']} zones={n_zones}")

    MANIFEST_PATH.write_text(json.dumps({"scenarios": manifest_items}, indent=2), encoding="utf-8")
    print(f"Saved locked 12x30d OOD manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
