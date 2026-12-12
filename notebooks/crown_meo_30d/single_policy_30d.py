"""One policy, 30 independent 30-day episodes. Archived references are numbers only."""
import hashlib
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import fmean

import pandas as pd
from ml_candidate import Candidate
from ml_audit import rollout

STEPS = 8640


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def evaluate(root, config):
    return rollout(root, config, Candidate, STEPS)


def run(root, dest, workers, archive, run_id):
    tag = Candidate.name
    ref = archive["scores"]
    base = root / "smart_buildings/training_scenarios"
    configs = sorted(base.glob("building_train_*/*/config.gin"))
    scenarios = {p.parent.relative_to(base).as_posix(): p for p in configs}
    if len(scenarios) != 30 or set(scenarios) != set(ref):
        raise ValueError("Expected the archived 6 buildings x 5 climates.")
    digest = hashlib.sha256()
    for name, path in scenarios.items():
        digest.update(name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    if digest.hexdigest() != archive["configs"]:
        raise ValueError("Scenario configs differ from the archived reference. Check the competition input.")
    cache = dest / f"cache_{tag}_{run_id[:16]}"
    cache.mkdir(exist_ok=True, parents=True)
    complete, pending = {}, {}
    def checkpoint(name):
        return cache / (name.replace("/", "__") + ".json")

    def accept(name, rows, save):
        if (len(rows) != 3 or {r["phase"] for r in rows} != {"standby","pre_start","occupied"}
                or sum(r["steps"] for r in rows) != STEPS):
            raise ValueError(f"Invalid episode length or phases: {name}")
        for r in rows:
            if (r["scenario"] != name or r["policy"] != tag or not math.isfinite(r["reward"])
                    or not all(math.isfinite(v) for v in r.values() if isinstance(v, (float,int)))
                    or r["steps"] <= 0 or r["steps"] != int(r["steps"])
                    or r["released_zone_steps"] != r["checked_zone_steps"] + r["unmapped_zone_steps"]
                    or not 0 <= r["occupied_release_zone_steps"] <= r["checked_zone_steps"]):
                raise ValueError(f"Invalid result: {name}")
        if save:
            atomic(checkpoint(name), rows)
        complete[name] = rows
        print(f"{len(complete):2d}/30 {name} {'done' if save else 'cached'}", flush=True)

    for name, path in scenarios.items():
        cp = checkpoint(name)
        if cp.is_file():
            accept(name, json.loads(cp.read_text()), False)
        else:
            pending[name] = path
    if pending and workers > 1 and "fork" in mp.get_all_start_methods():
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            jobs = {pool.submit(evaluate, root, path): name for name, path in pending.items()}
            for job in as_completed(jobs):
                accept(jobs[job], job.result(), True)
    else:
        for name, path in pending.items():
            accept(name, evaluate(root, path), True)

    scores = {name:abs(math.fsum(r["reward"] for r in complete[name])/STEPS) for name in scenarios}
    phases = pd.DataFrame([r for name in scenarios for r in complete[name]])
    summary = pd.DataFrame.from_dict(ref, orient="index").sort_index()
    summary.index.name = "scenario"
    summary[tag] = pd.Series(scores)
    for target in ("v6","occ6"):
        summary["gain_vs_"+target] = summary[target] - summary[tag]
    buildings = summary.groupby(summary.index.str.split("/").str[0]).mean()
    phases.to_csv(dest / f"phase_energy_{tag}.csv", index=False)
    summary.to_csv(dest / f"scores_{tag}.csv")
    buildings.to_csv(dest / f"buildings_{tag}.csv")
    diag = {key:int(phases[key].sum()) for key in (
        "released_zone_steps","checked_zone_steps","occupied_release_zone_steps",
        "unmapped_zone_steps","occ_sensor_disabled_steps","credited_departures","ctrly_group_steps")}
    print(buildings.to_string(float_format=lambda v:f"{v:.10f}"))
    print(f"{tag} score = {fmean(scores.values()):.12f}")
    for target in ("v6","occ6"):
        g = summary["gain_vs_"+target]
        print(f"vs stored {target}: gain {g.mean():+.12f} W/T/L {(g>1e-12).sum()}/{(g.abs()<=1e-12).sum()}/{(g< -1e-12).sum()}")
    print(diag)
    if any(diag[k] for k in ("unmapped_zone_steps","occ_sensor_disabled_steps","occupied_release_zone_steps")):
        print("Review occupancy diagnostics before choosing a submission.")
    report = dict(schema="cleanv3-30d-v1", tag=tag, run_id=run_id,
                  steps=STEPS, scores=scores, diagnostics=diag)
    atomic(dest / f"report_{tag}.json", report)
    return report
