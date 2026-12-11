"""Check the archived Kaggle evidence without importing or running notebook code."""

import ast
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "experiment_logs" / "wave_crown_v7_physics"
PIN = "6cbabdf4fe9e9974a250fdfea453430ffe923191c21f6038cc7e125681931fa0"
BASE = "nextgen_crown_v6"
STEPS = 8640


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cells(name):
    nb = json.loads((HERE / name).read_text(encoding="utf8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, name, "exec")
            yield source


def constants(name):
    return {
        node.targets[0].id: node.value.value
        for source in cells(name)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }


def verify_bundle():
    original = constants("01_crown_occ6.ipynb")
    fields = ("SETUP", "DATA", "AUDIT", "DRIVER", "SERVE")
    for filename, tag in [
        ("01_crown_occ6.ipynb", "occ6"),
        ("02_crown_weather.ipynb", "weather"),
        ("03_crown_combined.ipynb", "combined"),
    ]:
        cfg = constants(filename)
        require(cfg["TAG"] == tag and cfg["STEPS"] == STEPS, filename)
        require(all(cfg[k] == original[k] for k in fields), f"Source mismatch in {filename}")
    setup, data, entry = cells("submit_occ6__occ6.ipynb")
    require((setup, data) == (original["SETUP"], original["DATA"]), "Submission snapshot")
    require(entry == "from crown_v7 import OccRelax6 as SelectedPolicy\n" + original["SERVE"],
            "Submission entry point")
    modules = {
        n.func.value.right.value: n.args[0].value
        for n in ast.walk(ast.parse(setup))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr in {"write_text", "write_bytes"} and isinstance(n.func.value, ast.BinOp)
    }
    require(hashlib.sha256(modules["nextgen_crown_v6.py"]).hexdigest() == PIN, "Crown v6 pin")
    require(modules["crown_v7.py"] == (HERE / "crown_v7.py").read_text(encoding="utf8"),
            "Published adapter differs from notebook")
    source_id = hashlib.sha256("".join(original[k] for k in fields).encode()).hexdigest()
    fingerprint = hashlib.sha256((source_id + str(STEPS)).encode())
    root = ROOT / "smart_buildings" / "training_scenarios"
    configs = sorted(root.glob("building_train_*/*/config.gin"))
    require(len(configs) == 30, "Expected 30 training scenarios")
    for config in configs:
        # Kaggle reads LF, including when a Windows checkout uses autocrlf.
        fingerprint.update(config.read_bytes().replace(b"\r\n", b"\n"))
    return fingerprint.hexdigest(), {p.parent.relative_to(root).as_posix() for p in configs}


def read_csv(name):
    with (LOG / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_run(tag, fingerprint, baseline):
    report = json.loads((LOG / f"report_{tag}.json").read_text(encoding="utf8"))
    require(report["experiment"] == fingerprint and report["crown_sha256"] == PIN,
            f"{tag} code or scenario mismatch")
    require(report["tag"] == tag and report["steps"] == STEPS, f"{tag} run mismatch")
    scores = report["scores"]
    require(scores.keys() == baseline.keys(), f"{tag} scenario mismatch")
    phases = defaultdict(dict)
    for row in read_csv(f"phase_energy_{tag}.csv"):
        key = row["scenario"], row["policy"]
        require(row["phase"] not in phases[key], f"Duplicate phase {key}")
        phases[key][row["phase"]] = row
    require(set(phases) == {(s, p) for s in baseline for p in (BASE, tag)}, "Unpaired runs")
    for (scenario, policy), rows in phases.items():
        require(set(rows) == {"occupied", "pre_start", "standby"}, f"Missing phase {scenario}")
        require(sum(float(r["steps"]) for r in rows.values()) == STEPS, f"Incomplete {scenario}")
        score = abs(sum(float(r["reward"]) for r in rows.values()) / STEPS)
        require(abs(score - scores[scenario][policy]) <= 1e-12, f"Wrong score {scenario} {policy}")
        require(scores[scenario][BASE] == baseline[scenario], f"Baseline drift {scenario}")
    gain = [baseline[s] - scores[s][tag] for s in baseline]
    wins = sum(d > 1e-12 for d in gain)
    losses = sum(d < -1e-12 for d in gain)
    winner = tag if fmean(gain) > 1e-12 else BASE
    require(report["winner"] == winner, f"Wrong winner for {tag}")
    print(f"{tag}: {fmean(baseline.values()) - fmean(gain):.12f}  "
          f"W/T/L {wins}/{len(gain) - wins - losses}/{losses}  selected {winner}")
    for metric in ("reward", "comfort_regret", "energy_cost", "carbon", "gas_kWh"):
        delta = math.fsum(float(row[metric]) * (1 if p == tag else -1)
                          for (_, p), rows in phases.items() for row in rows.values())
        print(f"  delta {metric}: {delta:+.6f}")


if __name__ == "__main__":
    digest, scenarios = verify_bundle()
    air = read_csv("air_30d.csv")
    baseline = {r["scenario"]: float(r[BASE]) for r in air}
    require(len(air) == 30 and baseline.keys() == scenarios, "Invalid 30-day reference")
    print(f"v6: {fmean(baseline.values()):.12f}")
    for variant in ("occ6", "weather"):
        verify_run(variant, digest, baseline)
