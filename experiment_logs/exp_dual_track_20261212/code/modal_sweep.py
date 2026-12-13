"""Parallel multi-variant Canary8 sweep on Modal reusing modal_eval."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from modal_eval import CSV_FIELDS, _discover_scenarios, app, eval_scenario


@app.local_entrypoint()
def sweep_main(
    variants_json: str,
    suite: str = "canary8",
    csv_out: str = "experiment_logs/exp_dual_track_20261212/results/canary8_sweep_modal.csv",
) -> None:
    variants = json.loads(variants_json)
    scens = _discover_scenarios(suite)
    csv_path = Path(csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, str]] = set()
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["policy_name"], r["scenario"]))

    items = []
    for pname, pspec, pkwargs in variants:
        for s in scens:
            label = f"{s['building']}/{s['weather']}"
            if (pname, label) not in done:
                items.append(
                    {
                        "policy_name": pname,
                        "policy_spec": pspec,
                        "policy_kwargs": pkwargs,
                        **s,
                    }
                )

    if not items:
        print(f"[modal_sweep] All variant-scenarios already in {csv_path}")
        return

    print(f"[modal_sweep] Dispatching {len(items)} containers across {len(variants)} variants on Modal...", flush=True)
    write_hdr = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_hdr:
            writer.writeheader()
            f.flush()
        for row in eval_scenario.map(items, order_outputs=False):
            writer.writerow(row)
            f.flush()
            print(
                f"  {row['policy_name']:22s} | {row['scenario']:28s} | R={row['total_r']} | Cmf={row['total_cmf']} | {row['mean_ms_step']}ms",
                flush=True,
            )
