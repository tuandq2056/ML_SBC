"""Validate the completed 7-day rollouts and produce a paired result file."""
import json
import math
from pathlib import Path
from statistics import fmean

from run_full6_week import BOOKS, DEST, STEPS, TAGS, write_json


def main():
    progress=json.loads((DEST/"progress.json").read_text(encoding="utf8"))
    assert progress["paired"]==30 and progress["completed"]==90
    records={}
    for path in DEST.glob("cache_*/*.json"):
        item=json.loads(path.read_text(encoding="utf8"))
        key=(item["scenario"],item["tag"])
        assert key not in records
        phases=item["phases"]
        assert {r["phase"] for r in phases}=={"standby","pre_start","occupied"}
        assert all(r["policy"]==key[1] and r["scenario"]==key[0] for r in phases)
        assert sum(r["steps"] for r in phases)==item["steps"]==STEPS
        assert math.isclose(abs(math.fsum(r["reward"] for r in phases)/STEPS),item["score"],abs_tol=1e-15,rel_tol=0)
        records[key]=item
    cases=sorted({s for s,_ in records})
    assert len(records)==90 and len(cases)==30
    means={tag:fmean(records[s,tag]["score"] for s in cases) for tag in BOOKS}
    def compare(baseline,tag):
        gains={s:records[s,baseline]["score"]-records[s,tag]["score"] for s in cases}
        ordered=sorted(gains,key=gains.get)
        def group_gain(names):return fmean(gains[s] for s in names)
        climates={s.split("/")[1].split("_")[0] for s in cases}
        buildings={s.split("/")[0] for s in cases}
        diagnostics={}
        for k in ("comfort_regret","energy_cost","carbon","gas_kWh","cooling_kWh","fan_kWh",
                  "pump_kWh","ashp_heat_kWh","occupied_release_zone_steps","checked_zone_steps","unmapped_zone_steps"):
            diagnostics[k]=math.fsum(r[k] for s in cases for r in records[s,tag]["phases"])-math.fsum(
                r[k] for s in cases for r in records[s,baseline]["phases"])
        return dict(gain=group_gain(cases),improvement_pct=100*group_gain(cases)/means[baseline],
                    wins=sum(x>1e-12 for x in gains.values()),ties=sum(abs(x)<=1e-12 for x in gains.values()),
                    losses=sum(x< -1e-12 for x in gains.values()),gain_without_best=group_gain(ordered[:-1]),
                    best={ordered[-1]:gains[ordered[-1]]},worst={ordered[0]:gains[ordered[0]]},
                    by_climate={c:group_gain([s for s in cases if "/"+c+"_" in s]) for c in sorted(climates)},
                    by_building={b:group_gain([s for s in cases if s.startswith(b+"/")]) for b in sorted(buildings)},
                    totals_difference=diagnostics)
    paired={t:compare("01_full6",t) for t in TAGS}
    for t in TAGS:
        for k in ("wins","ties","losses"):
            assert paired[t][k]==progress["summary"][t][k]
    report=dict(days=7,steps_per_scenario=STEPS,scenarios=30,completed_episodes=len(records),
                total_simulated_steps=len(records)*STEPS,mean_scores=means,
                comparisons_against_01_full6=paired,comparison_09_against_10=compare(TAGS[1],TAGS[0]))
    write_json(DEST/"report_7d.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
