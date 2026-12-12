"""Paired, seeded seven-day rerun using the delivered notebooks on Windows."""
import ast
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir
from pathlib import Path
from statistics import fmean

from build_full6_pair import OUTPUT, ROOT, SOURCE, TAGS, cell_sources

REPO = ROOT
BASE = REPO / "smart_buildings/training_scenarios"
DEST = ROOT / "results" / "crown_full6_ab_7d"
STEPS = 2016
BOOKS = {"01_full6": SOURCE, **{tag: OUTPUT / (tag + ".ipynb") for tag in TAGS}}
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def literal(source, key):
    return next(ast.literal_eval(node.value) for node in ast.parse(source).body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == key)


def initialize():
    global POLICIES, ROLLOUT
    POLICIES = {}
    audit = None
    for tag, book in BOOKS.items():
        _, _, pack, evaluate, _ = cell_sources(json.loads(book.read_text(encoding="utf8")))
        scope = {}
        with chdir(REPO):
            exec(pack, scope)
        current = literal(evaluate,"AUDIT")
        assert audit is None or audit == current
        audit = current
        from ml_candidate import Candidate
        assert Candidate.name == tag
        POLICIES[tag] = Candidate
    exec(audit, scope)
    ROLLOUT = scope["rollout"]


def episode(scenario, tag):
    import time
    start = time.monotonic()
    rows = ROLLOUT(REPO, BASE / scenario / "config.gin", POLICIES[tag], STEPS)
    assert sum(row["steps"] for row in rows) == STEPS
    assert len(rows)==3 and {r["phase"] for r in rows}=={"occupied","standby","pre_start"}
    assert all(r["scenario"]==scenario and r["policy"]==tag and r["steps"]>0 for r in rows)
    assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v,(float,int)))
    return {"scenario":scenario,"tag":tag,"steps":STEPS,"wall_seconds":time.monotonic()-start,
            "score":abs(math.fsum(row["reward"] for row in rows)/STEPS),"phases":rows}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(path)


def summarize(completed, scenarios):
    paired = []
    for s in scenarios:
        if all((s,t) in completed for t in BOOKS):
            row={"scenario":s, **{t:completed[s,t]["score"] for t in BOOKS}}
            for t in TAGS:
                row["gain_"+t]=row["01_full6"]-row[t]
            paired.append(row)
    summary = {}
    if paired:
        for tag in BOOKS:
            gain=[r["01_full6"]-r[tag] for r in paired]
            best=max(range(len(gain)),key=gain.__getitem__)
            summary[tag]=dict(mean=fmean(r[tag] for r in paired),gain=fmean(gain),
                              wins=sum(x>1e-12 for x in gain),losses=sum(x< -1e-12 for x in gain),
                              ties=sum(abs(x)<=1e-12 for x in gain),best=paired[best]["scenario"],
                              gain_without_best=fmean(gain[:best]+gain[best+1:]) if len(gain)>1 else None)
        temp=DEST/"scenarios.tmp"
        with temp.open("w",encoding="utf-8-sig",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
        temp.replace(DEST/"scenarios.csv")
    write_json(DEST/"progress.json",dict(completed=len(completed),total=30*len(BOOKS),steps=STEPS,
                                         paired=len(paired),summary=summary))
    return summary


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args=parser.parse_args()
    configs=sorted(BASE.glob("building_train_*/*/config.gin"))
    scenarios=[p.parent.relative_to(BASE).as_posix() for p in configs]
    assert len(scenarios)==30
    digest=hashlib.sha256()
    for s,p in zip(scenarios,configs):
        digest.update(s.encode())
        digest.update(p.read_bytes().replace(b"\r\n",b"\n"))
    assert digest.hexdigest()=="b30e16417479b715ddf3000ae2aed7130cceb44f90c339723085319270b4180f"
    config_hash=digest.hexdigest()
    for tag,p in BOOKS.items():
        spec=cell_sources(json.loads(p.read_text(encoding="utf8")))
        archive=literal(spec[3],"ARCHIVE")
        assert set(archive["scores"])==set(scenarios) and config_hash==archive["configs"]
        digest.update(tag.encode())
        digest.update(p.read_bytes())
    cache=DEST / ("cache_"+digest.hexdigest()[:16])
    cache.mkdir(parents=True,exist_ok=True)
    locations={(s,t):cache/(s.replace("/","__")+"__"+t+".json") for s in scenarios for t in BOOKS}
    completed={key:json.loads(p.read_text(encoding="utf8")) for key,p in locations.items() if p.is_file()}
    for (s,t),r in completed.items():
        assert r["tag"]==t and r["scenario"]==s and r["steps"]==STEPS
    summarize(completed,scenarios)
    # Interleave building sizes and climates so intermediate pairs cover diverse scenarios.
    groups=[scenarios[i:i+5] for i in range(0,30,5)]
    order=[groups[b][(i+b)%5] for i in range(5) for b in (4,1,2,0,3,5)]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        jobs={pool.submit(episode,s,t):(s,t) for s in order for t in BOOKS if (s,t) not in completed}
        for job in as_completed(jobs):
            key=jobs[job]
            result=job.result()
            write_json(locations[key],result)
            completed[key]=result
            summarize(completed,scenarios)
            print(len(completed),key,"seconds",round(result["wall_seconds"]),flush=True)
    assert len(completed)==90
    print(summarize(completed,scenarios),flush=True)


if __name__=="__main__":
    main()
