"""Join full episodes from a directory of JSON reports and/or Kaggle output ZIPs."""
from pathlib import Path
from statistics import fmean
import csv
import json
import math
import zipfile

ARCHIVE = {'scores': {'building_train_1/atlanta_2': {'v6': 0.0026527038891587112, 'occ6': 0.0026527038891587112}, 'building_train_1/denver_7': {'v6': 0.001478254744382765, 'occ6': 0.001478254744382765}, 'building_train_1/fairbanks_1': {'v6': 0.04224089986872641, 'occ6': 0.04222681116418193}, 'building_train_1/phoenix_5': {'v6': 0.014103826837686871, 'occ6': 0.014103826837686871}, 'building_train_1/singapore_8': {'v6': 0.006142472982363685, 'occ6': 0.006142472982363685}, 'building_train_2/atlanta_3': {'v6': 0.002729255745148546, 'occ6': 0.002729255745148546}, 'building_train_2/denver_8': {'v6': 0.00355515246376441, 'occ6': 0.0035545846943322162}, 'building_train_2/fairbanks_2': {'v6': 0.010067486752429718, 'occ6': 0.010067486752429718}, 'building_train_2/phoenix_6': {'v6': 0.007133451385040958, 'occ6': 0.007133451385040958}, 'building_train_2/singapore_1': {'v6': 0.0046466094370654475, 'occ6': 0.0046466094370654475}, 'building_train_4/atlanta_5': {'v6': 0.006228611501900564, 'occ6': 0.006228611501900564}, 'building_train_4/denver_2': {'v6': 0.004605267588621481, 'occ6': 0.004603992629538172}, 'building_train_4/fairbanks_4': {'v6': 0.0010481208513788765, 'occ6': 0.0010481208513788765}, 'building_train_4/phoenix_8': {'v6': 0.0011559622652982768, 'occ6': 0.0011559622652982768}, 'building_train_4/singapore_3': {'v6': 0.006508351158506305, 'occ6': 0.006508351158506305}, 'building_train_5/atlanta_6': {'v6': 0.0040517127369217, 'occ6': 0.0040517127369217}, 'building_train_5/denver_3': {'v6': 0.0033140425047804454, 'occ6': 0.0033140324706386714}, 'building_train_5/fairbanks_5': {'v6': 0.00132014303853783, 'occ6': 0.00132014303853783}, 'building_train_5/phoenix_1': {'v6': 0.0019155016952700627, 'occ6': 0.0019155016952700627}, 'building_train_5/singapore_4': {'v6': 0.005261892222318999, 'occ6': 0.005261892222318999}, 'building_train_7/atlanta_8': {'v6': 0.005758045605972695, 'occ6': 0.005743291148667561}, 'building_train_7/denver_5': {'v6': 0.004095105874768971, 'occ6': 0.004095105874768971}, 'building_train_7/fairbanks_7': {'v6': 0.007120354867250474, 'occ6': 0.007095758559552013}, 'building_train_7/phoenix_3': {'v6': 0.005303263032123205, 'occ6': 0.005303263032123205}, 'building_train_7/singapore_6': {'v6': 0.0053871482662802535, 'occ6': 0.0053871482662802535}, 'building_train_8/atlanta_1': {'v6': 0.0038986556750438064, 'occ6': 0.0038986556750438064}, 'building_train_8/denver_6': {'v6': 0.002960510898538747, 'occ6': 0.002960510898538747}, 'building_train_8/fairbanks_8': {'v6': 0.02052455963967077, 'occ6': 0.020523399857861307}, 'building_train_8/phoenix_4': {'v6': 0.009456057877393254, 'occ6': 0.009456057877393254}, 'building_train_8/singapore_7': {'v6': 0.005198486425096071, 'occ6': 0.005198486425096071}}, 'configs': 'b30e16417479b715ddf3000ae2aed7130cceb44f90c339723085319270b4180f', 'origin': '2593c73d19bf53267dbc36f3167742b39bf740f258a3170d73860ea58a0c7dfb'}
IDS = {'01_full6': '0ba8093d575683420f54e696fc6fe3237a6fc9f4b2ebf49a9bb5743ce15c13eb', '02_h1': 'c2510fb4859d4507ae5c84b9e1e6cea86ac2233c614827cd71c721e9bcbc40d4', '03_h4': '8fd83606bb01666d2ed0653ec708faf807cfe73cc876aa31e1d06d0b8df26a9e', '04_h14': 'cb1bc7bee9a91b05942f4dc805dc63aeb3b9ef43c474ba464a32cdcfd9c3c8ac', '05_h3': '785483025067f89962f0cab60b8ef44f9e44a2dc2277973e0290f883ce46dd48', '06_h13': '0af2ed0d3e48b7e997501f422c36e70ae9b0e6ff8437fd303884d1df7c4ca1f5', '07_h34': 'b4a9687279c6d3464dfbade6b3467102adf837298b7ab6bf3417fa3a94d23024'}
EPS = 1e-12
REF = ARCHIVE["scores"]
NAMES = {"report_" + t + ".json" for t in IDS}


def reports(root):
    for p in sorted(root.rglob("report_*.json")):
        if p.stat().st_size <= 1000000:
            yield str(p), p.read_bytes()
    for p in sorted(root.rglob("*.zip")):
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for entry in z.infolist():
                    if Path(entry.filename).name in NAMES and entry.file_size <= 1000000:
                        yield str(p) + "/" + entry.filename, z.read(entry)


def compare(roots, dest):
    seen = {}
    for root in roots:
        for source, raw in reports(root):
            row = json.loads(raw)
            if row.get("schema") != "cleanv3-30d-v1":
                continue
            tag = row["tag"]
            scores = row["scores"]
            if (tag not in IDS or row["steps"] != 8640 or row["run_id"] != IDS[tag]
                    or set(scores) != set(REF) or any(not isinstance(s,(int,float)) or not math.isfinite(s)
                                                    or s < 0 for s in scores.values())):
                raise ValueError("Báo cáo sai phiên bản hoặc chưa đủ kịch bản. " + source)
            if tag in seen and seen[tag] != row:
                raise ValueError("Hai báo cáo khác nhau cho " + tag + ". Chỉ giữ một lượt chạy.")
            seen[tag] = row
    if not seen:
        raise FileNotFoundError("Cần ít nhất một report_*.json hoặc ZIP từ 01–07.")
    dest.mkdir(parents=True, exist_ok=True)
    values = {t:{s:x[t] for s,x in REF.items()} for t in ("v6","occ6")}
    values.update({t:seen[t]["scores"] for t in sorted(seen)})
    means = {t:fmean(row.values()) for t,row in values.items()}
    def gain(a, b):
        g = [values[a][s]-values[b][s] for s in REF]
        w = sum(x > EPS for x in g)
        l = sum(x < -EPS for x in g)
        return [fmean(g), w, len(g)-w-l, l, min(g)]
    def save(name, header, rows):
        with (dest/name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    ranking = []
    missing = sorted(set(IDS)-set(seen))
    print("Còn thiếu", ", ".join(missing) if missing else "không")
    diags = ["released_zone_steps","checked_zone_steps","occupied_release_zone_steps",
             "unmapped_zone_steps","occ_sensor_disabled_steps"]
    for t in sorted(values, key=means.get):
        g,w,tie,l,worst = gain("occ6",t)
        diag = seen[t]["diagnostics"] if t in seen else {}
        ranking.append([t,means[t],means["v6"]-means[t],g,w,tie,l,worst]+[diag.get(k,"") for k in diags])
        print(f"{t:12s} {means[t]:.12f}  gain vs Occ6 {g:+.12f}   W/T/L {w}/{tie}/{l}")
        if any(diag.get(k,0) for k in diags[2:]):
            print("  Kiểm tra chẩn đoán occupancy trong ranking.csv",diag)
    save("ranking.csv",["policy","score","gain_vs_v6","gain_vs_occ6","wins_vs_occ6","ties_vs_occ6",
                         "losses_vs_occ6","worst_gain_vs_occ6"]+diags,ranking)
    save("scenarios.csv",["scenario",*values],[[s]+[v[s] for v in values.values()] for s in sorted(REF)])
    groups=sorted({s.split("/")[0] for s in REF})
    save("buildings.csv",["building",*values],[[b]+[fmean(v[s] for s in REF if s.startswith(b+"/"))
                                                    for v in values.values()] for b in groups])
    # Compare pairs that differ by one flag. H3 + H4 jointly activate the weekday pricing branch.
    arms = {"":"occ6","1":"02_h1","3":"05_h3","4":"03_h4","13":"06_h13",
            "14":"04_h14","34":"07_h34","134":"01_full6"}
    changes=[]
    for flags, a in arms.items():
        for flag in "134":
            if flag not in flags:
                b=arms["".join(sorted(flags+flag))]
                if a in values and b in values:
                    changes.append(["H"+flag,a,b,*gain(a,b)])
    save("effects.csv",["change","from","to","gain","wins","ties","losses","worst_gain"],changes)
    best=min(seen,key=means.get)
    if means[best] < means["occ6"]-EPS:
        print("Ứng viên có điểm train tốt nhất trong các bản đã chạy",f"submit_{best}.ipynb")
    else:
        print("Chưa có bản nào vượt OccRelax6. Giữ bản OccRelax6 đã lưu.")
    print("Đã lưu các bảng tại",dest)


if __name__=="__main__":
    if "__file__" in globals():
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent)
        args = parser.parse_args()
        compare([args.folder],args.folder/"comparison")
    else:
        roots=[Path.cwd()]
        if Path("/kaggle/input").is_dir():
            roots.append(Path("/kaggle/input"))
        compare(roots,Path.cwd())
