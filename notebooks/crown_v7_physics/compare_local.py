from pathlib import Path
import argparse
import csv
import json
import math
import zipfile
from statistics import fmean

BASE = "nextgen_crown_v6"
TAGS = ("occ6", "weather", "combined")
PIN = "6cbabdf4fe9e9974a250fdfea453430ffe923191c21f6038cc7e125681931fa0"
EPS = 1e-12
expected = {(f"building_train_{b}", c) for b in (1,2,4,5,7,8)
            for c in ("atlanta","denver","fairbanks","phoenix","singapore")}


def sources(folder):
    for p in sorted(folder.rglob("report_*.json")):
        if p.stat().st_size < 1000000:
            yield str(p), p.read_bytes()
    for p in sorted(folder.rglob("*.zip")):
        if not zipfile.is_zipfile(p):
            continue
        with zipfile.ZipFile(p) as z:
            for item in z.infolist():
                name = Path(item.filename).name
                if name.startswith("report_") and name.endswith(".json") and item.file_size < 1000000:
                    yield f"{p}/{name}", z.read(item)


def compare(folder, dest):
    reports = {}
    signature = None
    baseline = None
    for location, raw in sources(folder):
        r = json.loads(raw)
        if r.get("schema") != "crown-v7-ab-1":
            continue
        tag = r["tag"]
        if tag not in TAGS or r["steps"] != 8640 or r["crown_sha256"] != PIN:
            raise ValueError(f"Sai bản hoặc chưa đủ 8640 bước. Tách tệp này ra trước khi gộp. {location}")
        s = r["scores"]
        pairs = {(k.split("/")[0], k.split("/")[1].split("_")[0]) for k in s if k.count("/")==1}
        if len(s)!=30 or pairs != expected or any(set(v)!={BASE,tag} or
            not all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0 for x in v.values()) for v in s.values()):
            raise ValueError(f"Ma trận điểm không hợp lệ tại {location}")
        if signature is None:
            signature = r["experiment"]
            baseline = {k:v[BASE] for k,v in s.items()}
        if r["experiment"] != signature or set(s) != set(baseline):
            raise ValueError(f"Khác mã nguồn hoặc cấu hình tại {location}")
        err = max(abs(baseline[k]-v[BASE]) for k,v in s.items())
        if err > EPS:
            raise ValueError(f"Đối chứng lệch tối đa {err:.10g} tại {location}. Kiểm tra dữ liệu, seed và phiên bản thư viện.")
        if tag in reports and reports[tag] != r:
            raise ValueError(f"Có hai kết quả khác nhau cho {tag}. Chỉ giữ một lần chạy.")
        reports[tag] = r
    if not reports:
        raise FileNotFoundError("Cần report_*.json hoặc ZIP chứa báo cáo từ các notebook 01–03.")
    tags = [t for t in TAGS if t in reports]
    missing = [t for t in TAGS if t not in tags]
    if missing:
        print("So sánh tạm, còn thiếu", ", ".join(missing))
    names = [BASE]+tags
    table = {k:{BASE:baseline[k], **{t:reports[t]["scores"][k][t] for t in tags}} for k in sorted(baseline)}
    scores = {t:fmean(row[t] for row in table.values()) for t in names}
    ranking = []
    for t in sorted(names,key=scores.get):
        delta = [row[BASE]-row[t] for row in table.values()]
        wins = sum(x>EPS for x in delta)
        losses = sum(x< -EPS for x in delta)
        ranking.append([t,scores[t],fmean(delta),wins,len(delta)-wins-losses,losses,min(delta)])
        print(f"{t:18s} score {scores[t]:.12f}   gain {fmean(delta):+.12f}   W/T/L {wins}/{30-wins-losses}/{losses}")
    def write(name, columns, rows):
        with (dest/name).open("w",newline="",encoding="utf-8-sig") as f:
            wr=csv.writer(f)
            wr.writerow(columns)
            wr.writerows(rows)
    write("ranking.csv",["policy","score","gain_vs_v6","wins","ties","losses","worst_gain"],ranking)
    write("scenarios.csv",["scenario"]+names,[[k]+[row[t] for t in names] for k,row in table.items()])
    buildings = sorted({k.split("/")[0] for k in table})
    by_building = [[b]+[fmean(row[t] for k,row in table.items() if k.startswith(b+"/")) for t in names] for b in buildings]
    write("buildings.csv",["building"]+names,by_building)
    if not missing:
        interaction = scores["occ6"]+scores["weather"]-scores["combined"]-scores[BASE]
        print(f"Gain kết hợp trừ tổng hai gain riêng = {interaction:+.12f}")
    best = min(names,key=scores.get)
    if scores[BASE]-scores[best] <= EPS:
        best=BASE
    src = best if best!=BASE else tags[0]
    if reports[src]["winner"] != best:
        raise ValueError("Bản chọn trong báo cáo khác với kết quả tính lại. Kiểm tra điểm.")
    print("Notebook được chọn trong các bản đã có", f"submit_{src}__{best}.ipynb")
    print("Kết quả CSV lưu tại",dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare full Crown v7 reports or Kaggle ZIPs.")
    parser.add_argument("folder", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[2] / "experiment_logs" / "wave_crown_v7_physics")
    parser.add_argument("--output", type=Path, default=Path("results/crown_v7_physics"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    compare(args.folder, args.output)
