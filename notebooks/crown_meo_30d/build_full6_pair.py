"""Build the two 30-day experiments from the verified Full6 submission."""
import ast
import copy
import hashlib
import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
SOURCE = OUTPUT / "01_full6.ipynb"
TAGS = ("09_h3_load", "10_gas_plan_mode")


def cell_sources(book):
    return ["".join(cell["source"]) for cell in book["cells"]]


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old[:70]!r}")
    return source.replace(old, new, 1)


def module_sources(setup):
    return {call.func.value.right.value: call.args[0].value
            for call in ast.walk(ast.parse(setup)) if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute) and call.func.attr in ("write_text", "write_bytes")
            and isinstance(call.func.value, ast.BinOp)}


LOAD_WEIGHT = '''        # Proxy for group sensible heating capacity at maximum zone airflow (W).
        design_heat = self.AIR_CAPACITY * float(np.dot(capacity, np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)))
        heating = float(heat.sum())
        cooling = float(cool.sum())
        load_fraction = min(1.0, heating / max(0.10 * design_heat, 1e-9))
        heating_share = heating / max(heating + cooling, 1e-9)
        w = load_fraction * heating_share'''

GAS_BLOCK = '''            if bool(self.parameters.get("enable_h4_adaptive_precond", False)):
                weekday = bool(
                    self._is_confirmed_weekday(getattr(self, "_last_obs_arr", None))
                    and not getattr(self, "_cur_step_empty_relaxed", False)
                )
            else:
                weekday = bool(getattr(self, "plan_mode", True))'''

COMPARISON = '''    gain = summary["gain_vs_01_full6"]
    best_scenario = gain.idxmax()
    comparison = dict(reference="01_full6", reference_run_id=archive["origin"],
                      mean_score=fmean(scores.values()), mean_reference=fmean(summary["01_full6"]),
                      mean_gain=float(gain.mean()), wins=int((gain > 1e-12).sum()),
                      ties=int((gain.abs() <= 1e-12).sum()), losses=int((gain < -1e-12).sum()),
                      best_scenario=best_scenario, best_gain=float(gain[best_scenario]),
                      mean_gain_without_best=float(gain.drop(best_scenario).mean()))
    report["comparison"] = comparison
    print("Mean gain vs 01_full6 excluding largest gain:", comparison["mean_gain_without_best"],
          "| omitted scenario:", best_scenario)
'''


def build():
    template = json.loads(SOURCE.read_text(encoding="utf8"))
    _, settings, _, evaluation, export = cell_sources(template)
    spec = {}
    exec(evaluation.split("import hashlib,json")[0], spec)
    raw = (OUTPUT / "submit_01_full6.ipynb").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "bf5905a5a1a4a7475f89ef726eac48cf0260b6056ec8d4fa3e5e8a7358a780ea"
    _, original, data, entry = cell_sources(json.loads(raw))
    report = json.loads((ROOT / "experiment_logs/wave_crown_meo/30d/report_01_full6.json").read_text(encoding="utf8"))
    assert report["tag"] == "01_full6" and report["steps"] == 8640
    old_id = hashlib.sha256((original+data+entry+spec["AUDIT"]+spec["DRIVER"]+
                             json.dumps(spec["ARCHIVE"], sort_keys=True)).encode()).hexdigest()
    assert old_id == report["run_id"] and len(report["scores"]) == 30
    assert set(report["scores"]) == set(spec["ARCHIVE"]["scores"])
    archive = dict(scores={s:{"01_full6":v} for s,v in report["scores"].items()},
                   configs=spec["ARCHIVE"]["configs"], origin=old_id)
    mods = module_sources(original)
    assert hashlib.sha256(mods["nextgen_crown_v6.py"]).hexdigest() == "6cbabdf4fe9e9974a250fdfea453430ffe923191c21f6038cc7e125681931fa0"
    team = mods["clean_v3_hypotheses.py"]
    driver = spec["DRIVER"].replace('("v6","occ6")', '("01_full6",)').replace("cleanv3-30d-v1", "full6-ab-30d-v1")
    driver = replace_once(driver,'    atomic(dest / f"report_', COMPARISON+'    atomic(dest / f"report_')
    run_code = evaluation[evaluation.index("import hashlib,json"):]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for tag in TAGS:
        if tag == TAGS[0]:
            policy = replace_once(team, '        w = float(self.parameters.get("h3_flow_weight", 1.0))', LOAD_WEIGHT)
            change = "Trọng số nhiệt độ khí hồi theo lưu lượng tăng tuyến tính đến mức tải sưởi bằng 10% công suất sưởi ước tính của cụm AHU, sau đó nhân với tỷ lệ sưởi trong tổng nhu cầu sưởi và làm mát. Lịch giá gas theo Full6."
        else:
            policy = replace_once(team, GAS_BLOCK, '            weekday = bool(getattr(self, "plan_mode", True))')
            change = "Boiler dùng plan_mode để chọn giá gas ngày thường. Trọng số H3 bằng 1 khi có nhu cầu sưởi. H4 vẫn điều chỉnh thời điểm khởi động buổi sáng."
        setup = replace_once(original, repr(team), repr(policy))
        setup = replace_once(setup, repr(mods["ml_candidate.py"]), repr(replace_once(mods["ml_candidate.py"], "01_full6", tag)))
        compile(policy, tag, "exec")
        key = hashlib.sha256((setup+data+entry+spec["AUDIT"]+driver+json.dumps(archive, sort_keys=True)).encode()).hexdigest()
        note = f"""# {tag} · Thí nghiệm từ 01 Full6

{change}

Gắn dữ liệu cuộc thi NeurIPS 2026 Smart Buildings, chọn CPU, tắt Internet và chọn Run All.
Notebook chỉ chạy ứng viên này trên 6 tòa × 5 khí hậu, mỗi kịch bản 30 ngày (8.640 bước).
Điểm đối chiếu 01_full6 lấy từ lượt verify 30 ngày. Gain dương nghĩa là điểm ứng viên thấp hơn.
Sau khi hoàn thành, tải output gồm report_{tag}.json, các bảng CSV và submit_{tag}.ipynb.
"""
        pack = f"SETUP = {setup!r}\nDATA = {data!r}\nENTRY = {entry!r}\nexec(SETUP)\nexec(DATA)\n"
        evaluate = (f"AUDIT = {spec['AUDIT']!r}\nDRIVER = {driver!r}\nARCHIVE = {archive!r}\n"
                    +replace_once(run_code, old_id, key))
        book = copy.deepcopy(template)
        for cell, source in zip(book["cells"],(note, replace_once(settings,"01_full6",tag),pack,evaluate,export),strict=True):
            cell["source"] = source.splitlines(True)
            if cell["cell_type"] == "code":
                compile(source, cell["id"], "exec")
                cell.update(execution_count=None, outputs=[])
        (OUTPUT / (tag+".ipynb")).write_text(json.dumps(book,ensure_ascii=False,indent=1),encoding="utf8",newline="\r\n")
        print(tag,key)


if __name__ == "__main__":
    build()
