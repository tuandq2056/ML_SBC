"""Rebuild the six 6 K CleanV3 ablations from the verified Full6 notebook."""
import copy
import hashlib
import json
from build_full6_pair import OUTPUT, SOURCE, cell_sources, module_sources, replace_once
from run_full6_week import literal

FLAGS = {"1":"enable_h1_multi_occ", "3":"enable_h3_flow_return", "4":"enable_h4_adaptive_precond"}
ARMS = {"02_h1":"1", "03_h4":"4", "04_h14":"14", "05_h3":"3", "06_h13":"13", "07_h34":"34"}


def main():
    base = json.loads(SOURCE.read_text(encoding="utf8"))
    note, settings, pack, evaluate, export = cell_sources(base)
    setup, data, entry = (literal(pack, key) for key in ("SETUP", "DATA", "ENTRY"))
    candidate = module_sources(setup)["ml_candidate.py"]
    audit, driver, ref = (literal(evaluate, key) for key in ("AUDIT", "DRIVER", "ARCHIVE"))
    suffix = data + entry + audit + driver + json.dumps(ref, sort_keys=True)
    original_id = hashlib.sha256((setup + suffix).encode()).hexdigest()
    for tag, flags in ARMS.items():
        source = candidate.replace("01_full6", tag)
        for flag, parameter in FLAGS.items():
            if flag not in flags:
                source = replace_once(source, parameter + "=True", parameter + "=False")
        new_setup = replace_once(setup, repr(candidate), repr(source))
        run_id = hashlib.sha256((new_setup + suffix).encode()).hexdigest()
        title = " + ".join("H" + f for f in flags)
        cells = (note.replace("01_full6", tag).replace("H1 + H3 + H4", title), settings.replace("01_full6", tag),
                 replace_once(pack, repr(setup), repr(new_setup)), replace_once(evaluate, original_id, run_id), export)
        result = copy.deepcopy(base)
        for cell, text in zip(result["cells"], cells, strict=True):
            cell["source"] = text.splitlines(True)
        (OUTPUT / (tag + ".ipynb")).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf8", newline="\r\n")


if __name__ == "__main__":
    main()
