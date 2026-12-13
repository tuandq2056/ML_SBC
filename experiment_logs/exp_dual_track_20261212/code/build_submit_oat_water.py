"""Build standalone Kaggle submission notebook for TwoNodeOATWaterPolicy (W_p20_o0)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_NB = ROOT / "notebooks" / "submit_two_node_dispatch.ipynb"
OAT_CODE = ROOT / "code" / "two_node_oat_water.py"
OUT_NB = ROOT / "notebooks" / "submit_two_node_oat_water_w20_o0.ipynb"


def _mk_md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _mk_code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def main():
    base = json.loads(BASE_NB.read_text(encoding="utf-8"))
    core_src = "".join(base["cells"][1]["source"])
    cell2_src = "".join(base["cells"][2]["source"])

    # Standalone cell 2: strip relative import of TwoNodeDispatchPolicy already defined in cell 1.
    oat_src = OAT_CODE.read_text(encoding="utf-8")
    oat_src = oat_src.replace("from two_node_dispatch import TwoNodeDispatchPolicy\n", "")

    # Point SubmissionPolicy to TwoNodeOATWaterPolicy (W_p20_o0 default: +20 K when OAT < 0 C).
    new_cell3 = cell2_src.replace(
        "class SubmissionPolicy(TwoNodeDispatchPolicy):\n    name = 'two_node_dispatch'",
        "class SubmissionPolicy(TwoNodeOATWaterPolicy):\n    name = 'two_node_oat_water'",
    )
    assert "SubmissionPolicy(TwoNodeOATWaterPolicy)" in new_cell3

    md = (
        "# TwoNodeOATWaterPolicy\n\n"
        "Adjusts `hot_water_active` by `water_delta_k` (default `+20.0 K`, clipped to "
        "`[308.0, 358.0] K`) when the smoothed outdoor temperature is strictly below "
        "`0.0 C`. Otherwise follows `TwoNodeDispatchPolicy`; idle and warm-idle water "
        "targets remain unchanged.\n"
    )

    out = {
        "cells": [
            _mk_md(md),
            _mk_code(core_src),
            _mk_code(oat_src),
            _mk_code(new_cell3),
        ],
        "metadata": base.get("metadata", {}),
        "nbformat": base.get("nbformat", 4),
        "nbformat_minor": base.get("nbformat_minor", 5),
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"BUILT: {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, cells={len(out['cells'])})")


if __name__ == "__main__":
    main()
