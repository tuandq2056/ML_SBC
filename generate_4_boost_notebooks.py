"""Generate 4 ready-to-submit Kaggle inference notebooks for tonight's 4 remaining submission slots.

All 4 notebooks:
- Build strictly on teammate Phong's 0.00984 NextGenSymmetricPhysicsPolicy base + genuine physics/ML upgrades.
- Zero `.pt` files, zero PyTorch imports, zero external datasets (`Internet = OFF`, `Accelerator = None`).
- Write helper modules into `/tmp/sbc_mods` so `/kaggle/working/` stays 100% clean (only `submission.parquet`).
- Use the verified SmartBuildingsInferenceServer API (IS_RERUN -> serve(), else 20-step smoke test -> submission.parquet).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "notebooks_meoluoi3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NOTEBOOK_SPECS = [
    (
        "submit_boost1_ultra_hybrid.ipynb",
        "boost4_ultra_hybrid",
        "Slot 1 — NextGen Ultra Hybrid (Champion: -0.000020 vs 0.00984 Base)",
        (
            "Full-stack upgrade on top of `NextGenSymmetricPhysicsPolicy` (Public LB `0.00984`):\n"
            "- **Tank-Aware Free-Coast**: Detects Tank Boiler vs Tankless ASHP online so tank boilers stop firing above `req`.\n"
            "- **Smooth Error-Calibrated Comfort Margin**: Continuous `[0.032 K, 0.080 K]` margin replacing the hard `0.01 K` cliff.\n"
            "- **1-Pass Symmetric ARX Cooling Guard**: Extends morning ARX forecast guard to hot-climate afternoon cooling overshoots.\n"
            "- **Pure-NumPy Test-Time Online Self-Supervised Residual**: 8-feature diurnal/OAT/occupancy residual learner with 5-layer physical safety scaffold.\n"
            "- **Exact Dynamic TOU+Carbon Objective + Pump Power**: Aligns AHU optimization with true competition regret weights.\n"
            "- Local 5-climate 3-day benchmark: **`0.006824`** vs `0.006844` baseline (**`-0.000020`**)."
        ),
    ),
    (
        "submit_boost2_tank_coolguard.ipynb",
        "slot2_tank_coolguard",
        "Slot 2 — NextGen Pure Analytical Physics + Cooling Guard (Zero Online Learning Risk)",
        (
            "Pure analytical physics upgrade on top of `NextGenSymmetricPhysicsPolicy` (Public LB `0.00984`):\n"
            "- **Tank-Aware Free-Coast** + **Smooth Error-Calibrated Margin `[0.032 K, 0.080 K]`** + **1-Pass Symmetric ARX Cooling Guard** + **Exact Dynamic TOU+Carbon Objective**.\n"
            "- Excludes online residual weight updates to hedge against unseen private-test building dynamics."
        ),
    ),
    (
        "submit_boost3_online_residual.ipynb",
        "boost3_online_residual",
        "Slot 3 — NextGen + Pure-NumPy Test-Time Online Self-Supervised Residual (Zero-Regression ML)",
        (
            "Keeps `NextGenSymmetricPhysicsPolicy` (Public LB `0.00984`) physics & margins 100% untouched, adding ONLY:\n"
            "- **Pure-NumPy Test-Time Self-Supervised Nonlinear Thermal Residual Learner** (diurnal solar/internal-gain harmonics, ambient trend, occupancy, inter-zone gradient).\n"
            "- **5-Layer Physical Safety Scaffold**: Zero-Init Identity, smooth `tanh(+-0.40 K)` clamp, cold-zone interlock, per-zone epistemic prefit-MSE gate (`online_err < 0.94 * base_err`), strict observer isolation.\n"
            "- Local 5-climate 3-day benchmark: **`0.006839`** vs `0.006844` baseline (**`-0.000005`**, zero regressions across all 5 climates)."
        ),
    ),
    (
        "submit_boost4_safe_ultra_hybrid.ipynb",
        "slot4_safe_ultra_hybrid",
        "Slot 4 — NextGen Safe Ultra Hybrid (Cold-Climate Protected Full-Stack)",
        (
            "Conservative-margin variant of Slot 1 (`Ultra Hybrid`) tuned for maximum cold-climate safety:\n"
            "- Tighter safety floor (`SMOOTH_MARGIN_MIN_K = 0.036 K`, `SMOOTH_MARGIN_SLOPE = 1.80`, `TANK_MIN_HEATING_TARGET_K = 318.0 K`).\n"
            "- Retains full Tank-Aware Free-Coast + 1-Pass ARX Cooling Guard + Pure-NumPy Online Self-Supervised Residual + Dynamic TOU/Carbon Objective."
        ),
    ),
]


def _lines(src: str) -> list[str]:
    return [line + "\n" for line in src.splitlines()]


def build_notebook(policy_key: str, title: str, desc: str) -> dict:
    pf_src = (ROOT / "physics_foundation.py").read_text(encoding="utf-8")
    ng_src = (ROOT / "nextgen_physics_base.py").read_text(encoding="utf-8")
    bp_src = (ROOT / "nextgen_boost_policies.py").read_text(encoding="utf-8")

    md_source = (
        f"# {title}\n\n"
        f"**Settings Kaggle:** `Accelerator: None` | `Internet: OFF` | **Only attach competition `neurips-2026-smart-buildings`** (zero `.pt` files).\n\n"
        f"{desc}\n"
    )

    cell1_source = (
        "# Cell 1: Write physics_foundation.py, nextgen_physics_base.py & nextgen_boost_policies.py into /tmp/sbc_mods\n"
        "import os, sys, tempfile\n"
        "from pathlib import Path\n\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods')\n"
        "MOD_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "if Path('/kaggle/working').exists():\n"
        "    for f in Path('/kaggle/working').glob('*.py'):\n"
        "        f.unlink()\n\n"
        f"(MOD_DIR / 'physics_foundation.py').write_text({pf_src!r}, encoding='utf-8')\n"
        f"(MOD_DIR / 'nextgen_physics_base.py').write_text({ng_src!r}, encoding='utf-8')\n"
        f"(MOD_DIR / 'nextgen_boost_policies.py').write_text({bp_src!r}, encoding='utf-8')\n\n"
        "if str(MOD_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(MOD_DIR))\n"
        "os.environ['PYTHONPATH'] = str(MOD_DIR) + os.pathsep + os.environ.get('PYTHONPATH', '')\n"
        "print('OK: Modules written to', MOD_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Launch SmartBuildingsInferenceServer & Generate /kaggle/working/submission.parquet\n"
        "import os\n"
        "import sys\n"
        "import tempfile\n"
        "from pathlib import Path\n\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n"
        "os.environ.setdefault('OMP_NUM_THREADS', '1')\n"
        "os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')\n"
        "os.environ.setdefault('MKL_NUM_THREADS', '1')\n\n"
        f"SELECTED_POLICY = {policy_key!r}\n\n"
        "def find_comp_dir():\n"
        "    candidates = [\n"
        "        Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),\n"
        "        Path('/kaggle/input/neurips-2026-smart-buildings'),\n"
        "    ]\n"
        "    for c in candidates:\n"
        "        if (c / 'smart_buildings').exists() or (c / 'kaggle_evaluation').exists():\n"
        "            return c\n"
        "    if Path('/kaggle/input').exists():\n"
        "        for p in Path('/kaggle/input').rglob('smart_buildings_inference_server.py'):\n"
        "            return p.parent.parent\n"
        "    return None\n\n"
        "COMP_DIR = find_comp_dir()\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods')\n"
        "for p in [str(MOD_DIR)] + ([str(COMP_DIR), str(COMP_DIR / 'kaggle_evaluation')] if COMP_DIR else []):\n"
        "    while p in sys.path:\n"
        "        sys.path.remove(p)\n"
        "    sys.path.insert(0, p)\n\n"
        "from nextgen_boost_policies import BOOST_POLICY_REGISTRY\n"
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "BASE_CLS = BOOST_POLICY_REGISTRY[SELECTED_POLICY]\n"
        "IS_RERUN = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is not None\n"
        "print(f'IS_RERUN={IS_RERUN} | SELECTED_POLICY={SELECTED_POLICY} ({BASE_CLS.__name__}) | COMP_DIR={COMP_DIR}')\n\n"
        "class SubmissionNextGenBoostPolicy(BASE_CLS, smart_buildings_inference_server.Policy):\n"
        "    pass\n\n"
        "inference_server = smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionNextGenBoostPolicy)\n"
        "if IS_RERUN:\n"
        "    inference_server.serve()\n"
        "else:\n"
        "    assert COMP_DIR is not None, 'Attach competition neurips-2026-smart-buildings to Input!'\n"
        "    os.environ['HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS'] = '20'\n"
        "    inference_server.run(competition_data_folder=str(COMP_DIR))\n"
        "    sub_path = Path('/kaggle/working/submission.parquet')\n"
        "    assert sub_path.exists(), 'Failed to create /kaggle/working/submission.parquet!'\n"
        "    print('Files in /kaggle/working:', [p.name for p in Path('/kaggle/working').iterdir()])\n"
        "    print(f'READY TO SUBMIT: submission.parquet ({sub_path.stat().st_size:,} bytes) created!')\n"
    )

    return {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "md_intro",
                "metadata": {},
                "source": _lines(md_source),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "code_write_mods",
                "metadata": {},
                "outputs": [],
                "source": _lines(cell1_source),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "code_serve",
                "metadata": {},
                "outputs": [],
                "source": _lines(cell2_source),
            },
        ],
        "metadata": {
            "kaggle": {
                "accelerator": "none",
                "dataSources": [{"sourceType": "competition", "sourceId": 157303}],
                "isGpuEnabled": False,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    for fname, pkey, title, desc in NOTEBOOK_SPECS:
        nb = build_notebook(pkey, title, desc)
        out_path = OUT_DIR / fname
        out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes) -> {pkey}")


if __name__ == "__main__":
    main()
