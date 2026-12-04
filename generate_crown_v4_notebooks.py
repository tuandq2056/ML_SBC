"""Generate & synchronize the production Kaggle notebooks for NextGen Crown v4 + Hierarchical Residual PPO:

1. `submit_nextgen_crown_v4_inference_only.ipynb`:
   - Standalone Kaggle submission notebook (`Accelerator: None`, `Internet: OFF`, `0 torch`,
     only attaches Competition `neurips-2026-smart-buildings`).
   - Defaults to `crown_v4_hierarchical_ppo` (`CrownV4HierarchicalRLPolicy`: `NextGenCrownV4Policy` +
     Pure-NumPy Entity-Factored Hierarchical RL actor `< 100 KB`, `hold = 6..12`; auto-loads
     `hierarchical_ppo_weights.json` if attached or falls back to exact Zero-Init Identity =
     `NextGenCrownV4Policy`).
   - Writes all 6 pure-NumPy modules to `/tmp/sbc_mods` so `/kaggle/working/` stays clean
     (only `submission.parquet`).

2. `run_hierarchical_ppo_kaggle.ipynb`:
   - Kaggle GPU training notebook (`isGpuEnabled: True`, `isInternetEnabled: True`,
     `batch_scenarios=10`, `base_policy='crown_v4'`) training Entity-Factored Hierarchical
     Residual PPO directly on `NextGenCrownV4Policy` (ZERO `Data v3`, ZERO `wu_weights`).
   - Exports compact pure-NumPy `/kaggle/working/hierarchical_ppo_weights.json` (`< 100 KB`).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

EMBED_MODULES = (
    "physics_foundation.py",
    "nextgen_physics_base.py",
    "nextgen_boost_policies.py",
    "nextgen_apex_hybrid.py",
    "nextgen_crown_v4.py",
    "hierarchical_residual_ppo.py",
)


def _lines(src: str) -> list[str]:
    return [line + "\n" for line in src.splitlines()]


def _read_mod(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def build_submit_crown_v4_notebook() -> dict:
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}

    md_source = (
        "# Submit NextGen Crown v4 + Entity-Factored Hierarchical RL (`Pure NumPy`, `0 PyTorch`, `Internet = OFF`)\n\n"
        "Notebook nộp bài độc lập chuẩn hóa cho **NeurIPS 2026 Smart Buildings**:\n"
        "- **Settings Kaggle:** `Accelerator: None` | `Internet: OFF` | Chỉ cần gắn Competition **`NeurIPS 2026 - Smart Buildings`** "
        "(tùy chọn gắn thêm Dataset chứa `hierarchical_ppo_weights.json` sau khi train GPU).\n"
        "- Toàn bộ 6 module pure-NumPy được ghi vào `/tmp/sbc_mods` để `/kaggle/working/` **chỉ chứa duy nhất 1 file `submission.parquet`**.\n"
        "- **Kiến trúc `NextGen Crown v4` (`100%` bảo toàn năng lượng trên `Boiler(energy_balance=True)` & `AirSourceHeatPump`, `0` billing exploit, `0` `wu_weights`, `0 torch`):**\n"
        "  1. **Lõi `NextGen Apex v3`:** True Zero-Burner `310 K` Free-Coasting + Step-1 `Tank vs ASHP` detector + Inverse-VAV Coil Sizing + `2R2C ARX` + `Online 8-Feat Solar/Occ RLS` + `5-Step Hard-Shielded MPC` (`_cur_step_empty_relaxed`) + `1-Pass 2R2C Cooling Guard` + `Poisson Vacancy`.\n"
        "  2. **Các nâng cấp đã kiểm chứng ablation `NextGen Crown v4`:**\n"
        "     - `[C2]` Nới kẹp `_free_drift` lạnh `-5.0 -> -8.0 K/bước` (`drift_clip_K = 8.0`).\n"
        "     - `[C1]` `standby_minimum = 262.0 K` + `CtrlY` Group-Level Heating-Rate RLS (`3.5h`, giải mã `dow_sin/cos` nghỉ cuối tuần, lọc bão hòa thực `tg1 < asked - 0.20 K`, `y_safety = 0.92`, Cold-Start Fallback theo nhiệt dung $C_{\\text{tot}}$ cho Ngày 1–2, Deep-Freeze `05:00–06:00` Active Tank Precharge).\n"
        "     - `[C4]` Lưới Economizer `5%` (`0.00..0.65`, cận dưới `-0.5 K`) + Hot-Night Gentle Pre-Cooling (`T > comfort_high + 2.5 K`, `recovery = 2.0`).\n"
        "     - `[C5]` Prior `theta[:, 5]` đồng nhất `0.80` (giữ nguyên envelope `theta[:, :2]` ở `0.75`).\n"
        "  3. **Entity-Factored Pure-NumPy Hierarchical Residual PPO (`zone_net` / `ahu_net` / `plant_net`, `< 100 KB`, `hold = 6` bước):** Zero-Init Identity (`0.000000` tương đương `NextGenCrownV4Policy` khi chưa gắn JSON) và đứng dưới Hard Comfort Shield.\n"
    )

    write_lines = "\n".join(
        f"(MOD_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in EMBED_MODULES
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 6 module pure-NumPy vao /tmp/sbc_mods (giu /kaggle/working sach)\n"
        "import os, sys, tempfile\n"
        "from pathlib import Path\n\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods_crown_v4')\n"
        "MOD_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "if Path('/kaggle/working').exists():\n"
        "    for f in Path('/kaggle/working').glob('*.py'):\n"
        "        f.unlink()\n\n"
        f"{write_lines}\n\n"
        "if str(MOD_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(MOD_DIR))\n"
        "print('Synced pure-NumPy NextGen Crown v4 + Entity-Factored RL modules to:', MOD_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Khoi tao SmartBuildingsInferenceServer & tao /kaggle/working/submission.parquet (0 PyTorch)\n"
        "import json, os, sys, tempfile\n"
        "from pathlib import Path\n"
        "import numpy as np\n\n"
        "for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):\n"
        "    os.environ.setdefault(_k, '1')\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n\n"
        "# Bien the mac dinh: 'crown_v4_hierarchical_ppo' (Zero-Init = NextGenCrownV4Policy; tu dong nap JSON neu co)\n"
        "ACTIVE_VARIANT = 'crown_v4_hierarchical_ppo'\n"
        "MACRO_HOLD_STEPS = 6  # 6..12 steps (30..60 min macro decision hold)\n"
        "INLINE_RL_WEIGHTS = None\n\n"
        "def find_comp_dir():\n"
        "    for c in [\n"
        "        Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),\n"
        "        Path('/kaggle/input/neurips-2026-smart-buildings'),\n"
        "    ]:\n"
        "        if (c / 'smart_buildings').exists() or (c / 'kaggle_evaluation').exists():\n"
        "            return c\n"
        "    if Path('/kaggle/input').exists():\n"
        "        for p in Path('/kaggle/input').rglob('smart_buildings_inference_server.py'):\n"
        "            return p.parent.parent\n"
        "    return None\n\n"
        "def find_rl_weights():\n"
        "    if INLINE_RL_WEIGHTS is not None:\n"
        "        return INLINE_RL_WEIGHTS\n"
        "    for root in (Path('/kaggle/input'), Path('/kaggle/working'), Path.cwd()):\n"
        "        if root.exists():\n"
        "            for p in sorted(root.rglob('hierarchical_ppo_weights.json')):\n"
        "                try:\n"
        "                    data = json.loads(p.read_text(encoding='utf-8'))\n"
        "                    if isinstance(data, dict) and data.get('arch') in ('entity_factored_v3', 'entity_factored_v2'):\n"
        "                        print('Loaded Entity-Factored RL weights from:', p, '| arch:', data.get('arch'))\n"
        "                        return data\n"
        "                except Exception:\n"
        "                    continue\n"
        "    return None\n\n"
        "COMP_DIR = find_comp_dir()\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods_crown_v4')\n"
        "for p in [str(MOD_DIR)] + ([str(COMP_DIR), str(COMP_DIR / 'kaggle_evaluation')] if COMP_DIR else []):\n"
        "    while p in sys.path:\n"
        "        sys.path.remove(p)\n"
        "    sys.path.insert(0, p)\n\n"
        "import nextgen_crown_v4 as ncv4\n"
        "from hierarchical_residual_ppo import CrownV4HierarchicalRLPolicy, make_zero_init_entity_weights\n"
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "if ACTIVE_VARIANT == 'crown_v4_hierarchical_ppo':\n"
        "    _rl_w = find_rl_weights()\n"
        "    if _rl_w is None:\n"
        "        _rl_w = make_zero_init_entity_weights(macro_steps=MACRO_HOLD_STEPS)\n"
        "        print('No external weights attached -> using Zero-Init Identity Entity-Factored RL (exact NextGenCrownV4Policy)')\n"
        "    CrownV4HierarchicalRLPolicy.WEIGHTS_DICT = _rl_w\n"
        "    CrownV4HierarchicalRLPolicy.DEFAULT_MACRO_STEPS = int(_rl_w.get('macro_steps', MACRO_HOLD_STEPS))\n"
        "    BasePolicyCls = CrownV4HierarchicalRLPolicy\n"
        "else:\n"
        "    BasePolicyCls = ncv4.CROWN_V4_REGISTRY[ACTIVE_VARIANT]\n\n"
        "print(f'Active Submission Policy: {ACTIVE_VARIANT} -> {BasePolicyCls.__name__}')\n\n"
        "class SubmissionNextGenCrownV4Policy(BasePolicyCls, smart_buildings_inference_server.Policy):\n"
        "    pass\n\n"
        "inference_server = smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionNextGenCrownV4Policy)\n"
        "if os.getenv('KAGGLE_IS_COMPETITION_RERUN') is not None:\n"
        "    inference_server.serve()\n"
        "else:\n"
        "    assert COMP_DIR is not None, 'Hay Attach competition neurips-2026-smart-buildings vao Input!'\n"
        "    os.environ['HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS'] = '20'\n"
        "    _prev_cwd = os.getcwd()\n"
        "    try:\n"
        "        inference_server.run(competition_data_folder=str(COMP_DIR))\n"
        "    finally:\n"
        "        os.chdir(_prev_cwd)\n"
        "    sub_path = Path('/kaggle/working/submission.parquet')\n"
        "    assert sub_path.exists(), 'Khong tao duoc /kaggle/working/submission.parquet!'\n"
        "    print('Files in /kaggle/working:', [p.name for p in Path('/kaggle/working').iterdir()])\n"
        "    print(f'READY TO SUBMIT: submission.parquet ({sub_path.stat().st_size:,} bytes) created!')\n"
    )

    return {
        "cells": [
            {"cell_type": "markdown", "id": "md_intro", "metadata": {}, "source": _lines(md_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_write_mods", "metadata": {}, "outputs": [], "source": _lines(cell1_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_serve", "metadata": {}, "outputs": [], "source": _lines(cell2_source)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
            "kaggle": {
                "accelerator": "none",
                "isGpuEnabled": False,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_train_ppo_notebook() -> dict:
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}

    md_source = (
        "# Train Active-Masked Entity-Factored RL on NextGen Crown v4 Base (Kaggle GPU/CPU)\n\n"
        "- **Base Foundation:** `NextGenCrownV4Policy` (`0.00971` Public LB; Zero-Init Identity `0.000000` parity).\n"
        "- **3 Positive-Oracle Supervisory Axes + Active Masking (`entity_factored_v3`):**\n"
        "  1. `rl_precond_delta_h` (`02:30–05:30` weekday pre-dawn, conditioned on `CtrlY` `_n_heat` convergence: `+0.5h` Day-1 vs `-0.35h` Learned).\n"
        "  2. `rl_tank_bias_k` (active heating / high pump differential pressure `_last_pump_dp` vs EOD discharge).\n"
        "  3. `rl_ahu_relax_k` (shielded internal-margin `[0, +0.026K]` & EOD coast `[0, +0.035K]` strictly inside `comfort_band`).\n"
        "- **Clean Zero-Init + Cross-Climate Batch PPO:**\n"
        "  - `warmup_from_snapshots=False` (avoids train-building overfitting) with automatic Zero-Init rollback safety.\n"
        "  - Cross-Climate Batch Gradient Accumulation (averages gradients across all 10 trajectories / 5 climates per step).\n"
        "- **Integrated Weak-Spot Diagnostics (Zero Extra Simulation Overhead for Phases + Frozen Val Snapshot X-Ray):**\n"
        "  - Per-phase breakdown (`P1_PREDAWN`, `P2_PREDAWN_LEARNED`, `P3_OCC_STARTUP`, `P4_OCC_MID`, `P5_PUMP_HIGH`, `P6_EOD`) and per-scenario `Δr` at every Val Gate.\n"
        "  - Frozen Snapshot X-Ray (`Iter 06`, `Iter 15`, `BEST_SAVED`) showing exact Base vs RL Actor action deltas and 3h counterfactual outcomes on unseen validation buildings.\n"
        "- **Outputs in `/kaggle/working/`:** `hierarchical_ppo_weights.json` (`< 100 KB` pure-NumPy, `0 torch` at inference), `rl_train_log.txt`, `rl_val_details.csv`, `rl_snapshot_decisions.csv`.\n"
    )

    write_lines = "\n".join(
        f"(CODE_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in EMBED_MODULES
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 6 module vao /tmp/sbc_ppo\n"
        "import tempfile\n"
        "from pathlib import Path\n\n"
        "CODE_DIR = Path('/tmp/sbc_ppo') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_ppo')\n"
        "CODE_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        f"{write_lines}\n\n"
        "print('OK: NextGen Crown v4 + 2-Stage Active-Masked RL modules written to', CODE_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Train 2-Stage Active-Masked Entity RL on NextGen Crown v4 Base (Snapshot Warm-Start -> Masked PPO)\n"
        "import json, os, sys, subprocess, tempfile\n"
        "from pathlib import Path\n\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n"
        "try:\n"
        "    import gin\n"
        "except ImportError:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'gin-config'])\n"
        "    import gin\n\n"
        "CODE_DIR = Path('/tmp/sbc_ppo') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_ppo')\n"
        "OUT_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()\n\n"
        "DATA_ROOT = None\n"
        "for cand in [\n"
        "    Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),\n"
        "    Path('/kaggle/input/neurips-2026-smart-buildings'),\n"
        "    Path('/kaggle/input/smart-buildings-competition'),\n"
        "    Path.cwd(),\n"
        "]:\n"
        "    if cand.exists() and (cand / 'smart_buildings' / 'training_scenarios').exists():\n"
        "        DATA_ROOT = cand\n"
        "        break\n"
        "if DATA_ROOT is None and Path('/kaggle/input').exists():\n"
        "    for hit in sorted(Path('/kaggle/input').rglob('smart_buildings')):\n"
        "        if hit.is_dir() and (hit / 'training_scenarios').exists():\n"
        "            DATA_ROOT = hit.parent\n"
        "            break\n"
        "assert DATA_ROOT is not None, 'Khong tim thay smart_buildings/training_scenarios! Hay attach competition vao Input.'\n\n"
        "for p in [str(DATA_ROOT), str(CODE_DIR)]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n\n"
        "from hierarchical_residual_ppo import train_hierarchical_ppo\n\n"
        "OUT_WEIGHTS = OUT_DIR / 'hierarchical_ppo_weights.json'\n"
        "best_val, base_val = train_hierarchical_ppo(\n"
        "    repo_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    n_iters=15,\n"
        "    n_workers=4,\n"
        "    batch_scenarios=10,  # 2 scenarios/climate across all 5 climates\n"
        "    n_steps=2016,\n"
        "    train_steps=1152,    # 4-day rollout covering Day-1 + Learned CtrlY + Weekend\n"
        "    macro_steps=6,       # 30m supervisory hold\n"
        "    lr=1.5e-4,\n"
        "    ppo_epochs=5,\n"
        "    split_mode='building_fold',\n"
        "    fold_id=1,\n"
        "    base_policy='crown_v4',\n"
        "    warmup_from_snapshots=False,\n"
        "    out_weights=OUT_WEIGHTS,\n"
        ")\n"
        "print(f'DONE | base(nextgen_crown_v4)={base_val:.4f} | best_rl={best_val:.4f} | gain={best_val - base_val:+.4f}')\n"
        "for fname in ['hierarchical_ppo_weights.json', 'rl_train_log.txt', 'rl_val_details.csv', 'rl_snapshot_decisions.csv']:\n"
        "    fp = OUT_DIR / fname\n"
        "    if fp.exists():\n"
        "        print(f'Saved artifact: {fp} ({fp.stat().st_size:,} bytes)')\n"
    )

    return {
        "cells": [
            {"cell_type": "markdown", "id": "md_intro", "metadata": {}, "source": _lines(md_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_write_mods", "metadata": {}, "outputs": [], "source": _lines(cell1_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_train", "metadata": {}, "outputs": [], "source": _lines(cell2_source)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
            "kaggle": {
                "accelerator": "gpu",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    sub_nb = build_submit_crown_v4_notebook()
    sub_path = ROOT / "submit_nextgen_crown_v4_inference_only.ipynb"
    sub_path.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {sub_path.name} ({sub_path.stat().st_size:,} bytes)")

    trn_nb = build_train_ppo_notebook()
    trn_path = ROOT / "run_hierarchical_ppo_kaggle.ipynb"
    trn_path.write_text(json.dumps(trn_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {trn_path.name} ({trn_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
