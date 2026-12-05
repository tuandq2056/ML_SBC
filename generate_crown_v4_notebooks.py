"""Generate & synchronize the production Kaggle notebooks for NextGen Crown v4 + Crown v5 + SMDP Options v4:

1. `submit_nextgen_crown_v4_inference_only.ipynb`:
   - Standalone Kaggle submission notebook (`Accelerator: None`, `Internet: OFF`, `0 PyTorch`,
     only attaches Competition `neurips-2026-smart-buildings`).
   - Defaults to `crown_v5_hierarchical_ppo` (`CrownV5HierarchicalRLPolicy`: `NextGenCrownV5Policy` +
     Pure-NumPy SMDP Options v4 `< 6 KB`; auto-loads `hierarchical_ppo_weights.json` if attached or
     falls back to exact Zero-Init Identity = `NextGenCrownV5Policy`).
   - Writes all 7 pure-NumPy modules to `/tmp/sbc_mods` so `/kaggle/working/` stays clean
     (only `submission.parquet`).

2. `run_hierarchical_ppo_kaggle.ipynb`:
   - Kaggle GPU/CPU training notebook (`isGpuEnabled: True`, `isInternetEnabled: True`,
     `batch_scenarios=10`, `base_policy='crown_v5'`) training Phase-Factored SMDP Options v4
     with `gamma_opt=1.0` & `zero_anchor_relax=True` directly on `NextGenCrownV5Policy`.
   - Exports compact pure-NumPy `/kaggle/working/hierarchical_ppo_weights.json` (`< 6 KB`).

3. `verify_crown_v4_and_rl_snapshots_kaggle.ipynb`:
   - Kaggle CPU (`4` workers, `0 GPU`) Unified Snapshot & Ablation Verifier:
     * Cell 2 (~2-3 min): Unified `Crown v4` + `Crown v5 (H1b)` + `SMDP Options v4` Snapshot Audit.
     * Cell 3 (~2-3 min): Fine 6-position Snapshot Counterfactual RL Oracle on `NextGenCrownV5Policy`.
     * Cell 4 (~15-18 min): 8-Phase Leak Map & 8-Scenario (`2,016` steps) Ablation (`Crown v4` vs `Crown v5`).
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
    "nextgen_crown_v5.py",
    "hierarchical_residual_ppo.py",
)

VERIFY_EXTRA_MODULES = ("crown_v4_verifier.py",)


def _lines(src: str) -> list[str]:
    return [line + "\n" for line in src.splitlines()]


def _read_mod(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def build_submit_crown_v4_notebook() -> dict:
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}

    md_source = (
        "# Submit NextGen Crown v5 (Crown v4 + H1b) + SMDP Options v4 (`Pure NumPy`, `0 PyTorch`, `Internet = OFF`)\n\n"
        "Notebook nộp bài độc lập chuẩn hóa cho **NeurIPS 2026 Smart Buildings**:\n"
        "- **Settings Kaggle:** `Accelerator: None` | `Internet: OFF` | Chỉ cần gắn Competition **`NeurIPS 2026 - Smart Buildings`** "
        "(tùy chọn gắn thêm Dataset chứa `hierarchical_ppo_weights.json` sau khi train SMDP Options v4).\n"
        "- Toàn bộ 7 module pure-NumPy được ghi vào `/tmp/sbc_mods` để `/kaggle/working/` **chỉ chứa duy nhất 1 file `submission.parquet`**.\n"
        "- **Kiến trúc hợp nhất `NextGen Crown v4 + Crown v5 (H1b) + SMDP Options v4` (`0` billing exploit, `0` `wu_weights`, `0 PyTorch`):**\n"
        "  1. **Lõi `Crown v4`:** `2R2C ARX` + Online RLS + `CtrlY` Group RLS + `5-Step Hard-Shielded MPC` + Zero-Burner `310 K` + `Tank vs ASHP` + `SMDP v4` hooks (`rl_precond_delta_h`, `rl_tank_bias_k`, `rl_ahu_relax_k`).\n"
        "  2. **Nâng cấp `Crown v5 (H1b)`:** Căn pha bước cuối `05:55 AM` (`final_step_lead_n=1`, `final_step_oat_c=8.0`) bù trễ `observation_delay = 1` + nới trần cấp nước RL `348 -> 350 K`.\n"
        "  3. **Semi-MDP Options v4 (`< 6 KB` JSON):** Zero-Init Identity (`0.000000` tương đương `NextGenCrownV5Policy` khi chưa gắn JSON) và đứng dưới Hard Comfort Shield.\n"
    )

    write_lines = "\n".join(
        f"(MOD_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in EMBED_MODULES
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 7 module pure-NumPy vao /tmp/sbc_mods (giu /kaggle/working sach)\n"
        "import os, sys, tempfile\n"
        "from pathlib import Path\n\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods_crown_v5')\n"
        "MOD_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "if Path('/kaggle/working').exists():\n"
        "    for f in Path('/kaggle/working').glob('*.py'):\n"
        "        f.unlink()\n\n"
        f"{write_lines}\n\n"
        "if str(MOD_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(MOD_DIR))\n"
        "print('Synced pure-NumPy Crown v4 + Crown v5 + SMDP v4 modules to:', MOD_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Khoi tao SmartBuildingsInferenceServer & tao /kaggle/working/submission.parquet (0 PyTorch)\n"
        "import json, os, sys, tempfile\n"
        "from pathlib import Path\n"
        "import numpy as np\n\n"
        "for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):\n"
        "    os.environ.setdefault(_k, '1')\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n\n"
        "# Bien the mac dinh: 'crown_v5_hierarchical_ppo' (Zero-Init = NextGenCrownV5Policy; tu dong nap JSON neu co)\n"
        "ACTIVE_VARIANT = 'crown_v5_hierarchical_ppo'\n"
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
        "                    if isinstance(data, dict) and data.get('arch') in ('smdp_options_v4', 'entity_factored_v3', 'entity_factored_v2'):\n"
        "                        print('Loaded Supervisory RL weights from:', p, '| arch:', data.get('arch'))\n"
        "                        return data\n"
        "                except Exception:\n"
        "                    continue\n"
        "    return None\n\n"
        "COMP_DIR = find_comp_dir()\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods_crown_v5')\n"
        "for p in [str(MOD_DIR)] + ([str(COMP_DIR), str(COMP_DIR / 'kaggle_evaluation')] if COMP_DIR else []):\n"
        "    while p in sys.path:\n"
        "        sys.path.remove(p)\n"
        "    sys.path.insert(0, p)\n\n"
        "import nextgen_crown_v4 as ncv4\n"
        "import nextgen_crown_v5 as ncv5\n"
        "from hierarchical_residual_ppo import CrownV4HierarchicalRLPolicy, CrownV5HierarchicalRLPolicy, make_zero_init_smdp_weights\n"
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "if ACTIVE_VARIANT in ('crown_v5_hierarchical_ppo', 'crown_v4_hierarchical_ppo'):\n"
        "    _rl_w = find_rl_weights()\n"
        "    if _rl_w is None:\n"
        "        _rl_w = make_zero_init_smdp_weights()\n"
        "        print('No external weights attached -> using Zero-Init SMDP Options v4 (exact Physics Identity)')\n"
        "    _RLCls = CrownV5HierarchicalRLPolicy if ACTIVE_VARIANT == 'crown_v5_hierarchical_ppo' else CrownV4HierarchicalRLPolicy\n"
        "    _RLCls.WEIGHTS_DICT = _rl_w\n"
        "    _RLCls.DEFAULT_MACRO_STEPS = int(_rl_w.get('macro_steps', MACRO_HOLD_STEPS))\n"
        "    BasePolicyCls = _RLCls\n"
        "elif ACTIVE_VARIANT in ncv5.CROWN_V5_REGISTRY:\n"
        "    BasePolicyCls = ncv5.CROWN_V5_REGISTRY[ACTIVE_VARIANT]\n"
        "else:\n"
        "    BasePolicyCls = ncv4.CROWN_V4_REGISTRY[ACTIVE_VARIANT]\n\n"
        "print(f'Active Submission Policy: {ACTIVE_VARIANT} -> {BasePolicyCls.__name__}')\n\n"
        "class SubmissionNextGenCrownV4Policy(BasePolicyCls, smart_buildings_inference_server.Policy):\n"
        "    def __init__(self, building_meta_data, action_spec=None, parameters=None, **kwargs):\n"
        "        if action_spec is None:\n"
        "            action_spec = getattr(building_meta_data, 'action_spec', None)\n"
        "        self._safe_action_spec = action_spec\n"
        "        super().__init__(building_meta_data, action_spec, parameters=parameters, **kwargs)\n\n"
        "    def get_action(self, obs):\n"
        "        try:\n"
        "            return super().get_action(obs)\n"
        "        except Exception:\n"
        "            if hasattr(self, 'action_space') and self.action_space is not None:\n"
        "                return self.action_space.sample()\n"
        "            raise\n\n"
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
        "# Train Phase-Factored Semi-MDP Options (`smdp_options_v4`) on NextGen Crown v5 Base (`Crown v4 + H1b`)\n\n"
        "- **Unified Base (`crown_v5`):** `NextGenCrownV5Policy` (`Crown v4` + OAT-gated `H1b` `05:55 AM` arrival alignment + `350 K` RL water clip) with all `SMDP Options v4` hooks (`rl_precond_delta_h`, `rl_tank_bias_k`, `rl_ahu_relax_k`).\n"
        "- **2 Proven SMDP v4 Fixes Included:**\n"
        "  1. **`gamma_opt = 1.0` Same-Day Telescoping Return:** Loai bo hoan toan bay 'No Nhiet Lien Option' giua `O1_PRECOND` va `O2_OCC_MORN`.\n"
        "  2. **`zero_anchor_relax = True`:** Neo `a_relax(u_1 = -3.0) == 0.000000` khong co buoc nhay gian doan tai `Iter 0`.\n"
        "- **Outputs in `/kaggle/working/`:** `hierarchical_ppo_weights.json`, `rl_train_log.txt`, `rl_val_details.csv`, `rl_option_decisions_val.csv`, `rl_snapshot_decisions.csv`.\n"
    )

    write_lines = "\n".join(
        f"(CODE_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in EMBED_MODULES
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 7 module vao /tmp/sbc_ppo\n"
        "import tempfile\n"
        "from pathlib import Path\n\n"
        "CODE_DIR = Path('/tmp/sbc_ppo') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_ppo')\n"
        "CODE_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        f"{write_lines}\n\n"
        "print('OK: Crown v4 + Crown v5 + SMDP Options v4 modules written to', CODE_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Train Phase-Factored SMDP Options v4 tren nen NextGenCrownV5Policy\n"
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
        "    n_iters=12,\n"
        "    n_workers=4,\n"
        "    batch_scenarios=10,  # Alternating complementary halves -> 100% of 20 train scens in every 2-iter GePPO window\n"
        "    n_steps=2016,\n"
        "    train_steps=1080,    # Sun 06:00 -> Wed 24:00 Midnight (Full Sunday + 3 complete Weekdays: Day-1 ColdStart + 2 Learned)\n"
        "    lr=2.5e-3,\n"
        "    ppo_epochs=8,\n"
        "    split_mode='building_fold',\n"
        "    fold_id=1,\n"
        "    base_policy='crown_v5',\n"
        "    out_weights=OUT_WEIGHTS,\n"
        ")\n"
        "print(f'DONE | base(nextgen_crown_v5)={base_val:.4f} | best_rl={best_val:.4f} | gain={best_val - base_val:+.4f}')\n"
        "for fname in [\n"
        "    'hierarchical_ppo_weights.json',\n"
        "    'rl_train_log.txt',\n"
        "    'rl_val_details.csv',\n"
        "    'rl_option_decisions_val.csv',\n"
        "    'rl_snapshot_decisions.csv',\n"
        "]:\n"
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


def build_verify_snapshot_notebook() -> dict:
    all_mods = EMBED_MODULES + VERIFY_EXTRA_MODULES
    srcs = {m: _read_mod(m) for m in all_mods}

    md_source = (
        "# Unified Snapshot Audit: `Crown v4` + `Crown v5 (H1b)` + `SMDP Options v4`\n"
        "Notebook chạy trên **Kaggle CPU (4 cores, 0 GPU)** để kiểm chứng toàn bộ nhánh kết hợp:\n"
        "1. **Cell 2 (~2-3 phút) — Unified `Crown v4 + Crown v5 (H1b) + SMDP Options v4` Snapshot Audit (`smdp_v5_snapshot_oracle.csv`):**\n"
        "   - So sánh trực tiếp **`Crown v5 (H1b)` vs `Crown v4`** tại cùng trạng thái đóng băng trước `05:00 AM` & `02:00 AM` qua 5 khí hậu (`atlanta_2`, `fairbanks_2`, `denver_2`, `phoenix_3`, `singapore_4`).\n"
        "   - Đo oracle counterfactual của từng cửa sổ **SMDP Options v4** (`O1_PRECOND_DAY1`, `O1_PRECOND_LRN`, `V5_MORNING_0500`, `O2_OCC_MORN`, `O2_OCC_PEAK`, `O3_EOD_COAST`), tách rõ **`d_win`** (trong cửa sổ) và **`d_debt`** (nợ nhiệt / hoàn trả ở pha kế tiếp trong cùng ngày).\n"
        "   - Tự động chấm thêm `hierarchical_ppo_weights.json` nếu bạn attach kèm Input Dataset.\n"
        "2. **Cell 3 (~2-3 phút, tùy chọn) — 6-Position Fine Snapshot RL Oracle Grid trên `NextGenCrownV5Policy` (`48` bước = `4h`).**\n"
        "3. **Cell 4 (~15-18 phút, tùy chọn) — Full 2,016-Step 8-Scenario Ablation & Leak Map (`nextgen_crown_v4` vs `nextgen_crown_v5`, `H2b`, `H4`).**\n"
    )

    write_lines = "\n".join(
        f"(CODE_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in all_mods
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 7 module + crown_v4_verifier.py vao /tmp/sbc_verify\n"
        "import os, sys, subprocess, tempfile, multiprocessing\n"
        "from pathlib import Path\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n"
        "try:\n"
        "    import gin\n"
        "except ImportError:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'gin-config'])\n"
        "    import gin\n"
        "CODE_DIR = Path('/tmp/sbc_verify') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_verify')\n"
        "CODE_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        f"{write_lines}\n\n"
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
        "assert DATA_ROOT is not None, 'Khong tim thay smart_buildings/training_scenarios! Hay attach competition vao Input.'\n"
        "for p in [str(DATA_ROOT), str(CODE_DIR)]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "OUT_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()\n"
        "N_WORKERS = min(4, multiprocessing.cpu_count())\n"
        "print(f'OK: Unified Crown v4 + Crown v5 + SMDP v4 Verifier ready in {CODE_DIR} | DATA_ROOT={DATA_ROOT} | N_WORKERS={N_WORKERS}')\n"
    )

    cell2_source = (
        "# Cell 2 (~2-3 phut): Unified Crown v4 + Crown v5 (H1b) + SMDP Options v4 Snapshot Audit\n"
        "from crown_v4_verifier import run_smdp_v5_snapshot_audit\n\n"
        "df_smdp_v5 = run_smdp_v5_snapshot_audit(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        "    rollout_steps=1152,\n"
        "    n_workers=N_WORKERS,\n"
        ")\n"
    )

    cell3_source = (
        "# Cell 3 (~2-3 phut, tuy chon): Fine 6-Position Snapshot Counterfactual RL Oracle Audit tren NextGenCrownV5Policy\n"
        "from crown_v4_verifier import run_part2_snapshot_rl_oracle\n\n"
        "df_snap = run_part2_snapshot_rl_oracle(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        "    rollout_steps=1152,\n"
        "    horizon=48,\n"
        "    n_workers=N_WORKERS,\n"
        "    base_policy='crown_v5',\n"
        ")\n"
    )

    cell4_source = (
        "# Cell 4 (~15-18 phut, tuy chon): Full 2,016-Step 8-Phase Leak Map & Crown v4 vs Crown v5 Ablation\n"
        "from crown_v4_verifier import run_part1_leak_and_ablation\n\n"
        "df_scen, df_phase = run_part1_leak_and_ablation(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        "    n_steps=2016,\n"
        "    n_workers=N_WORKERS,\n"
        ")\n"
    )

    return {
        "cells": [
            {"cell_type": "markdown", "id": "md_intro", "metadata": {}, "source": _lines(md_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_setup_mods", "metadata": {}, "outputs": [], "source": _lines(cell1_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_smdp_v5_snap", "metadata": {}, "outputs": [], "source": _lines(cell2_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_fine_rl_snap", "metadata": {}, "outputs": [], "source": _lines(cell3_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_full_ablation", "metadata": {}, "outputs": [], "source": _lines(cell4_source)},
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


def main():
    sub_nb = build_submit_crown_v4_notebook()
    sub_path = ROOT / "submit_nextgen_crown_v4_inference_only.ipynb"
    sub_path.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {sub_path.name} ({sub_path.stat().st_size:,} bytes)")

    trn_nb = build_train_ppo_notebook()
    trn_path = ROOT / "run_hierarchical_ppo_kaggle.ipynb"
    trn_path.write_text(json.dumps(trn_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {trn_path.name} ({trn_path.stat().st_size:,} bytes)")

    ver_nb = build_verify_snapshot_notebook()
    ver_path = ROOT / "verify_crown_v4_and_rl_snapshots_kaggle.ipynb"
    ver_path.write_text(json.dumps(ver_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {ver_path.name} ({ver_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
