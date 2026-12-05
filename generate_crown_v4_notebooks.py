"""Generate & synchronize BOTH requested Kaggle notebook suites on GitHub:

- Version 1 (`Crown v4 + Crown v5 (H1b) + SMDP Options v4`):
  * `verify_crown_v5_and_smdp_snapshots_kaggle.ipynb`
  * `run_hierarchical_ppo_crown_v5_kaggle.ipynb`
  * `submit_nextgen_crown_v5_inference_only.ipynb`

- Version 2 (`Crown v6 (Thermal OccSense) + Crown v5 + Crown v4 + SMDP Options v4`):
  * `verify_crown_v6_and_smdp_snapshots_kaggle.ipynb` (also mirrored to `verify_crown_v4_and_rl_snapshots_kaggle.ipynb`)
  * `run_hierarchical_ppo_crown_v6_kaggle.ipynb` (also mirrored to `run_hierarchical_ppo_kaggle.ipynb`)
  * `submit_nextgen_crown_v6_inference_only.ipynb` (also mirrored to `submit_nextgen_crown_v4_inference_only.ipynb`)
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
    "nextgen_crown_v6.py",
    "hierarchical_residual_ppo.py",
)

VERIFY_EXTRA_MODULES = ("crown_v4_verifier.py",)


def _lines(src: str) -> list[str]:
    return [line + "\n" for line in src.splitlines()]


def _read_mod(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def build_submit_notebook(version: str = "crown_v6") -> dict:
    is_v5 = version == "crown_v5"
    active_var = "crown_v5_hierarchical_ppo" if is_v5 else "crown_v6_hierarchical_ppo"
    title_ver = "Crown v5 (Crown v4 + H1b)" if is_v5 else "Crown v6 (Crown v4 + v5 H1b + Thermal OccSense)"
    tmp_tag = "sbc_mods_crown_v5" if is_v5 else "sbc_mods_crown_v6"
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}

    md_source = (
        f"# Submit NextGen {title_ver} + SMDP Options v4 (`Pure NumPy`, `0 PyTorch`, `Internet = OFF`)\n\n"
        "Notebook nộp bài độc lập chuẩn hóa cho **NeurIPS 2026 Smart Buildings**:\n"
        "- **Settings Kaggle:** `Accelerator: None` | `Internet: OFF` | Chỉ cần gắn Competition **`NeurIPS 2026 - Smart Buildings`** "
        "(tùy chọn gắn thêm Dataset chứa `hierarchical_ppo_weights.json` sau khi train SMDP Options v4).\n"
        "- Toàn bộ 8 module pure-NumPy được ghi vào `/tmp/sbc_mods` để `/kaggle/working/` **chỉ chứa duy nhất 1 file `submission.parquet`**.\n"
        f"- **Active Variant mặc định:** `{active_var}` (Zero-Init Identity = đúng hệt bản vật lý gốc khi chưa gắn file JSON; đứng dưới Hard Comfort Shield).\n"
    )

    write_lines = "\n".join(
        f"(MOD_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in EMBED_MODULES
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 8 module pure-NumPy vao /tmp/sbc_mods (giu /kaggle/working sach)\n"
        "import os, sys, tempfile\n"
        "from pathlib import Path\n\n"
        f"MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / {tmp_tag!r})\n"
        "MOD_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "if Path('/kaggle/working').exists():\n"
        "    for f in Path('/kaggle/working').glob('*.py'):\n"
        "        f.unlink()\n\n"
        f"{write_lines}\n\n"
        "if str(MOD_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(MOD_DIR))\n"
        "print('Synced pure-NumPy Crown v4 + Crown v5 + Crown v6 + SMDP v4 modules to:', MOD_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Khoi tao SmartBuildingsInferenceServer & tao /kaggle/working/submission.parquet (0 PyTorch)\n"
        "import json, os, sys, tempfile\n"
        "from pathlib import Path\n"
        "import numpy as np\n\n"
        "for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):\n"
        "    os.environ.setdefault(_k, '1')\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n\n"
        f"ACTIVE_VARIANT = {active_var!r}\n"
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
        f"MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / {tmp_tag!r})\n"
        "for p in [str(MOD_DIR)] + ([str(COMP_DIR), str(COMP_DIR / 'kaggle_evaluation')] if COMP_DIR else []):\n"
        "    while p in sys.path:\n"
        "        sys.path.remove(p)\n"
        "    sys.path.insert(0, p)\n\n"
        "import nextgen_crown_v4 as ncv4\n"
        "import nextgen_crown_v5 as ncv5\n"
        "import nextgen_crown_v6 as ncv6\n"
        "from hierarchical_residual_ppo import (\n"
        "    CrownV4HierarchicalRLPolicy,\n"
        "    CrownV5HierarchicalRLPolicy,\n"
        "    CrownV6HierarchicalRLPolicy,\n"
        "    make_zero_init_smdp_weights,\n"
        ")\n"
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "_RL_MAP = {\n"
        "    'crown_v6_hierarchical_ppo': CrownV6HierarchicalRLPolicy,\n"
        "    'crown_v5_hierarchical_ppo': CrownV5HierarchicalRLPolicy,\n"
        "    'crown_v4_hierarchical_ppo': CrownV4HierarchicalRLPolicy,\n"
        "}\n"
        "if ACTIVE_VARIANT in _RL_MAP:\n"
        "    _rl_w = find_rl_weights()\n"
        "    if _rl_w is None:\n"
        "        _rl_w = make_zero_init_smdp_weights()\n"
        "        print('No external weights attached -> using Zero-Init SMDP Options v4 (exact Physics Identity)')\n"
        "    _RLCls = _RL_MAP[ACTIVE_VARIANT]\n"
        "    _RLCls.WEIGHTS_DICT = _rl_w\n"
        "    _RLCls.DEFAULT_MACRO_STEPS = int(_rl_w.get('macro_steps', MACRO_HOLD_STEPS))\n"
        "    BasePolicyCls = _RLCls\n"
        "elif ACTIVE_VARIANT in ncv6.CROWN_V6_REGISTRY:\n"
        "    BasePolicyCls = ncv6.CROWN_V6_REGISTRY[ACTIVE_VARIANT]\n"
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
        "            if getattr(self, 'last_action', None) is not None:\n"
        "                return self.last_action\n"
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


def build_train_ppo_notebook(version: str = "crown_v6") -> dict:
    is_v5 = version == "crown_v5"
    base_pol = "crown_v5" if is_v5 else "crown_v6"
    title_ver = "NextGen Crown v5 (`Crown v4 + H1b`)" if is_v5 else "NextGen Crown v6 (`Crown v5 H1b + Thermal OccSense`)"
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}

    md_source = (
        f"# Train Phase-Factored Semi-MDP Options (`smdp_options_v4`) on {title_ver}\n\n"
        f"- **Base Policy:** `base_policy={base_pol!r}`.\n"
        "- **2 Proven SMDP v4 Fixes Included:**\n"
        "  1. **`gamma_opt = 1.0` Same-Day Telescoping Return:** Loai bo hoan toan bay 'No Nhiet Lien Option' giua `O1_PRECOND` va `O2_OCC_MORN`.\n"
        "  2. **`zero_anchor_relax = True`:** Neo `a_relax(u_1 = -3.0) == 0.000000` khong co buoc nhay gian doan tai `Iter 0`.\n"
        "- **Outputs in `/kaggle/working/`:** `hierarchical_ppo_weights.json`, `rl_train_log.txt`, `rl_val_details.csv`, `rl_option_decisions_val.csv`, `rl_snapshot_decisions.csv`.\n"
    )

    write_lines = "\n".join(
        f"(CODE_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in EMBED_MODULES
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 8 module vao /tmp/sbc_ppo\n"
        "import tempfile\n"
        "from pathlib import Path\n\n"
        "CODE_DIR = Path('/tmp/sbc_ppo') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_ppo')\n"
        "CODE_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        f"{write_lines}\n\n"
        "print('OK: Crown v4 + Crown v5 + Crown v6 + SMDP Options v4 modules written to', CODE_DIR)\n"
    )

    cell2_source = (
        f"# Cell 2: Train Phase-Factored SMDP Options v4 tren nen {base_pol}\n"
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
        "    train_steps=1080,    # Sun 06:00 -> Wed 24:00 Midnight (Full Sunday + 3 complete Weekdays)\n"
        "    lr=2.5e-3,\n"
        "    ppo_epochs=8,\n"
        "    split_mode='building_fold',\n"
        "    fold_id=1,\n"
        f"    base_policy={base_pol!r},\n"
        "    out_weights=OUT_WEIGHTS,\n"
        ")\n"
        f"print(f'DONE | base({base_pol})={{base_val:.4f}} | best_rl={{best_val:.4f}} | gain={{best_val - base_val:+.4f}}')\n"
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


def build_verify_snapshot_notebook(version: str = "crown_v6") -> dict:
    is_v5 = version == "crown_v5"
    fn_name = "run_smdp_v5_snapshot_audit" if is_v5 else "run_smdp_v6_snapshot_audit"
    roll_n = 1152 if is_v5 else 1440
    base_pol = "crown_v5" if is_v5 else "crown_v6"
    csv_out = "smdp_v5_snapshot_oracle.csv" if is_v5 else "smdp_v6_snapshot_oracle.csv"
    title_hdr = (
        "`Crown v4` + `Crown v5 (H1b)` + `SMDP Options v4`"
        if is_v5
        else "`Crown v6` (`Thermal OccSense`) + `Crown v5 (H1b)` + `Crown v4` + `SMDP Options v4`"
    )

    all_mods = EMBED_MODULES + VERIFY_EXTRA_MODULES
    srcs = {m: _read_mod(m) for m in all_mods}

    md_source = (
        f"# Unified Snapshot Audit: {title_hdr}\n"
        "Notebook chạy trên **Kaggle CPU (4 cores, 0 GPU)** để kiểm chứng nhánh kết hợp:\n"
        f"1. **Cell 2 (~3 phút) — `{fn_name}` (`{csv_out}`):**\n"
        "   - Đo trực tiếp chênh lệch so với `Crown v4` / `Crown v5` và quét toàn bộ **SMDP Options v4** qua đủ 5 khí hậu (`atlanta_2`, `fairbanks_2`, `denver_2`, `phoenix_3`, `singapore_4`), tách rõ **`d_win`** (trong cửa sổ) và **`d_debt`** (nợ nhiệt / hoàn trả ở pha kế tiếp trong cùng ngày).\n"
        "   - Tự động chấm thêm `hierarchical_ppo_weights.json` nếu attach kèm Input Dataset.\n"
        f"2. **Cell 3 (~3 phút, tùy chọn) — 6-Position Fine Snapshot RL Oracle Grid trên `{base_pol}` (`48` bước = `4h`).**\n"
        "3. **Cell 4 (~18 phút, tùy chọn) — Full 2,016-Step 8-Scenario Ablation & Leak Map (`nextgen_crown_v4` vs `nextgen_crown_v5` vs `nextgen_crown_v6`).**\n"
    )

    write_lines = "\n".join(
        f"(CODE_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in all_mods
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 8 module + crown_v4_verifier.py vao /tmp/sbc_verify\n"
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
        f"print(f'OK: Unified {base_pol} + SMDP v4 Verifier ready in {{CODE_DIR}} | DATA_ROOT={{DATA_ROOT}} | N_WORKERS={{N_WORKERS}}')\n"
    )

    cell2_source = (
        f"# Cell 2 (~3 phut): Unified {base_pol} + SMDP Options v4 Snapshot Audit\n"
        f"from crown_v4_verifier import {fn_name}\n\n"
        f"df_smdp = {fn_name}(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        f"    rollout_steps={roll_n},\n"
        "    n_workers=N_WORKERS,\n"
        ")\n"
    )

    cell3_source = (
        f"# Cell 3 (~3 phut, tuy chon): Fine 6-Position Snapshot Counterfactual RL Oracle Audit tren {base_pol}\n"
        "from crown_v4_verifier import run_part2_snapshot_rl_oracle\n\n"
        "df_snap = run_part2_snapshot_rl_oracle(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        f"    rollout_steps={roll_n},\n"
        "    horizon=48,\n"
        "    n_workers=N_WORKERS,\n"
        f"    base_policy={base_pol!r},\n"
        ")\n"
    )

    cell4_source = (
        "# Cell 4 (~18 phut, tuy chon): Full 2,016-Step 8-Phase Leak Map & Crown v4 vs Crown v5 vs Crown v6 Ablation\n"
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
            {"cell_type": "code", "execution_count": None, "id": "code_smdp_snap", "metadata": {}, "outputs": [], "source": _lines(cell2_source)},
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


def _write_nb(nb: dict, fname: str):
    p = ROOT / fname
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {p.name} ({p.stat().st_size:,} bytes)")


def main():
    # --- Suite 1: Crown v4 + Crown v5 (H1b) + SMDP Options v4 ---
    _write_nb(build_verify_snapshot_notebook("crown_v5"), "verify_crown_v5_and_smdp_snapshots_kaggle.ipynb")
    _write_nb(build_train_ppo_notebook("crown_v5"), "run_hierarchical_ppo_crown_v5_kaggle.ipynb")
    _write_nb(build_submit_notebook("crown_v5"), "submit_nextgen_crown_v5_inference_only.ipynb")

    # --- Suite 2: Crown v6 (Thermal OccSense) + Crown v5 + Crown v4 + SMDP Options v4 ---
    nb_ver_v6 = build_verify_snapshot_notebook("crown_v6")
    nb_trn_v6 = build_train_ppo_notebook("crown_v6")
    nb_sub_v6 = build_submit_notebook("crown_v6")

    _write_nb(nb_ver_v6, "verify_crown_v6_and_smdp_snapshots_kaggle.ipynb")
    _write_nb(nb_trn_v6, "run_hierarchical_ppo_crown_v6_kaggle.ipynb")
    _write_nb(nb_sub_v6, "submit_nextgen_crown_v6_inference_only.ipynb")

    # Keep canonical root filenames synchronized to latest Crown v6 + SMDP v4
    _write_nb(nb_ver_v6, "verify_crown_v4_and_rl_snapshots_kaggle.ipynb")
    _write_nb(nb_trn_v6, "run_hierarchical_ppo_kaggle.ipynb")
    _write_nb(nb_sub_v6, "submit_nextgen_crown_v4_inference_only.ipynb")


if __name__ == "__main__":
    main()
