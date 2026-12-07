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


def _build_submit_cell2_source(active_var: str, tmp_tag: str, inline_weights_expr: str = "None") -> str:
    return (
        "# Cell 2: Khoi tao SmartBuildingsInferenceServer & tao /kaggle/working/submission.parquet (0 PyTorch)\n"
        "import json, os, sys, tempfile\n"
        "from pathlib import Path\n"
        "import numpy as np\n\n"
        "for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):\n"
        "    os.environ.setdefault(_k, '1')\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n\n"
        f"ACTIVE_VARIANT = {active_var!r}\n"
        "MACRO_HOLD_STEPS = 6  # 6..12 steps (30..60 min macro decision hold)\n"
        f"INLINE_RL_WEIGHTS = {inline_weights_expr}\n\n"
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
        "        print('Loaded INLINE Supervisory RL weights | arch:', INLINE_RL_WEIGHTS.get('arch'), '| zero_init:', INLINE_RL_WEIGHTS.get('zero_init_identity'))\n"
        "        return INLINE_RL_WEIGHTS\n"
        "    for root in (Path('/kaggle/input'), Path('/kaggle/working'), Path.cwd()):\n"
        "        if root.exists():\n"
        "            for p in sorted(root.rglob('hierarchical_ppo_weights.json')):\n"
        "                try:\n"
        "                    data = json.loads(p.read_text(encoding='utf-8'))\n"
        "                    if isinstance(data, dict) and data.get('arch') in (\n"
        "                        'smdp_options_v5', 'smdp_options_v4', 'entity_factored_v3', 'entity_factored_v2'\n"
        "                    ):\n"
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
        "        _rl_w = make_zero_init_smdp_weights(arch='smdp_options_v5')\n"
        "        print('No external weights attached -> using Zero-Init SMDP Options v5 (exact Physics Identity)')\n"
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


def build_submit_notebook(version: str = "crown_v6") -> dict:
    is_v5 = version == "crown_v5"
    active_var = "crown_v5_hierarchical_ppo" if is_v5 else "crown_v6_hierarchical_ppo"
    title_ver = "Crown v5 (Crown v4 + H1b)" if is_v5 else "Crown v6 (Crown v4 + v5 H1b + Thermal OccSense)"
    tmp_tag = "sbc_mods_crown_v5" if is_v5 else "sbc_mods_crown_v6"
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}

    md_source = (
        f"# Submit NextGen {title_ver} + SMDP Options v5/v4 (`Pure NumPy`, `0 PyTorch`, `Internet = OFF`)\n\n"
        "Notebook nộp bài độc lập chuẩn hóa cho **NeurIPS 2026 Smart Buildings**:\n"
        "- **Settings Kaggle:** `Accelerator: None` | `Internet: OFF` | Chỉ cần gắn Competition **`NeurIPS 2026 - Smart Buildings`** "
        "(tùy chọn gắn thêm Dataset/Notebook Output chứa `hierarchical_ppo_weights.json`, hoặc dùng trực tiếp file `submit_crown_v6_smdp_trained.ipynb` đã nhúng sẵn `INLINE_RL_WEIGHTS` từ bước train GPU).\n"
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
        "print('Synced pure-NumPy Crown v4 + Crown v5 + Crown v6 + SMDP v5/v4 modules to:', MOD_DIR)\n"
    )

    cell2_source = _build_submit_cell2_source(active_var=active_var, tmp_tag=tmp_tag, inline_weights_expr="None")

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


def build_train_ppo_notebook(version: str = "crown_v6", arch: str = "smdp_options_v5") -> dict:
    is_v5 = version == "crown_v5"
    base_pol = "crown_v5" if is_v5 else "crown_v6"
    active_var = "crown_v5_hierarchical_ppo" if is_v5 else "crown_v6_hierarchical_ppo"
    tmp_tag = "sbc_mods_crown_v5" if is_v5 else "sbc_mods_crown_v6"
    trained_sub_name = f"submit_{base_pol}_smdp_trained.ipynb"
    title_ver = "NextGen Crown v5 (`Crown v4 + H1b`)" if is_v5 else "NextGen Crown v6 (`Crown v5 H1b + Thermal OccSense`)"
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}
    sub_md_tpl = (
        f"# Submit Trained {base_pol} + {arch} (`Pure NumPy`, `0 PyTorch`, `Internet = OFF`)\n\n"
        f"- Tu dong xuat tu phien train GPU (`base={base_pol}`, `best_rl=__BEST_VAL__`, `gain=__GAIN_VAL__`).\n"
        "- **Settings khi Submit tren Kaggle:** `Accelerator: None` | `Internet: OFF` | Chi can attach duy nhat Competition `NeurIPS 2026 - Smart Buildings` (trong so RL da nhung san trong `INLINE_RL_WEIGHTS`).\n"
    )
    sub_c1_tpl = (
        "# Cell 1: Ghi toan bo 8 module pure-NumPy vao /tmp/sbc_mods (giu /kaggle/working sach)\n"
        "import os, sys, tempfile\n"
        "from pathlib import Path\n\n"
        f"MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / {tmp_tag!r})\n"
        "MOD_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "if Path('/kaggle/working').exists():\n"
        "    for f in Path('/kaggle/working').glob('*.py'):\n"
        "        f.unlink()\n\n"
        "__WRITE_LINES_PLACEHOLDER__\n\n"
        "if str(MOD_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(MOD_DIR))\n"
        "print('Synced pure-NumPy modules to:', MOD_DIR)\n"
    )
    sub_cell2_tpl = _build_submit_cell2_source(
        active_var=active_var,
        tmp_tag=tmp_tag,
        inline_weights_expr="__INLINE_RL_WEIGHTS_PLACEHOLDER__",
    )

    md_source = (
        f"# Train Phase-Factored Semi-MDP Options (`{arch}` 3-Pillar CRN + Counterfactual + GePPO) on {title_ver}\n\n"
        f"- **Base Policy:** `base_policy={base_pol!r}` | **SMDP Arch:** `{arch}`.\n"
        "- **3 Tru Cot Hoc Thuc Chat + Auto-Export Submit:**\n"
        "  1. **Per-Step Common Random Numbers (`CRN`):** Dong bo tuyet doi hat giong Numba/NumPy/Python theo `(scenario, step)`, triet tieu `0.000000` nhieu doi luu ngoai lai.\n"
        "  2. **Stage-1 Multi-Arm Counterfactual Gauss-Hermite (`RELAX_PRIOR=-0.35`, `ARX Dynamic Barrier`):** Nhanh doi chung truc tiep tren 20 kich ban Train (`o1_lrn`, `o2_morn`, `o2_peak`, `o3`) + toi uu ky vong kha vi 320 buoc.\n"
        "  3. **Stage-2 Reference-Anchored Closed-Loop GePPO (`gamma_opt=0.55`):** Tinh chinh tuong tac nhieu ngay quanh neo `Stage1_CF` (`ref_model`) + chon checkpoint theo Risk Score.\n"
        f"- **Outputs in `/kaggle/working/`:** `hierarchical_ppo_weights.json`, `{trained_sub_name}` (notebook nop bai nhung san trong so RL, `Internet=OFF`, `0 PyTorch`), `rl_train_log.txt`, `rl_val_details.csv`, `rl_option_decisions_val.csv`, `rl_snapshot_decisions.csv`, `*_crn_*.pkl.gz`.\n"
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
        f"print('OK: Crown v4 + Crown v5 + Crown v6 + {arch} (unlocked) modules written to', CODE_DIR)\n"
    )

    cell2_source = (
        f"# Cell 2: Train Phase-Factored SMDP Options ({arch} Mo Khoa) tren nen {base_pol}\n"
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
        "N_WORKERS = min(10, os.cpu_count() or 4)\n"
        "best_val, base_val = train_hierarchical_ppo(\n"
        "    repo_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    n_iters=10,\n"
        "    n_workers=N_WORKERS,\n"
        "    batch_scenarios=10,  # Alternating complementary halves -> 100% of 20 train scens in every 2-iter GePPO window\n"
        "    n_steps=2016,\n"
        "    train_steps=1368,    # Sun 06:00 -> Thu 24:00 Midnight (Sun + Mon + Tue + Wed + Thu -> o1_lrn & OccSense calibrated)\n"
        "    lr=2.5e-3,\n"
        "    gamma_opt=0.55,\n"
        "    beta_anchor=0.015,\n"
        "    kl_stop=0.035,\n"
        "    ppo_epochs=8,\n"
        "    split_mode='building_fold',\n"
        "    fold_id=1,\n"
        f"    base_policy={base_pol!r},\n"
        f"    arch={arch!r},\n"
        "    zero_baseline=True,\n"
        "    climate_balance=True,\n"
        "    cosine_lr=True,\n"
        "    out_weights=OUT_WEIGHTS,\n"
        ")\n"
        f"print(f'DONE | base({base_pol})={{base_val:.4f}} | best_rl={{best_val:.4f}} | gain={{best_val - base_val:+.4f}}')\n\n"
        "# Tu dong xuat notebook nop bai doc lap da nhung san INLINE_RL_WEIGHTS (Internet=OFF, Accelerator=None, 0 PyTorch)\n"
        "if OUT_WEIGHTS.exists():\n"
        "    _w_obj = json.loads(OUT_WEIGHTS.read_text(encoding='utf-8'))\n"
        f"    _mods = {list(EMBED_MODULES)!r}\n"
        "    _w_lines = '\\n'.join(\n"
        "        f'(MOD_DIR / {m!r}).write_text({(CODE_DIR / m).read_text(encoding=\"utf-8\")!r}, encoding=\\'utf-8\\')' for m in _mods\n"
        "    )\n"
        f"    _sub_md = {sub_md_tpl!r}.replace('__BEST_VAL__', f'{{best_val:.4f}}').replace('__GAIN_VAL__', f'{{best_val - base_val:+.4f}}')\n"
        f"    _sub_c1 = {sub_c1_tpl!r}.replace('__WRITE_LINES_PLACEHOLDER__', _w_lines)\n"
        f"    _sub_c2 = {sub_cell2_tpl!r}.replace('__INLINE_RL_WEIGHTS_PLACEHOLDER__', repr(_w_obj))\n"
        "    _sub_nb = {\n"
        "        'cells': [\n"
        "            {'cell_type': 'markdown', 'id': 'md_intro', 'metadata': {}, 'source': [l + '\\n' for l in _sub_md.splitlines()]},\n"
        "            {'cell_type': 'code', 'execution_count': None, 'id': 'code_write_mods', 'metadata': {}, 'outputs': [], 'source': [l + '\\n' for l in _sub_c1.splitlines()]},\n"
        "            {'cell_type': 'code', 'execution_count': None, 'id': 'code_serve', 'metadata': {}, 'outputs': [], 'source': [l + '\\n' for l in _sub_c2.splitlines()]},\n"
        "        ],\n"
        "        'metadata': {\n"
        "            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},\n"
        "            'language_info': {'name': 'python', 'version': '3.12.0'},\n"
        "            'kaggle': {'accelerator': 'none', 'isGpuEnabled': False, 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook'},\n"
        "        },\n"
        "        'nbformat': 4,\n"
        "        'nbformat_minor': 5,\n"
        "    }\n"
        f"    (OUT_DIR / {trained_sub_name!r}).write_text(json.dumps(_sub_nb, indent=1, ensure_ascii=False), encoding='utf-8')\n\n"
        "for fname in [\n"
        "    'hierarchical_ppo_weights.json',\n"
        f"    {trained_sub_name!r},\n"
        "    'rl_train_log.txt',\n"
        "    'rl_val_details.csv',\n"
        "    'rl_option_decisions_val.csv',\n"
        "    'rl_snapshot_decisions.csv',\n"
        "]:\n"
        "    fp = OUT_DIR / fname\n"
        "    if fp.exists():\n"
        "        print(f'Saved artifact: {fp} ({fp.stat().st_size:,} bytes)')\n"
        "for fp in sorted(OUT_DIR.glob('*_crn_*.pkl.gz')):\n"
        "    print(f'Saved cache: {fp} ({fp.stat().st_size:,} bytes)')\n"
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
    roll_n = 864 if is_v5 else 1080
    base_pol = "crown_v5" if is_v5 else "crown_v6"
    csv_out = "smdp_v5_snapshot_oracle.csv" if is_v5 else "smdp_v6_snapshot_oracle.csv"
    title_hdr = (
        "`Crown v4` + `Crown v5 (H1b)` + `SMDP Options v5/v4`"
        if is_v5
        else "`Crown v6` (`Thermal OccSense`) + `Crown v5 (H1b)` + `Crown v4` + `SMDP Options v5/v4`"
    )

    all_mods = EMBED_MODULES + VERIFY_EXTRA_MODULES
    srcs = {m: _read_mod(m) for m in all_mods}

    md_source = (
        f"# Unified Snapshot Audit (Rut Gon): {title_hdr}\n"
        "Notebook chạy trên **Kaggle CPU (4 cores, 0 GPU)**:\n"
        f"1. **Cell 2 (~8–10 phút) — `{fn_name}` (`{csv_out}`):** So sánh trực tiếp với `Crown v4` / `Crown v5` và quét gọn bộ trục **SMDP Options** (`d_win` & `d_debt`).\n"
        f"2. **Cell 3 (~8 phút, tùy chọn) — 6-Position Fine Snapshot Grid trên `{base_pol}`.**\n"
        "3. **Cell 4 (~12–15 phút, rút gọn còn đúng 3 bản `v4 / v5 / v6`) — Full 2,016-Step 8-Scenario Benchmark.**\n"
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
        f"print(f'OK: Unified {base_pol} + SMDP Verifier ready in {{CODE_DIR}} | DATA_ROOT={{DATA_ROOT}} | N_WORKERS={{N_WORKERS}}')\n"
    )

    cell2_source = (
        f"# Cell 2 (~8-10 phut): Unified {base_pol} + SMDP Options Snapshot Audit (rut gon)\n"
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
        f"# Cell 3 (~8 phut, tuy chon): Fine 6-Position Snapshot Counterfactual RL Oracle Audit tren {base_pol}\n"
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
        "# Cell 4 (~12-15 phut, rut gon dung 3 ban): Full 2,016-Step Benchmark (Crown v4 vs Crown v5 vs Crown v6)\n"
        "from crown_v4_verifier import run_part1_leak_and_ablation\n\n"
        "df_scen, df_phase = run_part1_leak_and_ablation(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        "    candidates=['nextgen_crown_v4', 'nextgen_crown_v5', 'nextgen_crown_v6'],\n"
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


def build_ablation_cpu_notebook() -> dict:
    """CPU Notebook: Full 10-Scenario Fold-1 Base Component & `v6 -> v4` Transfer Ablation."""
    all_mods = EMBED_MODULES + VERIFY_EXTRA_MODULES
    srcs = {m: _read_mod(m) for m in all_mods}

    md_source = (
        "# Ablation Suite (CPU 4 cores): Base Physics (`v4` vs `v4 + v6 modules` vs `v5` vs `v6` vs `crown_v6_full`)\n\n"
        "Notebook đánh giá **7 biến thể vật lý** trên đúng **10 kịch bản Validation Unseen (`Fold-1`, 2.016 bước = 7 ngày)** "
        "cùng tập với quá trình RL training để trả lời dứt điểm:\n"
        "1. `nextgen_crown_v4` (Public LB 0.00971) vs `nextgen_crown_v5` (`+ H1b`).\n"
        "2. Tư tưởng của **`v6` / `nmindui`** áp trực tiếp lên **`v4` cũ** có giúp gì không (`v4_plus_occsense`, `v4_plus_mp2`, `v4_plus_modestep`)?\n"
        "3. Kết hợp đầy đủ `nextgen_crown_v6` (`v5 + OccSense`) vs `crown_v6_full` (`v5 + OccSense + MP2 + ModeStep`) khác gì?\n\n"
        "- **Outputs in `/kaggle/working/`:** `ablation_base_fold1_ablation_summary.csv`, `ablation_base_fold1_ablation_scenarios.csv`, `ablation_base_fold1_phase_leaks.csv`, `smdp_v6_snapshot_oracle.csv`.\n"
    )

    write_lines = "\n".join(
        f"(CODE_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in all_mods
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo module + crown_v4_verifier.py vao /tmp/sbc_ablate\n"
        "import os, sys, subprocess, tempfile, multiprocessing\n"
        "from pathlib import Path\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n"
        "try:\n"
        "    import gin\n"
        "except ImportError:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'gin-config'])\n"
        "    import gin\n"
        "CODE_DIR = Path('/tmp/sbc_ablate') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_ablate')\n"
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
        "print(f'OK: Base/Transfer Ablation ready | DATA_ROOT={DATA_ROOT} | N_WORKERS={N_WORKERS}')\n"
    )

    cell2_source = (
        "# Cell 2 (~1.5-2h CPU): Fold-1 10-Scenario 7-Day Full Base & v6->v4 Transfer Ablation\n"
        "from crown_v4_verifier import run_part1_leak_and_ablation\n\n"
        "CANDIDATES_TO_RUN = [\n"
        "    'nextgen_crown_v4',   # Public LB 0.00971 baseline\n"
        "    'v4_plus_occsense',   # Crown v4 + chi rieng Thermal OccSense cua v6\n"
        "    'v4_plus_mp2',        # Crown v4 + chi rieng Multi-Pressure 2-level cua nmindui/v6\n"
        "    'v4_plus_modestep',   # Crown v4 + chi rieng ModeStep 06:00/19:00 isolation\n"
        "    'nextgen_crown_v5',   # Crown v4 + H1b adaptive cold-start\n"
        "    'nextgen_crown_v6',   # Crown v5 + Thermal OccSense\n"
        "    'crown_v6_full',      # Crown v6 + MP2 + ModeStep\n"
        "]\n"
        "df_scen, df_phase = run_part1_leak_and_ablation(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        "    scenarios='fold1',\n"
        "    candidates=CANDIDATES_TO_RUN,\n"
        "    n_steps=2016,\n"
        "    n_workers=N_WORKERS,\n"
        "    fold_id=1,\n"
        "    out_prefix='ablation_base_fold1',\n"
        ")\n"
    )

    cell3_source = (
        "# Cell 3 (~3 phut, tuy chon): Unified SMDP Snapshot Oracle (5 khi hau)\n"
        "from crown_v4_verifier import run_smdp_v6_snapshot_audit\n\n"
        "df_snap = run_smdp_v6_snapshot_audit(\n"
        "    code_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        "    rollout_steps=1440,\n"
        "    n_workers=N_WORKERS,\n"
        ")\n"
    )

    return {
        "cells": [
            {"cell_type": "markdown", "id": "md_intro", "metadata": {}, "source": _lines(md_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_setup_mods", "metadata": {}, "outputs": [], "source": _lines(cell1_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_base_ablation", "metadata": {}, "outputs": [], "source": _lines(cell2_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_snap_audit", "metadata": {}, "outputs": [], "source": _lines(cell3_source)},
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


def build_ablation_rl_notebook() -> dict:
    """GPU Notebook: Multi-Case RL Algorithm (`smdp_options_v4` vs `v5`) & Base-Pairing (`v4`/`v5`/`v6`) Ablation."""
    srcs = {m: _read_mod(m) for m in EMBED_MODULES}

    md_source = (
        "# RL Multi-Case Ablation Suite (GPU): Thuật Toán Học `smdp_options_v5` × Đổi Base (`v4` vs `v5` vs `v6`)\n\n"
        "Chạy tuần tự **4 trường hợp thực nghiệm khoa học** trên cùng `Fold-1` (20 Train / 10 Unseen Val Scenarios, 2.016 bước) "
        "có **dùng lại Base Cache (`val_base_map`/`trn_base_map`)** để tiết kiệm ~30 phút:\n\n"
        "| Case | Base Policy | RL Arch & Cải Thiện Thuật Toán | Mục tiêu kiểm chứng |\n"
        "|---|---|---|---|\n"
        "| `1_RL_v4_1_on_CrownV4` | `crown_v4` | `smdp_options_v4` + **Zero-Baseline RMS + Climate Balance + Cosine LR** | Đo riêng hiệu quả sửa credit/baseline trên nền v4 cũ |\n"
        "| `2_RL_v5_on_CrownV4` | `crown_v4` | `smdp_options_v5` (tách `o1_day1`/`o1_lrn` + POMDP `Occ`/`Noise` + `comfort_guard`) | Đo hiệu quả đưa tư tưởng v6 vào kiến trúc học RL trên nền v4 |\n"
        "| `3_RL_v5_on_CrownV5` | `crown_v5` (`+H1b`) | `smdp_options_v5` | Đổi base sang v5 có thắng RL tự học trên v4 không? |\n"
        "| `4_RL_v5_on_CrownV6` | `crown_v6` (`+OccSense`) | `smdp_options_v5` | Base v6 (OccSense) + RL v5 (POMDP+Guard) có cộng hưởng tối đa? |\n\n"
        "- **Outputs in `/kaggle/working/`:** `ablation_rl_summary.csv`, `hierarchical_ppo_weights.json` (bản tốt nhất), `best_ablation_meta.json`, và thư mục từng case trong `ablation_cases/`.\n"
    )

    write_lines = "\n".join(
        f"(CODE_DIR / {m!r}).write_text({srcs[m]!r}, encoding='utf-8')" for m in EMBED_MODULES
    )
    cell1_source = (
        "# Cell 1: Ghi toan bo 8 module vao /tmp/sbc_rl_ablate\n"
        "import tempfile\n"
        "from pathlib import Path\n\n"
        "CODE_DIR = Path('/tmp/sbc_rl_ablate') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_rl_ablate')\n"
        "CODE_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        f"{write_lines}\n\n"
        "print('OK: RL Multi-Case Ablation modules written to', CODE_DIR)\n"
    )

    cell2_source = (
        "# Cell 2 (~5-6h GPU): Chay 4 Case RL Ablation co dung chung Base Cache\n"
        "import json, os, sys, subprocess, tempfile\n"
        "from pathlib import Path\n\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n"
        "try:\n"
        "    import gin\n"
        "except ImportError:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'gin-config'])\n"
        "    import gin\n\n"
        "CODE_DIR = Path('/tmp/sbc_rl_ablate') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_rl_ablate')\n"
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
        "from hierarchical_residual_ppo import run_rl_ablation_suite\n\n"
        "CASES_TO_RUN = [\n"
        "    {\n"
        "        'name': '1_RL_v4_1_on_CrownV4',\n"
        "        'base_policy': 'crown_v4',\n"
        "        'arch': 'smdp_options_v4',\n"
        "        'zero_baseline': True,\n"
        "        'climate_balance': True,\n"
        "        'cosine_lr': True,\n"
        "        'note': 'Legacy v4 arch + Zero-Baseline RMS + Climate Balance on Crown v4',\n"
        "    },\n"
        "    {\n"
        "        'name': '2_RL_v5_on_CrownV4',\n"
        "        'base_policy': 'crown_v4',\n"
        "        'arch': 'smdp_options_v5',\n"
        "        'zero_baseline': True,\n"
        "        'climate_balance': True,\n"
        "        'cosine_lr': True,\n"
        "        'note': 'SMDP v5 (split o1 + POMDP Occ/Noise + guard) on Crown v4 (cached base)',\n"
        "    },\n"
        "    {\n"
        "        'name': '3_RL_v5_on_CrownV5',\n"
        "        'base_policy': 'crown_v5',\n"
        "        'arch': 'smdp_options_v5',\n"
        "        'zero_baseline': True,\n"
        "        'climate_balance': True,\n"
        "        'cosine_lr': True,\n"
        "        'note': 'SMDP v5 paired with Crown v5 (v4 + H1b adaptive cold-start)',\n"
        "    },\n"
        "    {\n"
        "        'name': '4_RL_v5_on_CrownV6',\n"
        "        'base_policy': 'crown_v6',\n"
        "        'arch': 'smdp_options_v5',\n"
        "        'zero_baseline': True,\n"
        "        'climate_balance': True,\n"
        "        'cosine_lr': True,\n"
        "        'note': 'SMDP v5 paired with Crown v6 (v5 + Thermal OccSense)',\n"
        "    },\n"
        "]\n\n"
        "df_ablation = run_rl_ablation_suite(\n"
        "    repo_dir=CODE_DIR,\n"
        "    data_root=DATA_ROOT,\n"
        "    out_dir=OUT_DIR,\n"
        "    cases=CASES_TO_RUN,\n"
        "    n_iters=8,\n"
        "    n_workers=4,\n"
        "    batch_scenarios=10,\n"
        "    n_steps=2016,\n"
        "    train_steps=1080,\n"
        "    lr=2.5e-3,\n"
        "    fold_id=1,\n"
        "    seed=42,\n"
        ")\n"
    )

    cell3_source = (
        "# Cell 3: Hien thi bang tong hop & danh sach file ket qua trong /kaggle/working\n"
        "import pandas as pd\n"
        "summary_p = OUT_DIR / 'ablation_rl_summary.csv'\n"
        "if summary_p.exists():\n"
        "    display(pd.read_csv(summary_p))\n"
        "for fp in sorted(OUT_DIR.rglob('*')):\n"
        "    if fp.is_file():\n"
        "        print(f'{fp.relative_to(OUT_DIR)} ({fp.stat().st_size:,} bytes)')\n"
    )

    return {
        "cells": [
            {"cell_type": "markdown", "id": "md_intro", "metadata": {}, "source": _lines(md_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_write_mods", "metadata": {}, "outputs": [], "source": _lines(cell1_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_run_ablation", "metadata": {}, "outputs": [], "source": _lines(cell2_source)},
            {"cell_type": "code", "execution_count": None, "id": "code_summary", "metadata": {}, "outputs": [], "source": _lines(cell3_source)},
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


def _write_nb(nb: dict, fname: str):
    p = ROOT / fname
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {p.name} ({p.stat().st_size:,} bytes)")


def main():
    # --- Suite 1: Crown v4 + Crown v5 (H1b) + SMDP Options v5 ---
    _write_nb(build_verify_snapshot_notebook("crown_v5"), "verify_crown_v5_and_smdp_snapshots_kaggle.ipynb")
    _write_nb(build_train_ppo_notebook("crown_v5", arch="smdp_options_v5"), "run_hierarchical_ppo_crown_v5_kaggle.ipynb")
    _write_nb(build_submit_notebook("crown_v5"), "submit_nextgen_crown_v5_inference_only.ipynb")

    # --- Suite 2: Crown v6 (Thermal OccSense) + Crown v5 + Crown v4 + SMDP Options v5 ---
    nb_ver_v6 = build_verify_snapshot_notebook("crown_v6")
    nb_trn_v6 = build_train_ppo_notebook("crown_v6", arch="smdp_options_v5")
    nb_sub_v6 = build_submit_notebook("crown_v6")

    _write_nb(nb_ver_v6, "verify_crown_v6_and_smdp_snapshots_kaggle.ipynb")
    _write_nb(nb_trn_v6, "run_hierarchical_ppo_crown_v6_kaggle.ipynb")
    _write_nb(nb_sub_v6, "submit_nextgen_crown_v6_inference_only.ipynb")

    # Keep canonical root filenames synchronized to latest Crown v6 + SMDP v5
    _write_nb(nb_ver_v6, "verify_crown_v4_and_rl_snapshots_kaggle.ipynb")
    _write_nb(nb_trn_v6, "run_hierarchical_ppo_kaggle.ipynb")
    _write_nb(nb_sub_v6, "submit_nextgen_crown_v4_inference_only.ipynb")

    # --- Suite 3: Complete Multi-Case Scientific Ablations (CPU Base/Transfer + GPU RL) ---
    _write_nb(build_ablation_cpu_notebook(), "verify_ablation_all_cases_kaggle.ipynb")
    _write_nb(build_ablation_rl_notebook(), "run_rl_smdp_v5_ablation_kaggle.ipynb")


if __name__ == "__main__":
    main()
