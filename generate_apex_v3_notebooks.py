"""Generate & synchronize the production Kaggle notebooks for NextGen Apex v3 + Entity-Factored Hierarchical PPO:

1. `submit_nextgen_apex_inference_only.ipynb`:
   - Standalone Kaggle submission notebook (`Accelerator: None`, `Internet: OFF`, 0 `torch`).
   - Fixes the fatal `ACTIVE_DOWNWARD_STEP_K` -> `ACTIVE_STEPDOWN_LIMIT_K` ASHP crash bug.
   - Defaults to `apex_v3_hierarchical_ppo` (NextGenApexV3CleanBasePolicy = Apex v2 + Arm 10a
     Fixed Hard-Comfort-Shielded MPC + boost3 Test-Time Online RLS + Pure-NumPy Entity-Factored
     Hierarchical RL actor at hold=6..12 steps; auto-loads `hierarchical_ppo_weights.json` if
     attached or falls back to exact Zero-Init Identity = `apex_v3_mpc_clean`).
   - Keeps `/kaggle/working/` 100% clean (only `submission.parquet`).

2. `run_hierarchical_ppo_kaggle.ipynb`:
   - Kaggle GPU/CPU training notebook for Entity-Factored Hierarchical Residual PPO
     (`zone_net` + `ahu_net` + `plant_net`) trained strictly on-policy on `NextGenApexV3CleanBasePolicy`
     with climate-normalized GAE Advantage & leak-free Building-Disjoint OOF validation.
   - Exports compact (~90 KB) pure-NumPy `hierarchical_ppo_weights.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _lines(src: str) -> list[str]:
    return [line + "\n" for line in src.splitlines()]


def _read_mod(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def build_submit_notebook() -> dict:
    pf_src = _read_mod("physics_foundation.py")
    ng_src = _read_mod("nextgen_physics_base.py")
    bp_src = _read_mod("nextgen_boost_policies.py")
    ah_src = _read_mod("nextgen_apex_hybrid.py")
    hp_src = _read_mod("hierarchical_residual_ppo.py")

    md_source = (
        "# Submit NextGen Apex v3 + Entity-Factored Hierarchical RL (`Pure NumPy`, `0 PyTorch`, `Internet = OFF`)\n\n"
        "Notebook nộp bài độc lập chuẩn hóa cho **NeurIPS 2026 Smart Buildings**:\n"
        "- **Settings Kaggle:** `Accelerator: None` | `Internet: OFF` | Chỉ cần gắn Competition **`NeurIPS 2026 - Smart Buildings`** "
        "(tùy chọn gắn thêm Dataset chứa `hierarchical_ppo_weights.json` sau khi train GPU).\n"
        "- Toàn bộ module được ghi vào `/tmp/sbc_mods` để `/kaggle/working/` **chỉ chứa duy nhất 1 file `submission.parquet`**.\n"
        "- **Kiến trúc `apex_v3_hierarchical_ppo` (0 `torch` trong inference, `< 2 ms/step` 1-thread CPU):**\n"
        "  1. **NextGen Apex v3 Clean Base (`apex_v3_mpc_clean`)**: Hợp nhất `Apex v2` (8-feat Online RLS tự giám sát + "
        "Tank-vs-ASHP Free-Discharge + Asymmetric Cold-Safe Smooth Margin `[0.032K, 0.080K]` + Dynamic TOU/Carbon/ASHP-COP/Pump + "
        "Poisson Occupancy-Gated Vacancy + 2R2C ARX Cooling Guard) **+** `Arm 10a` Fixed Hard-Comfort-Shielded 5-Step MPC.\n"
        "  2. **Đã vá lỗi chí mạng ASHP (`ACTIVE_DOWNWARD_STEP_K` -> `ACTIVE_STEPDOWN_LIMIT_K`)** giúp an toàn tuyệt đối trên cả tòa Boiler lẫn Tankless ASHP.\n"
        "  3. **Entity-Factored Pure-NumPy Hierarchical RL (`zone_net` / `ahu_net` / `plant_net`, `hold = 6` bước = 30 phút)**: "
        "đứng hoàn toàn dưới Hard Comfort Shield (Shadow Price Theorem); tự động nạp `hierarchical_ppo_weights.json` nếu có, "
        "hoặc giữ Zero-Init Identity (`0.000000` tương đương `apex_v3_mpc_clean`) để đảm bảo zero-regression.\n"
    )

    cell1_source = (
        "# Cell 1: Ghi cac module vat ly, online adaptation & pure-NumPy RL vao /tmp/sbc_mods\n"
        "import os, sys, tempfile\n"
        "from pathlib import Path\n\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods')\n"
        "MOD_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "if Path('/kaggle/working').exists():\n"
        "    for f in Path('/kaggle/working').glob('*.py'):\n"
        "        f.unlink()\n\n"
        f"(MOD_DIR / 'physics_foundation.py').write_text({pf_src!r}, encoding='utf-8')\n"
        f"(MOD_DIR / 'nextgen_physics_base.py').write_text({ng_src!r}, encoding='utf-8')\n"
        f"(MOD_DIR / 'nextgen_boost_policies.py').write_text({bp_src!r}, encoding='utf-8')\n"
        f"(MOD_DIR / 'nextgen_apex_hybrid.py').write_text({ah_src!r}, encoding='utf-8')\n"
        f"(MOD_DIR / 'hierarchical_residual_ppo.py').write_text({hp_src!r}, encoding='utf-8')\n\n"
        "if str(MOD_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(MOD_DIR))\n"
        "print('Synced pure-NumPy NextGen Apex v3 + Entity-Factored RL modules to:', MOD_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Khoi tao SmartBuildingsInferenceServer (kem Action-Spec Contract Shield) & tao /kaggle/working/submission.parquet (0 PyTorch)\n"
        "import json, os, sys, tempfile, traceback\n"
        "from pathlib import Path\n"
        "import numpy as np\n\n"
        "for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):\n"
        "    os.environ.setdefault(_k, '1')\n"
        "os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')\n\n"
        "# Chon bien the: 'apex_v3_hierarchical_ppo' (Mac dinh), 'apex_v3_mpc_clean', hoac 'apex_base_clean'\n"
        "ACTIVE_VARIANT = 'apex_v3_hierarchical_ppo'\n"
        "MACRO_HOLD_STEPS = 6  # 6..12 steps (30..60 min macro decision hold)\n"
        "# Optional: dan dict trong so pure-NumPy tu run_hierarchical_ppo_kaggle.ipynb vao day (hoac attach file JSON)\n"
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
        "    search_roots = [Path('/kaggle/input'), Path('/kaggle/working'), Path.cwd()]\n"
        "    for root in search_roots:\n"
        "        if root.exists():\n"
        "            for p in sorted(root.rglob('hierarchical_ppo_weights.json')):\n"
        "                try:\n"
        "                    data = json.loads(p.read_text(encoding='utf-8'))\n"
        "                    if isinstance(data, dict) and data.get('arch') == 'entity_factored_v2':\n"
        "                        print('Loaded Entity-Factored RL weights from:', p)\n"
        "                        return data\n"
        "                except Exception:\n"
        "                    continue\n"
        "    return None\n\n"
        "COMP_DIR = find_comp_dir()\n"
        "MOD_DIR = Path('/tmp/sbc_mods') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_mods')\n"
        "for p in [str(MOD_DIR)] + ([str(COMP_DIR), str(COMP_DIR / 'kaggle_evaluation')] if COMP_DIR else []):\n"
        "    while p in sys.path:\n"
        "        sys.path.remove(p)\n"
        "    sys.path.insert(0, p)\n\n"
        "import nextgen_apex_hybrid as nah\n"
        "from hierarchical_residual_ppo import HierarchicalRLInferencePolicy, make_zero_init_entity_weights\n"
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "if ACTIVE_VARIANT == 'apex_v3_hierarchical_ppo':\n"
        "    _rl_w = find_rl_weights()\n"
        "    if _rl_w is None:\n"
        "        _rl_w = make_zero_init_entity_weights(macro_steps=MACRO_HOLD_STEPS)\n"
        "        print('No external weights attached -> using Zero-Init Identity Entity-Factored RL (exact apex_v3_mpc_clean)')\n"
        "    HierarchicalRLInferencePolicy.WEIGHTS_DICT = _rl_w\n"
        "    HierarchicalRLInferencePolicy.DEFAULT_MACRO_STEPS = int(_rl_w.get('macro_steps', MACRO_HOLD_STEPS))\n"
        "    BasePolicyCls = HierarchicalRLInferencePolicy\n"
        "else:\n"
        "    BasePolicyCls = nah.APEX_REGISTRY[ACTIVE_VARIANT]\n\n"
        "print(f'Active Submission Policy: {ACTIVE_VARIANT} -> {BasePolicyCls.__name__}')\n\n"
        "class SubmissionNextGenApexPolicy(smart_buildings_inference_server.Policy):\n"
        "    \"\"\"Defense-in-depth wrapper enforcing exact action_spec shape, bounds, and runtime exception safety.\"\"\"\n\n"
        "    def __init__(self, building_meta_data, action_spec):\n"
        "        super().__init__(building_meta_data, action_spec)\n"
        "        c_spec = action_spec['continuous_action']\n"
        "        d_spec = action_spec['discrete_action']\n"
        "        self._c_shape = tuple(c_spec.shape)\n"
        "        self._c_low = np.asarray(c_spec.low, dtype=np.float64)\n"
        "        self._c_high = np.asarray(c_spec.high, dtype=np.float64)\n"
        "        self._d_shape = tuple(d_spec.shape)\n"
        "        self._d_low = np.asarray(d_spec.low, dtype=np.float64)\n"
        "        self._d_high = np.asarray(d_spec.high, dtype=np.float64)\n"
        "        self._safe_action = {\n"
        "            'continuous_action': np.clip(np.zeros(self._c_shape, dtype=np.float64), self._c_low, self._c_high).astype(np.float32),\n"
        "            'discrete_action': np.clip(np.ones(self._d_shape, dtype=np.float64), self._d_low, self._d_high).astype(np.int32),\n"
        "        }\n"
        "        self._err_count = 0\n"
        "        self._impl = BasePolicyCls(building_meta_data, action_spec)\n\n"
        "    def reset(self):\n"
        "        self._err_count = 0\n"
        "        self._impl.reset()\n\n"
        "    def get_action(self, observation):\n"
        "        try:\n"
        "            raw = self._impl.get_action(observation)\n"
        "            c_arr = np.asarray(raw['continuous_action'], dtype=np.float64).reshape(self._c_shape)\n"
        "            c_arr = np.clip(np.nan_to_num(c_arr, nan=0.0, posinf=0.0, neginf=0.0), self._c_low, self._c_high).astype(np.float32)\n"
        "            d_arr = np.asarray(raw['discrete_action'], dtype=np.float64).reshape(self._d_shape)\n"
        "            d_arr = np.clip(np.rint(np.nan_to_num(d_arr, nan=0.0, posinf=0.0, neginf=0.0)), self._d_low, self._d_high).astype(np.int32)\n"
        "            out = {'continuous_action': c_arr, 'discrete_action': d_arr}\n"
        "            self._safe_action = out\n"
        "            return out\n"
        "        except Exception:\n"
        "            self._err_count += 1\n"
        "            if self._err_count == 1:\n"
        "                traceback.print_exc()\n"
        "            return {\n"
        "                'continuous_action': self._safe_action['continuous_action'].copy(),\n"
        "                'discrete_action': self._safe_action['discrete_action'].copy(),\n"
        "            }\n\n"
        "inference_server = smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionNextGenApexPolicy)\n"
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
    pf_src = _read_mod("physics_foundation.py")
    ng_src = _read_mod("nextgen_physics_base.py")
    bp_src = _read_mod("nextgen_boost_policies.py")
    ah_src = _read_mod("nextgen_apex_hybrid.py")
    hp_src = _read_mod("hierarchical_residual_ppo.py")

    md_source = (
        "# Train Entity-Factored Hierarchical Residual PPO on NextGen Apex v3 Clean Base (Kaggle GPU/CPU)\n\n"
        "- **Base Foundation:** `NextGenApexV3CleanBasePolicy` (`Apex v2` + `Arm 10a Fixed Hard-Comfort-Shielded MPC` + `boost3` Online RLS). "
        "**Tuyệt đối không dùng `Data v3`** (loại bỏ hoàn toàn offline distribution shift).\n"
        "- **Entity-Factored Architecture:** Tách `zone_net` (chia sẻ cho mọi `Z` phòng), `ahu_net` (chia sẻ cho mọi `K` AHU), `plant_net` (tối ưu đa giờ bồn nước & preconditioning) với Zero-Init Identity và Hard Comfort Shield.\n"
        "- **Climate-Normalized GAE Advantage & Building-Disjoint OOF Split:** Chuẩn hóa Advantage theo từng vùng khí hậu + đánh giá OOF trên **2 tòa nhà hoàn toàn ẩn** (`building_train_2`, `building_train_5`).\n"
        "- **Output:** Xuất `/kaggle/working/hierarchical_ppo_weights.json` (~90 KB pure-NumPy, `hold = 6..12` bước) sẵn sàng gắn vào `submit_nextgen_apex_inference_only.ipynb`.\n"
    )

    cell1_source = (
        "# Cell 1: Ghi toan bo module vao /tmp/sbc_ppo\n"
        "import tempfile\n"
        "from pathlib import Path\n\n"
        "CODE_DIR = Path('/tmp/sbc_ppo') if Path('/kaggle/working').exists() else (Path(tempfile.gettempdir()) / 'sbc_ppo')\n"
        "CODE_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        f"(CODE_DIR / 'physics_foundation.py').write_text({pf_src!r}, encoding='utf-8')\n"
        f"(CODE_DIR / 'nextgen_physics_base.py').write_text({ng_src!r}, encoding='utf-8')\n"
        f"(CODE_DIR / 'nextgen_boost_policies.py').write_text({bp_src!r}, encoding='utf-8')\n"
        f"(CODE_DIR / 'nextgen_apex_hybrid.py').write_text({ah_src!r}, encoding='utf-8')\n"
        f"(CODE_DIR / 'hierarchical_residual_ppo.py').write_text({hp_src!r}, encoding='utf-8')\n\n"
        "print('OK: Modules written to', CODE_DIR)\n"
    )

    cell2_source = (
        "# Cell 2: Train Entity-Factored Hierarchical Residual PPO (CPU rollouts + GPU PPO updates)\n"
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
        "    n_iters=18,\n"
        "    n_workers=4,\n"
        "    batch_scenarios=10,  # 2 scenarios/climate across all 5 climates\n"
        "    n_steps=2016,\n"
        "    macro_steps=6,  # 6..12 steps (30..60m hold)\n"
        "    lr=3e-4,\n"
        "    split_mode='building_fold',\n"
        "    fold_id=1,\n"
        "    out_weights=OUT_WEIGHTS,\n"
        ")\n"
        "print(f'DONE | base(apex_v3_mpc_clean)={base_val:.4f} | best_ppo={best_val:.4f} | gain={best_val - base_val:+.4f}')\n"
        "print(f'Saved pure-NumPy weights: {OUT_WEIGHTS} ({OUT_WEIGHTS.stat().st_size:,} bytes)')\n"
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
    sub_nb = build_submit_notebook()
    sub_path = ROOT / "submit_nextgen_apex_inference_only.ipynb"
    sub_path.write_text(json.dumps(sub_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {sub_path.name} ({sub_path.stat().st_size:,} bytes)")

    trn_nb = build_train_ppo_notebook()
    trn_path = ROOT / "run_hierarchical_ppo_kaggle.ipynb"
    trn_path.write_text(json.dumps(trn_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {trn_path.name} ({trn_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
