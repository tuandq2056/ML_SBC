"""Packaging, AST hygiene, bit-parity, nbclient E2E & Day-4 Stress Harness for TwoNodeDispatchPolicy."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
CODE_DIR = REPO_ROOT / "experiment_logs" / "exp_dual_track_20261212" / "code"
NB_OUT = REPO_ROOT / "experiment_logs" / "exp_dual_track_20261212" / "notebooks" / "submit_two_node_dispatch.ipynb"
RESULTS_DIR = REPO_ROOT / "experiment_logs" / "exp_dual_track_20261212" / "results"
COMP_DIR = Path("/home/meoluoi/sbc_persist/data")
OOD_V4_DIR = Path("/home/meoluoi/sbc_persist/exp_v4_cooling_broad_20261211/ood_v4/ood_scenarios")

for p in (str(COMP_DIR), str(REPO_ROOT), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

FORBIDDEN_PAT = re.compile(
    r"(?i)(crown|elreyleon|penguin|nmindui|hbd|huong\s*b|track\s*b|ablation|hypothesis|v2final|v3_final|"
    r"sha256|hashlib|sbc_mods|EXPECTED_SHA256|eco_band|setback_cold|setback_warm|idle_lo|idle_hi)"
)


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


def verify_ast_hygiene() -> dict:
    src_path = CODE_DIR / "two_node_dispatch.py"
    txt = src_path.read_text(encoding="utf-8")
    tree = ast.parse(txt)
    lines = txt.splitlines()

    assert "import torch" not in txt and "from torch" not in txt
    assert "import sklearn" not in txt and "from sklearn" not in txt

    flagged = FORBIDDEN_PAT.findall(txt)
    assert not flagged, f"Forbidden terms in two_node_dispatch.py: {flagged}"

    semicolons = [i + 1 for i, l in enumerate(lines) if ";" in l.split("#")[0]]
    assert not semicolons, f"Semicolons found on lines: {semicolons}"

    # Check unused imports
    imported_names = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imported_names.append(a.asname or a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name != "annotations":
                    imported_names.append(a.asname or a.name)
    loaded_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    unused_imports = [name for name in imported_names if name not in loaded_names]
    assert not unused_imports, f"Unused imports: {unused_imports}"

    # Check self attributes assigned but never read
    assigned = {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" and isinstance(n.ctx, ast.Store)
    }
    loaded_attrs = {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self" and isinstance(n.ctx, ast.Load)
    }
    only_assigned = sorted(assigned - loaded_attrs)
    assert not only_assigned, f"self attributes assigned but never read: {only_assigned}"

    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    defaults_keys = []
    for c in classes:
        for node in c.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "DEFAULTS" and isinstance(node.value, ast.Dict):
                        defaults_keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    unused = [k for k in defaults_keys if txt.count(f'"{k}"') + txt.count(f"'{k}'") <= 1]
    assert not unused, f"Unused DEFAULTS keys: {unused}"

    print(
        f"[AST] Hygiene PASS: 0 forbidden terms, 0 semicolons, 0 unused imports/attrs, "
        f"{len(defaults_keys)} DEFAULTS all used"
    )
    return {
        "forbidden_terms": 0,
        "semicolons": 0,
        "unused_imports": 0,
        "unused_self_attrs": 0,
        "defaults_count": len(defaults_keys),
        "unused_defaults": 0,
        "pass": True,
    }


def verify_bit_for_bit_parity() -> dict:
    import gin
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from clean_hbd_final import CleanHBDV2FinalPolicy
    from two_node_dispatch import TwoNodeDispatchPolicy

    cases = [
        ("B1_fb1", COMP_DIR / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"),
        ("B4_sg3", COMP_DIR / "smart_buildings" / "training_scenarios" / "building_train_4" / "singapore_3"),
    ]
    out = {}
    for lbl, sc_dir in cases:
        os.chdir(str(COMP_DIR))
        gin.clear_config()
        env = load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        res = env.reset()
        obs = res[0] if isinstance(res, tuple) else res
        meta = create_building_meta_data(env, sc_dir)
        spec = env.action_spec()

        pol_ref = CleanHBDV2FinalPolicy(meta, spec)
        pol_new = TwoNodeDispatchPolicy(meta, spec)
        pol_ref.reset()
        pol_new.reset()

        max_c_diff = 0.0
        max_d_diff = 0
        for _ in range(288):
            a_ref = pol_ref.get_action(obs)
            a_new = pol_new.get_action(obs)
            max_c_diff = max(max_c_diff, float(np.max(np.abs(a_ref["continuous_action"] - a_new["continuous_action"]))))
            max_d_diff = max(max_d_diff, int(np.max(np.abs(a_ref["discrete_action"] - a_new["discrete_action"]))))
            obs, _, _, _, _ = env.step(a_new)
        assert max_c_diff == 0.0 and max_d_diff == 0, f"Parity mismatch on {lbl}: c={max_c_diff}, d={max_d_diff}"
        out[lbl] = {"steps": 288, "max_cont_diff": max_c_diff, "max_disc_diff": max_d_diff, "pass": True}
        print(f"[Parity] {lbl}: 288 steps max_cont_diff={max_c_diff}, max_disc_diff={max_d_diff} PASS")
    return out


def build_notebook() -> None:
    src_path = CODE_DIR / "two_node_dispatch.py"
    raw_lf = src_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if not raw_lf.endswith("\n"):
        raw_lf += "\n"

    cells = [
        _mk_md(
            "# TwoNodeDispatchPolicy\n\n"
            "Online two-node heat-balance controller with closed-form 3D grid dispatch "
            "over static pressure, supply air temperature, and recirculation ratio.\n"
        ),
        _mk_code(raw_lf),
    ]

    serve_code = (
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        "import numpy as np\n\n\n"
        "def find_comp_dir():\n"
        "    if os.environ.get('SBC_LOCAL_COMP_DIR'):\n"
        "        p = Path(os.environ['SBC_LOCAL_COMP_DIR'])\n"
        "        if p.exists():\n"
        "            return p\n"
        "    for c in [\n"
        "        Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),\n"
        "        Path('/kaggle/input/neurips-2026-smart-buildings'),\n"
        "    ]:\n"
        "        if (c / 'smart_buildings').exists() or (c / 'kaggle_evaluation').exists():\n"
        "            return c\n"
        "    if Path('/kaggle/input').exists():\n"
        "        for p in Path('/kaggle/input').rglob('smart_buildings_inference_server.py'):\n"
        "            return p.parent.parent\n"
        "    return None\n\n\n"
        "COMP_DIR = find_comp_dir()\n"
        "if COMP_DIR is not None:\n"
        "    for p in (str(COMP_DIR), str(COMP_DIR / 'kaggle_evaluation')):\n"
        "        if p not in sys.path:\n"
        "            sys.path.insert(0, p)\n\n"
        "import kaggle_evaluation.smart_buildings_inference_server as smart_buildings_inference_server\n\n\n"
        "class SubmissionPolicy(TwoNodeDispatchPolicy):\n"
        "    name = 'two_node_dispatch'\n\n"
        "    def _deterministic_fallback(self):\n"
        "        cs = self.action_spec['continuous_action']\n"
        "        ds = self.action_spec['discrete_action']\n"
        "        c_lo = np.asarray(getattr(cs, 'low', getattr(cs, 'minimum', -1.0)), dtype=np.float32)\n"
        "        c_hi = np.asarray(getattr(cs, 'high', getattr(cs, 'maximum', 1.0)), dtype=np.float32)\n"
        "        d_lo = np.asarray(getattr(ds, 'low', getattr(ds, 'minimum', 0)), dtype=np.int32)\n"
        "        d_hi = np.asarray(getattr(ds, 'high', getattr(ds, 'maximum', 1)), dtype=np.int32)\n"
        "        c_act = np.clip(np.zeros(cs.shape, dtype=np.float32), c_lo, c_hi).astype(np.float32)\n"
        "        d_act = np.clip(np.ones(ds.shape, dtype=np.int32), d_lo, d_hi).astype(np.int32)\n"
        "        return {'continuous_action': c_act, 'discrete_action': d_act}\n\n"
        "    def get_action(self, obs):\n"
        "        try:\n"
        "            act = super().get_action(obs)\n"
        "            assert np.all(np.isfinite(act['continuous_action']))\n"
        "            assert np.all(np.isfinite(act['discrete_action']))\n"
        "            return act\n"
        "        except Exception:\n"
        "            if getattr(self, 'last_action', None) is not None:\n"
        "                return self.last_action\n"
        "            return self._deterministic_fallback()\n\n\n"
        "inference_server = smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy)\n"
        "if os.getenv('KAGGLE_IS_COMPETITION_RERUN') is not None:\n"
        "    inference_server.serve()\n"
        "else:\n"
        "    assert COMP_DIR is not None\n"
        "    os.environ['HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS'] = os.environ.get('SBC_MAX_STEPS', '288')\n"
        "    _out_dir = Path(os.environ['SBC_LOCAL_OUT_DIR']) if os.environ.get('SBC_LOCAL_OUT_DIR') else Path('/kaggle/working')\n"
        "    _out_dir.mkdir(parents=True, exist_ok=True)\n"
        "    _prev_cwd = os.getcwd()\n"
        "    try:\n"
        "        os.chdir(_out_dir)\n"
        "        inference_server.run(competition_data_folder=str(COMP_DIR))\n"
        "    finally:\n"
        "        os.chdir(_prev_cwd)\n"
        "    sub_path = _out_dir / 'submission.parquet'\n"
        "    assert sub_path.exists() and sub_path.stat().st_size > 500\n"
        "    print(f'E2E OK: submission.parquet ({sub_path.stat().st_size:,} bytes)')\n"
    )
    cells.append(_mk_code(serve_code))

    for idx, c in enumerate(cells):
        src_c = "".join(c["source"])
        nb_flags = FORBIDDEN_PAT.findall(src_c)
        assert not nb_flags, f"Forbidden terms in notebook cell {idx}: {nb_flags}"

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_OUT.parent.mkdir(parents=True, exist_ok=True)
    NB_OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[Package] Saved clean 0-output notebook ({len(cells)} cells): {NB_OUT}")


def run_nbclient_e2e() -> dict:
    import nbformat
    from nbclient import NotebookClient

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        tmp_nb = tmp_dir / NB_OUT.name
        shutil.copy2(NB_OUT, tmp_nb)
        nb = nbformat.read(tmp_nb, as_version=4)
        old_cwd = os.getcwd()
        old_env = {
            "HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS": os.environ.get("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"),
            "SBC_LOCAL_COMP_DIR": os.environ.get("SBC_LOCAL_COMP_DIR"),
            "SBC_LOCAL_OUT_DIR": os.environ.get("SBC_LOCAL_OUT_DIR"),
        }
        try:
            os.chdir(tmp_dir)
            os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = "288"
            os.environ["SBC_LOCAL_COMP_DIR"] = str(COMP_DIR)
            os.environ["SBC_LOCAL_OUT_DIR"] = str(tmp_dir)
            t0 = time.perf_counter()
            client = NotebookClient(nb, timeout=300, kernel_name="python3")
            client.execute()
            elapsed = time.perf_counter() - t0
            sub = tmp_dir / "submission.parquet"
            assert sub.exists(), "submission.parquet not created"
            sz = sub.stat().st_size
            assert sz > 500, f"submission.parquet too small: {sz}"
            print(f"[E2E] nbclient 288-step PASS in {elapsed:.1f}s (submission.parquet = {sz} bytes)")
            return {"nbclient_steps": 288, "nbclient_sec": round(elapsed, 2), "parquet_bytes": sz, "pass": True}
        finally:
            os.chdir(old_cwd)
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def run_day4_stress_harness() -> dict:
    import gin
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from two_node_dispatch import TwoNodeDispatchPolicy

    cases = [
        ("B2_fb2_day4", COMP_DIR / "smart_buildings" / "training_scenarios" / "building_train_2" / "fairbanks_2", 1152, False),
        ("B7_fb7_day4", COMP_DIR / "smart_buildings" / "training_scenarios" / "building_train_7" / "fairbanks_7", 1152, False),
        ("ASHP_oodv4_tr_s903_at4", OOD_V4_DIR / "oodv4_tr_s903" / "atlanta_4", 288, False),
        ("NaN_injection_B1_phx5", COMP_DIR / "smart_buildings" / "training_scenarios" / "building_train_1" / "phoenix_5", 288, True),
    ]

    results = {}
    for label, sc_dir, n_steps, inject_nan in cases:
        os.chdir(str(COMP_DIR))
        gin.clear_config()
        env = load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        res = env.reset()
        obs = res[0] if isinstance(res, tuple) else res
        aspec = env.action_spec()
        pol = TwoNodeDispatchPolicy(building_meta_data=create_building_meta_data(env, sc_dir), action_spec=aspec)
        pol.reset()

        ms_list = []
        nan_safe = False
        for st in range(n_steps):
            obs_in = np.asarray(obs, dtype=float).copy()
            if inject_nan and st == 50:
                bad_obs = obs_in.copy()
                bad_obs[:] = np.nan
                act_bad = pol.get_action(bad_obs)
                assert np.all(np.isfinite(act_bad["continuous_action"]))
                assert np.all(np.isfinite(act_bad["discrete_action"]))
                nan_safe = True
            t0 = time.perf_counter()
            act = pol.get_action(obs_in)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            cont = np.asarray(act["continuous_action"], dtype=np.float32)
            assert np.all(np.isfinite(cont))
            obs, _, _, _, _ = env.step(act)

        mean_ms = float(np.mean(ms_list))
        assert mean_ms < 5.0, f"{label} latency {mean_ms:.3f} >= 5.0 ms/step"
        if inject_nan:
            assert nan_safe, "NaN injection safety check failed"
        results[label] = {"steps": n_steps, "mean_ms_step": round(mean_ms, 3), "nan_safe": nan_safe, "pass": True}
        print(f"[Stress] {label}: steps={n_steps}, mean_ms={mean_ms:.3f}, nan_safe={nan_safe} PASS")
    return results


def main() -> None:
    ast_res = verify_ast_hygiene()
    parity = verify_bit_for_bit_parity()
    build_notebook()
    e2e = run_nbclient_e2e()
    day4 = run_day4_stress_harness()
    audit = {
        "policy": "TwoNodeDispatchPolicy",
        "ast_hygiene": ast_res,
        "parity": parity,
        "nbclient_e2e": e2e,
        "day4_harness": day4,
        "ALL_GATES_PASS": bool(
            ast_res["pass"]
            and all(v["pass"] for v in parity.values())
            and e2e["pass"]
            and all(v["pass"] for v in day4.values())
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "two_node_dispatch_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[Verify] Saved two_node_dispatch_audit.json, ALL_GATES_PASS =", audit["ALL_GATES_PASS"])


if __name__ == "__main__":
    main()
