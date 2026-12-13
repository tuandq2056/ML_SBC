"""Final Packaging, Parity, nbclient E2E & Day-4 Stress Harness for CleanHBDV2FinalPolicy."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path("/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC")
CODE_DIR = REPO_ROOT / "experiment_logs" / "exp_dual_track_20261212" / "code"
NB_OUT = REPO_ROOT / "experiment_logs" / "exp_dual_track_20261212" / "notebooks" / "submit_clean_hbd_v3_final.ipynb"
RESULTS_DIR = REPO_ROOT / "experiment_logs" / "exp_dual_track_20261212" / "results"
COMP_DIR = Path("/home/meoluoi/sbc_persist/data")
OOD_V4_DIR = Path("/home/meoluoi/sbc_persist/exp_v4_cooling_broad_20261211/ood_v4/ood_scenarios")

for p in (str(COMP_DIR), str(REPO_ROOT), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

ROBUST_FINE_KWARGS = {
    "lead_max_h": 6.5,
    "cold_boiler_precharge": True,
    "robust_lead": True,
    "occ_holiday_guard": True,
    "fix_precharge": True,
    "warm_idle_water": True,
    "finer_sat_grid": True,
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def verify_bit_for_bit_parity() -> dict:
    import gin
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from clean_hbd_v2 import CleanHBDV2Policy
    from clean_hbd_final import CleanHBDV2FinalPolicy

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

        pol_ref = CleanHBDV2Policy(meta, spec, **ROBUST_FINE_KWARGS)
        pol_fin = CleanHBDV2FinalPolicy(meta, spec)
        pol_ref.reset()
        pol_fin.reset()

        max_c_diff = 0.0
        max_d_diff = 0
        for _ in range(288):
            a_ref = pol_ref.get_action(obs)
            a_fin = pol_fin.get_action(obs)
            max_c_diff = max(max_c_diff, float(np.max(np.abs(a_ref["continuous_action"] - a_fin["continuous_action"]))))
            max_d_diff = max(max_d_diff, int(np.max(np.abs(a_ref["discrete_action"] - a_fin["discrete_action"]))))
            obs, _, _, _, _ = env.step(a_fin)
        assert max_c_diff == 0.0 and max_d_diff == 0, f"Parity mismatch on {lbl}: c={max_c_diff}, d={max_d_diff}"
        out[lbl] = {"steps": 288, "max_cont_diff": max_c_diff, "max_disc_diff": max_d_diff, "pass": True}
        print(f"[Parity] {lbl}: 288 steps max_cont_diff={max_c_diff}, max_disc_diff={max_d_diff} PASS")
    return out


def build_notebook() -> dict[str, str]:
    src_path = CODE_DIR / "clean_hbd_final.py"
    raw_lf = src_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if not raw_lf.endswith("\n"):
        raw_lf += "\n"
    assert "import torch" not in raw_lf and "from torch" not in raw_lf, "Forbidden torch import"
    assert "import sklearn" not in raw_lf and "from sklearn" not in raw_lf, "Forbidden sklearn import"
    expected_hashes = {"clean_hbd_final.py": _sha256_bytes(raw_lf.encode("utf-8"))}

    cells = [
        _mk_md(
            "# CleanHBDV2Final (`HBDV3_Robust_Fine`)\n\n"
            "Standalone pure-NumPy physics controller (zero Crown inheritance, zero PyTorch, zero `sklearn`).\n"
            "Two-node air+slab thermal observer, 14-point closed-form `(P, SAT, recirc)` dispatch, "
            "TOU/carbon weighting, ASHP adaptation, multi-departure occupancy sensing, and q90 morning lead with holiday guard.\n"
        ),
        _mk_code(
            "import sys\nfrom pathlib import Path\n\n"
            "MOD_DIR = Path('/tmp/sbc_mods')\n"
            "MOD_DIR.mkdir(parents=True, exist_ok=True)\n"
            "if Path('/kaggle/working').exists():\n"
            "    for f in Path('/kaggle/working').glob('*.py'):\n"
            "        f.unlink()\n"
            "if str(MOD_DIR) not in sys.path:\n"
            "    sys.path.insert(0, str(MOD_DIR))\n"
            "print('Prepared module directory:', MOD_DIR)\n"
        ),
        _mk_code("%%writefile /tmp/sbc_mods/clean_hbd_final.py\n" + raw_lf),
    ]

    serve_code = (
        "import hashlib, os, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n\n"
        "MOD_DIR = Path('/tmp/sbc_mods')\n"
        "if str(MOD_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(MOD_DIR))\n"
        "assert 'torch' not in sys.modules, 'PyTorch must NOT be loaded at inference!'\n"
        "assert 'sklearn' not in sys.modules, 'sklearn must NOT be loaded at inference!'\n\n"
        f"EXPECTED_SHA256 = {json.dumps(expected_hashes, indent=2)}\n"
        "for _fname, _exp in EXPECTED_SHA256.items():\n"
        "    _got = hashlib.sha256((MOD_DIR / _fname).read_bytes()).hexdigest()\n"
        "    assert _got == _exp, f'SHA256 mismatch for {_fname}: {_got} != {_exp}'\n"
        "print(f'Verified sha256 for clean_hbd_final.py OK!')\n\n"
        "def find_comp_dir():\n"
        "    if os.environ.get('SBC_LOCAL_COMP_DIR'):\n"
        "        p = Path(os.environ['SBC_LOCAL_COMP_DIR'])\n"
        "        if p.exists(): return p\n"
        "    for c in [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'), Path('/kaggle/input/neurips-2026-smart-buildings')]:\n"
        "        if (c / 'smart_buildings').exists() or (c / 'kaggle_evaluation').exists(): return c\n"
        "    if Path('/kaggle/input').exists():\n"
        "        for p in Path('/kaggle/input').rglob('smart_buildings_inference_server.py'): return p.parent.parent\n"
        "    return None\n\n"
        "COMP_DIR = find_comp_dir()\n"
        "if COMP_DIR is not None:\n"
        "    for p in (str(COMP_DIR), str(COMP_DIR / 'kaggle_evaluation')):\n"
        "        if p not in sys.path: sys.path.insert(0, p)\n\n"
        "import kaggle_evaluation.smart_buildings_inference_server as smart_buildings_inference_server\n"
        "from clean_hbd_final import CleanHBDV2FinalPolicy\n\n"
        "class SubmissionPolicy(CleanHBDV2FinalPolicy):\n"
        "    name = 'clean_hbd_v3_final'\n"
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
        "            return self._deterministic_fallback()\n\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'sklearn' not in sys.modules\n"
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
    return expected_hashes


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
    from clean_hbd_final import CleanHBDV2FinalPolicy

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
        pol = CleanHBDV2FinalPolicy(building_meta_data=create_building_meta_data(env, sc_dir), action_spec=aspec)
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
    parity = verify_bit_for_bit_parity()
    hashes = build_notebook()
    e2e = run_nbclient_e2e()
    day4 = run_day4_stress_harness()
    audit = {
        "policy": "CleanHBDV2FinalPolicy",
        "equivalent_config": ROBUST_FINE_KWARGS,
        "parity": parity,
        "sha256": hashes,
        "nbclient_e2e": e2e,
        "day4_harness": day4,
        "ALL_GATES_PASS": bool(
            all(v["pass"] for v in parity.values())
            and e2e["pass"]
            and all(v["pass"] for v in day4.values())
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "final_verification_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[Verify] Saved final_verification_audit.json, ALL_GATES_PASS =", audit["ALL_GATES_PASS"])


if __name__ == "__main__":
    main()
