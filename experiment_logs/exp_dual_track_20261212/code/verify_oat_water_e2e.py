"""Run real nbclient E2E verification on submit_two_node_oat_water_w20_o0.ipynb."""
from __future__ import annotations

import os
import time
from pathlib import Path

import nbclient
import nbformat

NB_PATH = Path(
    "/mnt/e/UET/Bài tập cuối kì ML/01_Repo_ML_SBC/experiment_logs/"
    "exp_dual_track_20261212/notebooks/submit_two_node_oat_water_w20_o0.ipynb"
)


def main():
    os.environ["SBC_LOCAL_COMP_DIR"] = "/home/meoluoi/sbc_persist/data"
    os.environ["SBC_LOCAL_OUT_DIR"] = "/tmp/sbc_oat_e2e"
    os.environ["SBC_MAX_STEPS"] = "288"
    Path("/tmp/sbc_oat_e2e").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    nb = nbformat.read(NB_PATH, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=300, kernel_name="python3")
    client.execute()
    dt = time.time() - t0
    out_txt = "".join(o.get("text", "") for o in nb.cells[-1].outputs if o.get("output_type") == "stream")
    print(f"NBCLIENT_E2E_OK in {dt:.1f}s")
    print(out_txt.strip())


if __name__ == "__main__":
    main()
