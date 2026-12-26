"""Retrieve completed private runs. Never launch or overwrite a worker implicitly."""

import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from kz_worker import JOBS, REV, index_date


def collect(out, i):
    slug = f"diasknspv/crestguard-kz-v1-{i}"

    def cmd(*args):
        return subprocess.check_output(
            ["kaggle", "kernels", *args],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=300,
        )

    folder = out / "raw" / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder / "status.json").exists():
        status = cmd("status", slug).splitlines()[-1]
        print(status, flush=True)
        if "RUNNING" in status or "QUEUED" in status or "INITIALIZING" in status:
            return False
        cmd("output", slug, "-p", str(folder))
    if not (folder / "status.json").exists():
        raise RuntimeError(f"{slug}: missing status")
    state = json.loads((folder / "status.json").read_text())
    if state["failed"] or state["revision"] != REV:
        raise RuntimeError(state)
    for job in JOBS[i - 1]:
        site, orbit = job.split(":")
        for lead in (30, 180, 365):
            with np.load(
                folder / f"{site}_{orbit}_{lead}.npz", allow_pickle=False
            ) as a:
                assert a["revision"] == REV and str(a["index_date"]) == index_date(site)
                assert (
                    a["pair_los"].shape
                    == a["pair_coh"].shape
                    == (len(a["edges"]), len(a["pair_xy"]))
                )
                stop = np.datetime64(index_date(site)) - np.timedelta64(lead, "D")
                assert (
                    a["dates"].min() >= stop - np.timedelta64(179, "D")
                    and a["dates"].max() <= stop
                )
    print("Verified", slug, flush=True)
    return True


if __name__ == "__main__":
    pending = set(range(1, 6))
    for _ in range(180):
        for i in sorted(pending):
            try:
                if collect(Path(sys.argv[1]) / "kz", i):
                    pending.remove(i)
            except subprocess.SubprocessError as exc:
                print(type(exc).__name__, i, flush=True)
        if not pending:
            break
        time.sleep(45)
    if pending:
        raise RuntimeError(pending)
