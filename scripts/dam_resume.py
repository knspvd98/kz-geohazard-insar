"""Restore compatible orbit caches up front and stage one ASF download ahead."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from merge_dam_transfer import archive_path

# Only these exact builds share afb2d63's orbit inputs and numerical processing.
# A change to a hashed script or a site's bank file invalidates the alias.
COMPATIBLE = {
    # Completed runs already had their reference available for look geometry.
    "bc2ace00c66ed515": "f0d514c24e2c1b0a",
    "f83f92592deb083e": "c19f477f5f9f00da",
    "4e620506bbac3582": "9c4f02c78163ea0e",
    "40b6610c6f32e9d2": "9038999aa8fe3c5e",
    "661f6b5f6af02e43": "6857990af7dbe8f2",
    "3fc997999f6381d4": "c2108d526591d61d",
    "2c64e40ebb7cf41d": "f0d514c24e2c1b0a",
    "a0214af7c842e046": "c19f477f5f9f00da",
    "8eb16ec960141554": "9c4f02c78163ea0e",
    "38565742d6e61657": "9038999aa8fe3c5e",
    "71f1c711f8042db4": "6857990af7dbe8f2",
    "40517a11da37c74c": "c2108d526591d61d",
}


def validate(path, start, stop):
    with np.load(path, allow_pickle=False) as a:
        data = dict(a)
    dates = data["dates"]
    n, m, k = len(dates), len(data["xy"]), len(data["pair_xy"])
    pairs = int(data["pairs"])
    if (
        n < 10
        or not m
        or pairs < n - 1
        or np.isnat(dates).any()
        or dates.min() < np.datetime64(start)
        or dates.max() > np.datetime64(stop)
        or not (np.diff(dates).astype(int) > 0).all()
        or int(data["ref_pixels"]) < 15
        or data["los"].shape != (n, m)
        or not np.isfinite(data["los"]).any()
        or data["resolved"].shape != (n,)
        or data["xy"].shape != (m, 2)
        or data["pair_xy"].shape != (k, 2)
        or any(
            data[name].shape != (m,) for name in ("coh", "vertical", "east", "shore")
        )
        or any(data[name].shape != (k,) for name in ("bg", "ref", "corridor"))
        or data["corridor"].sum() != m
        or data["edges"].shape != (pairs, 2)
        or data["edges"].min() < 0
        or data["edges"].max() >= n
        or any(data[name].shape != (pairs, k) for name in ("pair_coh", "pair_los"))
    ):
        raise ValueError(f"Inconsistent orbit cache: {path}")


def restore_all(out, inputs, expected, *, required=True):
    """Copy only expected site/filename pairs, including wrapped and expanded ZIPs."""
    ready = set()

    def accept(name, source):
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        try:
            with source, tmp.open("wb") as target:
                shutil.copyfileobj(source, target)
            validate(tmp, *expected[name])
            tmp.replace(dest)
            ready.add(name)
        finally:
            tmp.unlink(missing_ok=True)

    for name, bounds in expected.items():
        if (out / name).is_file():
            validate(out / name, *bounds)
            ready.add(name)
    for path in sorted(inputs.rglob("*.npz")):
        name = f"{path.parent.name}/{path.name}"
        if name in expected and name not in ready:
            accept(name, path.open("rb"))
    archives = sorted(inputs.rglob("dam_transfer*.zip"))
    for local in dict.fromkeys([out.parent / "dam_transfer.zip", archive_path(out)]):
        if local.is_file():
            archives.insert(0, local)
    for path in archives:
        with ZipFile(path) as z:
            for entry in z.infolist():
                name = "/".join(entry.filename.split("/")[-2:])
                if name in expected and name not in ready:
                    accept(name, z.open(entry))
    if required and not ready:
        raise RuntimeError(
            "No compatible orbit NPZ found. Attach the current dam_transfer.zip "
            "or its extracted contents. No downloads started."
        )
    print(
        f"Resume: {len(ready)}/{len(expected)} orbits restored, "
        f"{len(expected) - len(ready)} remaining",
        flush=True,
    )
    for name in sorted(ready):
        print("Reuse", name, flush=True)
    return ready


def download(key, year, orbit):
    from dam_transfer import config, fingerprint, window
    from insardev_toolkit import ASF
    from run_s1_burst_insar import _earthdata_creds, query_shared_bursts

    cfg = config(key)
    oc = cfg["orbits"][orbit]
    files, dates = query_shared_bursts(
        oc["bursts"], cfg["crop"], oc["flight_direction"], *window(key, year)
    )
    if len(dates) < 10:
        raise ValueError(f"Insufficient scenes for {key} {year} {orbit}")
    user, pwd = _earthdata_creds()
    asf = ASF(username=user, password=pwd) if user else ASF()
    for burst, ids in files.items():
        raw = (
            Path("/tmp/dam-transfer")
            / fingerprint(key)
            / key
            / str(year)
            / orbit
            / f"raw_{burst}"
        )
        raw.mkdir(exist_ok=True, parents=True)
        asf.download(str(raw), ids, n_jobs=4, skip_exist=True)


class Prefetch:
    """Isolate ASF's joblib workers from the foreground Dask client."""

    def __init__(self, pending):
        self.pending = list(pending)
        self.process = None

    def start(self):
        key, year, orbit = self.pending[0]
        print(f"Prefetch {key} {year} {orbit}", flush=True)
        self.process = subprocess.Popen(
            [sys.executable, "-u", __file__, key, str(year), orbit],
            start_new_session=True,
        )

    def before(self, task):
        if task not in self.pending:
            return
        if self.process is None:
            self.start()
        if self.process.wait():
            print(
                "Prefetch failed. ASF will retry missing scenes in foreground.",
                flush=True,
            )
        self.process = None
        # A failed season can skip its second orbit.
        self.pending = self.pending[self.pending.index(task) + 1 :]
        if self.pending:
            self.start()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            import signal

            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.process.wait()


if __name__ == "__main__":
    download(sys.argv[1], int(sys.argv[2]), sys.argv[3])
