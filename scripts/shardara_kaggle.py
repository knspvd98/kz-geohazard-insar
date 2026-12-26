"""Isolate InSAR dependencies and archive the Shardara validation."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
root = repo.parent
envdir = Path("/tmp/shardara-env")
python = envdir / "bin/python"
out = Path(tempfile.mkdtemp(prefix="shardara-results-"))
env = dict(
    os.environ,
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MPLBACKEND="Agg",
    PYTHONPATH=os.pathsep.join([str(repo / "scripts"), str(repo / "src")]),
)


def run(*args):
    subprocess.run(list(map(str, args)), cwd=repo, env=env, check=True)


run(sys.executable, "-m", "venv", "--without-pip", envdir)
run(
    sys.executable,
    "-m",
    "pip",
    "--python",
    python,
    "install",
    "-q",
    "--progress-bar",
    "off",
    "insardev==2026.12.12",
    "insardev-toolkit==2026.12.12",
    "insardev-pygmtsar==2026.12.12",
    "rioxarray",
    "netCDF4",
    "dask[distributed]",
    "matplotlib",
    "pandas",
    "scipy",
    "shapely",
    "asf-search",
    "pytest",
)
if "--stage6" in sys.argv:
    run(python, "-u", "scripts/dam_stage6_kaggle.py")
    raise SystemExit(0)
if "--stage5-external" in sys.argv:
    run(python, "-u", "scripts/dam_stage5_external.py", root / "dam_stage5_external")
    raise SystemExit(0)
if "--vorosh-crest" in sys.argv:
    run(python, "-u", "scripts/vorosh_crest.py", root / "vorosh_crest")
    raise SystemExit(0)
if "--all" in sys.argv or "--part" in sys.argv:
    run(
        python,
        "-m",
        "pytest",
        "-q",
        "tests/test_shardara_transfer.py",
        "tests/test_dam_transfer.py",
    )
    flags = [flag for flag in sys.argv[1:] if flag != "--all"]
    run(python, "-u", "scripts/dam_transfer.py", *flags)
    raise SystemExit(0)
run(python, "-m", "pytest", "-q", "tests/test_shardara_transfer.py")
try:
    run(python, "-u", "scripts/shardara_transfer.py", "--out", out)
except subprocess.CalledProcessError:
    if any(out.iterdir()):
        print(shutil.make_archive(str(root / "shardara_partial"), "zip", out))
    raise
(out / "revision.txt").write_bytes(
    subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo)
)
print(shutil.make_archive(str(root / "shardara_transfer"), "zip", out))
