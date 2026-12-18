import csv
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dam_transfer as dt
from merge_dam_transfer import PARTS, merge


def test_group_schedule_and_merge(tmp_path, monkeypatch):
    archives = {}
    tasks = set()
    out = tmp_path / "dam_results"

    def isolated_path(path):
        if path in ("/kaggle/input", "/tmp/dam-transfer"):
            return tmp_path / "empty"
        return Path(path)

    def fake_seasons(folder, jobs, archives, optical, prefetch, ready):
        assert not ready
        assert len(prefetch.pending) == counts[part]
        assert not tasks.intersection(prefetch.pending)
        tasks.update(prefetch.pending)
        rows = []
        for index, site in jobs:
            year = dt.SEASONS[site][index]
            dest = folder / site
            dest.mkdir(exist_ok=True)
            for orbit in dt.SITES[site][-1]:
                (dest / f"{year}_{orbit}_{dt.fingerprint(site)}.npz").write_bytes(
                    b"test"
                )
            for file in (
                "scores.csv",
                "coverage.csv",
                "profiles.csv",
                f"sections_{year}.csv",
                f"forecast_{year}.csv",
            ):
                (dest / file).touch()
            rows.append(
                {
                    "site": site,
                    "year": year,
                    "component": "DESC",
                    "status": "ok",
                    f"part{part}": 1,
                }
            )
        dt.pd.DataFrame(rows).to_csv(folder / "status.csv", index=False)
        dt.archive(folder)

    counts = {1: 10, 2: 9, 3: 8}
    monkeypatch.setattr(dt, "Path", isolated_path)
    monkeypatch.setattr(dt, "process", fake_seasons)
    for part in PARTS:
        dt.run(out, part=part)
        archives[part] = tmp_path / f"dam_transfer_part{part}.zip"
    assert len(tasks) == 27
    target = tmp_path / "merged" / "dam_transfer.zip"
    merge(archives, target)
    with ZipFile(target) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("status.csv").decode())))
        assert len(rows) == 19
        assert all(f"part{i}" in rows[0] for i in PARTS)
        assert len([n for n in z.namelist() if n.endswith(".npz")]) == 27
    original = target.read_bytes()
    with ZipFile(archives[2], "a") as z:
        z.writestr("karat/unknown.npz", b"unexpected")
    with pytest.raises(ValueError, match="Part 2"):
        merge(archives, target)
    assert target.read_bytes() == original
