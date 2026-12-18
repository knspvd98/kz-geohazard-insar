"""Combine the three Kaggle dam outputs locally using the Python standard library."""

import argparse
import csv
import io
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo, is_zipfile

PARTS = {
    1: ("shardara",),
    2: ("aktogay", "karat", "verkh"),
    3: ("vorosh", "ssgpo"),
}


def archive_path(out):
    for part in PARTS:
        if out.name == f"dam_results_part{part}":
            return out.parent / f"dam_transfer_part{part}.zip"
    return out.parent / "dam_transfer.zip"


def read_status(z, part, plan):
    names = set(z.namelist())
    if len(names) != len(z.namelist()):
        raise ValueError(f"Part {part}: duplicate ZIP entries")
    expected = {row["cache"] for row in plan if row["site"] in PARTS[part]}
    found = {name for name in names if name.endswith(".npz")}
    if found != expected:
        raise ValueError(
            f"Part {part}: missing {sorted(expected - found)}, unexpected {sorted(found - expected)}"
        )
    seasons = {(row["site"], row["year"]) for row in plan if row["site"] in PARTS[part]}
    if "status.csv" not in names:
        raise ValueError(f"Part {part}: waiting for season results, status.csv missing")
    rows = list(csv.DictReader(io.StringIO(z.read("status.csv").decode())))
    for row in rows:
        site, year = row["site"], row["year"]
        if (site, year) not in seasons:
            raise ValueError(f"Part {part}: duplicate or unexpected {site} {year}")
        seasons.remove((site, year))
        if row["status"] not in {"ok", "too_short_for_300m", "no_spatial_support"}:
            raise ValueError(
                f"Part {part}: {site} {year} {row['status']} {row.get('reason', '')}"
            )
        required = {f"{site}/sections_{year}.csv"}
        if row["component"] == "Up":
            required.add(f"{site}/sections_{year}_east.csv")
        if not row.get("forecast_missing"):
            required.add(f"{site}/forecast_{year}.csv")
        if row["status"] != "too_short_for_300m":
            required.update(
                f"{site}/{file}"
                for file in ("profiles.csv", "scores.csv", "coverage.csv")
            )
        if not required <= names:
            raise ValueError(f"Part {part}: missing {sorted(required - names)}")
    if seasons:
        raise ValueError(f"Part {part}: missing seasons {sorted(seasons)}")
    return rows


def merge(parts, dest):
    rows = []
    common = {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "merged.zip"
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as result:
            for part, sites in PARTS.items():
                with ZipFile(parts[part]) as z:
                    for name in z.namelist():
                        if ".." in name or "\\" in name or name.startswith("/"):
                            raise ValueError(f"Unexpected output path: {name}")
                    shared = {
                        n: z.read(n)
                        for n in z.namelist()
                        if n.startswith("inputs/") or n == "revision.txt"
                    }
                    if part == 1:
                        common = shared
                        if not common.get("revision.txt", b"").strip():
                            raise ValueError("Missing revision.txt")
                        plan = list(
                            csv.DictReader(
                                io.StringIO(common["inputs/orbits.csv"].decode())
                            )
                        )
                        if (
                            len(plan) != 27
                            or len({row["cache"] for row in plan}) != 27
                            or len({(row["site"], row["year"]) for row in plan}) != 19
                            or {row["site"] for row in plan}
                            != set().union(*PARTS.values())
                        ):
                            raise ValueError(
                                "Expected 27 orbits across 19 seasons and 6 sites"
                            )
                        for name, data in shared.items():
                            result.writestr(name, data)
                    elif common != shared:
                        raise ValueError(
                            f"Part {part}: code revision or inputs differ from part 1"
                        )
                    rows.extend(read_status(z, part, plan))
                    for info in z.infolist():
                        name = info.filename
                        if name in common or name == "status.csv":
                            continue
                        if len(name.split("/")) != 2 or name.split("/")[0] not in sites:
                            raise ValueError(f"Unexpected output path: {name}")
                        if name.endswith(".npz") and not info.file_size:
                            raise ValueError(f"Empty orbit: {name}")
                        entry = ZipInfo(name, info.date_time)
                        entry.compress_type = info.compress_type
                        with z.open(info) as src, result.open(entry, "w") as dst:
                            shutil.copyfileobj(src, dst)
                print(f"Verified part {part}: {', '.join(sites)}", flush=True)
            status = io.StringIO()
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(status, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            result.writestr("status.csv", status.getvalue())
        tmp.replace(dest)
    print(f"6 sites, {len(rows)} seasons, 27 orbits: {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path.home() / "Downloads")
    parser.add_argument(
        "--wait", action="store_true", help="Wait for all three downloads"
    )
    args = parser.parse_args()
    paths = {part: args.folder / f"dam_transfer_part{part}.zip" for part in PARTS}
    previous = None
    while True:
        missing = [
            p.name for p in paths.values() if not p.is_file() or not is_zipfile(p)
        ]
        if not missing:
            break
        if not args.wait:
            parser.error(f"Missing or invalid: {', '.join(missing)}")
        if missing != previous:
            print(f"Waiting for {', '.join(missing)}", flush=True)
            previous = missing
        time.sleep(5)
    merge(paths, args.folder / "dam_transfer_merged" / "dam_transfer.zip")


if __name__ == "__main__":
    main()
