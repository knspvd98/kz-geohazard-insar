"""Check timing and graph support only. Do not stitch independent seasonal networks."""

from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from collections import defaultdict
import numpy as np
import pandas as pd
from run_stage11_step1_variance import causal_sbas_gamma

import sys

base = Path(sys.argv[1])
groups = defaultdict(list)
for src, filename in [
    ("transfer", "dam_transfer_merged/dam_transfer.zip"),
    ("crest", "vorosh_crest (3).zip"),
]:
    with ZipFile(Path.home() / "Downloads" / filename) as z:
        for name in z.namelist():
            if not name.endswith(".npz"):
                continue
            site = "vorosh" if src == "crest" else name.split("/")[0]
            orbit = Path(name).stem.split("_")[1]
            with np.load(BytesIO(z.read(name)), allow_pickle=False) as a:
                dates = a["dates"].astype("datetime64[D]")
                edges = a["edges"].astype(int)
                assert (np.diff(dates) > np.timedelta64(0, "D")).all()
                assert edges.min() >= 0 and edges.max() < len(dates)
                groups[site, src, orbit].append((name, dates, edges))
assert sum(map(len, groups.values())) == 43


def check(blocks, stop):
    candidates = []
    for name, d, e in blocks:
        use = (d <= stop) & (d >= stop - np.timedelta64(179, "D"))
        if not use.any():
            continue
        sub = e[use[e].all(axis=1)] - np.flatnonzero(use)[0]
        dates = d[use]
        g = causal_sbas_gamma(dates, sub)
        age = int((stop - dates[-1]).astype(int))
        reason = (
            "too_few"
            if len(dates) < 4
            else "short"
            if g["span_days"] < 30
            else "stale"
            if age > 36
            else "disconnected"
            if g["n_comp"] != 1
            else "ok"
        )
        candidates.append(
            dict(
                block=name,
                status=reason,
                n=len(dates),
                age=age,
                span=g["span_days"],
                pairs=len(sub),
                gamma=g["gamma_comb"],
            )
        )
    return max(
        candidates,
        key=lambda x: (x["status"] == "ok", -x["age"]),
        default=dict(status="absent"),
    )


rows = []
for (site, src, orbit), blocks in sorted(groups.items()):
    dates = (
        [pd.Timestamp("2024-03-30")]
        if site == "vorosh"
        else pd.date_range(
            min(d.min() for _, d, _ in blocks) + np.timedelta64(365, "D"),
            max(d.max() for _, d, _ in blocks) + np.timedelta64(30, "D"),
            freq="ME",
        )
    )
    for t in dates:
        row = dict(site=site, source=src, orbit=orbit, index_date=str(t.date()))
        for lead in [365, 180, 30]:
            info = check(blocks, np.datetime64(t.date()) - np.timedelta64(lead, "D"))
            row.update({f"{k}_{lead}": v for k, v in info.items()})
        row["paired"] = all(row["status_" + k] == "ok" for k in ("365", "30"))
        row["all_three"] = row["paired"] and row["status_180"] == "ok"
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(base / "kz_coverage.csv", index=False)
print(
    df.groupby(["site", "source", "orbit"]).agg(
        total=("paired", "size"),
        paired=("paired", "sum"),
        all_three=("all_three", "sum"),
    )
)
print(
    df.loc[
        df.site == "vorosh",
        [
            "source",
            "orbit",
            "status_365",
            "status_180",
            "status_30",
            "n_365",
            "n_30",
            "age_30",
        ],
    ]
)
