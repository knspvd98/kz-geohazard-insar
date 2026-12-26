"""Local entry point. Uses existing, verified worker outputs only."""

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kz_unified import ROOT, DATA, banks, TRACKS
from kz_worker import JOBS
from kz_collect import collect


def stability(base):
    frame = pd.read_csv(
        base / "cached/profiles.csv.gz",
        usecols=[
            "site",
            "orbit",
            "index_date",
            "center",
            "speed",
            "M2",
            "M0",
            "geometry",
            "lead",
        ],
    )
    frame = frame.query("lead==30 and geometry=='primary'").copy()
    frame["month"] = pd.to_datetime(frame.index_date).dt.to_period("M").astype(int)
    groups = {
        k: g.set_index("center") for k, g in frame.groupby(["site", "orbit", "month"])
    }
    rows = []
    for (site, orbit, t), a in groups.items():
        for lag in (1, 12):
            b = groups.get((site, orbit, t - lag))
            if b is None:
                continue
            c = a.index.intersection(b.index).sort_values()
            for method in ["M2", "speed", "M0"]:
                row = dict(
                    site=site,
                    orbit=orbit,
                    date=a.index_date.iloc[0],
                    prior=b.index_date.iloc[0],
                    lag=lag,
                    method=method,
                    n_shared=len(c),
                    jaccard=len(c) / len(a.index.union(b.index)),
                    original_m=abs(a[method].idxmax() - b[method].idxmax()),
                )
                if len(c) >= 3:
                    x = c.to_numpy()
                    pairs = np.searchsorted(x, x + 25, "right") - np.searchsorted(
                        x, x - 25
                    )
                    row.update(
                        matched_m=abs(
                            a.loc[c, method].idxmax() - b.loc[c, method].idxmax()
                        ),
                        chance25=pairs.mean() / len(x),
                    )
                rows.append(row)
    pd.DataFrame(rows).to_csv(base / "cached/stability.csv", index=False)


def plot_support(base):
    fig, axs = plt.subplots(2, 2, figsize=(11, 5), layout="constrained", sharey=True)
    registry = (
        pd.read_csv(base / "registry.csv").query("site=='vorosh'").set_index("geometry")
    )
    for i, mode in enumerate(["cached", "window"]):
        path = base / mode / "vorosh_support.csv"
        support = (
            pd.read_csv(path)
            if path.stat().st_size > 2
            else pd.DataFrame(columns=["geometry", "lead", "orbit"])
        )
        for ax, geo in zip(axs[i], ["primary", "visual"]):
            g = support.loc[(support.geometry == geo) & (support.lead == 30)]
            for j, orbit in enumerate(["ASC", "DESC"]):
                p = g[g.orbit == orbit]
                if p.empty:
                    continue
                ax.step(
                    p.center,
                    p.usable,
                    where="mid",
                    lw=1.7,
                    ls=["-", "--"][j],
                    label=orbit,
                )
            target = registry.loc[geo, "target_m"]
            ax.axvspan(target - 12.5, target + 12.5, color="#d48c33", alpha=0.2)
            ax.axhline(2, color=".5", ls=":")
            ax.set_title(f"{mode} / {geo}", loc="left")
            ax.set_xlim(0, registry.loc[geo, "length_m"])
            if not g.empty:
                ax.set_ylim(
                    bottom=0, top=max(3, ax.get_ylim()[1], g.usable.max() + 0.4)
                )
            if not g.empty:
                ax.legend(loc="upper right", ncol=2, fontsize=8)
            else:
                ax.text(0.5, 0.5, "Нет пары окон", transform=ax.transAxes, ha="center")
    fig.supxlabel(
        "Центр вдоль оси, м. Заливка показывает 25 м вокруг проекции промоины"
    )
    fig.supylabel("Минимум пикселей в трёх ячейках")
    fig.suptitle(
        "Ворошиловское, 30 и 365 суток. Требуются ≥ 2 пикселей и ≥ 3 допустимых центров"
    )
    fig.savefig(base / "vorosh.png", dpi=160)
    plt.close(fig)


def plot_target(base):
    profile = pd.read_csv(base / "window/profiles.csv.gz").query(
        "site=='vorosh' and lead==30"
    )
    locations = pd.read_csv(base / "window/locations.csv").query(
        "site=='vorosh' and lead==30"
    )
    fig, axs = plt.subplots(
        2, 2, figsize=(11, 6), layout="constrained", sharex=True, sharey="row"
    )
    for j, orb in enumerate(["ASC", "DESC"]):
        for i, (key, unit) in enumerate([("speed", "|LOS|, мм/год"), ("M2", "M2")]):
            ax = axs[i, j]
            for geo, col, label in [
                ("primary", "#116275", "Исходная ось"),
                ("visual", "#b64b2a", "По снимку"),
            ]:
                p = profile.query("geometry==@geo and orbit==@orb")
                if p.empty:
                    continue
                target = (
                    locations.query("geometry==@geo and orbit==@orb and method==@key")
                    .iloc[0]
                    .target
                )
                x = p.center - target
                ax.plot(x, p[key], ".-", color=col, label=label, linewidth=1.5)
                m = np.isclose(p[key], p[key].max(), rtol=1e-10, atol=1e-10)
                ax.scatter(
                    x[m], p.loc[m, key], color=col, edgecolor="white", s=58, zorder=4
                )
            ax.axvspan(-12.5, 12.5, color="#d08f18", alpha=0.16)
            ax.axvline(0, color=".45", ls=":", lw=1)
            ax.grid(axis="y", alpha=0.2)
            if i == 0:
                ax.set_title(orb)
            if j == 0:
                ax.set_ylabel(unit)
    axs[1, 0].legend(fontsize=9)
    fig.supxlabel("Расстояние вдоль оси от проекции промоины, м. Полоса ±12,5 м")
    fig.suptitle(
        "Ворошиловское, отсечка 29.02.2024. Крупными точками отмечены все максимумы"
    )
    fig.savefig(base / "localization.png", dpi=170)
    plt.close(fig)


def inventory(work):
    base = work / "kz"
    paths = [
        Path.home() / "Downloads" / name
        for name in ["vorosh_crest (3).zip", "dam_transfer_merged/dam_transfer.zip"]
    ]
    paths.extend((base / "raw").glob("*/*.npz"))
    paths.extend(
        p
        for p in (work / "dam_stage7_results/cohort_checkpoints").rglob("*")
        if p.suffix in (".npz", ".zip")
    )
    paths.extend((ROOT / "scripts").glob("kz_*.py"))
    paths.extend(
        [
            ROOT / "scripts" / s
            for s in (
                "dam_stage5.py",
                "dam_stage6.py",
                "dam_stage7_sbas.py",
                "dam_banks.py",
                "dam_transfer.py",
                "run_stage11_step1_variance.py",
            )
        ]
    )
    paths.extend(DATA.rglob("*.csv"))
    paths.extend(
        [
            DATA / "kz/axes.json",
            ROOT / "results/stage11_sbas_variance/cohort_variance_features.csv",
        ]
    )
    for site in TRACKS:
        for f in banks.scenes(work.parent / "work", site, 2020):
            paths.extend(Path(str(f).replace("B08", k)) for k in ["B03", "B08", "SCL"])
    rows = []
    for path in sorted(set(paths)):
        with path.open("rb") as fp:
            rows.append(
                dict(
                    file="/".join(path.parts[-2:]),
                    bytes=path.stat().st_size,
                    sha256=hashlib.file_digest(fp, "sha256").hexdigest(),
                )
            )
    pd.DataFrame(rows).to_csv(base / "inputs.csv", index=False)


def compare_processing(base):
    # Keep the one-day anchor mismatch visible, including changes in the scene sets.
    keys = ["site", "orbit", "lead", "geometry", "method"]

    def locations(mode):
        df = pd.read_csv(base / mode / "locations.csv")
        return (
            df.query("lead == 30 and geometry == 'primary'")
            .sort_values("index_date")
            .drop_duplicates(keys, keep="last")
        )

    data = locations("window").merge(
        locations("cached"),
        on=keys,
        how="left",
        suffixes=("", "_cache"),
        validate="one_to_one",
    )
    data["offset_days"] = (
        pd.to_datetime(data.index_date_cache) - pd.to_datetime(data.index_date)
    ).dt.days
    data["shift_m"] = np.hypot(
        data.east - data.east_cache, data.north - data.north_cache
    )
    assert data.offset_days.dropna().abs().le(1).all()
    for mode, suffix in [("window", ""), ("cached", "_cache")]:
        nets = pd.read_csv(base / mode / "networks.csv")
        for lead in [365, 30]:
            idx = (
                nets[(nets.lead == lead) & (nets.source != "crest")]
                .set_index(["site", "orbit", "index_date"])
                .dates
            )
            data[f"scenes_{lead}" + suffix] = [
                idx.get((s, o, d), "")
                for s, o, d in zip(data.site, data.orbit, data["index_date" + suffix])
            ]
    for lead in [365, 30]:
        k = f"scenes_{lead}"
        data[k + "_equal"] = data[k].eq(data[k + "_cache"]) & data.offset_days.notna()
    data.to_csv(base / "processing.csv", index=False)


def finish(work):
    base = work / "kz"
    for i in range(1, len(JOBS) + 1):
        if not (base / "raw" / str(i) / "status.json").exists() or not collect(base, i):
            raise RuntimeError(f"Incomplete worker {i}")
    n = pd.read_csv(base / "window/networks.csv")
    assert len(n) == 24 and not n.status.eq("missing").any()
    assert set(n.site) == set(TRACKS)
    assert len(pd.read_csv(base / "us_control.csv")) == 148
    stability(base)
    compare_processing(base)
    plot_support(base)
    plot_target(base)
    inventory(work)
    shutil.copyfile(work / "kz_coverage.csv", base / "coverage.csv")
    with zipfile.ZipFile(work / "stage_kz.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in [
            "*.csv",
            "*.png",
            "cached/*",
            "window/*",
            "filtered/*",
            "raw/*/*.npz",
            "raw/*/status.json",
        ]:
            for p in sorted(base.glob(pattern)):
                if p.suffix in {".csv", ".gz", ".png", ".npz", ".json"}:
                    z.write(p, p.relative_to(base))
        for p in (ROOT / "scripts").glob("kz_*.py"):
            z.write(p, p.relative_to(ROOT))
        for p in (DATA / "kz/axes.json", ROOT / "results/kz/README.md"):
            if p.is_file():
                z.write(p, p.relative_to(ROOT))
    print(work / "stage_kz.zip")


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    if sys.argv[2:] != ["--package-only"]:
        for script in ["kz_unified.py", "kz_audit.py"]:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script), str(work)], check=True
            )
    finish(work)
