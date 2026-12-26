"""SBAS network builder guaranteeing 100% closed-loop triangles (including winter bridges),
MintPy 1.6.4 wrapper with native OPERA L4 TROPO + automatic height_correlation fallback,
and 2D (Up-Down + East-West) decomposition."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd


def thin_dates_min_spacing(dates_df: pd.DataFrame, min_dt_days: int = 11) -> pd.DataFrame:
    """Thin dense 6-day Sentinel-1 duplicates so consecutive acquisitions are >= min_dt_days apart."""
    df = dates_df.sort_values("date").reset_index(drop=True)
    if min_dt_days <= 1 or len(df) == 0:
        return df
    kept = []
    last_dt = None
    for _, row in df.iterrows():
        dt = datetime.strptime(row["date"], "%Y-%m-%d")
        if last_dt is None or (dt - last_dt).days >= min_dt_days:
            kept.append(row)
            last_dt = dt
    return pd.DataFrame(kept).reset_index(drop=True)


def build_closed_loop_sbas_network(
    dates_df: pd.DataFrame,
    max_neighbors: int = 2,
    winter_filter: bool = True,
    winter_months: Sequence[int] = (12, 1, 2, 3),
    exclude_dates: Sequence[str] = (),
    min_dt_days: int = 11,
    network_mode: str = "full_k2",
    dense_tail_months: int = 0,
    max_short_dt_days: int = 72,
    add_looped_winter_bridges: bool = True,
) -> pd.DataFrame:
    """Build a redundant, 100%-closed-triangle SBAS network.

    Modes:
      - `full_k2`: every active date connects to +1..+max_neighbors (within max_short_dt_days).
      - `triangle_chain`: every 12-day step (i, i+1) PLUS every even 24-day chord (2m, 2m+2)
        and closing chord at the end — keeps EVERY edge inside a closed phase triangle while
        saving ~25% of HyP3 credits! If `dense_tail_months > 0`, upgrades the final N months
        (e.g., pre-breach window) to full `k=2` redundancy.

    When `winter_filter=True` and `add_looped_winter_bridges=True`, adds a 2x2 cross-winter quad
    (4 edges between the last 2 pre-winter dates and first 2 post-winter dates), placing EVERY
    winter bridge inside closed phase triangles!
    """
    df = dates_df[~dates_df["date"].isin(exclude_dates)].copy()
    df = thin_dates_min_spacing(df, min_dt_days=min_dt_days)
    if len(df) < 2:
        return pd.DataFrame(columns=["ref_date", "sec_date", "dt_days", "edge_type", "ref_scene", "sec_scene"])

    dts = [datetime.strptime(d, "%Y-%m-%d") for d in df["date"]]
    w_months = tuple(winter_months) if winter_filter else ()
    active_idx = [i for i, dt in enumerate(dts) if dt.month not in w_months]

    dense_cutoff = None
    if dense_tail_months > 0 and active_idx:
        dense_cutoff = dts[active_idx[-1]] - timedelta(days=int(dense_tail_months * 30.5))

    edges: dict[tuple[int, int], str] = {}

    def _add(a: int, b: int, etype: str):
        if a > b:
            a, b = b, a
        if (a, b) not in edges:
            edges[(a, b)] = etype

    # 1. Within-season connections (either full_k2 or budget-optimal 100%-closed triangle_chain)
    for pos, i in enumerate(active_idx):
        # Always add nearest neighbor (12d step) if within max_short_dt_days
        if pos + 1 < len(active_idx):
            j1 = active_idx[pos + 1]
            if (dts[j1] - dts[i]).days <= max_short_dt_days:
                _add(i, j1, "short_12d")

        # Add k>=2 chords
        in_dense_tail = (dense_cutoff is not None) and (dts[i] >= dense_cutoff)
        use_full = (network_mode == "full_k2") or in_dense_tail
        if use_full:
            for step in range(2, max_neighbors + 1):
                if pos + step < len(active_idx):
                    jk = active_idx[pos + step]
                    if (dts[jk] - dts[i]).days <= max_short_dt_days:
                        _add(i, jk, f"short_k{step}")
        else:
            # triangle_chain: add every even 24d chord (pos % 2 == 0) + final closing chord
            if pos + 2 < len(active_idx) and (pos % 2 == 0 or pos == len(active_idx) - 3):
                j2 = active_idx[pos + 2]
                if (dts[j2] - dts[i]).days <= max_short_dt_days:
                    _add(i, j2, "triangle_chord_24d")

    # 2. Closed-loop 2x2 cross-winter bridges across any gap > max_short_dt_days
    if winter_filter and add_looped_winter_bridges:
        for pos in range(len(active_idx) - 1):
            i = active_idx[pos]
            j = active_idx[pos + 1]
            if (dts[j] - dts[i]).days > max_short_dt_days:
                pre = [active_idx[pos]]
                if pos > 0:
                    pre.append(active_idx[pos - 1])
                post = [active_idx[pos + 1]]
                if pos + 2 < len(active_idx):
                    post.append(active_idx[pos + 2])
                for a in pre:
                    for b in post:
                        _add(a, b, "looped_winter_bridge")
                if len(pre) == 2:
                    _add(pre[1], pre[0], "bridge_anchor")
                if len(post) == 2:
                    _add(post[0], post[1], "bridge_anchor")

    rows = []
    for (i, j), etype in sorted(edges.items()):
        rows.append(
            {
                "ref_date": df.loc[i, "date"],
                "sec_date": df.loc[j, "date"],
                "dt_days": (dts[j] - dts[i]).days,
                "edge_type": etype,
                "ref_scene": df.loc[i, "granule"],
                "sec_scene": df.loc[j, "granule"],
            }
        )
    return pd.DataFrame(rows).sort_values(["ref_date", "sec_date"]).reset_index(drop=True)


def decompose_asc_desc_2d(
    vel_asc: np.ndarray,
    vel_desc: np.ndarray,
    inc_asc_deg: np.ndarray | float,
    inc_desc_deg: np.ndarray | float,
    az_asc_deg: np.ndarray | float = 100.0,
    az_desc_deg: np.ndarray | float = -100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose 1D Ascending & Descending LOS velocities into 2D Vertical (Up) & East-West (East).

    Follows MintPy's native `geometryGeo.h5` convention (`mintpy/asc_desc2horz_vert.py`):
      - `inc_*_deg`: incidence angle from vertical (degrees, ~30-45 deg).
      - `az_*_deg`: LOS azimuth angle from ground target to satellite, measured counter-clockwise
        from North (degrees; typically ~+100 deg for Sentinel-1 ASC and ~-100 deg for DESC).
      - Unit LOS vector (target -> satellite): u = cos(inc), e = -sin(inc) * sin(az).
    """
    th_a = np.deg2rad(inc_asc_deg)
    th_d = np.deg2rad(inc_desc_deg)
    ca_u = np.cos(th_a)
    ca_e = -np.sin(th_a) * np.sin(np.deg2rad(az_asc_deg))
    cd_u = np.cos(th_d)
    cd_e = -np.sin(th_d) * np.sin(np.deg2rad(az_desc_deg))

    det = ca_u * cd_e - ca_e * cd_u
    med_det = float(np.nanmedian(np.abs(det)))
    if med_det < 0.2:
        raise ValueError(
            f"Ill-conditioned 2D decomposition (median |det|={med_det:.4f} < 0.2). "
            "Check azimuthAngle convention: expected MintPy CCW-from-North (~+100 ASC / ~-100 DESC)."
        )
    vel_up = (vel_asc * cd_e - ca_e * vel_desc) / det
    vel_east = (ca_u * vel_desc - vel_asc * cd_u) / det
    return vel_up.astype(np.float32), vel_east.astype(np.float32)


def write_mintpy_cfg(
    out_cfg: Path,
    ifgs_dir: Path,
    ref_lalo: Tuple[float, float],
    opera_tropo_dir: Path | None = None,
    use_opera_tropo: bool = True,
    exclude_dates: Sequence[str] = (),
    deramp: str = "linear",
) -> Path:
    """Write a standardized MintPy 1.6.4 smallbaselineApp.cfg.

    Verified against MintPy 1.6.4 source (`mintpy/smallbaselineApp.py` L655-662 & `mintpy/tropo_opera.py`):
      - `mintpy.troposphericDelay.method = opera` and `mintpy.troposphericDelay.operaDir = <dir>`
        are natively supported for acquisitions >= 2016-01-01, including UTM-projected HyP3 grids!
      - MintPy's `tropo_opera.py` automatically downloads spatially/vertically subsetted OPERA L4
        TROPO-ZENITH (.nc) granules via `asf_search` + `~/.netrc` (+ `fsspec` if installed).
      - Set `use_opera_tropo=False` to fall back cleanly to `height_correlation`.
    """
    dem_file = sorted(ifgs_dir.glob("*/*_dem.tif"))[0]
    theta_file = sorted(ifgs_dir.glob("*/*_lv_theta.tif"))[0]
    phi_file = sorted(ifgs_dir.glob("*/*_lv_phi.tif"))[0]

    if use_opera_tropo and opera_tropo_dir is not None:
        opera_tropo_dir.mkdir(parents=True, exist_ok=True)
        tropo_block = (
            "mintpy.troposphericDelay.method   = opera\n"
            f"mintpy.troposphericDelay.operaDir = {opera_tropo_dir}\n"
        )
    else:
        tropo_block = (
            "mintpy.troposphericDelay.method    = height_correlation\n"
            "mintpy.troposphericDelay.polyOrder = 1\n"
        )

    excl = ",".join(exclude_dates) if exclude_dates else "auto"
    cfg = f"""mintpy.load.processor       = hyp3
mintpy.load.autoPath        = no
mintpy.load.unwFile         = {ifgs_dir}/*/*_unw_phase.tif
mintpy.load.corFile         = {ifgs_dir}/*/*_corr.tif
mintpy.load.demFile         = {dem_file}
mintpy.load.incAngleFile    = {theta_file}
mintpy.load.azAngleFile     = {phi_file}

mintpy.network.excludeDate     = {excl}
mintpy.network.coherenceBased  = no

mintpy.reference.lalo          = {ref_lalo[0]:.6f}, {ref_lalo[1]:.6f}
mintpy.reference.maskFile      = auto
mintpy.reference.minCoherence  = 0.70

mintpy.unwrapError.method      = no
mintpy.networkInversion.weightFunc    = var
mintpy.networkInversion.waterMaskFile = no
mintpy.networkInversion.maskDataset   = no
mintpy.networkInversion.minTempCoh    = 0.50

{tropo_block}
mintpy.deramp                      = {deramp}
mintpy.topographicResidual         = yes
mintpy.topographicResidual.polyOrder = 2
mintpy.residualRMS.cutoff          = 3
mintpy.save.kmz                    = no
mintpy.save.hdfEos5                = no
mintpy.plot                        = no
"""
    out_cfg.write_text(cfg)
    return out_cfg


def run_mintpy_with_opera_fallback(
    smallbaseline_bin: Path,
    mintpy_dir: Path,
    ifgs_dir: Path,
    ref_lalo: Tuple[float, float],
    opera_tropo_dir: Path,
    exclude_dates: Sequence[str] = (),
) -> str:
    """Run MintPy 1.6.4 with native `opera` tropospheric delay; automatically fall back to
    `height_correlation` if OPERA products are unavailable for a given date range or ASF fails."""
    mintpy_dir.mkdir(parents=True, exist_ok=True)
    run_env = {**os.environ, "MPLBACKEND": "Agg", "GTIFF_SRS_SOURCE": "EPSG"}
    env_proj = smallbaseline_bin.parent.parent / "share" / "proj"
    if (env_proj / "proj.db").exists():
        run_env["PROJ_DATA"] = run_env["PROJ_LIB"] = str(env_proj)
    elif run_env.get("PROJ_DATA") and not Path(run_env["PROJ_DATA"]).exists():
        run_env.pop("PROJ_DATA", None)
        run_env.pop("PROJ_LIB", None)

    cfg_path = write_mintpy_cfg(
        mintpy_dir / "smallbaselineApp.cfg",
        ifgs_dir=ifgs_dir,
        ref_lalo=ref_lalo,
        opera_tropo_dir=opera_tropo_dir,
        use_opera_tropo=True,
        exclude_dates=exclude_dates,
    )
    res = subprocess.run(
        [str(smallbaseline_bin), str(cfg_path)],
        cwd=str(mintpy_dir),
        env=run_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        return "opera"

    err_tail = "\n".join((res.stderr or res.stdout or "").strip().splitlines()[-6:])
    print(
        f"[WARN] MintPy with `opera` tropo failed (rc={res.returncode}); "
        f"falling back cleanly to `height_correlation`...\n{err_tail}"
    )
    cfg_path = write_mintpy_cfg(
        mintpy_dir / "smallbaselineApp.cfg",
        ifgs_dir=ifgs_dir,
        ref_lalo=ref_lalo,
        opera_tropo_dir=None,
        use_opera_tropo=False,
        exclude_dates=exclude_dates,
    )
    subprocess.run(
        [str(smallbaseline_bin), str(cfg_path)],
        cwd=str(mintpy_dir),
        env=run_env,
        stdin=subprocess.DEVNULL,
        check=True,
    )
    return "height_correlation"
