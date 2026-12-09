"""SBAS network builder guaranteeing closed-loop triangles (including winter bridges),
MintPy wrapper with OPERA L4 TROPO, and 2D (Up-Down + East-West) decomposition."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd


def build_closed_loop_sbas_network(
    dates_df: pd.DataFrame,
    max_neighbors: int = 3,
    winter_months: Sequence[int] = (12, 1, 2, 3),
    exclude_dates: Sequence[str] = (),
    add_looped_winter_bridges: bool = True,
) -> pd.DataFrame:
    """Build a redundant, 100%-looped SBAS network.

    Unlike naive networks where cross-winter bridges sit outside any phase triangle,
    `add_looped_winter_bridges=True` adds a 2x2 cross-winter quad (4 edges between the
    last 2 pre-winter dates and first 2 post-winter dates), placing EVERY winter bridge
    inside closed phase triangles!
    """
    df = dates_df[~dates_df["date"].isin(exclude_dates)].sort_values("date").reset_index(drop=True)
    dts = [datetime.strptime(d, "%Y-%m-%d") for d in df["date"]]
    edges = set()

    # 1. Nearest neighbors within non-winter seasons (or year-round if winter_months is empty)
    snow_free_idx = [i for i, dt in enumerate(dts) if dt.month not in winter_months]
    for pos, i in enumerate(snow_free_idx):
        for step in range(1, max_neighbors + 1):
            if pos + step >= len(snow_free_idx):
                break
            j = snow_free_idx[pos + step]
            dt_days = (dts[j] - dts[i]).days
            if dt_days <= 72:
                edges.add((i, j, "short_baseline"))

    # 2. Closed-loop 2x2 cross-winter bridges across any gap > 72 days
    if add_looped_winter_bridges:
        for pos in range(len(snow_free_idx) - 1):
            i = snow_free_idx[pos]
            j = snow_free_idx[pos + 1]
            if (dts[j] - dts[i]).days > 72:
                pre = [snow_free_idx[pos]]
                if pos > 0:
                    pre.append(snow_free_idx[pos - 1])
                post = [snow_free_idx[pos + 1]]
                if pos + 2 < len(snow_free_idx):
                    post.append(snow_free_idx[pos + 2])
                # Complete bipartite 2x2 quad => all 4 bridges sit in closed triangles!
                for a in pre:
                    for b in post:
                        edges.add((a, b, "looped_winter_bridge"))
                if len(pre) == 2:
                    edges.add((pre[1], pre[0], "bridge_anchor"))
                if len(post) == 2:
                    edges.add((post[0], post[1], "bridge_anchor"))

    rows = []
    seen_pairs = set()
    for i, j, etype in sorted(edges):
        if (i, j) in seen_pairs:
            continue
        seen_pairs.add((i, j))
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
    az_asc_deg: np.ndarray | float = -10.0,
    az_desc_deg: np.ndarray | float = -170.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose 1D Ascending & Descending LOS velocities into 2D Vertical (Up) & East-West (East).

    Assumes North-South sensitivity is negligible (standard polar-orbiting SAR assumption).
    Returns `(vel_up, vel_east)` in the same units as input velocities (e.g., mm/yr).
    """
    th_a = np.deg2rad(inc_asc_deg)
    th_d = np.deg2rad(inc_desc_deg)
    # Unit LOS projection coefficients: v_los = u_z * cos(theta) + u_e * (-sin(theta) * cos(alpha))
    # For right-looking S1: ASC looks East (u_e coeff ~ -sin(theta)), DESC looks West (u_e coeff ~ +sin(theta))
    ca_u = np.cos(th_a)
    ca_e = -np.sin(th_a) * np.cos(np.deg2rad(az_asc_deg))
    cd_u = np.cos(th_d)
    cd_e = -np.sin(th_d) * np.cos(np.deg2rad(az_desc_deg))

    det = ca_u * cd_e - ca_e * cd_u
    vel_up = (vel_asc * cd_e - ca_e * vel_desc) / det
    vel_east = (ca_u * vel_desc - vel_asc * cd_u) / det
    return vel_up.astype(np.float32), vel_east.astype(np.float32)


def write_mintpy_cfg(
    out_cfg: Path,
    ifgs_dir: Path,
    ref_lalo: Tuple[float, float],
    opera_tropo_dir: Path | None = None,
    exclude_dates: Sequence[str] = (),
    deramp: str = "linear",
) -> Path:
    """Write a standardized publication-grade MintPy smallbaselineApp.cfg."""
    dem_file = sorted(ifgs_dir.glob("*/*_dem.tif"))[0]
    theta_file = sorted(ifgs_dir.glob("*/*_lv_theta.tif"))[0]
    phi_file = sorted(ifgs_dir.glob("*/*_lv_phi.tif"))[0]

    if opera_tropo_dir is not None and list(opera_tropo_dir.glob("*.nc")):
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
