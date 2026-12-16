"""Retrospective A-H scan along the pre-breach Sentinel-2 waterline, UTM 42N."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, shape
from shapely.geometry.polygon import orient

from run_stage1_sardoba_geomechanics import BREACH_DATE, BREACH_LONLAT, SARDOBA_WAYPOINTS
from sardoba_west_bank import BANK_CSV, read_scenes

BANK = BANK_CSV.with_name("sardoba_ah_bank.csv")
PROJECT = Transformer.from_crs(4326, 32642, always_xy=True).transform


def shoreline(xs, ys, ndwi):
    """Clockwise arc between the projections of A and H on the main water body."""
    from rasterio.features import shapes
    from rasterio.transform import from_origin

    wet = (ndwi > 0).sum(axis=0) >= 2
    mask = binary_closing(binary_opening(wet, iterations=2), iterations=3)
    transform = from_origin(xs[0]-5, ys[0]+5, 10, 10)
    polygons = shapes(mask.astype('uint8'), mask=mask, transform=transform)
    lake = max((shape(g) for g, _ in polygons), key=lambda p: p.area)
    ring = orient(lake, sign=-1).exterior
    marks = [Point(PROJECT(lon, lat)) for _, lon, lat in SARDOBA_WAYPOINTS]
    start = ring.project(marks[0])
    arc = [(ring.project(pt)-start) % ring.length for pt in marks]
    if np.any(np.diff(arc) <= 0) or max(pt.distance(ring) for pt in marks) > 600:
        raise ValueError("Waterline does not follow A-H in order")
    # Smooth the 10 m raster staircase, then resample by actual arc length.
    xy = np.array([ring.interpolate((start+s) % ring.length).coords[0]
                   for s in np.arange(0, arc[-1], 10)])
    smooth = LineString(gaussian_filter1d(xy, 2, axis=0, mode="nearest"))
    s = np.arange(0, smooth.length, 10)
    x, y = np.array([smooth.interpolate(i).coords[0] for i in s]).T
    dx, dy = np.gradient(x), np.gradient(y)
    norm = np.hypot(dx, dy)
    ne, nn = -dy/norm, dx/norm
    dry = (ndwi <= 0).sum(axis=0) >= 2
    valid = np.ones(len(s), bool)
    for offset in (20, 40, 60):
        ij = [(ys[0]-y-offset*nn)/10, (x+offset*ne-xs[0])/10]
        valid &= map_coordinates(dry, ij, order=0, cval=False)
    return pd.DataFrame(dict(s_m=s, east_m=x, north_m=y, normal_e=ne, normal_n=nn,
                             dry=valid.astype(int))).round(6)


def pre_event_scenes():
    from run_stage1_sardoba_geomechanics import PC_STAC_SEARCH, _http_json, _sign_pc_href
    # Contains modified Copernicus Sentinel-2 data (2020), Microsoft Planetary Computer.
    ids = json.loads(BANK_CSV.with_suffix(".json").read_text())["scenes"][:3]
    response = _http_json(PC_STAC_SEARCH, payload={"collections": ["sentinel-2-l2a"], "ids": ids})
    items = {f["id"]: f for f in response["features"]}
    x, y = PROJECT(*BREACH_LONLAT)
    return read_scenes([items[k] for k in ids], _sign_pc_href, x, y,
                       bounds=(x-1800, y-8200, x+9000, y+6200))


def contrasts(up, along, centers, length=150):
    """Fixed pixel support with >=3 samples in each 50 m segment of both windows."""
    if length <= 0 or length % 50:
        raise ValueError("Cell length must be a positive multiple of 50 m")
    order = np.argsort(along)
    stops = np.searchsorted(along[order], centers[:, None]+np.arange(-length, length+1, 50))
    valid = (np.diff(stops, axis=1) >= 3).all(axis=1)
    a, b, c = stops[valid][:, [0, length//50, -1]].T
    sums = np.c_[np.zeros(len(up)), np.cumsum(up[:, order], axis=1, dtype=float)]
    delta = (sums[:, c]-sums[:, b])/(c-b) - (sums[:, b]-sums[:, a])/(b-a)
    return valid, delta


def scan(ds, bank):
    if (ds.attrs.get("site") != "sardoba_breach_2020" or ds.attrs.get("epsg") != 32642
            or ds.attrs.get("inversion") != "finite-connected-v1"):
        raise ValueError("Expected connected Sardoba 2D NetCDF in EPSG:32642")
    dates = ds.date.values.astype("datetime64[D]")
    if not np.all(np.diff(dates).astype(int) > 0):
        raise ValueError("Expected increasing, unique dates")
    pre = dates < np.datetime64(BREACH_DATE)
    flags = ds.trend_resolved.values[pre] == 1
    dates = dates[pre]
    xy = bank[["east_m", "north_m"]].to_numpy()
    line = LineString(xy)
    # Intersect the western arc with the same northing used by the west-bank test.
    x0, y0 = PROJECT(*BREACH_LONLAT)
    cross = line.intersection(LineString([(x0-500, y0), (x0+500, y0)]))
    if cross.geom_type != "Point" or cross.is_empty:
        raise ValueError("Ambiguous G2 latitude crossing")
    boundary = np.interp(line.project(cross), np.r_[0., np.cumsum(np.linalg.norm(
        np.diff(xy, axis=0), axis=1))], bank.s_m)
    centers = np.arange(150, bank.s_m.iloc[-1]-149, 25)
    target = np.argmin(abs(centers-boundary))
    grid = np.column_stack([a.ravel() for a in np.meshgrid(ds.x.values, ds.y.values)])
    dist, j = cKDTree(xy).query(grid, distance_upper_bound=85)
    idx = np.flatnonzero(np.isfinite(dist))
    j = j[idx]
    delta = grid[idx]-xy[j]
    ne, nn = bank.normal_e.values[j], bank.normal_n.values[j]
    lateral = delta[:, 0]*ne + delta[:, 1]*nn
    along = bank.s_m.values[j] + delta[:, 0]*nn - delta[:, 1]*ne
    coh = np.minimum(ds.coh_asc.values, ds.coh_desc.values).ravel()[idx]
    up = ds.disp_up_mm.transpose("date", "y", "x").isel(date=np.flatnonzero(pre)).values
    up = up.reshape(len(dates), -1)[:, idx]
    good = (bank.dry.values[j] == 1) & np.isfinite(up).all(axis=0)
    rows, profiles = [], []
    for threshold in (.4, .5):
        for offset in (35, 40, 45):
            use = good & (coh >= threshold) & (lateral >= offset-25) & (lateral < offset+25)
            valid, diff = contrasts(up[:, use], along[use], centers)
            for end in ['2016-12-31', '2017-12-31', '2018-12-31', '2019-12-31', '2020-04-30']:
                for subset in ('all', 'resolved'):
                    keep = dates <= np.datetime64(end)
                    if subset == 'resolved':
                        keep &= flags
                    row = dict(cutoff=end, subset=subset, offset_m=offset, coherence=threshold,
                               n_dates=int(keep.sum()), centers=len(centers), supported=int(valid.sum()),
                               g2_m=boundary, tested_m=centers[target])
                    rows.append(row)
                    if keep.sum() < 10 or not valid.any():
                        row['status'] = 'insufficient_support'
                        continue
                    series = diff[keep]
                    t = (dates[keep]-dates[0]).astype(float)/365.25
                    t -= t.mean()
                    slopes = (t @ series)/(t @ t)
                    change = np.median(series[-3:], axis=0)-np.median(series[:3], axis=0)
                    row.update(last_date=str(dates[keep][-1]), status='unsupported_G2')
                    if valid[target]:
                        k = valid[:target].sum()
                        row.update(status='ok', change_mm=change[k], trend_mmyr=slopes[k],
                                   rank_change=1+int((abs(change) > abs(change[k])).sum()),
                                   rank_trend=1+int((abs(slopes) > abs(slopes[k])).sum()))
                    if offset == 40 and threshold == .4 and subset == 'all':
                        frame = pd.DataFrame(dict(cutoff=end, s_m=centers, supported=valid))
                        frame.loc[valid, 'change_mm'] = change
                        frame.loc[valid, 'trend_mmyr'] = slopes
                        profiles.append(frame)
    if not profiles:
        raise ValueError("No supported primary windows on A-H")
    return pd.DataFrame(rows), pd.concat(profiles, ignore_index=True)


def main():
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nc", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rebuild-bank", action="store_true")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    bank = shoreline(*pre_event_scenes()) if args.rebuild_bank else pd.read_csv(BANK)
    with xr.open_dataset(args.nc) as ds:
        ranks, profiles = scan(ds, bank)
    bank.to_csv(out/"bank.csv", index=False)
    ranks.to_csv(out/"ranks.csv", index=False)
    profiles.to_csv(out/"profiles.csv", index=False)
    primary = ranks[(ranks.offset_m == 40) & (ranks.coherence == .4)]
    print("Retrospective subsets of one inversion. Overlapping windows, absolute ranks.")
    print(primary.round(3).to_string(index=False))
    groups = list(profiles.groupby("cutoff"))
    fig, axes = plt.subplots(len(groups), 1, figsize=(14, 2*len(groups)+1), sharex=True, squeeze=False)
    for ax, (end, group) in zip(axes[:, 0], groups):
        ax.plot(group.s_m/1000, group.change_mm, lw=.9, color="#185470")
        ax.axvline(primary.g2_m.iloc[0]/1000, color="#b74321", ls="--")
        ax.axhline(0, color="grey", lw=.5)
        ax.set_ylabel(end+"\nmm")
    axes[0, 0].set_title("Sardoba A to H   |   Forward minus preceding 150 m cell   |   G2 dashed   |   Gaps lack support")
    axes[-1, 0].set_xlabel("Distance along pre-event waterline from projected A (km)")
    fig.tight_layout()
    fig.savefig(out/"scan.png", dpi=155)


if __name__ == "__main__":
    main()
