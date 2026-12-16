"""Compact pixel mask from the three pre-breach Sentinel-2 scenes used for A-H."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion

from sardoba_scan import BANK

LAND = BANK.with_name("sardoba_ah_land.csv")


def land_runs(xs, ys, ndwi, bank):
    """Require majority dry with a one-cell margin for the nominal 16 x 12 m grid."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import LineString

    if not np.allclose(np.diff(xs), 10) or not np.allclose(np.diff(ys), -10):
        raise ValueError("Expected a north-up 10 m grid")
    line = LineString(bank[['east_m', 'north_m']].values)
    band = rasterize([line.buffer(120)], out_shape=(len(ys), len(xs)),
                     transform=from_origin(xs[0]-5, ys[0]+5, 10, 10))
    dry = binary_erosion((ndwi <= 0).sum(axis=0) >= 2, structure=np.ones((3, 3), bool))
    edges = np.diff(np.pad((dry & (band > 0)).astype(int), ((0, 0), (1, 1))), axis=1)
    row, start = np.where(edges == 1)
    end = np.where(edges == -1)[1]
    return pd.DataFrame(dict(north_edge=ys[row]+5, west=xs[start]-5, east=xs[end-1]+5)).astype(int)


def on_land(xy, runs):
    """Half-open UTM raster cells. Reject locations outside the mapped corridor."""
    north = np.ceil(xy[:, 1]/10)*10
    order = np.lexsort((runs.west, runs.north_edge))
    rows = runs.iloc[order]
    # UTM eastings are strictly below 1,000,000 m.
    key = rows.north_edge.to_numpy()*1_000_000 + rows.west.to_numpy()
    i = np.searchsorted(key, north*1_000_000 + xy[:, 0], side='right')-1
    return (i >= 0) & (rows.north_edge.values[i] == north) & (xy[:, 0] < rows.east.values[i])


if __name__ == '__main__':
    from sardoba_scan import pre_event_scenes
    land_runs(*pre_event_scenes(), pd.read_csv(BANK)).to_csv(Path('sardoba_ah_land.csv'), index=False)
