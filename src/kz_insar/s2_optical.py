"""Element84 Earth Search STAC Sentinel-2 L2A (10m RGB/NIR/SWIR/NDWI) feature extractor
for multimodal earthwork attribution & reservoir water-area time series."""

from __future__ import annotations

import json
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

STAC_URL = "https://earth-search.aws.element84.com/v1/search"


def search_s2_l2a(
    bbox_wgs84: Tuple[float, float, float, float],
    start_iso: str,
    end_iso: str,
    max_cloud: float = 10.0,
    limit: int = 30,
) -> List[dict]:
    """Return cloud-filtered Sentinel-2 L2A STAC items fully covering bbox_wgs84."""
    body = json.dumps(
        {
            "collections": ["sentinel-2-l2a"],
            "bbox": list(bbox_wgs84),
            "datetime": f"{start_iso}T00:00:00Z/{end_iso}T23:59:59Z",
            "limit": limit,
            "query": {"eo:cloud_cover": {"lt": max_cloud}},
        }
    ).encode()
    req = urllib.request.Request(
        STAC_URL, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        feats = json.loads(resp.read().decode())["features"]
    good = [
        f
        for f in feats
        if f["bbox"][0] <= bbox_wgs84[0]
        and f["bbox"][1] <= bbox_wgs84[1]
        and f["bbox"][2] >= bbox_wgs84[2]
        and f["bbox"][3] >= bbox_wgs84[3]
    ]
    good.sort(key=lambda f: f["properties"].get("eo:cloud_cover", 100.0))
    return good


def read_s2_multispectral_crop(
    item: dict,
    bbox_wgs84: Tuple[float, float, float, float],
    bands: Tuple[str, ...] = ("red", "green", "blue", "nir", "swir16"),
) -> Dict[str, np.ndarray]:
    """Read COG window for requested bands and compute NDWI + BSI (Bare Soil Index)."""
    arrays = {}
    ref_shape = None
    for b in bands:
        href = item["assets"][b]["href"]
        with rasterio.open(href) as src:
            b_src = transform_bounds("EPSG:4326", src.crs, *bbox_wgs84)
            win = from_bounds(*b_src, transform=src.transform).round_offsets().round_lengths()
            if ref_shape is None:
                arr = src.read(1, window=win).astype(np.float32)
                ref_shape = arr.shape
            else:
                arr = src.read(
                    1,
                    window=win,
                    out_shape=ref_shape,
                    resampling=rasterio.enums.Resampling.bilinear,
                ).astype(np.float32)
            arrays[b] = arr

    if "green" in arrays and "nir" in arrays:
        g, nir = arrays["green"], arrays["nir"]
        arrays["ndwi"] = (g - nir) / np.maximum(1.0, g + nir)
    if all(k in arrays for k in ("red", "blue", "nir", "swir16")):
        r, bl, nir, sw = arrays["red"], arrays["blue"], arrays["nir"], arrays["swir16"]
        arrays["bsi"] = ((sw + r) - (nir + bl)) / np.maximum(1.0, (sw + r) + (nir + bl))
    return arrays
