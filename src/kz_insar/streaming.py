"""Zero-disk-bloat HTTP Range streaming for ASF HyP3, NISAR GUNW, and OPERA L4 TROPO."""

from __future__ import annotations

import io
import os
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Tuple

import asf_search as asf
import h5py
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
import requests

from .auth import get_earthdata_auth


class HTTPRangeFile(io.RawIOBase):
    """Seekable block-cached HTTP 206 Range reader for remote ZIPs (HyP3) & HDF5s (NISAR)."""

    def __init__(
        self,
        url: str,
        session: requests.Session | None = None,
        block_size: int = 2 * 1024 * 1024,
        max_blocks: int = 64,
    ):
        super().__init__()
        self.url = url
        self.session = session or requests.Session()
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._pos = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()

        resp = self.session.get(
            self.url, headers={"Range": "bytes=0-0"}, timeout=30, allow_redirects=True
        )
        if resp.status_code != 206 or "/" not in resp.headers.get("Content-Range", ""):
            raise RuntimeError(f"HTTP Range probe failed ({resp.status_code}) for {url}")
        self.final_url = resp.url
        self.size = int(resp.headers["Content-Range"].split("/")[-1])
        self._data_session = requests.Session()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self._pos = max(0, min(new_pos, self.size))
        return self._pos

    def _get_block(self, bidx: int) -> bytes:
        if bidx in self._cache:
            self._cache.move_to_end(bidx)
            return self._cache[bidx]
        start = bidx * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        expected_len = end - start + 1
        for attempt in range(4):
            try:
                r = self._data_session.get(
                    self.final_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=(15, 60),
                )
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    if cr and not cr.startswith(f"bytes {start}-{end}/"):
                        raise RuntimeError(
                            f"Unexpected Content-Range '{cr}' for requested bytes {start}-{end}"
                        )
                    data = r.content
                    if len(data) != expected_len:
                        raise RuntimeError(
                            f"Truncated 206 block {bidx}: got {len(data)} bytes, expected {expected_len}"
                        )
                    self._cache[bidx] = data
                    if len(self._cache) > self.max_blocks:
                        self._cache.popitem(last=False)
                    return data
                if r.status_code == 200:
                    raise RuntimeError(
                        f"Server ignored HTTP Range request (returned 200 OK instead of 206 Partial Content) for block {bidx}"
                    )
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Range read failed at block {bidx}")

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if n < 0:
            n = self.size - self._pos
        end = min(self.size, self._pos + n)
        chunks = []
        cur = self._pos
        while cur < end:
            bidx = cur // self.block_size
            off = cur % self.block_size
            blk = self._get_block(bidx)
            take = min(len(blk) - off, end - cur)
            chunks.append(blk[off : off + take])
            cur += take
        self._pos = cur
        return b"".join(chunks)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def stream_crop_hyp3_job(
    zip_url: str,
    out_dir: Path,
    bbox_wgs84: Tuple[float, float, float, float],
    dst_crs: str | None = None,
    dst_res: float = 40.0,
    include_geometry: bool = False,
) -> Path:
    """Stream ONLY core GeoTIFFs from a HyP3 ZIP via HTTP Range and crop to a fixed UTM grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted_suffixes = ("_unw_phase.tif", "_corr.tif")
    if include_geometry:
        wanted_suffixes += ("_dem.tif", "_lv_theta.tif", "_lv_phi.tif")

    rf = HTTPRangeFile(zip_url, block_size=4 * 1024 * 1024, max_blocks=16)
    with zipfile.ZipFile(rf, "r") as zf:
        for member in zf.namelist():
            base = os.path.basename(member)
            if not base:
                continue
            if base.endswith(".txt"):
                (out_dir / base).write_bytes(zf.read(member))
            elif base.endswith(wanted_suffixes):
                raw = zf.read(member)
                with rasterio.MemoryFile(raw) as mem:
                    with mem.open() as src:
                        target_crs = dst_crs or str(src.crs)
                        tr = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
                        x0, y0 = tr.transform(bbox_wgs84[0], bbox_wgs84[1])
                        x1, y1 = tr.transform(bbox_wgs84[2], bbox_wgs84[3])
                        # Snap bounds to exact dst_res grid so every IFG shares identical pixel alignment
                        gx0 = np.floor(min(x0, x1) / dst_res) * dst_res
                        gy0 = np.floor(min(y0, y1) / dst_res) * dst_res
                        gx1 = np.ceil(max(x0, x1) / dst_res) * dst_res
                        gy1 = np.ceil(max(y0, y1) / dst_res) * dst_res
                        w = int(round((gx1 - gx0) / dst_res))
                        h = int(round((gy1 - gy0) / dst_res))
                        dst_tf = from_bounds(gx0, gy0, gx1, gy1, w, h)

                        dst_arr = np.full((h, w), np.nan, dtype=np.float32)
                        reproject(
                            source=rasterio.band(src, 1),
                            destination=dst_arr,
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=dst_tf,
                            dst_crs=target_crs,
                            resampling=Resampling.nearest,
                            dst_nodata=np.nan,
                        )
                        prof = src.profile.copy()
                        prof.update(
                            driver="GTiff",
                            crs=target_crs,
                            transform=dst_tf,
                            width=w,
                            height=h,
                            dtype="float32",
                            nodata=np.nan,
                            compress="deflate",
                            predictor=2,
                        )
                        with rasterio.open(out_dir / base, "w", **prof) as dst:
                            dst.write(dst_arr, 1)
    return out_dir


def download_opera_tropo_for_dates(
    dates_yyyymmdd: Iterable[str],
    center_lat: float,
    center_lon: float,
    out_dir: Path,
    acq_utc_hour: int = 2,
) -> list[Path]:
    """Optional pre-downloader for NASA OPERA L4 TROPO-ZENITH (.nc) granules matching MintPy 1.6.4
    naming (`OPERA_L4_TROPO-ZENITH_<YYYYMMDDTHHMMSSZ>_*_HRES_v*.nc`, model hours 00/06/12/18 UTC).

    Note: MintPy 1.6.4 (`mintpy/tropo_opera.py`) automatically searches and spatially subsets
    missing OPERA files from ASF collections `C3717139408-ASF` / `C1273910987-ASF` using `~/.netrc`
    whenever `asf_search` and `fsspec` are installed in the MintPy environment. Use this helper only
    if you want to pre-cache granules explicitly before running `smallbaselineApp.py`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    user, pwd = get_earthdata_auth()
    session = asf.ASFSession().auth_with_creds(user, pwd)
    saved = []
    model_hours = (0, 6, 12, 18)
    nearest_hr = min(model_hours, key=lambda h: abs(h - acq_utc_hour))

    for d in sorted(set(dates_yyyymmdd)):
        token = f"{d}T{nearest_hr:02d}0000Z"
        existing = list(out_dir.glob(f"OPERA_L4_TROPO-ZENITH_{token}_*_HRES_v*.nc"))
        if existing:
            saved.append(existing[0])
            continue
        d_iso = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        res = asf.geo_search(
            intersectsWith=f"POINT({center_lon} {center_lat})",
            collections=["C3717139408-ASF", "C1273910987-ASF"],
            start=f"{d_iso}T{nearest_hr:02d}:00:00Z",
            end=f"{d_iso}T{nearest_hr:02d}:59:59Z",
            maxResults=4,
        )
        if not res:
            continue
        best = res[0]
        best.download(path=str(out_dir), session=session)
        fname = best.properties.get("fileName")
        if fname and (out_dir / fname).exists():
            saved.append(out_dir / fname)
    return saved
