"""Bounded Sentinel-1 pair processing with reusable, pre-reference LOS blocks."""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import xarray as xr


@contextmanager
def local_stack(source: Path, enabled: bool):
    """Read mounted chunks once. Fingerprint the compressed bytes while copying."""
    if not enabled:
        yield source, None
        return
    start = time.perf_counter()
    print(f"  Staging {source.name} in local scratch...")
    with TemporaryDirectory(prefix="sbas-") as scratch:
        target = Path(scratch) / source.name
        files = sorted(path.relative_to(source) for path in source.rglob("*") if path.is_file())
        if not files:
            raise ValueError(f"Empty Zarr store: {source}")

        def copy(relative):
            dst = target / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with (source / relative).open("rb") as src, dst.open("wb") as dest:
                while chunk := src.read(1024 * 1024):
                    digest.update(chunk)
                    dest.write(chunk)
            return digest.digest()

        signature = hashlib.sha256()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for path, checksum in zip(files, pool.map(copy, files)):
                signature.update(path.as_posix().encode() + b"\0" + checksum)
        print(f"  Staged {len(files)} files in {time.perf_counter() - start:.1f}s")
        yield target, signature.hexdigest()


def trend_quality(trend, dates, covars):
    """Track missing fits separately from valid zero slopes."""
    resolved = np.ones(len(dates), dtype=bool)
    signature = hashlib.sha256()
    for key in sorted(trend):
        model = trend[key]
        if [str(d)[:10] for d in model.date.values] != dates:
            raise ValueError(f"Unexpected trend dates in {key}")
        for name in ["intercept", *(f"slope_{v}" for v in covars)]:
            coefficients = np.asarray(model[name].values, dtype="<f8")
            resolved &= np.isfinite(coefficients)
            signature.update(coefficients.tobytes())
    return resolved, signature.hexdigest()


def compute_block(stack, pairs, dates, ifg, goldstein, spacing):
    """Each pair has its own filtering and unwrapping, including all bursts."""
    phase, corr = (stack.pairs(pairs).interferogram(ifg).goldstein(goldstein)
                   .angle().downsample(spacing).compute())
    if len(stack) > 1:
        phase = phase.dissolve().compute()
        corr = corr.dissolve().compute()
    unwrapped = stack.unwrap2d(phase, corr, union=True).compute()
    los = unwrapped.displacement_los(stack.transform()).multiply(1000.0).to_dataset()["VV"]
    los = los.transpose("pair", "y", "x").compute()
    coh = corr.to_dataset()["VV"].transpose("pair", "y", "x").compute()
    if los.sizes["pair"] != len(pairs) or not los.pair.equals(coh.pair):
        raise ValueError("Mismatched LOS and coherence pairs")
    for name, column in (("ref", 0), ("rep", 1)):
        expected = [dates[p[column]] for p in pairs]
        for arr in (los, coh):
            if name in arr.coords and [str(d)[:10] for d in arr[name].values] != expected:
                raise ValueError(f"Unexpected {name} acquisition order")
    if not np.array_equal(los.x, coh.x) or not np.array_equal(los.y, coh.y):
        raise ValueError("Mismatched LOS and coherence grids")
    return los.x.values, los.y.values, los.values.astype("f4", copy=False), coh.values.astype("f4", copy=False)


def _read_block(path, pairs):
    try:
        with np.load(path, allow_pickle=False) as src:
            x, y, los, coh = (src[k] for k in ("x", "y", "los", "coh"))
            if (not np.array_equal(src["pairs"], pairs) or los.shape != (len(pairs), len(y), len(x))
                    or coh.shape != los.shape or los.dtype != np.float32 or coh.dtype != np.float32):
                raise ValueError("Invalid pair block")
            return x, y, los, coh
    except (BadZipFile, KeyError, ValueError, OSError, EOFError) as exc:
        print(f"  Ignoring unreadable block {path}: {exc}")
        return None


def collect_pairs(stack, pairs, dates, ifg, goldstein, spacing, batch_size=0,
                  cache_dir=None, resume_dir=None, identity=None):
    """Keep one LOS cube on the driver, accumulating coherence block by block."""
    size = batch_size or len(pairs)
    if cache_dir:
        if not identity:
            raise ValueError("Checkpointing requires a stack fingerprint")
        signature = json.dumps(["los-v1", identity, dates, pairs, ifg, goldstein, spacing, size])
        folder = hashlib.sha256(signature.encode()).hexdigest()[:24]
        (cache_dir / folder).mkdir(parents=True, exist_ok=True)
    restored = 0
    for start in range(0, len(pairs), size):
        part = pairs[start:start + size]
        stop = start + len(part)
        tick = time.perf_counter()
        block = None
        if cache_dir:
            relative = Path(folder) / f"pairs_{start:04d}_{stop:04d}.npz"
            for root in (cache_dir, resume_dir):
                if root and (root / relative).is_file():
                    block = _read_block(root / relative, part)
                    if block is not None:
                        break
        if block is None:
            print(f"  Computing pairs {start+1}..{stop}/{len(pairs)} including unwrapping")
            block = compute_block(stack, part, dates, ifg, goldstein, spacing)
            if cache_dir:
                path = cache_dir / relative
                tmp = path.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez(stream, pairs=part, x=block[0], y=block[1], los=block[2], coh=block[3])
                tmp.replace(path)
        else:
            restored += len(part)
        x, y, los, coh = block
        if not start:
            grid = xr.DataArray(np.empty(los.shape[1:], dtype="f4"), dims=("y", "x"),
                                coords={"x": x, "y": y})
            cube = np.empty((len(pairs), *grid.shape), dtype="f4")
            total = np.zeros(grid.shape, dtype=float)
            count = np.zeros(grid.shape, dtype=np.int32)
        elif not np.array_equal(x, grid.x) or not np.array_equal(y, grid.y):
            raise ValueError(f"Grid changed at pair {start}")
        cube[start:stop] = los
        finite = np.isfinite(coh)
        total += np.sum(coh, axis=0, where=finite, dtype=float)
        count += finite.sum(axis=0, dtype=np.int32)
        del block, los, coh, finite
        print(f"  LOS complete: {stop}/{len(pairs)} pairs ({restored} reused), block {time.perf_counter()-tick:.1f}s")
    mean = np.divide(total, count, out=np.full(grid.shape, np.nan), where=count > 0)
    return grid, cube, mean.astype("f4")
