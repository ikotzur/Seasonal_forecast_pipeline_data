#!/usr/bin/env python3
"""
modis_vnp_common.py — shared, VALIDATED reprojection core for both
MCD64A1 (MODIS) and VNP64A1 (VIIRS) burned-area processing.

This is the exact method that was proven correct in 10.MODIS_VIIRS_BA
after extensive debugging:
  - gdal_translate extraction: verified exact against the official MODIS
    Sinusoidal Tile Grid formula (0.0m difference).
  - rio_merge tile mosaicking: verified essentially exact on real data
    (minor ~1px edge-only rounding, irrelevant at this scale).
  - Exact pyproj + Affine-inversion reprojection (NOT
    rasterio.warp.reproject/GDAL's approximate transformer, which was
    PROVEN to silently corrupt output for destination windows above
    ~100-150 pixels — the root cause of a real ~7.8km measured bias):
    verified exact against known ground-truth points spanning the whole
    continent, AND against the actual production _mosaic_and_regrid_month
    function on real 25-tile data (exact match, d_row=+0, d_col=+0).

Generalized here (vs. the original vnp64a1-only version) to:
  - auto-discover each granule's actual Burn Date subdataset name via
    rasterio, instead of hardcoding a grid name (the VNP64A1 version
    hardcoded "MOD_Grid_Monthly_500m_BA" only after verifying it with
    gdalinfo on a real file — for MCD64A1 we don't assume the same name
    applies, we ask each file directly).
  - accept different HDF4_EOS grid path styles if needed.
"""

import os
import gc
import re
import logging
import subprocess
import tempfile
from pathlib import Path
from datetime import date, timedelta

import numpy as np
import pyproj
from rasterio.merge import merge as rio_merge

os.environ.setdefault("GDAL_CACHEMAX", "256")  # MB — bound GDAL's internal cache

# Fixed MODIS/VIIRS sinusoidal projection — same for MCD64A1 and VNP64A1,
# confirmed via gdalinfo against a real VNP64A1 granule (custom sphere
# radius R=6371007.181, NOT a standard ellipsoid).
SINU_PROJ4 = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"


# ---------------------------------------------------------------------------
# SDS discovery — ask the file what it's actually called, don't guess
# ---------------------------------------------------------------------------

def find_burn_date_subdataset(granule_path: Path) -> str:
    """
    Return the exact GDAL subdataset URI for the 'Burn Date' layer inside
    an HDF4-EOS granule, discovered via the SYSTEM gdalinfo binary (which
    has HDF4 support via `module load gdal/3.6.4` on Gadi) rather than
    pip's rasterio (which cannot open HDF4 files at all — it doesn't
    even recognise the format, let alone list subdatasets inside it).
    """
    result = subprocess.run(
        ["gdalinfo", str(granule_path)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"gdalinfo failed on {granule_path.name}:\n{result.stderr}\n"
            f"(Is 'module load gdal/3.6.4' loaded? Check 'which gdalinfo'.)"
        )
    # Parse SUBDATASET_N_NAME lines, e.g.:
    # SUBDATASET_1_NAME=HDF4_EOS:EOS_GRID:"/path/file.hdf":GridName:"Burn Date"
    burn_date_sds = None
    for line in result.stdout.splitlines():
        line = line.strip()
        if "_NAME=" in line and "Burn Date" in line and "Uncertainty" not in line:
            burn_date_sds = line.split("_NAME=", 1)[1]
            break
    if burn_date_sds is None:
        # Fallback: any subdataset with BurnDate or Burn_Date in the name
        for line in result.stdout.splitlines():
            line = line.strip()
            if "_NAME=" in line and any(k in line for k in ["BurnDate", "Burn_Date"]):
                burn_date_sds = line.split("_NAME=", 1)[1]
                break
    if burn_date_sds is None:
        available = [l.strip() for l in result.stdout.splitlines() if "_NAME=" in l]
        raise RuntimeError(
            f"Could not find a 'Burn Date' subdataset in {granule_path.name}.\n"
            f"Available subdatasets:\n" + "\n".join(available)
        )
    return burn_date_sds


def _extract_sds_to_geotiff(granule_path: Path, tmp_dir: Path) -> Path:
    """Use system gdal_translate (needs HDF4 support — module gdal/3.6.4 on
    Gadi) to pull the Burn Date SDS out of one granule as a temp GeoTIFF."""
    sds_uri = find_burn_date_subdataset(granule_path)
    out_tif = tmp_dir / f"{granule_path.stem}_BurnDate.tif"
    result = subprocess.run(["gdal_translate", sds_uri, str(out_tif)],
                             capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"gdal_translate failed on {granule_path.name}:\n"
            f"  stdout: {result.stdout}\n  stderr: {result.stderr}\n"
            f"  (Is 'module load gdal/3.6.4' loaded? Check 'which gdal_translate'.)"
        )
    return out_tif


# ---------------------------------------------------------------------------
# Destination sinusoidal coordinate cache — precomputed once, reused always
# ---------------------------------------------------------------------------

_dest_sinu_coords_cache = {}


def get_dest_sinu_coords(ref_lats, ref_lons):
    """Precompute (once, cached) the sinusoidal x,y for every cell of the
    reference lat/lon grid. Independent of any month's data — the
    EPSG:4326 -> sinusoidal mapping is fixed — so this is computed once
    and reused across every month/product that uses this module."""
    key = (len(ref_lats), len(ref_lons), float(ref_lats[0]), float(ref_lons[0]))
    if key not in _dest_sinu_coords_cache:
        lon_grid, lat_grid = np.meshgrid(
            np.asarray(ref_lons, dtype=np.float64), np.asarray(ref_lats, dtype=np.float64)
        )
        transformer = pyproj.Transformer.from_crs("EPSG:4326", SINU_PROJ4, always_xy=True)
        x_sinu, y_sinu = transformer.transform(lon_grid, lat_grid)
        del lon_grid, lat_grid
        gc.collect()
        _dest_sinu_coords_cache[key] = (x_sinu, y_sinu)
    return _dest_sinu_coords_cache[key]


def reproject_and_threshold(src_array, src_transform, ref_lats, ref_lons) -> np.ndarray:
    """
    Exact reprojection (pyproj + Affine inversion, NOT GDAL's approximate
    transformer) of one sinusoidal-grid array onto the reference lat/lon
    grid, thresholded to binary burned/unburned (0 < value <= 366).

    VALIDATED: exact against known ground-truth points across the whole
    continent, and against the real 25-tile production function.
    """
    x_sinu, y_sinu = get_dest_sinu_coords(ref_lats, ref_lons)

    inv = ~src_transform
    col_f = inv.a * x_sinu + inv.b * y_sinu + inv.c
    row_f = inv.d * x_sinu + inv.e * y_sinu + inv.f

    src_row = np.round(row_f).astype(np.int32)
    src_col = np.round(col_f).astype(np.int32)
    del col_f, row_f

    h, w = src_array.shape
    valid = (src_row >= 0) & (src_row < h) & (src_col >= 0) & (src_col < w)

    dest = np.zeros(x_sinu.shape, dtype=np.int16)
    dest[valid] = src_array[src_row[valid], src_col[valid]]
    del src_row, src_col, valid

    burned = ((dest > 0) & (dest <= 366)).astype(np.int8)
    del dest
    return burned


def mosaic_and_regrid_month(granule_paths, ref_lats, ref_lons, logger) -> np.ndarray:
    """Extract + mosaic (rio_merge) + reproject (exact pyproj method) all
    tile granules for one month into a single binary burned layer."""
    with tempfile.TemporaryDirectory(prefix="ba_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tif_paths = [_extract_sds_to_geotiff(p, tmp_dir) for p in granule_paths]

        merged_arr, merged_transform = rio_merge(tif_paths)  # (1, H, W)

        burned = reproject_and_threshold(merged_arr[0], merged_transform, ref_lats, ref_lons)
        del merged_arr

    logger.info(f"    Mosaicked {len(granule_paths)} tile(s); "
                f"{int(burned.sum()):,} burned cells this month")
    return burned


# ---------------------------------------------------------------------------
# Generic month-label parsing (works for both MCD64A1 and VNP64A1 filenames,
# which both use the standard MODIS 'AYYYYDDD' convention)
# ---------------------------------------------------------------------------

def month_label_from_filename(fname: str) -> str:
    m = re.search(r"\.A(\d{4})(\d{3})\.", fname)
    if not m:
        raise ValueError(f"Could not parse date from filename: {fname}")
    year, doy = int(m.group(1)), int(m.group(2))
    d = date(year, 1, 1) + timedelta(days=doy - 1)
    return f"{d.year}-{d.month:02d}"


def save_monthly_nc(layer: np.ndarray, lats, lons, label: str, source: str,
                     monthly_dir: Path, logger):
    """Save one month's binary layer as BA_{label}.nc — same format/naming
    used throughout the pipeline so Phase 5 cube-building needs no changes."""
    import xarray as xr

    monthly_dir.mkdir(parents=True, exist_ok=True)
    out_path = monthly_dir / f"BA_{label}.nc"

    ds = xr.Dataset(
        {"burned_area": (("lat", "lon"), layer)},
        coords={"lat": lats, "lon": lons},
        attrs={"source": source, "label": label},
    )
    encoding = {"burned_area": {"zlib": True, "complevel": 5, "dtype": "int8"}}
    ds.to_netcdf(out_path, encoding=encoding)
    size_mb = out_path.stat().st_size / 1e6
    logger.info(f"      Saved -> {out_path.name}  ({size_mb:.1f} MB)")
