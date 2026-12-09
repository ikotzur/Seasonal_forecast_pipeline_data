#!/usr/bin/env python3
"""
10_Update_ignitions_monthly_local_Vfiredpy.py   (replaces 9_Extend_ignitions_to_2026_06.py)
================================================================
Updates the monthly fire-ignition cube from the newest FIRED GeoPackage
(produced by your firedpy runs) up to the latest complete month it covers.

  Cube (fixed name)  : 14.FireIgnitions/Ignitions_monthly_005_Aus.nc
  Variable           : ignition (int32: 1 = ignition cell, 0 = none,
                       -2147483648 = non-land fill, read as NaN by xarray)
  Time               : 'time', days since 2000-01-01, first day of month

Latest complete month
---------------------
= the month of the latest burn date (last_date) in the GeoPackage. firedpy
works from whole monthly MCD64A1 files, so a month it has processed is
complete. Set DATA_END_OVERRIDE to cap it if ever needed.

Safety checks (nothing is written if one fails)
-----------------------------------------------
  - A month is only written if the GeoPackage COVERS it. Months before the
    GeoPackage's first event month are never written as "no ignitions".
  - If the GeoPackage does not start at the beginning of the record, the
    first SPINUP_MONTHS months of it are not used: fires already burning
    when a firedpy run starts are recorded as "ignitions" on its first
    days. Start firedpy runs a few months before the months you need.

What it does
------------
FIRST RUN ONLY: copies the current cube (FIRST_SOURCE, the _to_2026_06
file) into the fixed-name cube, land-masked and extendable. Nothing is
recomputed. The original 2000 to 2024-07 file that had the fixed name is
renamed to  Ignitions_monthly_005_Aus_2000_to_2024-07_original.nc  first.
FIRST_SOURCE itself is left untouched -- delete it after checking.

EVERY RUN: appends each month after the cube's last month, up to the
latest complete month in the GeoPackage, land-masked.

OPTIONAL: REWRITE_FROM = 'YYYY-MM' recomputes existing months from that
month onward from the GeoPackage (e.g. to fix months that were written
from a GeoPackage that didn't cover them). Set it back to None afterwards.

Usage:
    1. Run firedpy; set GPKG_PATH below to its *_events.gpkg
    2. python3 10_Update_ignitions_monthly.py
================================================================
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd
import netCDF4 as nc4
from netCDF4 import date2num, num2date
from pyproj import Transformer
from scipy.spatial import KDTree

UTILS_DIR = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/utils"
sys.path.insert(0, UTILS_DIR)
from landmask_utils import get_land_mask

# ================================================================
# SETTINGS
# ================================================================
BASE_DIR = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions"

import glob
gpkg_files = glob.glob(f"{BASE_DIR}/0.Raw_data/firedpy_au_2024_2026_05/firedpy_au_2024_2026_05/outputs/shapefiles/*_events.gpkg")
if not gpkg_files:
    gpkg_files = glob.glob(f"{BASE_DIR}/0.Raw_data/firedpy_au_2025_2026_06_30_corefix/firedpy_au_2025_2026_06_30_corefix/outputs/shapefiles/*_events.gpkg")
if not gpkg_files:
    gpkg_files = glob.glob(os.path.expanduser("~/scratch/firedpy_aus/outputs/shapefiles/*_events.gpkg"))
if not gpkg_files:
    gpkg_files = glob.glob("/scratch/ey42/ik6014/firedpy_aus/outputs/shapefiles/*_events.gpkg")
GPKG_PATH = sorted(gpkg_files)[-1] if gpkg_files else None

CUBE          = f"{BASE_DIR}/Ignitions_monthly_005_Aus.nc"            # fixed name
FIRST_SOURCE  = f"{BASE_DIR}/Ignitions_monthly_005_Aus_to_2026_06.nc"  # used on the first run only
ORIGINAL_KEEP = f"{BASE_DIR}/Ignitions_monthly_005_Aus_2000_to_2024-07_original.nc"
LOG_PATH      = f"{BASE_DIR}/10_Update_ignitions_monthly.log"

REWRITE_FROM      = os.environ.get("REWRITE_FROM") or None   # e.g. '2024-08' to recompute existing months; else None
DATA_END_OVERRIDE = None   # e.g. '2026-06' to cap the latest month used; else None
SPINUP_MONTHS     = 0      # months at the start of a GeoPackage that are not used
RECORD_START      = "2000-11"   # MCD64A1 starts here: no spin-up needed for a full-record run

FILL = np.int32(-2147483648)   # non-land fill (same rule as the old masking step)
SINU = "+proj=sinu +R=6371007.181 +nadgrids=@null +wktext"


def log(msg):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def month_labels(nc_time):
    """'YYYY-MM' label for every entry of a numeric time variable."""
    cal = getattr(nc_time, "calendar", "standard")
    return [f"{d.year}-{d.month:02d}" for d in num2date(nc_time[:], nc_time.units, cal)]


def get_last_firedpy_month(ds, labs):
    """Return the latest official FIREDpy month ('YYYY-MM') in the cube,
    ignoring any trailing NRT FEDS gap-filled months so they get refilled
    when official FIREDpy data becomes available."""
    if "source" in ds.variables:
        srcs = [v.decode() if isinstance(v, bytes) else str(v) for v in ds.variables["source"][:]]
        official = [lab for lab, s in zip(labs, srcs) if not s.startswith("FEDS")]
        if official:
            return official[-1]
    if "last_firedpy_month" in ds.ncattrs():
        val = str(ds.getncattr("last_firedpy_month")).strip()
        if val in labs:
            return val
    desc = str(getattr(ds, "description", ""))
    title = str(getattr(ds, "title", ""))
    if "FEDS" in desc and " to " in title:
        cand = title.split(" to ")[-1].strip()[:7]
        if cand in labs:
            return cand
    return labs[-1]


def next_month(lab):
    y, m = int(lab[:4]), int(lab[5:7])
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{y}-{m:02d}"


def month_range(a, b):
    out = []
    while a <= b:
        out.append(a)
        a = next_month(a)
    return out


# ================================================================
# First run: masked, extendable copy of the current cube
# ================================================================
def first_run_conversion(land_mask):
    if os.path.exists(CUBE):
        if os.path.exists(ORIGINAL_KEEP):
            raise SystemExit(f"STOP: both {os.path.basename(CUBE)} and "
                             f"{os.path.basename(ORIGINAL_KEEP)} exist -- check them by hand.")
        os.rename(CUBE, ORIGINAL_KEEP)
        log(f"  Renamed the original 2000-2024 file to {os.path.basename(ORIGINAL_KEEP)}")

    tmp = CUBE + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    src = nc4.Dataset(FIRST_SOURCE)
    vs = src.variables["ignition"]
    vs.set_auto_mask(False)
    ts = src.variables["time"]
    labs = month_labels(ts)
    nlat, nlon = vs.shape[1], vs.shape[2]
    log(f"  Copying {len(labs)} months ({labs[0]} -> {labs[-1]}) from "
        f"{os.path.basename(FIRST_SOURCE)}, land-masked ...")

    dst = nc4.Dataset(tmp, "w", format="NETCDF4")
    dst.createDimension("time", None)
    dst.createDimension("lat", nlat)
    dst.createDimension("lon", nlon)
    vt = dst.createVariable("time", "f8", ("time",), zlib=True, complevel=5, shuffle=True)
    vt.units = ts.units
    vt.calendar = getattr(ts, "calendar", "gregorian")
    for name in ("lat", "lon"):
        vv = dst.createVariable(name, src.variables[name].dtype, (name,),
                                zlib=True, complevel=5, shuffle=True)
        for a in src.variables[name].ncattrs():
            vv.setncattr(a, src.variables[name].getncattr(a))
        vv[:] = src.variables[name][:]
    vi = dst.createVariable("ignition", "i4", ("time", "lat", "lon"),
                            zlib=True, complevel=5, shuffle=True,
                            chunksizes=(1, nlat, nlon), fill_value=FILL)
    for a in src.ncattrs():
        dst.setncattr(a, src.getncattr(a))
    dst.land_masked = "yes -- non-land cells = _FillValue (landmask_utils)"

    for i in range(len(labs)):
        band = np.asarray(vs[i, :, :]).astype(np.int32)
        band[~land_mask] = FILL
        vi[i, :, :] = band
        vt[i] = ts[i]
        if (i + 1) % 25 == 0 or i == len(labs) - 1:
            log(f"    copied {i + 1}/{len(labs)} ({labs[i]})")
    dst.close()
    src.close()
    os.replace(tmp, CUBE)
    log(f"  Created {os.path.basename(CUBE)}. {os.path.basename(FIRST_SOURCE)} left untouched.")


# ================================================================
# GeoPackage: events, coverage
# ================================================================
def read_events():
    log(f"  Reading {os.path.basename(GPKG_PATH)} ...")
    gdf = gpd.read_file(GPKG_PATH, columns=["ig_date", "last_date", "ig_utm_x", "ig_utm_y"])
    df = pd.DataFrame(gdf.drop(columns="geometry", errors="ignore"))
    df["ig_date"] = pd.to_datetime(df["ig_date"], errors="coerce")
    df["last_date"] = pd.to_datetime(df["last_date"], errors="coerce")
    df = df.dropna(subset=["ig_date"])
    df["month"] = df["ig_date"].dt.strftime("%Y-%m")
    first = df["ig_date"].min().strftime("%Y-%m")
    last_day = max(df["last_date"].max(), df["ig_date"].max())
    last = last_day.strftime("%Y-%m")
    if DATA_END_OVERRIDE:
        last = min(last, DATA_END_OVERRIDE)
    usable_from = first
    if first > RECORD_START:              # run does not start at the beginning of the record
        for _ in range(SPINUP_MONTHS):
            usable_from = next_month(usable_from)
    log(f"  GeoPackage: {len(df):,} events; first ignition month {first}; "
        f"latest burn date {last_day.date()} -> latest complete month {last}")
    if usable_from != first:
        log(f"  Spin-up: months before {usable_from} in this GeoPackage are not used.")
    return df, usable_from, last


def snap_events(df, lat, lon):
    """Nearest grid cell for each event -- same method as script 9 (KDTree)."""
    t = Transformer.from_proj(proj_from=SINU, proj_to="EPSG:4326", always_xy=True)
    lo, la = t.transform(df["ig_utm_x"].values, df["ig_utm_y"].values)
    lon_mesh, lat_mesh = np.meshgrid(lon, lat)
    tree = KDTree(np.column_stack([lat_mesh.ravel(), lon_mesh.ravel()]))
    del lon_mesh, lat_mesh
    _, idx = tree.query(np.column_stack([np.round(la, 4), np.round(lo, 4)]), k=1, workers=-1)
    df = df.copy()
    df["lat_idx"] = idx // len(lon)
    df["lon_idx"] = idx % len(lon)
    return df


# ================================================================
# Main
# ================================================================
def main():
    log("=" * 70)
    log("10_Update_ignitions_monthly: update ignitions to the latest complete month")
    log("=" * 70)

    first_run = True
    if os.path.exists(CUBE):
        with nc4.Dataset(CUBE) as d:
            first_run = "land_masked" not in d.ncattrs()
    with nc4.Dataset(FIRST_SOURCE if first_run else CUBE) as d:
        lat = np.asarray(d.variables["lat"][:])
        lon = np.asarray(d.variables["lon"][:])
    land_mask = get_land_mask(lat.astype(np.float64), lon.astype(np.float64))
    log(f"  Land mask: {int(land_mask.sum()):,} land cells ({land_mask.mean() * 100:.2f}%)")

    if first_run:
        log("  First run: creating the masked, extendable cube.")
        first_run_conversion(land_mask)

    ds = nc4.Dataset(CUBE, "a")
    vt, vi = ds.variables["time"], ds.variables["ignition"]
    cal = getattr(vt, "calendar", "gregorian")
    labs = month_labels(vt)
    last_firedpy = get_last_firedpy_month(ds, labs)
    feds_tail = [m for m in labs if m > last_firedpy]
    log(f"  Cube: {len(labs)} months, {labs[0]} -> {labs[-1]} "
        f"(official FIREDpy through {last_firedpy}"
        f"{f', FEDS gap-fill: {feds_tail}' if feds_tail else ''})")

    df, usable_from, gpkg_last = read_events()

    start = REWRITE_FROM or next_month(last_firedpy)
    if REWRITE_FROM and REWRITE_FROM not in labs:
        ds.close()
        raise SystemExit(f"STOP: REWRITE_FROM {REWRITE_FROM} is not a month in the cube.")
    if start > gpkg_last:
        log(f"  Up to date -- the GeoPackage has no complete month after {last_firedpy}. Nothing to add.")
        ds.close()
        return
    if start < usable_from:
        ds.close()
        raise SystemExit(
            f"STOP: the first month to write is {start}, but this GeoPackage is only usable "
            f"from {usable_from}. Rerun firedpy starting at least {SPINUP_MONTHS} month(s) "
            f"before {start}. Nothing written.")

    months = month_range(start, gpkg_last)
    refilling = [m for m in months if m in feds_tail]
    log(f"  Writing {len(months)} month(s): {months[0]} -> {months[-1]}"
        f"{'  (REWRITE of existing months included)' if REWRITE_FROM else ''}"
        f"{f'  (refilling FEDS gap month(s): {refilling})' if refilling else ''}")

    sub = df[df["month"].isin(months)]
    sub = snap_events(sub, lat, lon) if len(sub) else sub
    pos = {lab: i for i, lab in enumerate(labs)}
    nlat, nlon = len(lat), len(lon)
    is_float = np.issubdtype(vi.dtype, np.floating)
    v_src = ds.variables["source"] if "source" in ds.variables else None

    n_new = 0
    for mlab in months:
        if mlab in pos:                      # existing month (REWRITE_FROM or FEDS refill)
            i = pos[mlab]
            tag = "(refilled from FEDS)" if mlab in feds_tail else "(rewritten)"
        else:                                # new month, appended at the end
            i = len(labs) + n_new
            n_new += 1
            tag = "(new)"
        grid = np.zeros((nlat, nlon), dtype=vi.dtype if is_float else np.int32)
        ev = sub[sub["month"] == mlab]
        if len(ev):
            grid[ev["lat_idx"].values, ev["lon_idx"].values] = 1
        n_land = int((grid[land_mask] == 1).sum())
        grid[~land_mask] = np.nan if is_float else FILL
        vi[i, :, :] = grid
        vt[i] = date2num(datetime(int(mlab[:4]), int(mlab[5:7]), 1), vt.units, cal)
        if v_src is not None:
            v_src[i] = "FIREDpy"
        flag = "  <-- WARNING: no ignitions on land" if n_land == 0 else ""
        log(f"    {mlab}: band {i} {tag} -- "
            f"{len(ev):>5} events -> {n_land:>5} land ignition cells{flag}")

    final = month_labels(vt)
    new_last_firedpy = max(last_firedpy, gpkg_last)
    remaining_feds = [m for m in final if m > new_last_firedpy]
    ds.last_firedpy_month = new_last_firedpy
    ds.title = f"Combined Monthly Fire Ignition Data {final[0]} to {new_last_firedpy}"
    ds.last_updated = (f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} from "
                       f"{os.path.basename(GPKG_PATH)}")
    if remaining_feds:
        ds.description = (f" | Appended {len(remaining_feds)} NRT FEDS ignition month(s) "
                          f"({remaining_feds[0]} to {remaining_feds[-1]}).")
    elif "description" in ds.ncattrs() and "FEDS" in str(getattr(ds, "description", "")):
        ds.delncattr("description")
    ds.close()
    log(f"  Cube now has {len(final)} months, {final[0]} -> {final[-1]} "
        f"(FIREDpy through {new_last_firedpy}).")


if __name__ == "__main__":
    main()
