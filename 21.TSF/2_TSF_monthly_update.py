#!/usr/bin/env python3
"""
2_TSF_monthly_update.py
================================================================
Monthly update of the Time-Since-Fire (TSF) cube WITHOUT re-simulating.

After the first month, TSF follows a simple rule:
    TSF[t] = 0              if the cell burned in month t
             TSF[t-1] + 1   otherwise
So new months only need the cube's LAST month plus the new burned-area
months. The Gaussian-copula starting point (band 0) and every existing
month stay exactly as they are -- nothing in the past changes.

What it does
------------
1) ONE-TIME CONVERSION (first run only)
   If the TSF cube is still in the old format (fixed-size 'time'
   dimension, not land-masked), it is copied month by month into a new
   extendable, land-masked cube. Nothing is recomputed. The original file
   is kept as  <name>_pre_update_backup.nc  (renamed, not copied), so you
   can delete it once you have checked the new cube.

2) MONTHLY APPEND (every run)
   - Reads the month labels of the TSF cube and the burned-area (BA) cube.
   - Checks that every TSF month has the SAME label at the SAME position
     in the BA cube (stops if not -- the two must line up).
   - For each BA month after the TSF cube's last month: applies the rule
     above, land-masks it (non-land -> NaN) and appends it.
   - BA is read as raw integers: only value 1 counts as burned; the BA
     fill value (-128, non-land) never counts as burned.

Run AFTER the burned-area update (run_new_pipeline.pbs) has finished.
TSF can never get ahead of the BA cube.

Usage:
    python3 2_TSF_monthly_update.py
================================================================
"""

import os
import sys
from datetime import datetime

import numpy as np
import netCDF4 as nc4

# Shared land-mask helper (same one used by all other predictors)
UTILS_DIR = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/utils"
sys.path.insert(0, UTILS_DIR)
from landmask_utils import get_land_mask

# ================================================================
# SETTINGS
# ================================================================
BASE     = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data"
TSF_DIR  = f"{BASE}/21.TSF"
TSF_CUBE = f"{TSF_DIR}/TSF_nc_cube_005_Aus_Gaussian_Copula_native_vege.nc"
BA_CUBE  = f"{BASE}/11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc"
LOG_PATH = f"{TSF_DIR}/2_TSF_monthly_update.log"

TSF_VAR  = "tsf"
BA_VAR   = "burned_area"


def log(msg):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def labels(var):
    """String labels of a 1-D string variable (handles bytes)."""
    return [v.decode() if isinstance(v, bytes) else str(v) for v in var[:]]


def read_float_band(var, i):
    """One TSF band as float32 with NaN for missing (handles masked arrays)."""
    a = var[i, :, :]
    return np.ma.filled(a.astype(np.float32), np.nan) if np.ma.isMaskedArray(a) \
        else np.asarray(a, dtype=np.float32)


def next_label(lab):
    """'YYYY-MM' (or 'YYYY_MM...') -> the following month in the same style."""
    sep = lab[4]
    y, m = int(lab[:4]), int(lab[5:7])
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{y}{sep}{m:02d}" + lab[7:]


# ================================================================
# 1) One-time conversion to an extendable, land-masked cube
# ================================================================
def convert_old_cube(land_mask):
    tmp_path    = TSF_CUBE + ".tmp"
    backup_path = TSF_CUBE.replace(".nc", "_pre_update_backup.nc")
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    src = nc4.Dataset(TSF_CUBE, "r")
    v_src = src.variables[TSF_VAR]
    tlabs = labels(src.variables["time"])
    nlat, nlon = len(src.dimensions["lat"]), len(src.dimensions["lon"])
    log(f"  Converting {len(tlabs)} months ({tlabs[0]} -> {tlabs[-1]}) "
        f"to the extendable, land-masked format ...")

    dst = nc4.Dataset(tmp_path, "w", format="NETCDF4")
    dst.createDimension("time", None)                      # extendable
    dst.createDimension("lat", nlat)
    dst.createDimension("lon", nlon)
    v_time = dst.createVariable("time", str, ("time",))
    v_lat  = dst.createVariable("lat", "f8", ("lat",))
    v_lon  = dst.createVariable("lon", "f8", ("lon",))
    v_tsf  = dst.createVariable(TSF_VAR, "f4", ("time", "lat", "lon"),
                                zlib=True, complevel=4,
                                chunksizes=(1, nlat, nlon),
                                fill_value=np.float32(np.nan))
    for name in ("lat", "lon"):
        for a in src.variables[name].ncattrs():
            dst.variables[name].setncattr(a, src.variables[name].getncattr(a))
    v_lat[:] = src.variables["lat"][:]
    v_lon[:] = src.variables["lon"][:]
    for a in v_src.ncattrs():
        if a != "_FillValue":
            v_tsf.setncattr(a, v_src.getncattr(a))
    for a in src.ncattrs():
        dst.setncattr(a, src.getncattr(a))
    dst.land_mask = "Non-land cells set to NaN (landmask_utils)"

    for i, lab in enumerate(tlabs):
        band = read_float_band(v_src, i)
        band[~land_mask] = np.nan
        v_tsf[i, :, :] = band
        v_time[i] = lab
        if (i + 1) % 25 == 0 or i == len(tlabs) - 1:
            log(f"    copied {i + 1}/{len(tlabs)} ({lab})")
    dst.close()
    src.close()

    os.rename(TSF_CUBE, backup_path)
    os.replace(tmp_path, TSF_CUBE)
    log(f"  Conversion done. Original kept as: {os.path.basename(backup_path)}")
    log(f"  (delete the backup once you have checked the new cube)")


# ================================================================
# 2) Recompute refilled months & append new months from the BA cube
# ================================================================
LOOKBACK_CHECK_MONTHS = 6   # trailing months verified for BA refill/update on every run


def append_new_months(land_mask):
    ba = nc4.Dataset(BA_CUBE, "r")
    ba.set_auto_mask(False)                                # raw int8: 1 = burned, -128 = fill
    ba_labs = labels(ba.variables["band"])
    ba_sources = labels(ba.variables["source"]) if "source" in ba.variables else [""] * len(ba_labs)

    ds = nc4.Dataset(TSF_CUBE, "a")
    v_time = ds.variables["time"]
    v_tsf  = ds.variables[TSF_VAR]
    tsf_labs = labels(v_time)
    n_tsf = len(tsf_labs)
    n_ba  = len(ba_labs)
    n_common = min(n_tsf, n_ba)

    log(f"  TSF cube : {n_tsf} months, {tsf_labs[0]} -> {tsf_labs[-1]}")
    log(f"  BA cube  : {n_ba} months, {ba_labs[0]} -> {ba_labs[-1]}")

    # --- the two cubes must line up month for month across their overlap ---
    if ba_labs[:n_common] != tsf_labs[:n_common]:
        bad = next(i for i, (a, b) in enumerate(zip(ba_labs[:n_common], tsf_labs[:n_common])) if a != b)
        ds.close(); ba.close()
        raise SystemExit(
            f"STOP: TSF and BA months don't line up at position {bad} "
            f"(TSF={tsf_labs[bad]}, BA={ba_labs[bad]}). Nothing written.")

    # --- check trailing months (and any previously FEDS gap-filled months) for BA refills ---
    check_from = max(1, n_common - LOOKBACK_CHECK_MONTHS)
    first_feds_attr = str(getattr(ds, "first_feds_month", "") or "").strip()
    if first_feds_attr and first_feds_attr in tsf_labs[:n_common]:
        check_from = min(check_from, max(1, tsf_labs.index(first_feds_attr)))
    for idx, src in enumerate(ba_sources[:n_common]):
        if str(src).startswith("FEDS") and idx >= 1:
            check_from = min(check_from, idx)
            break

    n_recomputed = 0
    recompute = False
    prev = read_float_band(v_tsf, check_from - 1) if n_common > check_from else None

    for i in range(check_from, n_common):
        lab = ba_labs[i]
        burned = ba.variables[BA_VAR][i, :, :] == 1
        expected = np.where(burned, 0.0, prev + 1.0).astype(np.float32)
        expected[~land_mask] = np.nan

        if not recompute:
            stored = read_float_band(v_tsf, i)
            if not np.array_equal(expected[land_mask], stored[land_mask]):
                recompute = True
                log(f"  Detected BA update/refill at {lab} (band {i}); recomputing TSF from {lab} onward ...")

        if recompute:
            v_tsf[i, :, :] = expected
            n_recomputed += 1
            src_note = f", source={ba_sources[i]}" if ba_sources[i] else ""
            log(f"    {lab}: recomputed band {i}  "
                f"(burned land cells: {int((burned & land_mask).sum()):,}{src_note})")
        prev = expected

    new_labs = ba_labs[n_tsf:]
    if not new_labs and n_recomputed == 0:
        feds_in_ba = [ba_labs[i] for i, s in enumerate(ba_sources) if str(s).startswith("FEDS")]
        ds.first_feds_month = feds_in_ba[0] if feds_in_ba else ""
        log("  Up to date -- all existing months match the BA cube and no new months to add.")
        ds.close(); ba.close()
        return

    # --- new months must follow on without gaps ---
    if new_labs:
        expect = tsf_labs[-1]
        for lab in new_labs:
            expect = next_label(expect)
            if lab != expect:
                ds.close(); ba.close()
                raise SystemExit(f"STOP: BA month {lab} found where {expect} was expected. Nothing written.")

        log(f"  Appending {len(new_labs)} month(s): {new_labs}")
        if prev is None:
            prev = read_float_band(v_tsf, n_tsf - 1)
        for k, lab in enumerate(new_labs):
            idx = n_tsf + k
            burned = ba.variables[BA_VAR][idx, :, :] == 1
            cur = np.where(burned, 0.0, prev + 1.0).astype(np.float32)   # same rule as Script 1
            cur[~land_mask] = np.nan
            v_tsf[idx, :, :] = cur
            v_time[idx] = lab
            src_note = f", source={ba_sources[idx]}" if ba_sources[idx] else ""
            log(f"    {lab}: appended as band {idx}  "
                f"(burned land cells: {int((burned & land_mask).sum()):,}{src_note})")
            prev = cur

    feds_in_ba = [ba_labs[i] for i, s in enumerate(ba_sources) if str(s).startswith("FEDS")]
    ds.first_feds_month = feds_in_ba[0] if feds_in_ba else ""
    ds.last_updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_months = n_tsf + len(new_labs)
    last_month = new_labs[-1] if new_labs else tsf_labs[-1]
    ds.close()
    ba.close()
    log(f"  TSF cube now has {total_months} months, last {last_month} "
        f"(recomputed: {n_recomputed}, appended: {len(new_labs)}).")


# ================================================================
# Main
# ================================================================
def main():
    log("=" * 70)
    log("2_TSF_monthly_update: append new months (no re-simulation)")
    log("=" * 70)
    if not os.path.exists(TSF_CUBE):
        raise SystemExit(f"TSF cube not found: {TSF_CUBE}\n"
                         f"Build it once with the full script (1_TSF_...py) first.")

    with nc4.Dataset(TSF_CUBE) as ds:
        lat = ds.variables["lat"][:]
        lon = ds.variables["lon"][:]
        extendable = ds.dimensions["time"].isunlimited()
    land_mask = get_land_mask(np.asarray(lat), np.asarray(lon))
    log(f"  Land mask: {int(land_mask.sum()):,} land cells ({land_mask.mean() * 100:.2f}%)")

    if not extendable:
        log("  TSF cube is in the old format -- one-time conversion first.")
        convert_old_cube(land_mask)

    append_new_months(land_mask)
    log("Done.")


if __name__ == "__main__":
    main()
