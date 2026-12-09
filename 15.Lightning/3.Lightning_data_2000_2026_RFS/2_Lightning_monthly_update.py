#!/usr/bin/env python3
"""
2_Lightning_monthly_update.py
================================================================
Monthly update of the lightning cube WITHOUT rerunning the full pipeline.

Background
----------
WWLLN observations cover 2004-08 .. 2023-05 only. Every other month is
INFILLED by 1_Llightning_nc_005_Aus_RFS_pipeline.py from ingredients that
are computed ONLY from the observed months:
    - an OLS trend (slope, intercept) on Australia-wide monthly totals
    - a detrended climatological total per calendar month (clim_det)
    - 12 unit-sum spatial templates, one per calendar month
For a new month t (calendar month m):
    total = max(0, intercept + slope * x(t) + clim_det[m])
    grid  = clip(round(template[m] * total), 0, 32767)  as int16
These ingredients never change, so appending a month here gives EXACTLY
what a full rerun with a later end date would give.

End month
---------
The cube is extended up to the LAST month of the burned-area cube
(MODIS_VNP64A1_BA_005_Aus.nc), so lightning never runs ahead of the
response variable.

What it does
------------
FIRST RUN ONLY (cube still in the old fixed-size, unmasked format):
  1. Rebuilds the infill ingredients from the observed bands of the
     CURRENT UNMASKED cube (they must come from unmasked data: lightning
     over the sea counts in the Australia-wide totals).
  2. Checks them: the trend must match the values stored in the cube's
     attributes, and an existing infilled month is regenerated and must
     match the stored band EXACTLY. Stops if either check fails.
  3. Saves the ingredients to  lightning_infill_ingredients.nc  (next to
     the cube), so later runs don't need to re-read the observed months.
  4. Converts the cube to an extendable, land-masked cube (non-land ->
     -1, the cube's fill value; read as NaN by xarray). Nothing is
     recomputed. The original file is kept as
     <name>_pre_update_backup.nc  (renamed, not copied).
EVERY RUN:
  5. Appends every month after the cube's last month up to the BA cube's
     last month, land-masked.

Run AFTER the burned-area update (run_new_pipeline.pbs).

Usage:
    python3 2_Lightning_monthly_update.py
================================================================
"""

import os
import sys
from datetime import datetime

import numpy as np
import netCDF4 as nc4
from scipy import stats

UTILS_DIR = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/utils"
sys.path.insert(0, UTILS_DIR)
from landmask_utils import get_land_mask

# ================================================================
# SETTINGS
# ================================================================
BASE      = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data"
OUT_DIR   = f"{BASE}/15.Lightning/3.Lightning_data_2000_2026_RFS"
CUBE      = f"{OUT_DIR}/Llightning_nc_005_Aus_RFS_pipeline.nc"
INGRED    = f"{OUT_DIR}/lightning_infill_ingredients.nc"
BA_CUBE   = f"{BASE}/11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc"
LOG_PATH  = f"{OUT_DIR}/2_Lightning_monthly_update.log"

OBS_START = (2004, 8)     # observed window -- must match the pipeline script
OBS_END   = (2023, 5)
FILL      = np.int16(-1)  # the cube's fill value (non-land after masking)


def log(msg):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def labels(var):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in var[:]]


def ym(label):
    """'2026_07_01' or '2026-07' -> (2026, 7)"""
    return int(label[:4]), int(label[5:7])


def next_ym(y, m):
    return (y + 1, 1) if m == 12 else (y, m + 1)


def month_x(y, m):
    """x-position relative to the first observed month (as in the pipeline)."""
    return (y - OBS_START[0]) * 12 + (m - OBS_START[1])


def infill_grid(y, m, ing):
    """Exactly the pipeline's infill for one month (unmasked)."""
    tot = max(0.0, ing["intercept"] + ing["slope"] * month_x(y, m) + ing["clim_det"][m - 1])
    if tot > 0.0:
        grid_f = ing["templates"][m - 1] * tot
    else:
        grid_f = np.zeros(ing["templates"][m - 1].shape, dtype=np.float64)
    return np.clip(np.round(grid_f), 0, 32767).astype(np.int16), tot


# ================================================================
# Ingredients: rebuild once from the UNMASKED cube, then save
# ================================================================
def rebuild_ingredients(src):
    v = src.variables["lightning"]
    v.set_auto_mask(False)
    blabs = labels(src.variables["band"])
    nlat, nlon = v.shape[1], v.shape[2]

    obs = []
    y, m = OBS_START
    while (y, m) <= OBS_END:
        obs.append((y, m))
        y, m = next_ym(y, m)
    pos = {ym(b): i for i, b in enumerate(blabs)}
    missing = [f"{y}-{m:02d}" for y, m in obs if (y, m) not in pos]
    if missing:
        raise SystemExit(f"STOP: observed months missing from the cube: {missing[:5]} ...")

    log(f"  Rebuilding infill ingredients from {len(obs)} observed months "
        f"({obs[0][0]}-{obs[0][1]:02d} .. {obs[-1][0]}-{obs[-1][1]:02d}) ...")
    totals    = np.zeros(len(obs), dtype=np.float64)
    pat_sum   = np.zeros((12, nlat, nlon), dtype=np.float64)
    pat_count = np.zeros(12, dtype=np.int64)
    for i, (y, m) in enumerate(obs):
        band = np.asarray(v[pos[(y, m)], :, :])
        if (band == FILL).any():
            raise SystemExit("STOP: the cube already contains fill values (it looks "
                             "masked). The ingredients must come from the UNMASKED cube "
                             "-- restore the _pre_update_backup.nc file and rerun.")
        grid = band.astype(np.float64)
        tot = float(band.sum(dtype=np.int64))
        totals[i] = tot
        if tot > 0:
            pat_sum[m - 1] += grid / tot
        pat_count[m - 1] += 1
        if (i + 1) % 40 == 0 or i == len(obs) - 1:
            log(f"    read {i + 1}/{len(obs)} observed months")

    x = np.arange(len(obs), dtype=np.float64)
    slope, intercept, *_ = stats.linregress(x, totals)
    det = totals - (intercept + slope * x)
    clim_det = np.zeros(12, dtype=np.float64)
    clim_n = np.zeros(12, dtype=np.int64)
    for i, (y, m) in enumerate(obs):
        clim_det[m - 1] += det[i]
        clim_n[m - 1] += 1
    clim_det = np.where(clim_n > 0, clim_det / np.maximum(clim_n, 1), 0.0)
    templates = np.zeros_like(pat_sum)
    for k in range(12):
        if pat_count[k] > 0:
            templates[k] = pat_sum[k] / pat_count[k]
    del pat_sum
    return {"slope": float(slope), "intercept": float(intercept),
            "clim_det": clim_det, "templates": templates}


def check_ingredients(src, ing):
    """Trend must match the cube's attributes; an infilled month must match exactly."""
    a_slope = float(src.getncattr("trend_slope_flashes_per_month"))
    a_icpt  = float(src.getncattr("trend_intercept_flashes"))
    if not (np.isclose(ing["slope"], a_slope, rtol=1e-9) and
            np.isclose(ing["intercept"], a_icpt, rtol=1e-9)):
        raise SystemExit(f"STOP: rebuilt trend (slope={ing['slope']}, intercept={ing['intercept']}) "
                         f"differs from the cube's (slope={a_slope}, intercept={a_icpt}).")
    log(f"  Trend matches the cube: slope={ing['slope']:.4f}, intercept={ing['intercept']:.4f}")

    v = src.variables["lightning"]
    v.set_auto_mask(False)
    blabs = labels(src.variables["band"])
    infilled = [i for i, b in enumerate(blabs) if ym(b) > OBS_END]
    if not infilled:
        raise SystemExit("STOP: no infilled month after the observed period to check against.")
    i = infilled[-1]
    y, m = ym(blabs[i])
    regen, _ = infill_grid(y, m, ing)
    if not np.array_equal(regen, np.asarray(v[i, :, :])):
        n = int((regen != np.asarray(v[i, :, :])).sum())
        raise SystemExit(f"STOP: regenerated {blabs[i]} differs from the stored band in {n} cells.")
    log(f"  Regenerated {blabs[i]} matches the stored band exactly.")


def save_ingredients(ing, lat, lon):
    tmp = INGRED + ".tmp"
    with nc4.Dataset(tmp, "w", format="NETCDF4") as d:
        d.createDimension("month", 12)
        d.createDimension("lat", len(lat))
        d.createDimension("lon", len(lon))
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        d.createVariable("clim_det", "f8", ("month",))[:] = ing["clim_det"]
        t = d.createVariable("templates", "f8", ("month", "lat", "lon"),
                             zlib=True, complevel=4, chunksizes=(1, len(lat), len(lon)))
        for k in range(12):
            t[k, :, :] = ing["templates"][k]
        d.slope = ing["slope"]
        d.intercept = ing["intercept"]
        d.obs_start = f"{OBS_START[0]}-{OBS_START[1]:02d}"
        d.obs_end = f"{OBS_END[0]}-{OBS_END[1]:02d}"
        d.description = ("Infill ingredients of the lightning pipeline, rebuilt from the "
                         "UNMASKED observed months. Used by 2_Lightning_monthly_update.py. "
                         "Do not delete.")
        d.created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.replace(tmp, INGRED)
    log(f"  Saved ingredients: {os.path.basename(INGRED)}")


def load_ingredients():
    with nc4.Dataset(INGRED) as d:
        return {"slope": float(d.slope), "intercept": float(d.intercept),
                "clim_det": np.asarray(d["clim_det"][:], dtype=np.float64),
                "templates": np.asarray(d["templates"][:], dtype=np.float64)}


# ================================================================
# One-time conversion to extendable, land-masked format
# ================================================================
def convert_cube(land_mask):
    tmp_path    = CUBE + ".tmp"
    backup_path = CUBE.replace(".nc", "_pre_update_backup.nc")
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    src = nc4.Dataset(CUBE, "r")
    vs = src.variables["lightning"]
    vs.set_auto_mask(False)
    blabs = labels(src.variables["band"])
    nlat, nlon = vs.shape[1], vs.shape[2]
    log(f"  Converting {len(blabs)} months ({blabs[0]} -> {blabs[-1]}) "
        f"to the extendable, land-masked format ...")

    dst = nc4.Dataset(tmp_path, "w", format="NETCDF4")
    dst.createDimension("band", None)
    dst.createDimension("lat", nlat)
    dst.createDimension("lon", nlon)
    vb = dst.createVariable("band", str, ("band",))
    for a in src.variables["band"].ncattrs():
        vb.setncattr(a, src.variables["band"].getncattr(a))
    for name in ("lat", "lon"):
        vv = dst.createVariable(name, src.variables[name].dtype, (name,))
        for a in src.variables[name].ncattrs():
            vv.setncattr(a, src.variables[name].getncattr(a))
        vv[:] = src.variables[name][:]
    vl = dst.createVariable("lightning", "i2", ("band", "lat", "lon"),
                            chunksizes=(1, min(256, nlat), min(256, nlon)),
                            zlib=True, complevel=4, fill_value=FILL)
    for a in vs.ncattrs():
        if a != "_FillValue":
            vl.setncattr(a, vs.getncattr(a))
    for a in src.ncattrs():
        dst.setncattr(a, src.getncattr(a))
    dst.land_mask = "Non-land cells set to the fill value -1 (landmask_utils)"

    for i, b in enumerate(blabs):
        band = np.asarray(vs[i, :, :]).copy()
        band[~land_mask] = FILL
        vl[i, :, :] = band
        vb[i] = b
        if (i + 1) % 25 == 0 or i == len(blabs) - 1:
            log(f"    copied {i + 1}/{len(blabs)} ({b})")
    dst.close()
    src.close()
    os.rename(CUBE, backup_path)
    os.replace(tmp_path, CUBE)
    log(f"  Conversion done. Original kept as: {os.path.basename(backup_path)}")


# ================================================================
# Append infilled months up to the BA cube's last month
# ================================================================
def append_months(land_mask, ing):
    with nc4.Dataset(BA_CUBE) as ba:
        ba_last = ym(labels(ba.variables["band"])[-1])
    ds = nc4.Dataset(CUBE, "a")
    vb, vl = ds.variables["band"], ds.variables["lightning"]
    blabs = labels(vb)
    n = len(blabs)
    last = ym(blabs[-1])
    log(f"  Lightning cube ends {last[0]}-{last[1]:02d}; "
        f"BA cube ends {ba_last[0]}-{ba_last[1]:02d}")

    new = []
    y, m = next_ym(*last)
    while (y, m) <= ba_last:
        new.append((y, m))
        y, m = next_ym(y, m)
    if not new:
        log("  Up to date -- nothing to add.")
        ds.close()
        return

    log(f"  Appending {len(new)} infilled month(s): {[f'{y}-{m:02d}' for y, m in new]}")
    for k, (y, m) in enumerate(new):
        grid, tot = infill_grid(y, m, ing)
        grid[~land_mask] = FILL
        vl[n + k, :, :] = grid
        vb[n + k] = f"{y}_{m:02d}_01"
        log(f"    {y}-{m:02d}: band {n + k}, Australia-wide infill total {tot:,.0f}")

    ds.extended_period = f"{blabs[0][:4]}-{blabs[0][5:7]}-01 to {new[-1][0]}-{new[-1][1]:02d}-01"
    ds.n_infilled_bands = int(ds.getncattr("n_infilled_bands")) + len(new)
    ds.last_updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ds.close()
    log(f"  Cube now has {n + len(new)} months, last {new[-1][0]}-{new[-1][1]:02d}.")


# ================================================================
# Main
# ================================================================
def main():
    log("=" * 70)
    log("2_Lightning_monthly_update: append infilled months (no full rerun)")
    log("=" * 70)
    with nc4.Dataset(CUBE) as d:
        lat = np.asarray(d.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(d.variables["lon"][:], dtype=np.float64)
        extendable = d.dimensions["band"].isunlimited()
    land_mask = get_land_mask(lat, lon)
    log(f"  Land mask: {int(land_mask.sum()):,} land cells ({land_mask.mean() * 100:.2f}%)")

    if not os.path.exists(INGRED):
        if extendable:
            raise SystemExit("STOP: the cube is already converted but the ingredients file "
                             "is missing. Restore the _pre_update_backup.nc file as the cube "
                             "and rerun.")
        with nc4.Dataset(CUBE) as src:
            ing = rebuild_ingredients(src)
            check_ingredients(src, ing)
        save_ingredients(ing, lat, lon)
    else:
        ing = load_ingredients()
        log(f"  Loaded ingredients: slope={ing['slope']:.4f}, intercept={ing['intercept']:.4f}")

    if not extendable:
        convert_cube(land_mask)

    append_months(land_mask, ing)
    log("Done.")


if __name__ == "__main__":
    main()
