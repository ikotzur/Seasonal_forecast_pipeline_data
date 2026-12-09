"""
2_ERA5_Wind_MSLP_CAPE_gap_CDS.py
================================================================
STAGE 2 of 3 — Download gap months from Copernicus CDS API

Downloads months NOT yet on the NCI rt52 replica and processes
them identically to Script 1, saving matching interim files.

rt52 availability (as of September 2026):
  u10, v10, msl : up to March 2026  → gap: April–June 2026
  cape          : up to May   2026  → gap: June 2026 only

Each variable's gap is handled independently — variables that
already have an interim file for a given month are skipped
automatically (resume-capable).

UPDATE GAP_MONTHS whenever you extend the cubes in the future.
Check rt52 first:
  ls /g/data/rt52/era5/single-levels/reanalysis/cape/2026/
  ls /g/data/rt52/era5/single-levels/reanalysis/10u/2026/

IMPORTANT: Run via copyq PBS (2_PBS_ERA5_CAPE_gap_CDS.sh).
  copyq nodes have internet access AND sufficient RAM for the
  regrid step. Do NOT run on the login node (OOM risk) or
  on normal compute nodes (no internet).

New CDS API delivers files as ZIP archives containing data_0.nc.
This script handles that automatically.

MONTHLY-UPDATE CHANGES (marked  # <- UPDATE):
  - GAP_MONTHS is no longer typed in. For EACH variable, the script finds
    the latest month in that variable's interim files (rt52 year files +
    CDS month files) and fetches every month after it, up to LAST month.
    (Variables can differ, e.g. rt52 had CAPE to May 2026 but the winds
    only to March 2026.)
  - A month is only processed if CDS delivers EVERY hour of it and the
    last hour holds data. CDS usually runs about a week behind, so last
    month is often not complete early in the month. An incomplete download
    is deleted (so it can't be reused by mistake) and that variable stops;
    the month is picked up on the next run.
  Processing itself (means, CAPE daily-max, regridding) is unchanged.
================================================================
"""

import os
import sys
import gc
import zipfile
import shutil
import numpy as np
import xarray as xr
import cdsapi
from scipy.interpolate import RegularGridInterpolator
from datetime import datetime, date              # <- UPDATE
import calendar
import glob                                      # <- UPDATE
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# USER SETTINGS
# ================================================================
# <- UPDATE: no GAP_MONTHS to edit -- worked out per variable (see below).

REF_GRID_PATH = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer.nc'
INTERIM_DIR   = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/interim'
DOWNLOAD_DIR  = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/cds_downloads'
LOG_PATH      = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/2_gap_CDS.log'

# Australia bounding box [N, W, S, E] for CDS area parameter
AUS_AREA = [-9.5, 109.5, -44.5, 155.5]

CAPE_CLIP_MAX = 6000.0   # J/kg — physical upper bound; guards ERA5 outliers

# Variable definitions:
# (cds_variable_name, nc_varname_in_download, out_varname, long_name, units, aggregation)
#   aggregation = 'mean' → monthly mean of all hourly values
#   aggregation = 'dmax' → monthly mean of daily maxima
VARS = [
    ('10m_u_component_of_wind',          'u10',  'u10',       'Monthly mean 10m zonal wind component',      'm/s',  'mean'),
    ('10m_v_component_of_wind',          'v10',  'v10',       'Monthly mean 10m meridional wind component', 'm/s',  'mean'),
    ('mean_sea_level_pressure',          'msl',  'msl',       'Monthly mean mean sea level pressure',       'Pa',   'mean'),
    ('convective_available_potential_energy', 'cape', 'cape_dmax', 'Monthly mean of daily maximum CAPE',    'J/kg', 'dmax'),
]
VAR_NAMES = [v[2] for v in VARS]

# ================================================================
# SETUP
# ================================================================
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
for v in VAR_NAMES:
    os.makedirs(os.path.join(INTERIM_DIR, v), exist_ok=True)

def log(msg):
    ts   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, 'a') as f:
        f.write(line + '\n')

# ================================================================
# <- UPDATE: which months each variable needs
# ================================================================
def interim_last_month(out_varname):
    """Latest (year, month) in one variable's interim files."""
    months = []
    vdir = os.path.join(INTERIM_DIR, out_varname)
    for f in glob.glob(os.path.join(vdir, f'{out_varname}_[0-9][0-9][0-9][0-9].nc')):
        with xr.open_dataset(f) as ds:
            months += [tuple(map(int, str(b).split('_')[:2])) for b in ds['band'].values]
    for f in glob.glob(os.path.join(vdir, f'{out_varname}_cds_*.nc')):
        y, m = os.path.basename(f).replace(f'{out_varname}_cds_', '').split('_')[:2]
        months.append((int(y), int(m)))
    if not months:
        raise SystemExit(f"No interim files for {out_varname} -- run Script 1 (rt52) first.")
    return max(months)


def months_after(last, target):
    out, (y, m) = [], last
    while True:
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        if (y, m) > target:
            return out
        out.append((y, m))


def download_is_complete(path, n_expected):
    """True if the file has all expected hours and the last one has data."""
    with xr.open_dataset(path, engine='netcdf4') as ds:
        t_name = 'valid_time' if 'valid_time' in ds.dims else 'time'
        n_have = ds.sizes[t_name]
        if n_have < n_expected:
            log(f"    Only {n_have} of {n_expected} hours available.")
            return False
        last = ds[list(ds.data_vars)[0]].isel({t_name: -1}).values
        if not np.isfinite(last).any():
            log(f"    Last hour is empty (not yet published).")
            return False
    return True


_today  = date.today()
TARGET  = (_today.year - 1, 12) if _today.month == 1 else (_today.year, _today.month - 1)
NEEDED  = {v: months_after(interim_last_month(v), TARGET) for v in VAR_NAMES}   # var -> [(y, m)]
GAP_MONTHS = sorted(set(ym for ms in NEEDED.values() for ym in ms))

log("=" * 70)
log("Script 2: ERA5 Wind, MSLP & CAPE — CDS gap month processing")
log(f"Up to last month: {TARGET[0]}-{TARGET[1]:02d}")
for v in VAR_NAMES:
    lm = interim_last_month(v)
    log(f"  {v:<10} interim ends {lm[0]}-{lm[1]:02d} -> months to fetch: "
        f"{[f'{y}-{m:02d}' for y, m in NEEDED[v]] or 'none'}")
log("Variables: u10/v10/msl (mean), cape_dmax (daily-max mean)")
log("=" * 70)
if not GAP_MONTHS:
    log("All variables up to date. Nothing to do.")
    sys.exit(0)

# ================================================================
# Load reference grid
# ================================================================
log("Loading reference grid ...")
ref_ds  = xr.open_dataset(REF_GRID_PATH)
ref_lat = ref_ds['lat'].values.astype(np.float64)
ref_lon = ref_ds['lon'].values.astype(np.float64)
ref_ds.close()
n_lat = len(ref_lat)
n_lon = len(ref_lon)
log(f"Ref grid: {n_lat} lat x {n_lon} lon")

# ================================================================
# HELPERS
# ================================================================
def regrid(data2d, src_lat, src_lon):
    if src_lat[0] > src_lat[-1]:
        src_lat = src_lat[::-1]
        data2d  = data2d[::-1, :]
    interp = RegularGridInterpolator(
        (src_lat, src_lon), data2d,
        method='linear', bounds_error=False, fill_value=np.nan)
    lon_g, lat_g = np.meshgrid(ref_lon, ref_lat)
    pts = np.column_stack([lat_g.ravel(), lon_g.ravel()])
    return interp(pts).reshape(n_lat, n_lon).astype(np.float32)


def unzip_cds(filepath):
    """New CDS API wraps netCDF inside a ZIP. Detect and extract."""
    if not zipfile.is_zipfile(filepath):
        return filepath
    log(f"    Detected ZIP — extracting ...")
    with zipfile.ZipFile(filepath, 'r') as z:
        nc_names = [n for n in z.namelist() if n.endswith('.nc')]
        if not nc_names:
            raise RuntimeError(f"No .nc file inside ZIP: {filepath}")
        tmp_path = filepath + '.tmp.nc'
        with z.open(nc_names[0]) as src, open(tmp_path, 'wb') as dst:
            shutil.copyfileobj(src, dst)
    os.remove(filepath)
    os.rename(tmp_path, filepath)
    log(f"    Extracted OK.")
    return filepath


def download_var(c, cds_varname, year, month, days_list, hours_list,
                 out_path, label):
    """Download single variable from CDS if not already present."""
    if os.path.exists(out_path):
        log(f"  {label}: already downloaded.")
        return
    log(f"  Downloading {label} ...")
    c.retrieve('reanalysis-era5-single-levels', {
        'product_type': 'reanalysis',
        'variable'    : [cds_varname],
        'year'        : [str(year)],
        'month'       : [f'{month:02d}'],
        'day'         : days_list,
        'time'        : hours_list,
        'data_format' : 'netcdf',
        'area'        : AUS_AREA,
    }, out_path)
    unzip_cds(out_path)
    log(f"  {label}: download complete.")


def resolve_varname(ds, preferred):
    if preferred in ds.data_vars:
        return preferred
    dvars = list(ds.data_vars)
    if dvars:
        log(f"    INFO: '{preferred}' not found — using '{dvars[0]}'")
        return dvars[0]
    raise KeyError("No data variables found")


def aggregate_mean(da_values):
    """Monthly mean of all hourly values. Input: numpy array (n_hours, lat, lon)."""
    return da_values.mean(axis=0).astype(np.float32)


def aggregate_dmax(ds, vname):
    """
    Monthly mean of daily maximum CAPE values.

    Steps:
      1. Load as DataArray to keep time coordinate for resample.
      2. Detect the time coordinate name — CDS sometimes delivers
         'valid_time' instead of 'time'. Rename to 'time' if needed
         so resample works correctly.
      3. Resample to daily max (1D) — correct for any month length.
      4. Clip at CAPE_CLIP_MAX to guard against ERA5 outliers.
      5. Average daily maxima across the month.

    Returns numpy array (n_lat, n_lon).
    """
    da = ds[vname].astype(np.float64)

    # Detect time coordinate — CDS API may use 'valid_time' instead of 'time'
    if 'time' not in da.dims and 'valid_time' in da.dims:
        log(f"    INFO: time dim is 'valid_time' — renaming to 'time' for resample")
        da = da.rename({'valid_time': 'time'})
    elif 'time' not in da.dims:
        # Last resort: rename whatever the first dimension is
        first_dim = da.dims[0]
        log(f"    INFO: time dim is '{first_dim}' — renaming to 'time' for resample")
        da = da.rename({first_dim: 'time'})

    daily_max = da.resample(time='1D').max(skipna=True)
    daily_max = daily_max.clip(min=0.0, max=CAPE_CLIP_MAX)
    return daily_max.mean(dim='time').values.astype(np.float32)


def save_interim(data2d, band_name, out_varname, long_name, units):
    out_path = os.path.join(INTERIM_DIR, out_varname,
                            f'{out_varname}_cds_{band_name}.nc')
    ds_out = xr.Dataset(
        {out_varname: xr.DataArray(
            data2d[np.newaxis, :, :],
            dims=['band', 'lat', 'lon'],
            attrs={'long_name': long_name, 'units': units})},
        coords={'band': [band_name], 'lat': ref_lat, 'lon': ref_lon}
    )
    ds_out.attrs = {
        'source' : 'ERA5 single-levels, ECMWF/Copernicus CDS API',
        'created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    enc = {out_varname: {
        'zlib': True, 'complevel': 5,
        'chunksizes': (1, n_lat, n_lon), 'dtype': 'float32'}}
    ds_out.to_netcdf(out_path, encoding=enc)
    log(f"    Saved: {os.path.basename(out_path)}")

# ================================================================
# Connect to CDS
# ================================================================
log("Connecting to CDS API ...")
try:
    c = cdsapi.Client()
    log("CDS connected.")
except Exception as e:
    log(f"ERROR connecting to CDS: {e}")
    sys.exit(1)

# ================================================================
# Main gap loop — one month at a time, one variable at a time
# ================================================================
stopped = set()   # <- UPDATE: variables waiting for CDS to publish a month

for (year, month) in GAP_MONTHS:

    band_name = f"{year}_{month:02d}_01"
    log(f"\n{'─'*60}")
    log(f"Gap month: {band_name}")
    log(f"{'─'*60}")

    n_days    = calendar.monthrange(year, month)[1]
    days_list = [f"{d:02d}" for d in range(1, n_days + 1)]
    all_hours = [f"{h:02d}:00" for h in range(24)]

    for (cds_varname, nc_varname, out_varname, long_name, units, agg) in VARS:

        # <- UPDATE: only months this variable needs, in order
        if (year, month) not in NEEDED[out_varname] or out_varname in stopped:
            continue

        out_interim = os.path.join(INTERIM_DIR, out_varname,
                                   f'{out_varname}_cds_{band_name}.nc')
        if os.path.exists(out_interim):
            log(f"  {out_varname}: interim already exists — skipping.")
            continue

        dl_path = os.path.join(DOWNLOAD_DIR,
                               f'{out_varname}_{year}{month:02d}.nc')

        # <- UPDATE: download, then confirm the whole month is there
        complete = True
        try:
            download_var(c, cds_varname, year, month, days_list,
                         all_hours, dl_path, out_varname)
        except Exception as e:
            log(f"  {out_varname}: CDS could not supply {band_name} yet ({e}).")
            complete = False
        if complete and not download_is_complete(dl_path, n_days * 24):
            complete = False
        if not complete:
            if os.path.exists(dl_path):
                os.remove(dl_path)
                log(f"    Removed partial download: {os.path.basename(dl_path)}")
            log(f"  {out_varname}: {band_name} not complete on CDS yet -- "
                f"will be processed on a later run.")
            stopped.add(out_varname)
            continue

        log(f"  Processing {out_varname} ({agg}) ...")
        ds    = xr.open_dataset(dl_path, engine='netcdf4')
        vname = resolve_varname(ds, nc_varname)

        if agg == 'mean':
            data_raw = ds[vname].values
            data_2d  = aggregate_mean(data_raw)
            src_lat  = ds['latitude'].values.astype(np.float64)
            src_lon  = ds['longitude'].values.astype(np.float64)
            ds.close()
            del data_raw

        elif agg == 'dmax':
            # Keep dataset open for resample (needs time coordinate)
            src_lat = ds['latitude'].values.astype(np.float64)
            src_lon = ds['longitude'].values.astype(np.float64)
            data_2d = aggregate_dmax(ds, vname)
            ds.close()

        else:
            ds.close()
            raise ValueError(f"Unknown aggregation '{agg}'")

        gc.collect()

        save_interim(regrid(data_2d, src_lat.copy(), src_lon),
                     band_name, out_varname, long_name, units)
        del data_2d; gc.collect()

        # Remove raw download to save space
        if os.path.exists(dl_path):
            os.remove(dl_path)
            log(f"    Removed raw download: {os.path.basename(dl_path)}")

    log(f"  Gap month {band_name} complete.")

log("\n" + "=" * 70)
log("Script 2 complete. Run Script 3 to add the new month(s) to the cubes.")
log("=" * 70)
