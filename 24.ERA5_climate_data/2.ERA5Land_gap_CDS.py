"""
2_ERA5Land_gap_CDS_FIXED.py
================================================================
FIXED version of Script 2.

KEY FIX — Precipitation (tp):
  CDS hourly ERA5-Land tp is a forecast accumulation that resets
  at 00:00 UTC AND 12:00 UTC each day (two forecast cycles/day).

  Step 11:00 UTC = accumulation since 00Z (hours 1–12)
  Step 23:00 UTC = accumulation since 12Z (hours 13–24)

  CORRECT monthly total = sum(tp at 11 UTC) + sum(tp at 23 UTC)
  over all days in the month, then × 1000 m→mm.

  WRONG (old): tp.sum(axis=0) * 1000  — sums all 744 cumulative
               steps, overcounting by ~12×.

MONTHLY-UPDATE CHANGES (marked  # <- UPDATE):
  - GAP_MONTHS is no longer typed in. The script finds the latest month
    already in the interim files (zz93 year files + CDS month files) and
    fetches every month after it, up to LAST month.
  - A month is only processed if CDS delivers EVERY day and hour for all
    four downloads (2t, tp, u10/v10, 2d). CDS usually runs about a week
    behind, so last month is often not complete early in the month. An
    incomplete download is deleted (so it can't be reused by mistake) and
    the script stops; the month is picked up on the next run.
  - VARS reset to all 7 variables.
  Processing itself (precip method, regridding, vapour pressure) is unchanged.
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
from datetime import datetime
import calendar
import glob                                      # <- UPDATE
from datetime import date                        # <- UPDATE
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# USER SETTINGS  (unchanged from original)
# ================================================================
# <- UPDATE: GAP_MONTHS is worked out automatically (see months_to_fetch below)

REF_GRID_PATH = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer.nc'
INTERIM_DIR   = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/interim'
DOWNLOAD_DIR  = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/cds_downloads'
LOG_PATH      = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/2_gap_CDS_FIXED.log'

AUS_AREA = [-9.5, 109.5, -44.5, 155.5]

VARS = ['tmean', 'tmax', 'tmin', 'precip', 'wind', 'vp9am', 'vp3pm']   # <- UPDATE: all 7

# ================================================================
# SETUP
# ================================================================
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
for v in VARS:
    os.makedirs(os.path.join(INTERIM_DIR, v), exist_ok=True)

def log(msg):
    ts   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, 'a') as f:
        f.write(line + '\n')

# ================================================================
# <- UPDATE: which months to fetch
# ================================================================
def interim_last_month():
    """Latest (year, month) present in the tmean interim files."""
    months = []
    for f in glob.glob(os.path.join(INTERIM_DIR, 'tmean', 'tmean_[0-9][0-9][0-9][0-9].nc')):
        with xr.open_dataset(f) as ds:
            months += [tuple(map(int, str(b).split('_')[:2])) for b in ds['band'].values]
    for f in glob.glob(os.path.join(INTERIM_DIR, 'tmean', 'tmean_cds_*.nc')):
        y, m = os.path.basename(f).replace('tmean_cds_', '').split('_')[:2]
        months.append((int(y), int(m)))
    if not months:
        raise SystemExit("No interim files found -- run Script 1 (zz93 history) first.")
    return max(months)


def months_to_fetch(today=None):
    """Every month after the latest interim month, up to last month."""
    today = today or date.today()
    target = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
    y, m = interim_last_month()
    out = []
    while True:
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        if (y, m) > target:
            return out
        out.append((y, m))


def download_is_complete(path, n_expected):
    """True if the file has all expected time steps and the last one has data."""
    with xr.open_dataset(path, engine='netcdf4') as ds:
        t_name = get_coord(ds, ['time', 'valid_time'])
        n_have = ds[t_name].size
        if n_have < n_expected:
            log(f"    Only {n_have} of {n_expected} time steps available.")
            return False
        var = list(ds.data_vars)[0]
        last = ds[var].isel({t_name: -1}).values
        if not np.isfinite(last).any():
            log(f"    Last time step is empty (not yet published).")
            return False
    return True


GAP_MONTHS = months_to_fetch()

log("=" * 70)
log("Script 2 FIXED: CDS gap months processing")
log(f"Latest month in interim files: {interim_last_month()}")
log(f"Months to fetch (up to last month): {GAP_MONTHS or 'none -- up to date'}")
log("PRECIP FIX: sum of 11UTC + 23UTC steps (CDS dual-cycle)")
log("=" * 70)
if not GAP_MONTHS:
    log("Nothing to do.")
    sys.exit(0)

# ================================================================
# Load reference grid
# ================================================================
log("Loading reference grid ...")
ref_ds  = xr.open_dataset(REF_GRID_PATH)
ref_lat = ref_ds['lat'].values.astype(np.float64)
ref_lon = ref_ds['lon'].values.astype(np.float64)
ref_ds.close()
log(f"Ref grid: {len(ref_lat)} lat x {len(ref_lon)} lon")

# ================================================================
# HELPERS  (unchanged except precip_monthly_mm)
# ================================================================

def unzip_cds(filepath):
    if not zipfile.is_zipfile(filepath):
        return filepath
    log(f"    Detected ZIP archive - extracting ...")
    with zipfile.ZipFile(filepath, 'r') as z:
        names    = z.namelist()
        nc_names = [n for n in names if n.endswith('.nc')]
        if not nc_names:
            raise RuntimeError(f"No .nc file inside ZIP: {filepath}")
        tmp_path = filepath + '.tmp.nc'
        with z.open(nc_names[0]) as src, open(tmp_path, 'wb') as dst:
            shutil.copyfileobj(src, dst)
    os.remove(filepath)
    os.rename(tmp_path, filepath)
    log(f"    Extracted successfully.")
    return filepath


def download_var(c, variable_list, year, month, days_list,
                 hours_list, out_path, label):
    if os.path.exists(out_path):
        log(f"  {label} already downloaded.")
        return
    log(f"  Downloading {label} ...")
    c.retrieve('reanalysis-era5-land', {
        'variable'   : variable_list,
        'year'       : [str(year)],
        'month'      : [f'{month:02d}'],
        'day'        : days_list,
        'time'       : hours_list,
        'data_format': 'netcdf',
        'area'       : AUS_AREA,
    }, out_path)
    unzip_cds(out_path)
    log(f"  {label} ready.")


def regrid(data2d, src_lat, src_lon):
    if src_lat[0] > src_lat[-1]:
        src_lat = src_lat[::-1]
        data2d  = data2d[::-1, :]
    interp = RegularGridInterpolator(
        (src_lat, src_lon), data2d,
        method='linear', bounds_error=False, fill_value=np.nan
    )
    lon_grid, lat_grid = np.meshgrid(ref_lon, ref_lat)
    pts = np.column_stack([lat_grid.ravel(), lon_grid.ravel()])
    return interp(pts).reshape(len(ref_lat), len(ref_lon)).astype(np.float32)


def dewpoint_to_vp(td_kelvin):
    td_c = td_kelvin - 273.15
    return 6.1078 * np.exp(17.27 * td_c / (td_c + 237.3))


def get_coord(ds, candidates):
    for name in candidates:
        if name in ds.coords:
            return name
    raise KeyError(f"None of {candidates} in {list(ds.coords)}")


def precip_monthly_mm_cds(tp_all, time_coord):
    """
    Correct monthly precip from CDS ERA5-Land hourly tp.

    CDS ERA5-Land tp resets at 00:00 UTC and 12:00 UTC each day.
      - Step at 11:00 UTC = total accumulation from 00Z cycle (12 hrs)
      - Step at 23:00 UTC = total accumulation from 12Z cycle (12 hrs)
    Monthly total = sum(11UTC values) + sum(23UTC values) over all days.

    Parameters
    ----------
    tp_all     : np.ndarray (n_hours, nlat, nlon) in METRES
    time_coord : xarray time coordinate

    Returns
    -------
    monthly_mm : np.ndarray (nlat, nlon) in MM
    """
    hours = time_coord.dt.hour.values

    mask_11 = (hours == 11)   # end of 00Z forecast cycle
    mask_23 = (hours == 23)   # end of 12Z forecast cycle

    if mask_11.sum() == 0 or mask_23.sum() == 0:
        # Fallback to diff method if expected steps are absent
        log("    WARNING: Expected 11/23 UTC steps not found — using diff method")
        tp_diff   = np.diff(tp_all, axis=0)
        tp_diff   = np.where(tp_diff < 0, tp_all[1:], tp_diff)
        monthly_m = np.clip(tp_diff.sum(axis=0), 0, None)
    else:
        cycle1    = tp_all[mask_11]   # (n_days, lat, lon) — 00Z cycle daily totals
        cycle2    = tp_all[mask_23]   # (n_days, lat, lon) — 12Z cycle daily totals
        monthly_m = np.clip(cycle1.sum(axis=0) + cycle2.sum(axis=0), 0, None)

    return monthly_m * 1000.0   # metres → mm


def save_interim(data2d, band_name, var_name, long_name, units):
    out_path = os.path.join(INTERIM_DIR, var_name,
                            f'{var_name}_cds_{band_name}.nc')
    ds_out = xr.Dataset(
        {var_name: xr.DataArray(
            data2d[np.newaxis, :, :],
            dims=['band', 'lat', 'lon'],
            attrs={'long_name': long_name, 'units': units}
        )},
        coords={'band': [band_name], 'lat': ref_lat, 'lon': ref_lon}
    )
    ds_out.attrs = {
        'source'    : 'ERA5-Land, ECMWF/Copernicus CDS API',
        'precip_fix': 'Monthly total from 11UTC+23UTC accumulation steps',
        'created'   : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    enc = {var_name: {
        'zlib': True, 'complevel': 5,
        'chunksizes': (1, len(ref_lat), len(ref_lon)),
        'dtype': 'float32'
    }}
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
    log(f"ERROR: {e}")
    sys.exit(1)

# ================================================================
# Main gap loop
# ================================================================
for (year, month) in GAP_MONTHS:

    band_name = f"{year}_{month:02d}_01"
    log(f"\n{'─'*60}")
    log(f"Processing gap month: {band_name}")
    log(f"{'─'*60}")

    already_done = all(
        os.path.exists(os.path.join(INTERIM_DIR, v, f'{v}_cds_{band_name}.nc'))
        for v in VARS
    )
    if already_done:
        log(f"  Already complete - skipping.")
        continue

    n_days    = calendar.monthrange(year, month)[1]
    days_list = [f"{d:02d}" for d in range(1, n_days + 1)]
    all_hours = [f"{h:02d}:00" for h in range(24)]

    f_2t   = os.path.join(DOWNLOAD_DIR, f'2t_{year}{month:02d}.nc')
    f_tp   = os.path.join(DOWNLOAD_DIR, f'tp_{year}{month:02d}.nc')
    f_wind = os.path.join(DOWNLOAD_DIR, f'wind_{year}{month:02d}.nc')
    f_2d   = os.path.join(DOWNLOAD_DIR, f'2d_{year}{month:02d}.nc')

    # <- UPDATE: download each file, then confirm it covers the whole month.
    # If CDS hasn't published the whole month yet, delete the partial file
    # and stop -- this month (and any later ones) will be done next run.
    requests = [
        (['2m_temperature'],                                       all_hours,          f_2t,   '2t'),
        (['total_precipitation'],                                  all_hours,          f_tp,   'tp'),
        (['10m_u_component_of_wind', '10m_v_component_of_wind'],   all_hours,          f_wind, 'u10/v10'),
        (['2m_dewpoint_temperature'],                              ['23:00', '05:00'], f_2d,   '2d'),
    ]
    month_complete = True
    for var_list, hours, fpath, label in requests:
        try:
            download_var(c, var_list, year, month, days_list, hours, fpath, label)
        except Exception as e:
            log(f"  {label}: CDS could not supply {band_name} yet ({e}).")
            month_complete = False
        if month_complete and not download_is_complete(fpath, n_days * len(hours)):
            log(f"  {label}: {band_name} is not complete on CDS yet.")
            month_complete = False
        if not month_complete:
            if os.path.exists(fpath):
                os.remove(fpath)
                log(f"  Removed partial download: {os.path.basename(fpath)}")
            break
    if not month_complete:
        log(f"  Stopping at {band_name}: will be processed on a later run.")
        break

    # ── 2m temperature ────────────────────────────────────────────
    log(f"  Processing 2t ...")
    ds2t    = xr.open_dataset(f_2t, engine='netcdf4')
    t_var   = 't2m' if 't2m' in ds2t.data_vars else list(ds2t.data_vars)[0]
    lat_nm  = get_coord(ds2t, ['latitude', 'lat'])
    lon_nm  = get_coord(ds2t, ['longitude', 'lon'])
    t2m     = ds2t[t_var].values
    src_lat = ds2t[lat_nm].values.astype(np.float64)
    src_lon = ds2t[lon_nm].values.astype(np.float64)
    ds2t.close()

    save_interim(regrid(t2m.mean(axis=0) - 273.15, src_lat.copy(), src_lon),
                 band_name, 'tmean', 'Monthly mean 2m temperature', 'degC')
    save_interim(regrid(t2m.max(axis=0)  - 273.15, src_lat.copy(), src_lon),
                 band_name, 'tmax',  'Monthly maximum 2m temperature', 'degC')
    save_interim(regrid(t2m.min(axis=0)  - 273.15, src_lat.copy(), src_lon),
                 band_name, 'tmin',  'Monthly minimum 2m temperature', 'degC')
    del t2m; gc.collect()

    # ── Precipitation (FIXED) ─────────────────────────────────────
    log(f"  Processing tp (FIXED) ...")
    ds_tp   = xr.open_dataset(f_tp, engine='netcdf4')
    tp_var  = 'tp' if 'tp' in ds_tp.data_vars else list(ds_tp.data_vars)[0]
    t_coord = get_coord(ds_tp, ['time', 'valid_time'])
    tp      = ds_tp[tp_var].values
    tc      = ds_tp[t_coord]

    precip_2d = precip_monthly_mm_cds(tp, tc)
    valid     = precip_2d[~np.isnan(precip_2d)]
    log(f"    Precip domain mean: {valid.mean():.1f} mm (expect 20–300 mm)")

    save_interim(regrid(precip_2d, src_lat.copy(), src_lon),
                 band_name, 'precip', 'Monthly total precipitation', 'mm')
    ds_tp.close()
    del tp, precip_2d; gc.collect()

    # ── Wind (unchanged) ──────────────────────────────────────────
    log(f"  Processing wind ...")
    ds_w  = xr.open_dataset(f_wind, engine='netcdf4')
    u_var = 'u10' if 'u10' in ds_w.data_vars else [v for v in ds_w.data_vars if 'u' in v.lower()][0]
    v_var = 'v10' if 'v10' in ds_w.data_vars else [v for v in ds_w.data_vars if 'v' in v.lower()][0]
    u     = ds_w[u_var].values
    v     = ds_w[v_var].values
    ds_w.close()
    save_interim(regrid(np.sqrt(u**2 + v**2).mean(axis=0), src_lat.copy(), src_lon),
                 band_name, 'wind', 'Monthly mean 10m wind speed', 'm/s')
    del u, v; gc.collect()

    # ── Vapour pressure (unchanged) ───────────────────────────────
    log(f"  Processing dewpoint -> vapour pressure ...")
    ds_2d   = xr.open_dataset(f_2d, engine='netcdf4')
    d_var   = 'd2m' if 'd2m' in ds_2d.data_vars else list(ds_2d.data_vars)[0]
    t_coord = get_coord(ds_2d, ['time', 'valid_time'])
    hours   = ds_2d[t_coord].dt.hour.values
    d2m     = ds_2d[d_var].values
    ds_2d.close()

    save_interim(regrid(dewpoint_to_vp(d2m[hours == 23].mean(axis=0)),
                        src_lat.copy(), src_lon),
                 band_name, 'vp9am', 'Monthly mean vapour pressure 9am AEST', 'hPa')
    save_interim(regrid(dewpoint_to_vp(d2m[hours == 5].mean(axis=0)),
                        src_lat.copy(), src_lon),
                 band_name, 'vp3pm', 'Monthly mean vapour pressure 3pm AEST', 'hPa')
    del d2m; gc.collect()

    for fpath in [f_2t, f_tp, f_wind, f_2d]:
        if os.path.exists(fpath):
            os.remove(fpath)
            log(f"  Removed: {os.path.basename(fpath)}")

    log(f"  Gap month {band_name} complete.")

log("\n" + "=" * 70)
log("Script 2 complete. Run Script 3 to add the new month(s) to the cubes.")
log("=" * 70)
