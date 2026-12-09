"""
3.ERA5Land_merge_all.py  — memory-efficient merge, land-masked, monthly append
================================================================
Merges the interim files (Script 1 zz93 year files + Script 2 CDS month
files) into 7 final netCDFs using netCDF4 direct write, one month at a
time. Never loads more than one month into RAM.

Output format (unchanged):
  dims       : (band, lat, lon)
  band       : ['2000_01_01', ..., last complete month]
  dtype      : float32,  NaN = missing / masked
  compression: zlib level 5
  chunks     : (1, 6800, 9000)

CHANGES (marked  # <- UPDATE / # <- MASK):
  - LAND MASK: every band is land-masked before it is written (non-land
    cells -> NaN), using the shared landmask_utils.get_land_mask(). The
    interim files stay unmasked.
  - MONTHLY APPEND: the 'band' dimension is now extendable. If a cube
    exists, only the months it doesn't have yet are appended. Previously
    an existing cube was skipped ("Delete to rerun"), so nothing could be
    added.
  - ONE-TIME REBUILD: a cube in the old fixed-size format is rebuilt once
    (masked, extendable) from the interim files, written to a .tmp file
    and renamed at the end, so a crash never leaves you without a cube.
  - ALL 7 VARIABLES IN STEP: a month is only written once ALL 7 variables
    have it, and months must be consecutive. If a month is missing, the
    cubes stop at the month before it (with a warning) instead of writing
    a band of NaN, so band position always equals calendar month.
  - Source precedence unchanged: a CDS month file overrides a zz93 year
    file for the same month.
================================================================
"""

import os
import sys
import glob
import gc
import numpy as np
import xarray as xr
import netCDF4 as nc4
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# <- MASK: shared land-mask helper (same one used by all other predictors)
UTILS_DIR = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/utils'
sys.path.insert(0, UTILS_DIR)
from landmask_utils import get_land_mask                              # <- MASK

# ================================================================
# USER SETTINGS
# ================================================================
INTERIM_DIR = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/interim'
OUT_DIR     = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data'
LOG_PATH    = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/3_merge.log'
REF_GRID_PATH = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer.nc'

VARS = {
    'tmean' : ('Monthly mean 2m temperature',            'degC'),
    'tmax'  : ('Monthly maximum 2m temperature',         'degC'),
    'tmin'  : ('Monthly minimum 2m temperature',         'degC'),
    'precip': ('Monthly total precipitation',            'mm'),
    'wind'  : ('Monthly mean 10m wind speed',            'm/s'),
    'vp9am' : ('Monthly mean vapour pressure 9am AEST',  'hPa'),
    'vp3pm' : ('Monthly mean vapour pressure 3pm AEST',  'hPa'),
}

os.makedirs(OUT_DIR, exist_ok=True)

def log(msg):
    ts   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, 'a') as f:
        f.write(line + '\n')


def out_path_for(var_name):
    return os.path.join(OUT_DIR, f'era5land_{var_name}_monthly_005_Aus.nc')


# ================================================================
# Interim file discovery
# ================================================================
def band_sources(var_name):
    """band -> (file, index) for one variable; CDS month files override
    zz93 year files for the same month (same precedence as before)."""
    mapping = {}
    year_files = sorted(glob.glob(
        os.path.join(INTERIM_DIR, var_name, f'{var_name}_[0-9][0-9][0-9][0-9].nc')))
    cds_files  = sorted(glob.glob(
        os.path.join(INTERIM_DIR, var_name, f'{var_name}_cds_*.nc')))
    for f in year_files + cds_files:
        with xr.open_dataset(f, engine='netcdf4') as ds:
            for bi, band in enumerate(ds['band'].values.tolist()):
                mapping[str(band)] = (f, bi)
    return mapping


def next_band(band):
    y, m = int(band[:4]), int(band[5:7])
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{y}_{m:02d}_01"


def ready_bands(sources):
    """<- UPDATE: consecutive months (from the first) that ALL variables have."""
    common = set.intersection(*(set(s) for s in sources.values()))
    if not common:
        return []
    ordered = sorted(common)
    bands = [ordered[0]]
    while next_band(bands[-1]) in common:
        bands.append(next_band(bands[-1]))
    if len(bands) < len(ordered):
        gap = next_band(bands[-1])
        missing_in = [v for v, s in sources.items() if gap not in s]
        log(f"WARNING: {gap} is missing for {missing_in or 'some variables'} -- "
            f"cubes stop at {bands[-1]}. Later months will be added once "
            f"{gap} exists for all variables.")
    return bands


# ================================================================
# Writing
# ================================================================
def write_band(v_data, i, src_file, src_idx, var_name, land_mask, cache):
    """Read one month from the interim file, mask it, write it."""
    if cache.get('file') != src_file:
        if cache.get('ds') is not None:
            cache['ds'].close()
        cache['ds']   = xr.open_dataset(src_file, engine='netcdf4')
        cache['file'] = src_file
    data = cache['ds'][var_name].isel(band=src_idx).values.astype(np.float32)
    data[~land_mask] = np.nan                                         # <- MASK
    v_data[i, :, :] = data
    del data


def full_build(var_name, long_name, units, bands, sources, land_mask, ref_lat, ref_lon):
    out_path = out_path_for(var_name)
    tmp_path = out_path + '.tmp'
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    n_lat, n_lon = len(ref_lat), len(ref_lon)

    root = nc4.Dataset(tmp_path, 'w', format='NETCDF4')
    root.createDimension('band', None)                                # <- UPDATE: extendable
    root.createDimension('lat',  n_lat)
    root.createDimension('lon',  n_lon)

    v_band = root.createVariable('band', str,  ('band',))
    v_lat  = root.createVariable('lat',  'f8', ('lat',))
    v_lon  = root.createVariable('lon',  'f8', ('lon',))
    v_lat.units, v_lat.long_name = 'degrees_north', 'latitude'
    v_lon.units, v_lon.long_name = 'degrees_east',  'longitude'
    v_lat[:] = ref_lat
    v_lon[:] = ref_lon

    v_data = root.createVariable(
        var_name, 'f4', ('band', 'lat', 'lon'),
        zlib=True, complevel=5,
        chunksizes=(1, n_lat, n_lon),
        fill_value=np.float32(np.nan)
    )
    v_data.long_name = long_name
    v_data.units     = units

    root.description = f'ERA5-Land {long_name}, resampled to 0.005deg reference grid'
    root.source      = 'ERA5-Land ECMWF/Copernicus. NCI zz93 + CDS API gap fill.'
    root.CRS         = 'EPSG:4326 - WGS84'
    root.resolution  = '0.005 degrees (~500m)'
    root.created     = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    root.institution = 'WSU'

    log(f"  Writing {len(bands)} months (one at a time, land-masked) ...")
    cache = {}
    for i, band in enumerate(bands):
        src_file, src_idx = sources[band]
        write_band(v_data, i, src_file, src_idx, var_name, land_mask, cache)
        v_band[i] = band
        if (i + 1) % 12 == 0 or i == len(bands) - 1:
            log(f"  Written {i+1}/{len(bands)} months ({band})")
        gc.collect()
    if cache.get('ds') is not None:
        cache['ds'].close()
    root.close()

    os.replace(tmp_path, out_path)
    log(f"  Done: {os.path.getsize(out_path)/1e9:.2f} GB — {out_path}")


def append_months(var_name, bands, sources, land_mask):
    out_path = out_path_for(var_name)
    root = nc4.Dataset(out_path, 'a')
    v_band = root.variables['band']
    v_data = root.variables[var_name]
    n_have = len(root.dimensions['band'])
    have = [str(v_band[i]) for i in range(n_have)]

    if have != bands[:n_have]:
        root.close()
        raise RuntimeError(
            f"{os.path.basename(out_path)}: existing bands don't match the interim "
            f"files (cube ends {have[-1] if have else 'empty'}). Rename the cube to "
            f"force a rebuild.")

    new = bands[n_have:]
    if not new:
        log(f"  Up to date ({n_have} months, last {have[-1]}). Nothing to add.")
        root.close()
        return

    log(f"  Appending {len(new)} month(s): {new}")
    cache = {}
    for k, band in enumerate(new):
        i = n_have + k
        src_file, src_idx = sources[band]
        write_band(v_data, i, src_file, src_idx, var_name, land_mask, cache)
        v_band[i] = band
        log(f"    {band} appended as band {i}")
    if cache.get('ds') is not None:
        cache['ds'].close()
    root.last_updated = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    root.close()
    log(f"  Cube now has {n_have + len(new)} months ({new[-1]}).")


def is_extendable(path):
    with nc4.Dataset(path) as ds:
        return ds.dimensions['band'].isunlimited()


# ================================================================
# Main
# ================================================================
def main():
    log("=" * 70)
    log("Script 3: land-masked merge / monthly append (one month at a time)")
    log("=" * 70)

    ref_ds  = xr.open_dataset(REF_GRID_PATH)
    ref_lat = ref_ds['lat'].values.astype(np.float64)
    ref_lon = ref_ds['lon'].values.astype(np.float64)
    ref_ds.close()
    log(f"Ref grid: {len(ref_lat)} lat x {len(ref_lon)} lon")

    land_mask = get_land_mask(ref_lat, ref_lon)                        # <- MASK
    log(f"Land mask: {int(land_mask.sum()):,} land cells ({land_mask.mean()*100:.2f}%)")

    log("Reading interim file contents for all variables ...")
    sources = {v: band_sources(v) for v in VARS}
    for v, s in sources.items():
        if not s:
            log(f"ERROR: no interim files for {v}. Did Script 1 complete?")
            raise SystemExit(1)
    bands = ready_bands(sources)
    log(f"Months ready for all 7 variables: {len(bands)}  ({bands[0]} → {bands[-1]})")

    for var_name, (long_name, units) in VARS.items():
        out_path = out_path_for(var_name)
        log(f"\n{'─'*60}")
        log(f"Variable: {var_name}")
        log(f"Output  : {out_path}")
        log(f"{'─'*60}")

        if os.path.exists(out_path) and is_extendable(out_path):
            append_months(var_name, bands, sources[var_name], land_mask)
        else:
            if os.path.exists(out_path):
                log("  Existing cube is in the old fixed-size format -- "
                    "rebuilding once (land-masked, extendable).")
            full_build(var_name, long_name, units, bands, sources[var_name],
                       land_mask, ref_lat, ref_lon)
        gc.collect()

    log("\n" + "=" * 70)
    log("MERGE COMPLETE — Final output files:")
    total_gb = 0.0
    for var_name in VARS:
        p = out_path_for(var_name)
        if os.path.exists(p):
            with nc4.Dataset(p) as ds:
                n = len(ds.dimensions['band'])
                last = str(ds.variables['band'][n - 1])
            fsize = os.path.getsize(p) / 1e9
            total_gb += fsize
            log(f"  {os.path.basename(p):<45}  {fsize:.2f} GB  {n} months, last {last}")
        else:
            log(f"  {os.path.basename(p)}  MISSING")
    log(f"\n  Total: {total_gb:.2f} GB")
    log("=" * 70)


if __name__ == "__main__":
    main()
