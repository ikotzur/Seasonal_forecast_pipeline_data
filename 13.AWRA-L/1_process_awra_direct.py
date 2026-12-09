"""
1_process_awra_direct.py  (v11 — Direct GDATA Access)
====================================================================
Reads AWRA-L v7 NetCDF files DIRECTLY from NCI /g/data/iu04 storage,
aggregates daily -> monthly means, resamples to 500m locations_layer.nc grid
(nearest-neighbour), and writes/extends one NetCDF cube per variable.

By reading directly from /g/data/iu04, the intermediate scratch copy/download 
step is eliminated.

Usage:
    python3 process_awra_direct.py <variable>
    e.g. python3 process_awra_direct.py ss

Variables: s0, sd, ss, qtot, etot, e0, dd
"""

import sys
import os
import calendar
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc
from scipy.spatial import cKDTree
from pathlib import Path

# <- FIX 6: shared land-mask helper
UTILS_DIR = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/utils"
sys.path.insert(0, UTILS_DIR)
from landmask_utils import get_land_mask

# ── Configuration ─────────────────────────────────────────────────────────────

GDATA_BASE = (
    "/g/data/iu04/australian-water-outlook/historical/v1/AWRALv7"
)

LOCATIONS_FILE = (
    "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/"
    "0.Lat_Lon_layer/locations_layer.nc"
)

OUTPUT_DIR = (
    "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/"
    "13.AWRA-L/2.monthly_cubes"
)

VALID_VARIABLES = ["s0", "sd", "ss", "qtot", "etot", "e0", "dd"]

YEAR_START = 2000

# Set automatically at start-up by set_end_month()
YEAR_END   = None
MONTH_END  = None

FILL_THRESHOLD = -1.0e10
MAX_DIST_DEG = 0.04
FILL_VALUE = np.float32(-9999.0)


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_band_list() -> list:
    bands = []
    for year in range(YEAR_START, YEAR_END + 1):
        m_end = MONTH_END if year == YEAR_END else 12
        for month in range(1, m_end + 1):
            bands.append(f"{year}_{month:02d}_01")
    return bands


def parse_band(band_str):
    y, m, _ = band_str.split('_')
    return int(y), int(m)


def last_complete_month(last_day):
    last_day = pd.Timestamp(last_day)
    if (last_day + pd.Timedelta(days=1)).month != last_day.month:
        return last_day.year, last_day.month
    prev = last_day.replace(day=1) - pd.Timedelta(days=1)
    return prev.year, prev.month


def get_nc_path(var_name, year):
    """Helper to locate the file, handling potential subdirectories on GDATA."""
    base_path = Path(GDATA_BASE)
    flat_path = base_path / f"{var_name}_{year}.nc"
    nested_path = base_path / var_name / f"{var_name}_{year}.nc"
    
    if flat_path.exists():
        return flat_path
    if nested_path.exists():
        return nested_path
    return flat_path # default to flat to trigger standard error handling


def raw_last_day(var_name):
    """Last available day for one variable, read directly from /g/data."""
    base_path = Path(GDATA_BASE)
    
    # Try flat structure first, then nested
    files = list(base_path.glob(f"{var_name}_*.nc"))
    if not files:
        files = list((base_path / var_name).glob(f"{var_name}_*.nc"))
        
    if not files:
        raise RuntimeError(f"No raw files found for '{var_name}' in {GDATA_BASE}")
        
    years = []
    for f in files:
        try:
            years.append(int(f.stem.split('_')[-1]))
        except ValueError:
            pass
            
    newest = get_nc_path(var_name, max(years))
    with xr.open_dataset(str(newest), engine="netcdf4") as ds:
        return pd.Timestamp(ds['time'].values[-1]), newest.name


def set_end_month():
    global YEAR_END, MONTH_END
    print(f"  Checking raw GDATA coverage for all variables ...")
    ends = {}
    for v in VALID_VARIABLES:
        last_day, fname = raw_last_day(v)
        ends[v] = last_complete_month(last_day)
        print(f"    {v:<5} last day {last_day.date()}  ({fname})  "
              f"-> last complete month {ends[v][0]}-{ends[v][1]:02d}")
    YEAR_END, MONTH_END = min(ends.values())
    print(f"  End month for all cubes: {YEAR_END}-{MONTH_END:02d}\n")


def check_month_complete(da_year, year, months):
    month_of_day = da_year['time'].dt.month.values
    for m in months:
        n_have = int((month_of_day == m).sum())
        n_need = calendar.monthrange(year, m)[1]
        if n_have < n_need:
            raise RuntimeError(
                f"{year}-{m:02d} has only {n_have} of {n_need} days in the raw "
                f"data -- not appending an incomplete month. Wait for NCI update."
            )


def missing_bands(existing_last_band: str):
    all_bands = build_band_list()
    if existing_last_band not in all_bands and all_bands and \
            parse_band(existing_last_band) > parse_band(all_bands[-1]):
        return []
    try:
        last_idx = all_bands.index(existing_last_band)
    except ValueError:
        raise RuntimeError(
            f"Existing cube's last band '{existing_last_band}' is not in the "
            f"expected sequence. Check the cube before appending."
        )
    return [parse_band(b) for b in all_bands[last_idx + 1:]]


def build_src_kdtree(src_lat, src_lon):
    src_lat = src_lat.copy()
    if src_lat[0] > src_lat[-1]:
        src_lat = src_lat[::-1]
    lat_2d, lon_2d = np.meshgrid(src_lat, src_lon, indexing='ij')
    coords = np.column_stack((lat_2d.ravel(), lon_2d.ravel()))
    return cKDTree(coords), src_lat


def resample_slice(data_2d, src_lat_asc, src_tree, target_coords, target_shape):
    data_2d  = np.where(np.abs(data_2d) > 1e10, np.nan, data_2d)
    flat_src = data_2d.ravel()
    n_src    = flat_src.size

    dist, idx = src_tree.query(
        target_coords, k=1,
        distance_upper_bound=MAX_DIST_DEG
    )

    resampled        = np.full(len(target_coords), np.nan, dtype=np.float32)
    valid            = (dist < MAX_DIST_DEG) & (idx < n_src)
    resampled[valid] = flat_src[idx[valid]].astype(np.float32)

    return resampled.reshape(target_shape)


def init_netcdf(output_path, var_name, lat_vals, lon_vals, all_bands):
    ds = nc.Dataset(output_path, 'w', format='NETCDF4')

    ds.createDimension('band', None)
    ds.createDimension('lat',  len(lat_vals))
    ds.createDimension('lon',  len(lon_vals))

    v_lat  = ds.createVariable('lat',  'f8', ('lat',))
    v_lon  = ds.createVariable('lon',  'f8', ('lon',))
    v_band = ds.createVariable('band', str,  ('band',))

    v_lat[:]  = lat_vals.astype(np.float64)
    v_lon[:]  = lon_vals.astype(np.float64)
    for i, b in enumerate(all_bands):
        v_band[i] = b

    v_lat.units      = 'degrees_north'
    v_lat.long_name  = 'latitude'
    v_lon.units      = 'degrees_east'
    v_lon.long_name  = 'longitude'
    v_band.long_name = 'Month identifier (YYYY_MM_01)'

    chunk_lat = min(256, len(lat_vals))
    chunk_lon = min(256, len(lon_vals))

    v_data = ds.createVariable(
        var_name.upper(), 'f4', ('band', 'lat', 'lon'),
        fill_value=FILL_VALUE,
        zlib=True, complevel=4,
        chunksizes=(1, chunk_lat, chunk_lon)
    )
    v_data.units         = 'mm'
    v_data.long_name     = f'{var_name.upper()} monthly mean'
    v_data.missing_value = FILL_VALUE

    ds.description       = (
        f'AWRA-L v7 {var_name.upper()} monthly mean resampled to '
        f'500m grid (nearest-neighbour). Coverage: 2000-01 to '
        f'{YEAR_END}-{MONTH_END:02d}.'
    )
    ds.source            = f'Direct NCI /g/data/iu04: {GDATA_BASE}'
    ds.variable          = var_name.upper()
    ds.units             = 'mm'
    ds.native_resolution = '0.05 degrees (~5km)'
    ds.resampled_res     = '~500m (locations_layer.nc grid)'
    ds.resampling_method = 'nearest-neighbour'
    ds.CRS               = 'EPSG:4326 - WGS84'
    ds.time_coverage     = f'2000-01-01 to {YEAR_END}-{MONTH_END:02d}-30'
    ds.band_format       = 'YYYY_MM_01 (first day of each month)'
    ds.created_by        = 'process_awra_direct.py v11'
    ds.fix_notes         = 'v11: Direct read from /g/data/iu04 (no local copying required).'

    return ds


def load_target_grid():
    print(f"  Loading locations layer ...", flush=True)
    loc_ds        = xr.open_dataset(LOCATIONS_FILE)
    lat_tgt       = loc_ds.lat.values.astype(np.float64)
    lon_tgt       = loc_ds.lon.values.astype(np.float64)
    loc_ds.close()

    lat_2d, lon_2d = np.meshgrid(lat_tgt, lon_tgt, indexing='ij')
    target_shape   = lat_2d.shape
    target_coords  = np.column_stack((lat_2d.ravel(), lon_2d.ravel()))
    return lat_tgt, lon_tgt, target_shape, target_coords


# ── Full build ────────────────────────────────────────────────────────────────

def full_build(var_name, output_path):

    print(f"\n{'='*60}")
    print(f"  FULL BUILD : {var_name.upper()}")
    print(f"{'='*60}\n")

    lat_tgt, lon_tgt, target_shape, target_coords = load_target_grid()
    print(f"  Target grid : {target_shape[0]} lat x {target_shape[1]} lon "
          f"= {target_shape[0]*target_shape[1]:,} cells")

    land_mask = get_land_mask(lat_tgt, lon_tgt)
    print(f"  Land mask loaded: {land_mask.sum():,} land cells "
          f"({land_mask.mean()*100:.2f}%)")

    all_bands = build_band_list()
    print(f"  Total months: {len(all_bands)}  ({all_bands[0]} -> {all_bands[-1]})")

    print(f"  Creating output file: {output_path}")
    out_nc       = init_netcdf(output_path, var_name, lat_tgt, lon_tgt, all_bands)
    v_data       = out_nc.variables[var_name.upper()]
    band_idx     = 0
    src_tree     = None
    src_lat_asc  = None
    src_was_desc = None

    reference_mask = None

    for year in range(YEAR_START, YEAR_END + 1):

        nc_path = get_nc_path(var_name, year)
        m_end   = MONTH_END if year == YEAR_END else 12

        if not nc_path.exists():
            print(f"  [{year}] WARNING: file not found on /g/data: {nc_path}")
            print(f"  [{year}] Filling {m_end} months with fill value.")
            for _ in range(m_end):
                v_data[band_idx, :, :] = FILL_VALUE
                band_idx += 1
            continue

        print(f"  [{year}] Reading {nc_path} ...", flush=True)
        try:
            ds_year = xr.open_dataset(str(nc_path), engine="netcdf4")
            ds_year[var_name] = ds_year[var_name].where(
                ds_year[var_name] > FILL_THRESHOLD
            )
        except Exception as e:
            print(f"  [{year}] ERROR opening file: {e} -- filling with fill value.")
            band_idx += m_end
            continue

        if src_tree is None:
            src_lat = ds_year['latitude'].values
            src_lon = ds_year['longitude'].values
            src_was_desc = (src_lat[0] > src_lat[-1])
            src_tree, src_lat_asc = build_src_kdtree(src_lat, src_lon)

        da_year = ds_year[var_name].sel(
            time=ds_year['time'].dt.month.isin(range(1, m_end + 1))
        )
        check_month_complete(da_year, year, list(range(1, m_end + 1)))

        da_monthly = da_year.resample(time='ME').mean()
        monthly_np = da_monthly.values
        actual_months = [int(m) for m in da_monthly['time'].dt.month.values]
        ds_year.close()

        expected_months = list(range(1, m_end + 1))
        if actual_months != expected_months:
            raise RuntimeError(f"[{year}] CRITICAL: Expected months {expected_months}, "
                               f"but raw data yielded {actual_months}. This will cause "
                               f"time-axis misalignment in full_build.")

        for m_i in range(monthly_np.shape[0]):
            data_2d = monthly_np[m_i]
            if src_was_desc:
                data_2d = data_2d[::-1, :]

            resampled = resample_slice(
                data_2d, src_lat_asc, src_tree, target_coords, target_shape
            )

            if lat_tgt[0] > lat_tgt[-1]:
                resampled = resampled[::-1, :]

            if reference_mask is None:
                reference_mask = np.isnan(resampled)
            else:
                resampled[reference_mask] = np.nan

            resampled[~land_mask] = np.nan
            resampled = np.where(np.isnan(resampled), FILL_VALUE, resampled)

            v_data[band_idx, :, :] = resampled
            band_idx += 1

        out_nc.sync()
        print(f"  [{year}] Done. {band_idx}/{len(all_bands)} months written.\n", flush=True)

    out_nc.close()
    print(f"\n  Complete: {output_path}")
    print(f"  Total bands written: {band_idx}/{len(all_bands)}\n")


# ── Incremental append ────────────────────────────────────────────────────────

def incremental_append(var_name, output_path):

    print(f"\n{'='*60}")
    print(f"  INCREMENTAL UPDATE : {var_name.upper()}")
    print(f"{'='*60}\n")

    ds         = nc.Dataset(output_path, 'a')
    band_var   = ds.variables['band']
    n_existing = band_var.shape[0]
    
    last_val = band_var[n_existing - 1]
    if hasattr(last_val, 'decode'):
        last_band = last_val.decode('utf-8')
    else:
        last_band = "".join(last_val) if isinstance(last_val, (list, tuple, type(band_var[:]))) else str(last_val)
        
    print(f"  Existing cube has {n_existing} bands, last = {last_band}")

    need = missing_bands(last_band)
    if not need:
        print(f"  Already up to date. Nothing to do.\n")
        ds.close()
        return

    print(f"  Need to append {len(need)} month(s): "
          f"{[f'{y}_{m:02d}' for y, m in need]}")

    lat_vals       = np.asarray(ds.variables['lat'][:], dtype=np.float64)
    lon_vals       = np.asarray(ds.variables['lon'][:], dtype=np.float64)
    lat_2d, lon_2d = np.meshgrid(lat_vals, lon_vals, indexing='ij')
    target_shape   = lat_2d.shape
    target_coords  = np.column_stack((lat_2d.ravel(), lon_2d.ravel()))
    v_data         = ds.variables[var_name.upper()]
    years_needed   = sorted(set(y for y, m in need))
    band_idx       = n_existing

    land_mask = get_land_mask(lat_vals, lon_vals)

    bands_list = []
    for b in band_var[:]:
        if hasattr(b, 'decode'):
            bands_list.append(b.decode('utf-8'))
        else:
            bands_list.append("".join(b) if isinstance(b, (list, tuple, type(band_var[:]))) else str(b))
            
    ref_band   = "2000_01_01"
    if ref_band not in bands_list:
        raise RuntimeError(
            f"Reference band '{ref_band}' not found in existing cube. "
            f"Cannot enforce uniform mask. Re-run full_build instead."
        )
    ref_idx        = bands_list.index(ref_band)
    ref_data       = v_data[ref_idx, :, :]
    reference_mask = (ref_data == FILL_VALUE) | np.isnan(ref_data)

    for year in years_needed:
        months_this_year = sorted(m for y, m in need if y == year)
        nc_path = get_nc_path(var_name, year)

        if not nc_path.exists():
            print(f"  [{year}] WARNING: file not found on /g/data -- filling fill value "
                  f"for months {months_this_year}.")
            for m in months_this_year:
                v_data[band_idx, :, :] = FILL_VALUE
                band_var[band_idx] = f"{year}_{m:02d}_01"
                band_idx += 1
            continue

        print(f"  [{year}] Reading {nc_path} for months "
              f"{months_this_year} ...", flush=True)
        ds_year = xr.open_dataset(str(nc_path), engine="netcdf4")

        ds_year[var_name] = ds_year[var_name].where(
            ds_year[var_name] > FILL_THRESHOLD
        )

        src_lat = ds_year['latitude'].values
        src_lon = ds_year['longitude'].values

        src_was_desc = (src_lat[0] > src_lat[-1])
        src_tree, src_lat_asc = build_src_kdtree(src_lat, src_lon)

        da_year = ds_year[var_name].sel(
            time=ds_year['time'].dt.month.isin(months_this_year)
        )
        check_month_complete(da_year, year, months_this_year)
        da_monthly    = da_year.resample(time='ME').mean()
        monthly_np    = da_monthly.values
        actual_months = [int(m) for m in da_monthly['time'].dt.month.values]
        ds_year.close()

        for m, data_2d in zip(actual_months, monthly_np):
            if src_was_desc:
                data_2d = data_2d[::-1, :]

            resampled = resample_slice(
                data_2d, src_lat_asc, src_tree, target_coords, target_shape
            )

            if lat_vals[0] > lat_vals[-1]:
                resampled = resampled[::-1, :]

            resampled[reference_mask] = np.nan
            resampled[~land_mask] = np.nan
            resampled = np.where(np.isnan(resampled), FILL_VALUE, resampled)

            v_data[band_idx, :, :] = resampled
            band_var[band_idx] = f"{year}_{m:02d}_01"
            band_idx += 1
            print(f"  [{year}_{m:02d}] appended as band index {band_idx - 1}")

    if band_idx > n_existing:
        last_y, last_m = parse_band(str(band_var[band_idx - 1]))
        ds.description = (
            f'AWRA-L v7 {var_name.upper()} monthly mean resampled to '
            f'500m grid (nearest-neighbour). Coverage: 2000-01 to '
            f'{last_y}-{last_m:02d}.'
        )
        ds.time_coverage = f'2000-01-01 to {last_y}-{last_m:02d}-30'

    ds.sync()
    ds.close()
    print(f"\n  Complete: {output_path}")
    print(f"  Cube now has {band_idx} bands.\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def process_variable(var_name):
    set_end_month()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"AWRA_{var_name.upper()}_monthly_500m.nc")

    if os.path.exists(output_path):
        incremental_append(var_name, output_path)
    else:
        full_build(var_name, output_path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 process_awra_direct.py <variable>")
        print(f"  Valid: {', '.join(VALID_VARIABLES)}")
        sys.exit(1)

    var_arg = sys.argv[1].lower().strip()
    if var_arg not in VALID_VARIABLES:
        print(f"ERROR: '{var_arg}' not valid. "
              f"Choose: {', '.join(VALID_VARIABLES)}")
        sys.exit(1)

    process_variable(var_arg)
    print("All done.\n")