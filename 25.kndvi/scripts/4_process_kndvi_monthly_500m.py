# 4_process_kndvi_monthly_500m.py
import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import sys
import glob
import re
import shutil
import tarfile
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
import rasterio
from rasterio.merge import merge
from rasterio.enums import Resampling
import h5py
import dask.array as da
from concurrent.futures import ProcessPoolExecutor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_LIST_PATH = os.path.join(BASE_DIR, 'tile_list.txt')

def _process_single_interpolation_block_wrapper(args_tuple):
    y_start, y_end, x_start, x_end, temp_clean_path, temp_interpolated_path = args_tuple
    return _process_single_interpolation_block(y_start, y_end, x_start, x_end, temp_clean_path, temp_interpolated_path)

def _process_single_interpolation_block(y_start, y_end, x_start, x_end, temp_clean_path, temp_interpolated_path):
    with h5py.File(temp_clean_path, 'r') as f_in, h5py.File(temp_interpolated_path, 'r+') as f_out:
        h5_in = f_in['band_data']
        h5_out = f_out['band_data']
        raw_block = h5_in[:, y_start:y_end, x_start:x_end]
        t_len, curr_y, curr_x = raw_block.shape
        flat_pixels = raw_block.reshape(t_len, -1)
        local_time_steps = np.arange(t_len, dtype=np.float32)
        for i in range(flat_pixels.shape[1]):
            col = flat_pixels[:, i]
            nans = np.isnan(col)
            if np.any(nans) and not np.all(nans):
                col[nans] = np.interp(local_time_steps[nans], local_time_steps[~nans], col[~nans])
            flat_pixels[:, i] = col
        h5_out[:, y_start:y_end, x_start:x_end] = flat_pixels.reshape(t_len, curr_y, curr_x)
    return True

if __name__ == "__main__":
    tile_index_arg = int(sys.argv[1])
    with open(TILE_LIST_PATH) as f:
        unique_tiles = [line.strip() for line in f if line.strip()]
    TILE_ID = unique_tiles[tile_index_arg]
    
    # Parse target date and derive bounding spin-up month
    TARGET_DATE = sys.argv[2]
    target_dt = pd.to_datetime(TARGET_DATE)
    target_month_start = target_dt.replace(day=1)
    spinup_dt = target_month_start - pd.DateOffset(months=2)
    spinup_start_str = spinup_dt.strftime('%Y_%m_%d')
    
    SCRATCH_DIR = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi/hls_kndvi/'
    BASELINE_DIR = os.path.join(SCRATCH_DIR, 'Tile_Baselines_30m/')
    OUTPUT_KNDVI = os.path.join(SCRATCH_DIR, f"kNDVI_500m_monthly_master_{TILE_ID}.nc")
    GRID_TEMPLATE = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer_land_mask.nc'
    
    SCRATCH_HLS_DIR = os.path.join(SCRATCH_DIR, 'GEE_HLS_16day_kNDVI_Australia_Native30m_compressed')
    LOCAL_COMPRESSED_DIR = os.path.join(BASE_DIR, 'GEE_HLS_16day_kNDVI_Australia_Native30m_compressed')
    TAR_DIR = '/g/data/xc0/user/ivank'

    node_scratch_space = os.environ.get('PBS_JOBFS', '/tmp')
    temp_clean_path = os.path.join(node_scratch_space, f'temp_clean_30m_{target_dt.strftime("%Y%m")}_{TILE_ID}.nc')
    tile_stage_dir = os.path.join(node_scratch_space, f'stage_{target_dt.strftime("%Y%m")}_{TILE_ID}')
    os.makedirs(tile_stage_dir, exist_ok=True)

    with xr.open_dataset(GRID_TEMPLATE) as template_ds:
        first_var = list(template_ds.data_vars)[0]
        master_grid_500m = template_ds[first_var].rio.set_spatial_dims(x_dim='lon', y_dim='lat').rio.write_crs("EPSG:4326")

    baseline_path = os.path.join(BASELINE_DIR, f"Baseline_Metrics_30m_{TILE_ID}.nc")
    with xr.open_dataset(baseline_path, engine='h5netcdf') as base_ref:
        y_coords, x_coords = base_ref.y.values, base_ref.x.values
    n_y, n_x = len(y_coords), len(x_coords)

    date_regex = re.compile(r"_(\d{4}_\d{2}_\d{2})")

    # Harvest individual TIFs since spinup date (No upper bound, processes everything available)
    for src_dir in [SCRATCH_HLS_DIR, LOCAL_COMPRESSED_DIR]:
        if os.path.exists(src_dir):
            pattern = os.path.join(src_dir, f"*{TILE_ID}*.tif")
            for f in glob.glob(pattern):
                match = date_regex.search(os.path.basename(f))
                if match and (match.group(1) >= spinup_start_str):
                    try: shutil.copy(f, tile_stage_dir)
                    except OSError: continue

    # Harvest from Tarballs (check spinup year to current year)
    current_year = pd.Timestamp.now().year
    tar_patterns = [os.path.join(TAR_DIR, f"GEE_HLS_16day_kNDVI_Australia_Native30m_{y}.tar") for y in range(spinup_dt.year, current_year + 2)]
    
    for t_pat in tar_patterns:
        for tar_archive in glob.glob(t_pat):
            try:
                with tarfile.open(tar_archive, 'r|*') as tar:
                    while True:
                        member = tar.next()
                        if member is None: break
                        filename_only = os.path.basename(member.name)
                        if TILE_ID in filename_only and filename_only.endswith('.tif'):
                            match = date_regex.search(filename_only)
                            if match and (match.group(1) >= spinup_start_str):
                                member.name = filename_only
                                tar.extract(member, path=tile_stage_dir)
            except Exception: pass

    staged_tifs = sorted([os.path.join(tile_stage_dir, f) for f in os.listdir(tile_stage_dir) if f.endswith('.tif')])
    valid_records = [{'filepath': f, 'date_str': date_regex.search(os.path.basename(f)).group(1)} for f in staged_tifs if date_regex.search(os.path.basename(f))]
    df_all_files = pd.DataFrame(valid_records)

    if df_all_files.empty:
        print(f"⚠️ No files found to process since {spinup_start_str}. Exiting.")
        sys.exit(0)

    unique_date_strings = sorted(df_all_files['date_str'].unique())
    dates_idx = pd.to_datetime([d.replace('_', '-') for d in unique_date_strings])

    with h5py.File(temp_clean_path, 'w') as f_store:
        f_store.create_dataset('band_data', shape=(len(dates_idx), n_y, n_x), dtype=np.float32, fillvalue=np.nan)

    with h5py.File(temp_clean_path, 'r+') as f_store:
        h5_dataset = f_store['band_data']
        for time_slot_idx, date_str in enumerate(unique_date_strings):
            subset_files = df_all_files[df_all_files['date_str'] == date_str]['filepath'].tolist()
            if len(subset_files) == 1:
                with rasterio.open(subset_files[0]) as src:
                    daily_mosaic_buffer = src.read(1, out_shape=(n_y, n_x)).astype(np.float32)
            else:
                src_files_to_mosaic = [rasterio.open(f) for f in subset_files]
                daily_mosaic_buffer, _ = merge(src_files_to_mosaic, res=(30, 30))
                daily_mosaic_buffer = daily_mosaic_buffer[0].astype(np.float32)
                for src in src_files_to_mosaic: src.close()

            aligned_buffer = np.full((n_y, n_x), np.nan, dtype=np.float32)
            out_y = min(daily_mosaic_buffer.shape[0], n_y)
            out_x = min(daily_mosaic_buffer.shape[1], n_x)
            aligned_buffer[:out_y, :out_x] = daily_mosaic_buffer[:out_y, :out_x]
            h5_dataset[time_slot_idx, :, :] = aligned_buffer

    if os.path.exists(tile_stage_dir): shutil.rmtree(tile_stage_dir, ignore_errors=True)

    print("Running parallelized block-wise temporal gap interpolation...")
    interp_block = 2048
    temp_interpolated_path = temp_clean_path + '.tmp'
    with h5py.File(temp_interpolated_path, 'w') as f_out:
        f_out.create_dataset('band_data', shape=(len(dates_idx), n_y, n_x), dtype=np.float32, fillvalue=np.nan)

    interp_tasks = []
    for y_start in range(0, n_y, interp_block):
        y_end = min(y_start + interp_block, n_y)
        for x_start in range(0, n_x, interp_block):
            x_end = min(x_start + interp_block, n_x)
            interp_tasks.append((y_start, y_end, x_start, x_end, temp_clean_path, temp_interpolated_path))

    with ProcessPoolExecutor(max_workers=6) as executor:
        for _ in executor.map(_process_single_interpolation_block_wrapper, interp_tasks, chunksize=1): pass

    os.replace(temp_interpolated_path, temp_clean_path)

    print("Downsampling to 500m...")
    template_30m = xr.DataArray(np.empty((n_y, n_x)), dims=['y', 'x'], coords={'y': y_coords, 'x': x_coords}).rio.write_crs("EPSG:3577")
    xmin, ymin, xmax, ymax = template_30m.rio.bounds()
    target_grid_clipped = master_grid_500m.rio.clip_box(minx=xmin, miny=ymin, maxx=xmax, maxy=ymax, crs="EPSG:3577")

    kndvi_slices_500m = []
    with h5py.File(temp_clean_path, 'r') as f_clean:
        h5_band = f_clean['band_data']
        for t_idx in range(len(dates_idx)):
            slice_30m_buf = h5_band[t_idx, :, :]
            da_slice_30m = xr.DataArray(slice_30m_buf, dims=['y', 'x'], coords={'y': y_coords, 'x': x_coords}).rio.write_crs("EPSG:3577")
            da_slice_500m = da_slice_30m.rio.reproject_match(target_grid_clipped, resampling=Resampling.med, nodata=np.nan)
            da_slice_500m = da_slice_500m.rename({'x': 'lon', 'y': 'lat'}).assign_coords({"lon": target_grid_clipped.lon, "lat": target_grid_clipped.lat})
            kndvi_slices_500m.append(da_slice_500m)
            
    da_500m_daily = xr.concat(kndvi_slices_500m, dim=pd.Index(dates_idx, name='time'))
    if os.path.exists(temp_clean_path): os.remove(temp_clean_path)

    print("Aggregating to Monthly kNDVI...")
    da_500m_daily = da_500m_daily.resample(time='1D').interpolate(kind='linear')
    da_500m_monthly = da_500m_daily.resample(time='1MS').mean(dim='time', skipna=True)
    
    # Filter the final product strictly to the TARGET_DATE month forward (trim off the spin-up)
    target_start_str = target_month_start.strftime('%Y-%m-%d')
    da_500m_monthly = da_500m_monthly.sel(time=slice(target_start_str, None))
    ds_new = da_500m_monthly.to_dataset(name='kNDVI')

    if os.path.exists(OUTPUT_KNDVI):
        with xr.open_dataset(OUTPUT_KNDVI, engine='h5netcdf') as ds_existing:
            ds_existing = ds_existing.load()
            ds_final = xr.concat([ds_existing, ds_new], dim='time').drop_duplicates(dim='time', keep='last').sortby('time')
    else:
        ds_final = ds_new

    ds_final.to_netcdf(OUTPUT_KNDVI + '.tmp', engine='h5netcdf', encoding={'kNDVI': {'zlib': True, 'complevel': 4}})
    os.replace(OUTPUT_KNDVI + '.tmp', OUTPUT_KNDVI)
    print(f"✅ kNDVI monthly update complete for {TILE_ID} since {target_start_str}")