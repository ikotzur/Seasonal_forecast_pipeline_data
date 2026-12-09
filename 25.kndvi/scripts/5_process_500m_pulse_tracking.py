# 5_process_500m_pulse_tracking.py
import os
import sys
import numpy as np
import xarray as xr
import pandas as pd
import rioxarray

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TILE_LIST_PATH = os.path.join(BASE_DIR, 'tile_list.txt')

def calculate_pulse_metrics_with_state(kndvi_array, time_days, threshold_array, mean_array, state):
    n_time, n_y, n_x = kndvi_array.shape
    out_magnitude = np.full((n_time, n_y, n_x), np.nan, dtype=np.float32)
    out_time_since = np.full((n_time, n_y, n_x), np.nan, dtype=np.float32)

    mag_s = state.get('mag_s', np.zeros((n_y, n_x), dtype=np.float32))
    dur_s = state.get('dur_s', np.zeros((n_y, n_x), dtype=np.int32))
    pk_v_s = state.get('pk_v_s', np.full((n_y, n_x), -np.inf, dtype=np.float32))
    pk_d_s = state.get('pk_d_s', np.full((n_y, n_x), np.nan, dtype=np.float32))
    l_auc_s = state.get('l_auc_s', np.full((n_y, n_x), np.nan, dtype=np.float32))
    l_pk_s = state.get('l_pk_s', np.full((n_y, n_x), np.nan, dtype=np.float32))
    last_time_day = state.get('last_time_day', np.nan)

    time_diffs = np.zeros_like(time_days)
    if n_time > 1:
        time_diffs[1:] = np.diff(time_days)
        time_diffs[0] = time_days[0] - last_time_day if not np.isnan(last_time_day) else time_diffs[1]
    else:
        time_diffs[:] = time_days[0] - last_time_day if not np.isnan(last_time_day) else 30.0

    for t in range(n_time):
        current_val = kndvi_array[t, :, :]
        is_active = (current_val > threshold_array) & (~np.isnan(current_val))
        anomaly = current_val - mean_array

        sidebar_dur = dur_s.copy()
        dur_s = np.where(is_active, dur_s + 1, dur_s)
        mag_s = np.where(is_active, mag_s + (anomaly * time_diffs[t]), mag_s)

        is_new_peak = is_active & (current_val > pk_v_s)
        pk_v_s = np.where(is_new_peak, current_val, pk_v_s)
        current_day = time_days[t]
        pk_d_s = np.where(is_new_peak, current_day, pk_d_s)

        is_pulse_ended = (~is_active) & (sidebar_dur > 0)
        is_pulse_valid = is_pulse_ended & (sidebar_dur >= 2) 

        l_auc_s = np.where(is_pulse_valid, mag_s, l_auc_s)
        l_pk_s = np.where(is_pulse_valid, pk_d_s, l_pk_s)

        dur_s = np.where(is_pulse_ended, 0, dur_s)
        mag_s = np.where(is_pulse_ended, 0.0, mag_s)
        pk_v_s = np.where(is_pulse_ended, -np.inf, pk_v_s)
        pk_d_s = np.where(is_pulse_ended, np.nan, pk_d_s)

        out_magnitude[t, :, :] = l_auc_s
        out_time_since[t, :, :] = np.where(np.isnan(l_pk_s), np.nan, current_day - l_pk_s)

    new_state = {
        'mag_s': mag_s, 'dur_s': dur_s, 'pk_v_s': pk_v_s, 'pk_d_s': pk_d_s, 
        'l_auc_s': l_auc_s, 'l_pk_s': l_pk_s, 'last_time_day': time_days[-1]
    }
    return out_magnitude, out_time_since, new_state


if __name__ == "__main__":
    tile_index_arg = int(sys.argv[1])
    with open(TILE_LIST_PATH) as f:
        unique_tiles = [line.strip() for line in f if line.strip()]
    TILE_ID = unique_tiles[tile_index_arg]
    
    # Parse target date dynamically
    TARGET_DATE = sys.argv[2]
    TARGET_START = pd.to_datetime(TARGET_DATE).replace(day=1).strftime('%Y-%m-%d')
    
    DIR_BASE = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi/hls_kndvi/'
    KNDVI_FILE = os.path.join(DIR_BASE, f"kNDVI_500m_monthly_master_{TILE_ID}.nc")
    STATE_FILE = os.path.join(DIR_BASE, f"pulse_state_500m_{TILE_ID}.npy")
    OUTPUT_METRICS = os.path.join(DIR_BASE, f"HLS_Monthly_500m_Pulse_{TILE_ID}.nc")
    
    MASTER_ARCHIVE_KNDVI = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi/kndvi_monthly_005_Aus.nc'
    MASTER_ARCHIVE_MAG = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/26.pulse_magnitude/pulse_magnitude_monthly_005_Aus.nc'
    MASTER_ARCHIVE_TS = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/27.time_since_peak/time_since_peak_monthly_005_Aus.nc'

    ds_kndvi = xr.open_dataset(KNDVI_FILE, engine='h5netcdf')
    ds_new_months = ds_kndvi.sel(time=slice(TARGET_START, None)).load()
    
    kndvi_array = ds_new_months['kNDVI'].values
    time_days = (ds_new_months['time'].values - np.datetime64('1970-01-01')).astype('timedelta64[D]').astype(float)

    print("Loading historical baseline from master archive...")
    ds_new_months = ds_new_months.rio.write_crs("EPSG:4326")
    xmin, ymin, xmax, ymax = ds_new_months.rio.bounds()
    
    historical_dt = pd.to_datetime(TARGET_START) - pd.Timedelta(days=1)
    historical_end_date = historical_dt.strftime('%Y-%m-%d')
    
    use_state_file = False
    if os.path.exists(STATE_FILE):
        loaded_state = np.load(STATE_FILE, allow_pickle=True).item()
        saved_last_day = loaded_state.get('last_time_day', np.nan)
        if np.isnan(saved_last_day) or saved_last_day < time_days[0]:
            state = loaded_state
            use_state_file = True
        else:
            print(f"⚠️ STATE_FILE last_time_day ({saved_last_day}) >= target start ({time_days[0]}). Re-seeding prior to {TARGET_START}...")

    with xr.open_dataset(MASTER_ARCHIVE_KNDVI, engine='h5netcdf') as ds_master:
        is_float_time = ds_master.time.dtype in ['float64', 'float32']
        hist_slice_val = float(historical_dt.strftime('%Y%m%d')) if is_float_time else historical_end_date
        
        ds_historical = ds_master.sel(time=slice(None, hist_slice_val))
        ds_historical = ds_historical.rio.write_crs("EPSG:4326")
        if 'lon' in ds_historical.dims and 'lat' in ds_historical.dims:
            ds_historical = ds_historical.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
            
        ds_historical_clipped = ds_historical.rio.clip_box(minx=xmin, miny=ymin, maxx=xmax, maxy=ymax)
        ds_historical_aligned = ds_historical_clipped.rio.reproject_match(ds_new_months)
        
        var_name = 'kNDVI' if 'kNDVI' in ds_historical_aligned.data_vars else list(ds_historical_aligned.data_vars)[0]
        mean_val = ds_historical_aligned[var_name].mean(dim='time').compute().values
        std_val = ds_historical_aligned[var_name].std(dim='time').compute().values
        threshold = mean_val + (1.0 * std_val)

        spinup_state = {}
        if not use_state_file:
            print("🔄 Spinning up active pulse state (dur_s, mag_s, pk_v_s, pk_d_s) over trailing 12 historical months...")
            ds_spinup = ds_historical_aligned.isel(time=slice(-12, None))
            spinup_kndvi = ds_spinup[var_name].compute().values.astype(np.float32)
            if is_float_time:
                spinup_dts = pd.to_datetime([str(int(v)) for v in ds_spinup.time.values], format='%Y%m%d')
            else:
                spinup_dts = pd.to_datetime(ds_spinup.time.values)
            spinup_time_days = (spinup_dts - pd.to_datetime('1970-01-01')).days.values.astype(float)
            _, _, spinup_state = calculate_pulse_metrics_with_state(
                spinup_kndvi, spinup_time_days, threshold, mean_val, {}
            )

    if not use_state_file:
        print("⚠️ Seeding initial tracking state from master continental archives...")
        state = {
            'mag_s': spinup_state.get('mag_s', np.zeros(mean_val.shape, dtype=np.float32)),
            'dur_s': spinup_state.get('dur_s', np.zeros(mean_val.shape, dtype=np.int32)),
            'pk_v_s': spinup_state.get('pk_v_s', np.full(mean_val.shape, -np.inf, dtype=np.float32)),
            'pk_d_s': spinup_state.get('pk_d_s', np.full(mean_val.shape, np.nan, dtype=np.float32)),
        }
        if os.path.exists(MASTER_ARCHIVE_MAG) and os.path.exists(MASTER_ARCHIVE_TS):
            with xr.open_dataset(MASTER_ARCHIVE_MAG, engine='h5netcdf') as ds_mag, \
                 xr.open_dataset(MASTER_ARCHIVE_TS, engine='h5netcdf') as ds_ts:
                
                ds_mag_hist = ds_mag.sel(time=slice(None, hist_slice_val)).isel(time=-1)
                ds_ts_hist = ds_ts.sel(time=slice(None, hist_slice_val)).isel(time=-1)
                
                ds_mag_hist = ds_mag_hist.rio.write_crs("EPSG:4326").rio.set_spatial_dims(x_dim="lon", y_dim="lat")
                ds_ts_hist = ds_ts_hist.rio.write_crs("EPSG:4326").rio.set_spatial_dims(x_dim="lon", y_dim="lat")
                
                ds_mag_aligned = ds_mag_hist.rio.clip_box(minx=xmin, miny=ymin, maxx=xmax, maxy=ymax).rio.reproject_match(ds_new_months)
                ds_ts_aligned = ds_ts_hist.rio.clip_box(minx=xmin, miny=ymin, maxx=xmax, maxy=ymax).rio.reproject_match(ds_new_months)
                
                mag_var = 'pulse_magnitude' if 'pulse_magnitude' in ds_mag_aligned.data_vars else list(ds_mag_aligned.data_vars)[0]
                ts_var = 'time_since_peak' if 'time_since_peak' in ds_ts_aligned.data_vars else list(ds_ts_aligned.data_vars)[0]
                
                l_auc_s = ds_mag_aligned[mag_var].compute().values.astype(np.float32) * 1023.3508
                ts_vals = ds_ts_aligned[ts_var].compute().values.astype(np.float32)
                ts_vals = np.where(ts_vals < 0, np.nan, ts_vals)
                
                last_time_val = ds_mag_hist.time.values
                if is_float_time:
                    last_time_dt = pd.to_datetime(str(int(last_time_val)), format='%Y%m%d')
                else:
                    last_time_dt = pd.to_datetime(last_time_val)
                    
                last_time_day = float((last_time_dt - pd.to_datetime('1970-01-01')).days)
                l_pk_s = last_time_day - ts_vals
                
                state['l_auc_s'] = l_auc_s
                state['l_pk_s'] = l_pk_s
                state['last_time_day'] = last_time_day
                active_px = int((state['dur_s'] > 0).sum())
                print(f"✅ Seeding complete ({active_px:,} active pulse pixels spun up). Continuity restored.")
        else:
            print("⚠️ Master archives not found for seeding! Pulse tracking will start cold with NaNs.")

    print(f"🚀 Running 500m Pulse Engine starting from {TARGET_START}...")
    mag, ts, new_state = calculate_pulse_metrics_with_state(kndvi_array, time_days, threshold, mean_val, state)

    ds_metrics = xr.Dataset(
        data_vars={
            'pulse_magnitude': (['time', 'lat', 'lon'], mag),
            'time_since_peak': (['time', 'lat', 'lon'], ts)
        },
        coords=ds_new_months.coords
    )
    
    if os.path.exists(OUTPUT_METRICS):
        ds_existing = xr.open_dataset(OUTPUT_METRICS, engine='h5netcdf').load()
        ds_metrics = xr.concat([ds_existing, ds_metrics], dim='time').drop_duplicates(dim='time', keep='last').sortby('time')
        
    ds_metrics.to_netcdf(OUTPUT_METRICS + ".tmp", engine='h5netcdf')
    os.replace(OUTPUT_METRICS + ".tmp", OUTPUT_METRICS)
    np.save(STATE_FILE, new_state)
    print(f"✅ State successfully saved to {os.path.basename(STATE_FILE)}")