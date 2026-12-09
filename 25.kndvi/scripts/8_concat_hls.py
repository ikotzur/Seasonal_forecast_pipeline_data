# 8_concat_hls.py
import sys
import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import glob
import numpy as np
import pandas as pd
import xarray as xr

def scale_pulse_magnitude(da_mag, max_mag=1957.9496):
    da_mag = (da_mag - 0.0) / max_mag
    return da_mag

def update_target_file(output_file, new_files, encoding, input_dir, var_name, allow_create=True, min_replace_date=None, max_mag=1957.9496):
    if not os.path.exists(output_file):
        if not allow_create:
            print(f"Target file {output_file} does not exist and allow_create=False. Skipping.")
            return
            
        print(f"Output file {output_file} does not exist. Creating it from all available files...")
        all_files = sorted(glob.glob(os.path.join(input_dir, f"HLS_Monthly_500m_{var_name}_*.nc")), key=os.path.getmtime)
        # FIX 1: Use nested combination, deduplicate keeping newest file ('last'), then sort time
        with xr.open_mfdataset(all_files, combine='nested', concat_dim='time', engine='h5netcdf') as ds:
            ds = ds.drop_duplicates(dim='time', keep='last').sortby('time')
            if var_name == 'pulse_magnitude':
                ds['pulse_magnitude'] = scale_pulse_magnitude(ds['pulse_magnitude'], max_mag=max_mag)
            safe_encoding = encoding.copy()
            if ds.time.dtype.kind != 'M' and 'time' in safe_encoding:
                del safe_encoding['time']
            ds.to_netcdf(output_file, engine='h5netcdf', encoding=safe_encoding)
    else:
        print(f"Appending/Updating {len(new_files)} new files into {output_file}...")
        
        import shutil
        backup_file = output_file + ".bak"
        print(f"Creating backup of {os.path.basename(output_file)} to {os.path.basename(backup_file)}...")
        shutil.copy2(output_file, backup_file)
        
        try:
            with xr.open_dataset(output_file, engine='h5netcdf') as ds_existing:
                existing_time_max = ds_existing.time.values.max()
                existing_time_dtype = ds_existing.time.dtype
                has_units_attr = 'units' in ds_existing.time.attrs
                units_attr = ds_existing.time.attrs.get('units')

            # FIX 2: Use nested combination, deduplicate keeping newest file ('last'), and sort before slicing
            with xr.open_mfdataset(new_files, combine='nested', concat_dim='time', chunks='auto', engine='h5netcdf') as ds_new:
                ds_new = ds_new.drop_duplicates(dim='time', keep='last').sortby('time')
                if min_replace_date is not None:
                    print(f"Filtering new dataset to time >= {min_replace_date}...")
                    ds_new = ds_new.sel(time=slice(min_replace_date, None))
                if var_name == 'pulse_magnitude':
                    ds_new['pulse_magnitude'] = scale_pulse_magnitude(ds_new['pulse_magnitude'], max_mag=max_mag)

                if existing_time_dtype in ['float64', 'float32'] and ds_new.time.dtype.kind == 'M':
                    print(f"Master archive uses float time ({existing_time_dtype}). Casting new dataset to match...")
                    new_times_dt = pd.to_datetime(ds_new.time.values)
                    new_times_float = new_times_dt.strftime('%Y%m%d').astype(float)
                    ds_new = ds_new.assign_coords(time=new_times_float)
                    if has_units_attr:
                        ds_new.time.attrs['units'] = units_attr
                    else:
                        ds_new.time.attrs['units'] = 'day as %Y%m%d.%f'
                    ds_new.time.encoding.pop('units', None)
                    ds_new.time.encoding.pop('calendar', None)
                        
                overlapping = ds_new.time.values <= existing_time_max
                if np.any(overlapping):
                    print(f"Found {overlapping.sum()} overlapping time steps. Skipping fast append to perform overwrite via full rewrite.")
                else:
                    mask = ds_new.time.values > existing_time_max
                    if not np.any(mask):
                        print("No new time steps to append. Skipping.")
                        return
                    
                    ds_new_filtered = ds_new.isel(time=mask)
                    new_times = ds_new_filtered.time.values
                    print(f"Found {len(new_times)} new time steps to append. Max existing time was {existing_time_max}.")
                    
                    ds_new_filtered.encoding.pop('units', None)
                    ds_new_filtered.encoding.pop('calendar', None)
                    
                    for var_name_in_ds in list(ds_new_filtered.variables.keys()):
                        v = ds_new_filtered.variables[var_name_in_ds]
                        v.encoding.pop('units', None)
                        v.encoding.pop('calendar', None)
                        if var_name_in_ds == 'time':
                            v.attrs.pop('units', None)
                            v.attrs.pop('calendar', None)
    
                    print(f"Attempting fast append directly to {output_file}...")
                    try:
                        ds_new_filtered.to_netcdf(output_file, mode='a', engine='h5netcdf')
                        print(f"Successfully appended new data to {os.path.basename(output_file)}.")
                        return
                    except ValueError as ve:
                        if "Unable to update size for existing dimension" in str(ve):
                            print(f"Fast append failed (time dimension is fixed). Falling back to full rewrite to make it unlimited...")
                        else:
                            raise ve
                        
            temp_file = output_file + ".tmp"
            with xr.open_dataset(output_file, chunks='auto', engine='h5netcdf') as ds_existing:
                # FIX 3: Use nested combination, deduplicate keeping newest file ('last'), and sort before slicing
                with xr.open_mfdataset(new_files, combine='nested', concat_dim='time', chunks='auto', engine='h5netcdf') as ds_new_full:
                    ds_new_full = ds_new_full.drop_duplicates(dim='time', keep='last').sortby('time')
                    if min_replace_date is not None:
                        ds_new_full = ds_new_full.sel(time=slice(min_replace_date, None))
                    if var_name == 'pulse_magnitude':
                        ds_new_full['pulse_magnitude'] = scale_pulse_magnitude(ds_new_full['pulse_magnitude'], max_mag=max_mag)
                        
                    if existing_time_dtype in ['float64', 'float32'] and ds_new_full.time.dtype.kind == 'M':
                        new_times_dt = pd.to_datetime(ds_new_full.time.values)
                        new_times_float = new_times_dt.strftime('%Y%m%d').astype(float)
                        ds_new_full = ds_new_full.assign_coords(time=new_times_float)
                        if has_units_attr:
                            ds_new_full.time.attrs['units'] = units_attr
                        else:
                            ds_new_full.time.attrs['units'] = 'day as %Y%m%d.%f'
                        ds_new_full.time.encoding.pop('units', None)
                        ds_new_full.time.encoding.pop('calendar', None)
                        
                    keep_mask = ~np.isin(ds_existing.time.values, ds_new_full.time.values)
                    ds_existing_pruned = ds_existing.isel(time=keep_mask)
                    
                    if int(keep_mask.sum()) > 0:
                        ds_combined = xr.concat([ds_existing_pruned, ds_new_full], dim='time')
                    else:
                        ds_combined = ds_new_full
                        
                    # FIX 4: Rigorously drop duplicates (keeping newest) and sort
                    ds_combined = ds_combined.drop_duplicates(dim='time', keep='last').sortby('time')
                    
                    ds_combined.encoding.pop('units', None)
                    ds_combined.encoding.pop('calendar', None)
                    for var_name_in_ds in list(ds_combined.variables.keys()):
                        v = ds_combined.variables[var_name_in_ds]
                        v.encoding.pop('units', None)
                        v.encoding.pop('calendar', None)
                        if var_name_in_ds == 'time':
                            v.attrs.pop('units', None)
                            v.attrs.pop('calendar', None)
                            
                    print(f"Writing updated dataset to {temp_file} with unlimited 'time' dimension...")
                    safe_encoding = encoding.copy()
                    if ds_combined.time.dtype.kind != 'M' and 'time' in safe_encoding:
                        del safe_encoding['time']
                    ds_combined.to_netcdf(temp_file, engine='h5netcdf', encoding=safe_encoding, unlimited_dims=['time'])
            
            os.replace(temp_file, output_file)
            print(f"Successfully updated via safe rewrite for {os.path.basename(output_file)}.")
            
        except Exception as e:
            print(f"Update failed ({e}). Reverting to backup...")
            if 'temp_file' in locals() and os.path.exists(temp_file):
                os.remove(temp_file)
            shutil.copy2(backup_file, output_file)
            raise e

def main():
    if len(sys.argv) < 2:
        print("Usage: python 8_concat_hls.py <var_name> [target_date]")
        sys.exit(1)
        
    var_name = sys.argv[1]
    
    # Process dynamically off TARGET_DATE
    TARGET_DATE = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
    target_start = pd.to_datetime(TARGET_DATE).replace(day=1).strftime('%Y-%m-%d') if TARGET_DATE else None

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(BASE_DIR, "Monthly_Yearly_Outputs")
    output_dir = os.path.join(BASE_DIR, "Monthly_Outputs")
    
    if var_name == 'pulse_magnitude':
        fused_output_dir = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/26.pulse_magnitude"
    elif var_name == 'time_since_peak':
        fused_output_dir = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/27.time_since_peak"
    else:
        fused_output_dir = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi"
        
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(fused_output_dir, exist_ok=True)
    
    clean_var = var_name.lower()
    output_file = os.path.join(output_dir, f"{clean_var}_monthly_005_Aus.nc")
    fused_output_file = os.path.join(fused_output_dir, f"{clean_var}_monthly_005_Aus.nc")

    # Target all chunk files natively, sorted oldest-to-newest so keep='last' retains latest updates
    new_files = sorted(glob.glob(os.path.join(input_dir, f"HLS_Monthly_500m_{var_name}_*.nc")), key=os.path.getmtime)

    if not new_files:
        print(f"No files found to process for {var_name}. Exiting.")
        sys.exit(0)

    encoding = {
        var_name: {'zlib': True, 'complevel': 4},
        'time': {'units': "nanoseconds since 1970-01-01 00:00:00", 'calendar': "proleptic_gregorian"}
    }
    
    if var_name == 'time_since_peak':
        encoding[var_name]['dtype'] = 'int32'
        encoding[var_name]['_FillValue'] = -9999

    print("\n--- Updating Standard HLS Archive ---")
    update_target_file(output_file, new_files, encoding, input_dir, var_name, allow_create=True, min_replace_date=target_start, max_mag=1023.3508)
    
    print("\n--- Updating Fused MODIS-HLS Archive ---")
    update_target_file(fused_output_file, new_files, encoding, input_dir, var_name, allow_create=False, min_replace_date=target_start, max_mag=1023.3508)

if __name__ == "__main__":
    main()