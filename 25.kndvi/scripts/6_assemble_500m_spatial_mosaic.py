# 6_assemble_500m_spatial_mosaic.py
import os
import sys
import glob
import gc
import pandas as pd
import xarray as xr
import geopandas as gpd
import rioxarray
import dask.array as da
from shapely.geometry import mapping

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GRID_TEMPLATE_PATH = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer_land_mask.nc'

DIR_BASE = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi/hls_kndvi/'
OUTPUT_FINAL_DIR = os.path.join(BASE_DIR, 'Monthly_Yearly_Outputs')
SHAPEFILE_PATH = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi/study_area/AUS_2021_AUST_GDA2020.shp'
os.makedirs(OUTPUT_FINAL_DIR, exist_ok=True)

# Parse Date and create specific export tag
TARGET_DATE = sys.argv[1]
target_dt = pd.to_datetime(TARGET_DATE)
target_start = target_dt.replace(day=1).strftime('%Y-%m-%d')
target_export_tag = target_dt.strftime('%Y%m')

print(f"\n================================================================")
print(f"🚀 RUNNING CONTINENTAL SPATIAL MOSAIC FROM: {target_start}")
print(f"================================================================")

print(f"🗺️ Loading masking shapefile...")
gdf_mask = gpd.read_file(SHAPEFILE_PATH)
gdf_mask = gdf_mask[gdf_mask.geometry.notnull() & ~gdf_mask.geometry.is_empty]
mask_geometries = gdf_mask.geometry.apply(mapping)

print(f"📐 Initializing master coordinate grid layout from template...")
ds_template = xr.open_dataset(GRID_TEMPLATE_PATH, chunks={'lat': 500, 'lon': 500})
master_lat = ds_template.lat
master_lon = ds_template.lon

variables = ['kNDVI', 'pulse_magnitude', 'time_since_peak']

for var_name in variables:
    print(f"\n📦 Assembling continental layers for variable: {var_name}")
    
    if var_name == 'kNDVI':
        search_pattern = os.path.join(DIR_BASE, "kNDVI_500m_monthly_master_R*_C*.nc")
    else:
        search_pattern = os.path.join(DIR_BASE, "HLS_Monthly_500m_Pulse_R*_C*.nc")
        
    tile_files = sorted(glob.glob(search_pattern))
    
    if not tile_files:
        print(f"  ⚠️ Warning: No resampled tiles located for {var_name}. Skipping.")
        continue
        
    with xr.open_dataset(tile_files[0], engine='h5netcdf') as sample_ds:
        try:
            # Dynamically slice all months from target_start forward
            sample_ds = sample_ds.drop_duplicates(dim='time', keep='last').sortby('time')
            sample_update_ds = sample_ds.sel(time=slice(target_start, None))
            time_coords = sample_update_ds.time.values
        except KeyError:
            print(f"  ⚠️ Warning: Target start {target_start} not found in timeline for {var_name}. Skipping.")
            continue

    if len(time_coords) == 0:
        print(f"  ⚠️ Warning: No valid time steps found from {target_start}. Skipping.")
        continue

    print(f"  -> Constructing empty template canvas with time coordinates for updates...")
    empty_data = da.full(
        (len(time_coords), len(master_lat), len(master_lon)), 
        fill_value=float('nan'), 
        chunks=(-1, 500, 500)
    )
    
    ds_mosaic = xr.Dataset(
        data_vars={var_name: (['time', 'lat', 'lon'], empty_data)},
        coords={'time': time_coords, 'lat': master_lat, 'lon': master_lon}
    )

    print(f"  🧩 Injecting {len(tile_files)} tile components onto template matrix grid...")
    for f in tile_files:
        with xr.open_dataset(f, engine='h5netcdf', chunks={'time': -1, 'lat': 500, 'lon': 500}) as ds_tile:
            try:
                ds_tile = ds_tile.drop_duplicates(dim='time', keep='last').sortby('time')
                ds_update = ds_tile.sel(time=slice(target_start, None))[[var_name]]
                ds_mosaic = ds_mosaic.combine_first(ds_update)
            except KeyError:
                continue

    ds_mosaic = ds_mosaic.rio.write_crs("EPSG:4326")
    ds_mosaic = ds_mosaic.rio.set_spatial_dims(x_dim="lon", y_dim="lat", inplace=True)
    
    print(f"  ✂️ Clipping dataset to Australia boundary...")
    ds_mosaic = ds_mosaic.rio.clip(mask_geometries, gdf_mask.crs, all_touched=True, drop=False)
    
    output_filename = f"HLS_Monthly_500m_{var_name}_update_{target_export_tag}.nc"
    output_path = os.path.join(OUTPUT_FINAL_DIR, output_filename)
    
    descriptions = {
        'kNDVI': "Monthly mean kNDVI profile at 500m spatial resolution",
        'pulse_magnitude': "Monthly maximum integrated Area Under the Curve (AUC) pulse magnitude",
        'time_since_peak': "Monthly latest time elapsed since the most recent growth pulse peak (days)"
    }
    ds_mosaic.attrs['description'] = descriptions.get(var_name, "")
    ds_mosaic.attrs['spatial_resampling'] = "30m to 500m downscaled via Spatial Median"
    
    if var_name == 'pulse_magnitude':
        ds_mosaic[var_name].attrs['units'] = "Raw AUC (kNDVI * days)"
        ds_mosaic[var_name].attrs['scaling_note'] = "Data is Raw AUC. Must be normalized by dividing by FUSED_MAX_MAG before appending to the master archive."
        ds_mosaic[var_name].attrs['FUSED_MAX_MAG'] = 1023.3508
        
    print(f"  + Exporting compressed continental layer: {output_filename}")
    encoding = {
        var_name: {'zlib': True, 'complevel': 4, 'chunksizes': (1, 500, 500)},
        'time': {'units': "nanoseconds since 1970-01-01 00:00:00", 'calendar': "proleptic_gregorian"}
    }
    if var_name == 'time_since_peak':
        encoding[var_name]['dtype'] = 'int32'
        encoding[var_name]['_FillValue'] = -9999
        
    ds_mosaic.to_netcdf(output_path, engine='h5netcdf', encoding=encoding)
    ds_mosaic.close()
    
    del ds_mosaic
    gc.collect()

ds_template.close()