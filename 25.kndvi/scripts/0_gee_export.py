# 0_gee_export.py

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
0_gee_export.py
Native 30m 16-day kNDVI composites from HLS - NCI HPC Version
"""

import argparse
import time
import os
import sys
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import xarray as xr
import rioxarray
import geopandas as gpd
from shapely.geometry import box
from affine import Affine

# ================================================================
# 1. COMMAND LINE ARGUMENTS & SETUP
# ================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Run kNDVI Earth Engine Export")
parser.add_argument('--start', type=str, required=True, help="Start date YYYY-MM-DD")
parser.add_argument('--end', type=str, required=True, help="End date YYYY-MM-DD")
parser.add_argument('--no-wait', action='store_true', help="Submit tasks and exit without waiting")
parser.add_argument('--wait-only', action='store_true', help="Only wait for tasks, do not submit")
parser.add_argument('--wait-once', action='store_true', help="Check once and exit with code 99 if tasks are running")
args = parser.parse_args()

START_DATE = args.start
END_DATE = args.end

# Initialize Earth Engine (Requires `earthengine authenticate` to have been run on NCI)
print("Authenticating Earth Engine via User Credentials")
try:
    ee.Initialize(project='hip-cyclist-303802')
    print("Earth Engine authenticated successfully.")
except Exception as e:
    print(f"Failed to authenticate Earth Engine: {e}")
    sys.exit(1)

# Initialize Earth Engine using a headless Service Account Key
# SERVICE_ACCOUNT_EMAIL = 'nci-ee-transfer@hip-cyclist-303802.iam.gserviceaccount.com'
# KEY_FILE_PATH = '/scratch/ey42/ik6014/keys/gee_key_hip-cyclist-303802-50b547ba9306.json'
# print("Authenticating Earth Engine via Service Account...")
# try:
#     credentials = ee.ServiceAccountCredentials(SERVICE_ACCOUNT_EMAIL, KEY_FILE_PATH)
#     ee.Initialize(credentials, project='hip-cyclist-303802')
#     print("Earth Engine authenticated successfully.")
# except Exception as e:
#     print(f"Failed to authenticate Earth Engine: {e}")
#     sys.exit(1)

# ================================================================
# LOAD TARGET GRID FROM NETCDF (Local NCI Path)
# ================================================================
if not args.wait_only:
    # UPDATE THIS PATH: Ensure this NetCDF is uploaded to your NCI workspace
    GRID_FILE = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer_land_mask.nc'

    print("Loading target grid...")
    ds = xr.open_dataset(GRID_FILE)
    ds.attrs['CRS'] = 'EPSG:4326'

    varname = list(ds.data_vars)[0]
    da = ds[varname]
    da.attrs['crs'] = 'EPSG:4326'
    da = da.rio.set_spatial_dims(x_dim='lon', y_dim='lat')
    
    bounds = da.rio.bounds()
    xmin, ymin, xmax, ymax = bounds
    
    print('Target Bounds mapped from NetCDF:', bounds)
    
    # ================================================================
    # LOAD AUSTRALIAN SHAPEFILE FOR OCEAN FILTERING (Local NCI Path)
    # ================================================================
    # UPDATE THIS PATH: Ensure the shapefile is uploaded to NCI
    SHAPEFILE_PATH = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/AUS_2021_AUST_SHP_GDA2020/AUS_2021_AUST_GDA2020.shp'
    
    print("Loading Australian continent shapefile...")
    aus_gdf = gpd.read_file(SHAPEFILE_PATH)
    
    if aus_gdf.crs.to_string() != 'EPSG:4326':
        aus_gdf = aus_gdf.to_crs('EPSG:4326')
    
    aus_mainland = aus_gdf.union_all()
    print("Shapefile loaded and unified successfully.")
    
    # ================================================================
    # EE GEOMETRY & GRID GENERATION
    # ================================================================
    def generate_grid(bounds, rows, cols, land_geometry):
        """Divides a bounding box into grid parts and filters out tiles that don't overlap land."""
        xmin, ymin, xmax, ymax = bounds
        x_step = (xmax - xmin) / cols
        y_step = (ymax - ymin) / rows
    
        grid = {}
        skipped_count = 0
    
        for r in range(rows):
            for c in range(cols):
                x1 = xmin + c * x_step
                y1 = ymin + (rows - 1 - r) * y_step
                x2 = x1 + x_step
                y2 = y1 + y_step
    
                tile_box = box(x1, y1, x2, y2)
    
                if tile_box.intersects(land_geometry):
                    name = f'R{r}_C{c}'
                    grid[name] = {
                        'ee_geom': ee.Geometry.Rectangle([x1, y1, x2, y2], proj=None, geodesic=False),
                        'coords': [[x1, y1], [x1, y2], [x2, y2], [x2, y1], [x1, y1]]
                    }
                else:
                    skipped_count += 1
    
        print(f"Grid generated: {len(grid)} tiles kept, {skipped_count} ocean tiles skipped.")
        return grid
    
    GRID_TILES = generate_grid(bounds, rows=4, cols=4, land_geometry=aus_mainland)
    AOI = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=None, geodesic=False)
    
    # ================================================================
    # CONFIGURATION
    # ================================================================
    EXPORT_FOLDER = 'GEE_HLS_16day_kNDVI_Australia_Native30m'
    COMPOSITE_DAYS = 16
    SR_SCALE = 0.0001
    AUS_ALBERS = 'EPSG:3577'
    
    # ================================================================
    # HLS MASKING & PROCESSING
    # ================================================================
    def mask_hls(img):
        fmask = img.select('Fmask')
        clear = fmask.bitwiseAnd(63).eq(0)
        return img.updateMask(clear)
    
    def prep_l30(img):
        clear_img = mask_hls(img)
        spectral = clear_img.select(['B4', 'B5'], ['red', 'nir']).multiply(SR_SCALE)
        vza = clear_img.select(['VZA']).multiply(0.01).rename('VZA')
        return ee.Image.cat([spectral, vza]).copyProperties(img, ['system:time_start'])
    
    def prep_s30(img):
        clear_img = mask_hls(img)
        spectral = clear_img.select(['B4', 'B8A'], ['red', 'nir']).multiply(SR_SCALE)
        vza = clear_img.select(['VZA']).multiply(0.01).rename('VZA')
        return ee.Image.cat([spectral, vza]).copyProperties(img, ['system:time_start'])
    
    def add_kndvi(img):
        ndvi = img.normalizedDifference(['nir', 'red'])
        kndvi = ndvi.multiply(ndvi).tanh().rename('kNDVI')
        return ee.Image.cat([kndvi, img.select('VZA')]).copyProperties(img, ['system:time_start'])
    
    # ================================================================
    # LOAD HLS
    # ================================================================
    hls_l30 = (
        ee.ImageCollection('NASA/HLS/HLSL30/v002')
        .filterBounds(AOI)
        .filterDate(START_DATE, END_DATE)
        .map(prep_l30)
        .map(add_kndvi)
    )
    
    hls_s30 = (
        ee.ImageCollection('NASA/HLS/HLSS30/v002')
        .filterBounds(AOI)
        .filterDate(START_DATE, END_DATE)
        .map(prep_s30)
        .map(add_kndvi)
    )
    
    hls = hls_l30.merge(hls_s30)
    
    # ================================================================
    # BUILD 16-DAY INTERVALS
    # ================================================================
    target_year = datetime.strptime(START_DATE, "%Y-%m-%d").year
    year_start = ee.Date(f"{target_year}-01-01")

    # Find interval indices whose 16-day windows overlap [START_DATE, END_DATE]
    start_dt = datetime.strptime(START_DATE, "%Y-%m-%d")
    end_dt = datetime.strptime(END_DATE, "%Y-%m-%d")
    y_start_dt = datetime(target_year, 1, 1)

    min_interval = max(0, (start_dt - y_start_dt).days // COMPOSITE_DAYS)
    max_interval = ((end_dt - y_start_dt).days // COMPOSITE_DAYS) + 1
    intervals = ee.List.sequence(min_interval, max_interval - 1)

    # start = ee.Date(START_DATE)
    # end = ee.Date(END_DATE)
    
    # n_days = end.difference(start, 'day')
    # n_intervals = n_days.divide(COMPOSITE_DAYS).ceil()
    # intervals = ee.List.sequence(0, n_intervals.subtract(1))
    
    # ================================================================
    # CREATE 16-DAY COMPOSITES (Memory-Optimized 2-Band Array Sorter)
    # ================================================================
    def composite_16day(n):
        n = ee.Number(n)
        start_date = year_start.advance(n.multiply(COMPOSITE_DAYS), 'day')
        end_date = start_date.advance(COMPOSITE_DAYS, 'day')
    
        subset = hls.filterDate(start_date, end_date)
    
        def prep_array_sort(img):
            inverted_kndvi = ee.Image(1).subtract(img.select(['kNDVI'])).rename('inv_kNDVI')
            return ee.Image.cat([inverted_kndvi, img.select('VZA')])
    
        ranked_subset = subset.map(prep_array_sort).select(['inv_kNDVI', 'VZA'])
        array_2d = ranked_subset.toArray()
    
        image_axis = 0
        band_axis = 1
    
        inv_ndvi_key = array_2d.arraySlice(band_axis, 0, 1)
        payload_data = array_2d
    
        sorted_by_ndvi = payload_data.arraySort(inv_ndvi_key)
        top_two_ndvi = sorted_by_ndvi.arraySlice(image_axis, 0, 2)
    
        vza_key = top_two_ndvi.arraySlice(band_axis, 1, 2)
        nadir_sorted = top_two_ndvi.arraySort(vza_key)
    
        winning_inv_kndvi = nadir_sorted.arrayGet([0, 0])
        winning_kndvi = ee.Image(1).subtract(winning_inv_kndvi)
    
        composite_image = (
            winning_kndvi
            .rename('kNDVI')
            .float()
            .clip(AOI)
            .setDefaultProjection(crs=AUS_ALBERS, scale=30)
        )
    
        return composite_image.set({
            'system:time_start': start_date.millis(),
            'date_string': start_date.format('YYYY_MM_dd')
        })
    
    # ================================================================
    # NATIVE HYBRID EXPORT FUNCTION (Checking local NCI disk)
    # ================================================================
    # This points directly to your NCI storage where the TIFs are downloaded
    NCI_COMPRESSED_DIR = os.path.join(BASE_DIR, 'GEE_HLS_16day_kNDVI_Australia_Native30m_compressed')
    
    if not os.path.exists(NCI_COMPRESSED_DIR):
        os.makedirs(NCI_COMPRESSED_DIR, exist_ok=True)
    
    print("Scanning NCI directory for existing tiles to avoid re-exporting...")
    global_existing_files = [f for f in os.listdir(NCI_COMPRESSED_DIR) if f.endswith(('.tif', '.tiff'))]
    print(f"Scan complete. Found {len(global_existing_files)} true GeoTIFF files on local NCI disk.")
    
    print("Fetching existing Earth Engine tasks to prevent duplicates on restart...")
    try:
        existing_ee_tasks = ee.batch.Task.list()
        active_ee_task_names = set(
            t.status().get('description', '') for t in existing_ee_tasks 
            if t.state in ['READY', 'RUNNING', 'COMPLETED'] and 'HLS_16day_kNDVI' in t.status().get('description', '')
        )
        print(f"Found {len(active_ee_task_names)} existing tasks on Google Earth Engine.")
    except Exception as e:
        print(f"Warning: Could not fetch Earth Engine task list ({e}). Continuing without restart-safe check.")
        active_ee_task_names = set()
    
    def export_native_composite(img, date_string_label):
        export_image = img.select(['kNDVI']).float()
    
        for tile_name, tile_data in GRID_TILES.items():
            file_prefix = f'HLS_16day_kNDVI_30m_{date_string_label}_{tile_name}'
    
            # Check if file already exists locally on NCI
            file_exists = any(f.startswith(file_prefix) for f in global_existing_files)
    
            if file_exists:
                print(f"⏩ Skipping Task: {date_string_label} ({tile_name}) already exists on NCI.")
                continue
    
            # Check if task is already on Earth Engine (Restart-Safe logic)
            if file_prefix in active_ee_task_names:
                print(f"⏩ Skipping Task: {date_string_label} ({tile_name}) is already running or completed on Earth Engine.")
                continue
    
            local_coords = tile_data['coords']
    
            task = ee.batch.Export.image.toDrive(
                image=export_image,
                description=file_prefix,
                folder=EXPORT_FOLDER,
                fileNamePrefix=file_prefix,
                region=local_coords,
                crs=AUS_ALBERS,
                scale=30,
                maxPixels=1e13,
                fileFormat='GeoTIFF',
                shardSize=256,
                fileDimensions=None
            )
            task.start()
            print(f'🚀 GEE Task started for: {date_string_label} (Tile {tile_name})')
    
    # ================================================================
    # BATCH EXPORT LOOP
    # ================================================================
    intervals_client_side = intervals.getInfo()
    python_start_date = datetime.strptime(START_DATE, '%Y-%m-%d')
    python_year_start = datetime(target_year, 1, 1)
    
    def submit_tile_tasks(n_val):
        target_date = python_year_start + timedelta(days=int(n_val) * COMPOSITE_DAYS)
        current_date_string = target_date.strftime('%Y-%m-%d').replace('-', '_')
    
        img = composite_16day(ee.Number(n_val))
        export_native_composite(img, current_date_string)
    
    print(f"Starting task injection for {len(intervals_client_side)} intervals...")
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(submit_tile_tasks, n): n for n in intervals_client_side}
    
        for future in as_completed(futures):
            n_val = futures[future]
            try:
                future.result()
            except Exception as exc:
                print(f'Interval {n_val} generated an exception: {exc}')
    
        print("All jobs dispatched to Earth Engine.")
    
    # ================================================================
# WAIT LOOP: Monitor Earth Engine Tasks
# ================================================================
if not args.no_wait:
    print("Checking Earth Engine tasks...")
    
    while True:
        # Fetch all tasks from the EE server
        tasks = ee.batch.Task.list()
        
        # Filter for tasks that are actively running or queued AND belong to this script's output
        # We check the description to ensure we are only waiting on our HLS tiles
        active_tasks = [
            t for t in tasks 
            if t.state in ['READY', 'RUNNING'] and 'HLS_16day_kNDVI' in t.status().get('description', '')
        ]
        
        if not active_tasks:
            print("All Earth Engine exports have completed!")
            break
            
        if getattr(args, 'wait_once', False):
            print(f"{len(active_tasks)} Earth Engine tasks still running or queued. Exiting with code 99.")
            import sys
            sys.exit(99)
            
        print(f"{len(active_tasks)} Earth Engine tasks still running or queued. Checking again in 5 minutes...")
        time.sleep(300) # Wait 5 minutes before checking again