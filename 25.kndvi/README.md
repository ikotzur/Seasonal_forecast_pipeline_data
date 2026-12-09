# HLS kNDVI & Growth Pulse Metrics Update Pipeline (`25.kndvi`, `26.pulse_magnitude`, `27.time_since_peak`)

This directory contains the self-chaining Gadi PBS pipeline for extracting, downloading, downsampling, and tracking vegetation growth pulses for Australia from Harmonized Landsat Sentinel-2 (HLS) 30m kNDVI composites, updating three 0.005° (~500m) monthly predictor cubes:
- `25.kndvi/kndvi_monthly_005_Aus.nc`
- `26.pulse_magnitude/pulse_magnitude_monthly_005_Aus.nc`
- `27.time_since_peak/time_since_peak_monthly_005_Aus.nc`

## Pipeline Overview & Timestamp Convention

- **Orchestrator:** `25.kndvi/_update_dataset.sh` (invoked automatically by `run_all_pipelines.sh`, or run directly).
- **Timestamp Convention:** The cubes begin in **February 2000 (`2000-02-01`)** (start of the MODIS Terra record) and use month-start (`1MS`) timestamps where `YYYY-MM-01` represents the monthly composite for calendar month `YYYY-MM` (e.g., `2026-10-01` is the October 2026 composite).
- **Shared Credentials:** `submit_0_gee_export.pbs`, `submit_0b_gee_wait.pbs`, and `submit_1_rclone_gdrive_copy_batch.pbs` automatically source `/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.credentials/setup_ey42_credentials.sh`, configuring Google Earth Engine (`hip-cyclist-303802`) and `rclone` (`gdrive:`) for any member of project `ey42`.

**Usage:**
```bash
cd /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi
bash _update_dataset.sh [<START_DATE> <END_DATE> <NCI_PROJECT>]
```
When called without date arguments (as in `run_all_pipelines.sh`), `_update_dataset.sh` inspects the last timestamp in `kndvi_monthly_005_Aus.nc` and queues updates for all complete calendar months up to the end of the previous month. If already up to date through the previous calendar month, it exits cleanly without submitting jobs.

---

## Step-by-Step Breakdown (`scripts/`)

### Step 0: Google Earth Engine Export & Polling (`submit_0_gee_export.pbs` $\rightarrow$ `submit_0b_gee_wait.pbs`)
- **Step 0a (`submit_0_gee_export.pbs` $\rightarrow$ `0_gee_export.py --no-wait`):** Runs on `copyq`. Submits 16-day 30m HLS kNDVI export tasks on Google Earth Engine across the 13 Australian land tiles to Google Drive (`GEE_HLS_16day_kNDVI_Australia_Native30m`).
- **Step 0b (`submit_0b_gee_wait.pbs` $\rightarrow$ `0_gee_export.py --wait-only --wait-once`):** Runs on `copyq` after Step 0a. Polls GEE task status; if tasks are still running on GEE (exit code `99`), it reschedules itself with a 30-minute delay (`qsub -a +30 minutes`). Once all GEE tasks finish (exit code `0`), it automatically submits Steps 1 through 9 below.

### Step 1: Google Drive Synchronization (`submit_1_rclone_gdrive_copy_batch.pbs`)
- Runs on `copyq`. Builds a dynamic `rclone` filter list skipping any 30m `.tif` tiles already present on NCI (in `GEE_HLS_16day_kNDVI_Australia_Native30m` or `GEE_HLS_16day_kNDVI_Australia_Native30m_compressed`) and downloads only new `.tif` files from `gdrive:GEE_HLS_16day_kNDVI_Australia_Native30m`.

### Step 2: Cloud-Optimized GeoTIFF Compression (`submit_2_compress_tifs.pbs` $\rightarrow$ `2_compress_tifs.py`)
- Runs on `normal` (`depend=afterok:$JOB1`). Compresses newly downloaded 30m tiles into `GEE_HLS_16day_kNDVI_Australia_Native30m_compressed/`.

### Step 4: 13-Tile Parallel 30m Interpolation & 500m Monthly Downsampling (`submit_4_process_kndvi_monthly_500m.pbs` $\rightarrow$ `4_process_kndvi_monthly_500m.py`)
- Submitted as 13 parallel jobs (`TILE_INDEX=0..12`, `depend=afterok:$JOB2`).
- Harvests 30m TIFs from a 2-month spin-up buffer forward, performs block-wise linear temporal gap interpolation at 30m, downsamples each 16-day slice to the 0.005° (~500m) master grid via spatial median (`Resampling.med`), interpolates daily (`1D`), aggregates to monthly means (`1MS`), trims off the spin-up buffer, and updates `/scratch/bx16/hls_kndvi/kNDVI_500m_monthly_master_<TILE_ID>.nc`.

### Step 5: 13-Tile Parallel 500m Stateful Pulse Tracking (`submit_5_process_500m_pulse_tracking.pbs` $\rightarrow$ `5_process_500m_pulse_tracking.py`)
- Submitted as 13 parallel jobs (`TILE_INDEX=0..12`, `depend=afterok` on all 13 Step 4 jobs).
- Loads the 500m tile climatological baselines and prior pulse state snapshots, tracks growth pulses forward across the new months to compute monthly `pulse_magnitude` (integrated AUC) and `time_since_peak` (days elapsed since last growth peak), saves updated state snapshots, and writes `/scratch/bx16/hls_kndvi/HLS_Monthly_500m_Pulse_<TILE_ID>.nc`.

### Step 6: Continental Spatial Mosaic Assembly (`submit_6_assemble_500m_spatial_mosaic.pbs` $\rightarrow$ `6_assemble_500m_spatial_mosaic.py`)
- Runs on `normal` (`depend=afterok` on all 13 Step 5 jobs).
- Mosaics all 13 tiles onto the full Australian 0.005° reference grid (`6800 x 9000`), clips to the Australian coastline shapefile (`AUS_2021_AUST_GDA2020.shp`), and exports `Monthly_Yearly_Outputs/HLS_Monthly_500m_{kNDVI,pulse_magnitude,time_since_peak}_update_<YYYYMM>.nc`.

### Step 8: Append to Master Continental Cubes (`submit_8_concat_hls.pbs` $\rightarrow$ `8_concat_hls.py`)
- Runs as a 3-task PBS array job (`-J 1-3`, `depend=afterok:$JOB6`).
- Backs up each master cube to `*.nc.bak`, normalizes `pulse_magnitude`, and appends/updates the new month(s) into:
  - `25.kndvi/kndvi_monthly_005_Aus.nc`
  - `26.pulse_magnitude/pulse_magnitude_monthly_005_Aus.nc`
  - `27.time_since_peak/time_since_peak_monthly_005_Aus.nc`

### Step 9: Inspection Report & Diagnostic Maps (`submit_9_report.pbs` $\rightarrow$ `9_report.py`)
- Runs as a 3-task PBS array job (`-J 1-3`, `depend=afterok:$JOB8`).
- Generates per-timestep statistics (`{kndvi,pulse_magnitude,time_since_peak}_report.txt`) and spatial maps of the newest month (`{kndvi,pulse_magnitude,time_since_peak}_last_month.png`).
