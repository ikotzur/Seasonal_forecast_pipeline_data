# AWRA-L Dataset Update Pipeline (`13.AWRA-L`)

This directory contains the pipeline for directly accessing and processing the Australian Water Resources Assessment Landscape model (AWRA-L v7) dataset into 7 monthly 0.005° predictor cubes.

## Pipeline Overview

The pipeline runs as a 7-task PBS array job (`-J 1-7`) on the `normal` queue that reads daily AWRA-L v7 NetCDF files directly from the NCI `/g/data/iu04` replica (`/g/data/iu04/australian-water-outlook/historical/v1/AWRALv7/`), requiring no separate download step.

**Usage:**
Submitted automatically by the master orchestrator (`run_all_pipelines.sh`), or manually via:
```bash
cd /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/13.AWRA-L
qsub 1_process_awra_direct.pbs
```

---

## Step-by-Step Breakdown

### Step 1: Direct Processing & Incremental Append (`1_process_awra_direct.pbs` $\rightarrow$ `1_process_awra_direct.py`)
- **Environment:** Automatically activates `/scratch/ey42/ik6014/conda_envs/firedpy` (or falls back to `~/venvs/elevation_env`).
- **Completeness Check:** Inspects the raw daily files (`<var>_YYYY.nc`) across all 7 variables (`s0`, `sd`, `ss`, `qtot`, `etot`, `e0`, `dd`) to determine the latest complete calendar month shared by all 7 variables.
- **Incremental Update:** For each variable, compares the existing cube in `2.monthly_cubes/` against the latest complete month in `/g/data/iu04`, computes monthly means for any new complete months, regrids to the 0.005° reference grid (`0.Lat_Lon_layer/locations_layer.nc`) using KD-tree nearest-neighbour matching with uniform reference land masking (`utils/landmask_utils.py`), and appends the new band(s) in-place.

## Output Cubes (`2.monthly_cubes/`)
- `AWRA_DD_monthly_500m.nc` (Deep Drainage)
- `AWRA_E0_monthly_500m.nc` (Potential Evapotranspiration)
- `AWRA_ETOT_monthly_500m.nc` (Actual Evapotranspiration)
- `AWRA_QTOT_monthly_500m.nc` (Runoff)
- `AWRA_S0_monthly_500m.nc` (Upper Soil Moisture)
- `AWRA_SD_monthly_500m.nc` (Deep Soil Moisture)
- `AWRA_SS_monthly_500m.nc` (Lower Soil Moisture)
