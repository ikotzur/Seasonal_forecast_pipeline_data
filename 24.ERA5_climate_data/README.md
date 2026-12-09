# ERA5 Climate Data Update Pipeline (`24.ERA5_climate_data`)

This directory contains the pipelines for incrementally updating the **7 ERA5-Land** monthly climate cubes (`24.ERA5_climate_data/`) and the **4 ERA5 atmospheric** monthly climate cubes (`24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/`) on the 0.005° Australian reference grid.

## Pipeline Overview

Both jobs run on the internet-enabled `copyq` PBS queue, downloading only complete months published by the Copernicus Climate Data Store (CDS) since the last interim file and appending land-masked slices to the existing cubes.

**Credentials:**
Both PBS scripts automatically source `/.credentials/setup_ey42_credentials.sh`, which configures `CDSAPI_RC` (and `~/.cdsapirc`) for any member of project `ey42`.

**Usage:**
Submitted automatically in parallel by `run_all_pipelines.sh`, or manually via:
```bash
(cd /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data && qsub 5_PBS_ERA5Land_monthly_update.sh)
(cd /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE && qsub 5_PBS_ERA5_Wind_MSLP_CAPE_monthly_update.sh)
```

---

## Step-by-Step Breakdown

### 1. ERA5-Land Monthly Update (`5_PBS_ERA5Land_monthly_update.sh`)
- **Step 1 — CDS Download & Regrid (`2.ERA5Land_gap_CDS.py`):**
  - Identifies all complete calendar months after the latest month in `interim/{precip,tmax,tmean,tmin,vp3pm,vp9am,wind}/` up to the previous calendar month.
  - Verifies that CDS delivers every day and hour of the month before processing (incomplete months are deleted and retried on the next run).
  - Applies the dual-cycle forecast accumulation fix for precipitation (`sum(11 UTC) + sum(23 UTC)` converted from m to mm), computes monthly `tmean`, `tmax`, `tmin`, `wind`, `vp9am`, and `vp3pm`, and regrids to the 0.005° reference grid (`0.Lat_Lon_layer/locations_layer.nc`).
- **Step 2 — Land-Masked Append (`3.ERA5Land_merge_all.py`):**
  - Appends newly processed interim months to the 7 cubes with Australian land masking (`utils/landmask_utils.py`):
    - `era5land_precip_monthly_005_Aus.nc`
    - `era5land_tmax_monthly_005_Aus.nc`
    - `era5land_tmean_monthly_005_Aus.nc`
    - `era5land_tmin_monthly_005_Aus.nc`
    - `era5land_vp3pm_monthly_005_Aus.nc`
    - `era5land_vp9am_monthly_005_Aus.nc`
    - `era5land_wind_monthly_005_Aus.nc`

### 2. ERA5 Wind, MSLP, and CAPE Monthly Update (`ERA5_Wind_MSLP_CAPE/5_PBS_ERA5_Wind_MSLP_CAPE_monthly_update.sh`)
- **Step 1 — CDS Download & Regrid (`2_ERA5_Wind_MSLP_CAPE_gap_CDS.py`):**
  - Downloads and regrids complete missing months for 10m wind components (`u10`, `v10`), mean sea level pressure (`msl`), and daily-maximum convective available potential energy (`cape_dmax`).
- **Step 2 — Land-Masked Append (`3_ERA5_Wind_MSLP_CAPE_merge.py`):**
  - Appends the new month(s) shared by all 4 variables to the 4 cubes with Australian land masking:
    - `era5_cape_dmax_monthly_005_Aus.nc`
    - `era5_msl_monthly_005_Aus.nc`
    - `era5_u10_monthly_005_Aus.nc`
    - `era5_v10_monthly_005_Aus.nc`
