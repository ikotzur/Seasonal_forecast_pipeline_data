# Lightning Dataset Update Pipeline (`15.Lightning`)

This directory manages the monthly update of the infilled Australian 0.005° lightning predictor cube (`3.Lightning_data_2000_2026_RFS/Llightning_nc_005_Aus_RFS_pipeline.nc`).

## Pipeline Overview

WWLLN lightning observations cover `2004-08` through `2023-05`. Months outside the observed window are deterministically infilled using precomputed trend and seasonal spatial templates stored in `3.Lightning_data_2000_2026_RFS/lightning_infill_ingredients.nc` (OLS linear trend on Australia-wide monthly totals + 12 detrended monthly climatological totals + 12 unit-sum spatial templates rebuilt from the unmasked observed window).

To ensure the lightning predictor is always temporally aligned with the burned area response variable, the lightning cube extends up to the **last month of the Burned Area cube (`11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc`)**.

**Usage:**
Queued automatically by `run_all_pipelines.sh` with `-W depend=afterok:$BA_JOB` in **both** modes:
- `latency_gap_fill=false`: runs after `11.MODIS_VIIRS_BA/run_new_pipeline.pbs` finishes.
- `latency_gap_fill=true`: runs after `ik6014/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` finishes.

---

## Step-by-Step Breakdown

### Step 1: Monthly Infill Append (`3.Lightning_data_2000_2026_RFS/2_PBS_Lightning_monthly_update.sh` $\rightarrow$ `2_Lightning_monthly_update.py`)
- **Environment:** Runs on the `normal` queue; activates `/scratch/ey42/ik6014/conda_envs/firedpy` (or falls back to `~/venvs/elevation_env`).
- **Process:**
  1. Loads `lightning_infill_ingredients.nc` and the shared Australian land mask (`utils/landmask_utils.py`).
  2. Compares the last month of `Llightning_nc_005_Aus_RFS_pipeline.nc` against the last month of `11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc`.
  3. Appends any new month(s) up to the burned area cube's end month (`int16`, non-land masked to `_FillValue = -1`). If already at the burned area cube's end month, logs `"Up to date -- nothing to add."` and exits cleanly.
