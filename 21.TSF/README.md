# Time Since Fire (TSF) Update Pipeline (`21.TSF`)

This directory contains the pipeline for incrementally updating and synchronizing the 0.005° Australian Time-Since-Fire (TSF) predictor cube (`TSF_nc_cube_005_Aus_Gaussian_Copula_native_vege.nc`) with the burned area cube (`11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc`).

## Pipeline Overview

After the initial Gaussian-copula baseline month (`2000-11`), each monthly step $t$ follows a deterministic transition rule on land cells:
$$\text{TSF}[t] = \begin{cases} 0 & \text{if burned\_area}[t] = 1 \\ \text{TSF}[t-1] + 1 & \text{otherwise} \end{cases}$$

Because `11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc` can have trailing latency-window months gap-filled by `FEDS_NRT` and later **refilled** by official `VNP64A1` data, the TSF update script both **recomputes any refilled/updated existing months** and **appends any newly added months**.

**Usage:**
Queued automatically by `run_all_pipelines.sh` with `-W depend=afterok:$BA_JOB` whenever `11.MODIS_VIIRS_BA` is updated:
- `latency_gap_fill=false`: runs after `11.MODIS_VIIRS_BA/run_new_pipeline.pbs` completes.
- `latency_gap_fill=true`: runs after `ik6014/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` completes.

---

## Step-by-Step Breakdown

### Step 1: Monthly Recompute & Append (`2_PBS_TSF_monthly_update.sh` $\rightarrow$ `2_TSF_monthly_update.py`)
- **Environment:** Runs on the `normal` queue; activates `/scratch/ey42/ik6014/conda_envs/firedpy` (or falls back to `~/venvs/elevation_env`).
- **Process:**
  1. Verifies month-by-month alignment across the overlapping prefix of `TSF_nc_cube_005_Aus_Gaussian_Copula_native_vege.nc` and `11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc`.
  2. **Lookback & FEDS Refill Check:** Inspects the last `LOOKBACK_CHECK_MONTHS = 6` overlapping months (plus any earlier months from `first_feds_month` onward). If any burned area band in that window changed (for example, when a `FEDS_NRT` gap month is refilled with official `VNP64A1`), it recomputes and overwrites that TSF band in-place and rolls the updated TSF state forward through all subsequent months.
  3. **Append New Months:** Appends any months in the burned area cube beyond the current end of the TSF cube, applying the shared Australian land mask (`utils/landmask_utils.py`, non-land set to `NaN`).
  4. Records `first_feds_month` on the cube metadata if any trailing `FEDS_NRT` bands remain in the burned area cube.
