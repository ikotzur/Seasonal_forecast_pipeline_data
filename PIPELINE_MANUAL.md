# Seasonal Fire Forecast Pipeline - Master Update Manual

This manual details the architecture, execution modes, credentials, and internal steps for running the master update pipeline (`run_all_pipelines.sh`) for the **25 dynamic predictor NetCDF cubes** in `/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data`.

A visual flowchart of the pipeline is available in this directory:
- [pipeline_flowchart.png](pipeline_flowchart.png)

---

## 1. Execution & Modes (`run_all_pipelines.sh`)

The entire update is orchestrated from a **Gadi login node** via `run_all_pipelines.sh`.

### Mode A: Latency Gap-Fill + Official Refill (`latency_gap_fill=true`)
**When to run:** Around the **7th–10th of each month** (1–2 weeks after month end). 
At this time, ERA5, AWRA-L, and HLS kNDVI are available for the previous month ($M-1$), while official NASA VIIRS Burned Area (`VNP64A1`) and MODIS (`MCD64A1`/`FIREDpy`) have a ~1.5-month latency (so month $M-2$ has just become available in official NASA products, while month $M-1$ is inside the latency window).

```bash
cd /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data
bash run_all_pipelines.sh latency_gap_fill=true
# Also accepts: bash run_all_pipelines.sh true  OR  bash run_all_pipelines.sh --latency_gap_fill
```

In a **single run**, `latency_gap_fill=true` automatically queues a 3-stage PBS `depend=afterok` chain for the fire & lightning datasets alongside the independent climate/hydrology/vegetation jobs:
1. **Stage 1 (Official Refill):** Runs `14.FireIgnitions/run_pipeline.sh` and `11.MODIS_VIIRS_BA/run_new_pipeline.pbs` to refill any previously FEDS gap-filled month(s) (e.g. month $M-2$) that now have official NASA `MCD64A1`/`FIREDpy` and `VNP64A1` data. *(Pass `SKIP_OFFICIAL_REFILL=1` to skip Stage 1 if official refill was already run.)*
2. **Stage 2 (FEDS Latency Gap-Fill):** Automatically checks `/scratch/ey42/ik6014/fireatlas/data/viirs_firm/` for missing FIRMS VIIRS dates (submitting `download_firms_viirs.pbs` on `copyq` only if new dates are needed), and queues `run_feds_pipeline.pbs` with `-W depend=afterok` on Stage 1 (and the FIRMS download) to gap-fill month $M-1$ in both `11.MODIS_VIIRS_BA` and `14.FireIgnitions`.
3. **Stage 3 (`21.TSF` & `15.Lightning`):** Queued with `-W depend=afterok` after `run_feds_pipeline.pbs` to recompute TSF from any refilled official month forward, append the newly gap-filled month(s), and extend infilled Lightning to the BA end month.

---

### Mode B: Official Data Only (`latency_gap_fill=false`, Default)
**When to run:** Whenever you want to update using **only official satellite products** (e.g., ~1.5 months after month end to replace FEDS gap-filled months with official `VNP64A1` and `FIREDpy` without adding new FEDS proxy months).

```bash
cd /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data
bash run_all_pipelines.sh
# Or explicitly: bash run_all_pipelines.sh false  OR  bash run_all_pipelines.sh latency_gap_fill=false
```

---

### Dry-Run Mode & Cube Date Verification
To preview the exact `qsub` commands and dependency chains without submitting any jobs:
```bash
DRY_RUN=1 bash run_all_pipelines.sh [latency_gap_fill=true|false]
```

After jobs complete, verify the start/end month and band count of all 25 dynamic cubes:
```bash
python3 check_cube_dates.py
cat check_cube_dates.txt
```

---

## 2. Shared Project `ey42` Credentials & Environments

All external API keys and OAuth tokens required by the pipeline are stored in `/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.credentials/` (group `ey42`, mode `2750`) and are automatically bootstrapped for any `ey42` member via `.credentials/setup_ey42_credentials.sh`:

| Credential / Key | Shared Path in `.credentials/` | Used By |
| :--- | :--- | :--- |
| **Copernicus CDS API Key** | `cdsapirc` (`CDSAPI_RC` / `~/.cdsapirc`) | `24.ERA5_climate_data` & `ERA5_Wind_MSLP_CAPE` |
| **NASA Earthdata Login** | `netrc` (`~/.netrc`, `EARTHDATA_USERNAME`/`PASSWORD`) | `11.MODIS_VIIRS_BA` & `14.FireIgnitions` |
| **NASA FIRMS REST API Key** | `firms_map_key` (`FIRMS_MAP_KEY` / `~/.firms_map_key`) | `ik6014/fireatlas/rasterise_outputs/download_firms_viirs.pbs` |
| **Google Earth Engine OAuth** | `earthengine_credentials` (`~/.config/earthengine/credentials`) | `25.kndvi/scripts/0_gee_export.py` (`hip-cyclist-303802`) |
| **`rclone` Google Drive OAuth** | `rclone.conf` (`RCLONE_CONFIG` / `~/.config/rclone/rclone.conf`) | `25.kndvi/scripts/submit_1_rclone_gdrive_copy_batch.pbs` |

Shared Python environments on `/scratch`:
- `/scratch/ey42/ik6014/conda_envs/firedpy` (`11.MODIS_VIIRS_BA`, `13.AWRA-L`, `14.FireIgnitions`, `15.Lightning`, `21.TSF`)
- `/scratch/ey42/ik6014/conda_envs/fireatlas` (`ik6014/fireatlas/rasterise_outputs` FEDS pipeline)
- `/scratch/ey42/aw1142/venv_era5` (`24.ERA5_climate_data`)
- `/scratch/bx16/miniforge3/envs/minicube` (`25.kndvi`)

---

## 3. Pipeline Branches & Output Cubes (25 Dynamic Cubes)

### A. Independent Streams (Submitted Immediately in Parallel)

1. **`13.AWRA-L` (Hydrology — 7 cubes)**
   - **Job:** `13.AWRA-L/1_process_awra_direct.pbs` (`normal` queue, PBS array `-J 1-7`)
   - **Process:** Reads AWRA-L v7 daily files directly from `/g/data/iu04/australian-water-outlook/historical/v1/AWRALv7/`, aggregates complete months, regrids to 0.005° (`locations_layer.nc`), applies the Australian land mask, and appends new months.
   - **Outputs:** `13.AWRA-L/2.monthly_cubes/AWRA_{DD,E0,ETOT,QTOT,S0,SD,SS}_monthly_500m.nc`

2. **`24.ERA5_climate_data` (ERA5-Land — 7 cubes)**
   - **Job:** `24.ERA5_climate_data/5_PBS_ERA5Land_monthly_update.sh` (`copyq`)
   - **Process:** `2.ERA5Land_gap_CDS.py` downloads complete missing months from Copernicus CDS (using the dual-cycle 11 UTC + 23 UTC precipitation accumulation fix), and `3.ERA5Land_merge_all.py` appends land-masked months to the 7 cubes.
   - **Outputs:** `24.ERA5_climate_data/era5land_{precip,tmax,tmean,tmin,vp3pm,vp9am,wind}_monthly_005_Aus.nc`

3. **`24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE` (ERA5 Atmospheric — 4 cubes)**
   - **Job:** `24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/5_PBS_ERA5_Wind_MSLP_CAPE_monthly_update.sh` (`copyq`)
   - **Process:** `2_ERA5_Wind_MSLP_CAPE_gap_CDS.py` downloads complete missing months from CDS, and `3_ERA5_Wind_MSLP_CAPE_merge.py` appends land-masked months to the 4 cubes.
   - **Outputs:** `24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/era5_{cape_dmax,msl,u10,v10}_monthly_005_Aus.nc`

4. **`25.kndvi`, `26.pulse_magnitude`, `27.time_since_peak` (HLS Vegetation & Pulse Metrics — 3 cubes)**
   - **Orchestrator:** `25.kndvi/_update_dataset.sh` (internally chains Steps `0a` $\rightarrow$ `0b` $\rightarrow$ `1` $\rightarrow$ `2` $\rightarrow$ `4` $\rightarrow$ `5` $\rightarrow$ `6` $\rightarrow$ `8` $\rightarrow$ `9`)
   - **Process:** Exports 16-day 30m HLS kNDVI tiles from Google Earth Engine to Google Drive, syncs via `rclone`, compresses to COG, interpolates and downsamples 13 tiles to 500m monthly kNDVI, tracks stateful growth pulses (`pulse_magnitude` and `time_since_peak`), assembles continental Australia mosaics, and appends new months to the 3 master cubes.
   - **Outputs:** `25.kndvi/kndvi_monthly_005_Aus.nc`, `26.pulse_magnitude/pulse_magnitude_monthly_005_Aus.nc`, `27.time_since_peak/time_since_peak_monthly_005_Aus.nc`

---

### B. Fire & Lightning Streams (Chained Execution)

5. **`14.FireIgnitions` (Monthly Fire Ignitions — 1 cube)**
   - **Official Pipeline:** `14.FireIgnitions/run_pipeline.sh` (`download_aus_firedpy.pbs` $\rightarrow$ `process_aus_firedpy.pbs` + `append_firedpy_events.py` $\rightarrow$ `10_PBS_Update_ignitions_monthly_Vfiredpy.sh` $\rightarrow$ `checking_ignitions.pbs`). Tracks `last_firedpy_month` so official FIREDpy updates automatically refill any months previously gap-filled by FEDS.
   - **FEDS Latency Gap-Fill (`latency_gap_fill=true`):** `ik6014/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` (`merge_ignitions_into_historical.py`) appends/refreshes trailing `FEDS_NRT` months after `last_firedpy_month`.
   - **Output:** `14.FireIgnitions/Ignitions_monthly_005_Aus.nc`

6. **`11.MODIS_VIIRS_BA` (Monthly Burned Area — 1 cube)**
   - **Official Pipeline:** `11.MODIS_VIIRS_BA/run_new_pipeline.pbs` (`copyq`). Uses frozen `MCD64A1` (`2000-11..2012-02`) and `VNP64A1` v002 (`2012-03..present`). Automatically refills any `FEDS_NRT` bands `<= latest_vnp_month` with official `VNP64A1` while retaining any newer trailing `FEDS_NRT` bands still in the latency window.
   - **FEDS Latency Gap-Fill (`latency_gap_fill=true`):** `ik6014/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` (`merge_feds_into_historical.py`) appends/refreshes trailing `FEDS_NRT` bands (`source="FEDS_NRT"`).
   - **Output:** `11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc`

7. **`21.TSF` (Time Since Fire — 1 cube, `depend=afterok:$BA_JOB`)**
   - **Job:** `21.TSF/2_PBS_TSF_monthly_update.sh` (`normal` queue)
   - **Process:** `2_TSF_monthly_update.py` checks a trailing lookback window (`LOOKBACK_CHECK_MONTHS = 6`) and any months from `first_feds_month` onward against `MODIS_VNP64A1_BA_005_Aus.nc`. If any BA month was refilled (e.g. `FEDS_NRT` $\rightarrow$ `VNP64A1`) or updated, it recomputes TSF from that month forward and appends any newly added BA months.
   - **Output:** `21.TSF/TSF_nc_cube_005_Aus_Gaussian_Copula_native_vege.nc`

8. **`15.Lightning` (Infilled Monthly Lightning — 1 cube, `depend=afterok:$BA_JOB`)**
   - **Job:** `15.Lightning/3.Lightning_data_2000_2026_RFS/2_PBS_Lightning_monthly_update.sh` (`normal` queue)
   - **Process:** `2_Lightning_monthly_update.py` uses `lightning_infill_ingredients.nc` to append land-masked infilled lightning months up to the last month of `MODIS_VNP64A1_BA_005_Aus.nc`.
   - **Output:** `15.Lightning/3.Lightning_data_2000_2026_RFS/Llightning_nc_005_Aus_RFS_pipeline.nc`

---

## 4. Static Predictors
Static datasets (`0.Lat_Lon_layer`, `1.Elevation`, `2.Slope`, `3.Aspect`, `4.Population`, `5.PowerTransmission`, `6.Railway`, `7.Roads`, `8.Vegetation`, `9.LandForm`, `17.pyroregions`) do not change monthly and are not modified by `run_all_pipelines.sh`.
