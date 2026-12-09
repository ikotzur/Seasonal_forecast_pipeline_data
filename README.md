# Seasonal Fire Forecast Pipeline — Minimal Code Manual

This directory (`pipeline_code_minimal/`) is a **code-only, minimal distribution** of the master update pipeline (`run_all_pipelines.sh`) for the **25 dynamic predictor NetCDF cubes** used by the Seasonal Fire Forecasting model.

It preserves the exact directory layout of the production pipeline on NCI Gadi while **excluding** all data cubes (`.nc`), intermediate rasters/GeoPackages (`.tif`, `.gpkg`, `.npy`, `.shp`), API credentials (`.credentials/`), Python/conda environments (`.envs/`), logs, reports, and legacy/rebuild scripts.

---

## 1. Repository Layout

```text
pipeline_code_minimal/
├── run_all_pipelines.sh              # Master orchestrator (run from login node)
├── check_cube_dates.py               # Verifies start/end month & band count of all 25 cubes
├── generate_predictor_reports.pbs    # Step 7: diagnostic stats + maps/timeseries
├── generate_predictor_reports.py
├── export_latest_two_months.pbs      # Step 8: slices latest 2 months for transfer
├── export_latest_two_months.py
├── requirements.txt                  # Top-level Python dependencies
├── utils/
│   └── landmask_utils.py             # Shared 0.005° Australian land mask helper
├── 11.MODIS_VIIRS_BA/                # Official MODIS MCD64A1 + VIIRS VNP64A1 burned area
├── 13.AWRA-L/                        # AWRA-L v7 hydrology (7 cubes, direct from /g/data/iu04)
├── 14.FireIgnitions/                 # Official FIREDpy ignitions + custom firedpy/ package
├── 15.Lightning/                     # Infilled monthly lightning (WWLLN + climatology)
├── 21.TSF/                           # Time Since Fire (deterministic roll-forward from BA)
├── 24.ERA5_climate_data/             # ERA5-Land (7 cubes) & ERA5_Wind_MSLP_CAPE/ (4 cubes)
├── 25.kndvi/                         # HLS 30m -> 500m kNDVI, pulse_magnitude, time_since_peak
└── external/
    └── fireatlas/rasterise_outputs/  # FEDS NRT latency gap-fill scripts (used when latency_gap_fill=true)
```

> **Note on `external/fireatlas/rasterise_outputs/`:** In the production NCI deployment, these FEDS latency gap-fill scripts live in a separate directory (`FEDS_DIR` in `run_all_pipelines.sh`, currently `/scratch/ey42/ik6014/fireatlas/rasterise_outputs`). They are bundled under `external/` here so the full code of both execution modes is self-contained.

---

## 2. Prerequisites (Not Included in Minimal Code)

Before executing this code in a target environment, you must supply the following excluded components and update hardcoded NCI paths (`BASE_DIR`, `FEDS_DIR`, conda env paths, `#PBS -P` / `#PBS -l storage` directives) as needed:

### A. External Credentials (excluded)
In production, credentials are stored in `.credentials/` (bootstrapped via `.credentials/setup_ey42_credentials.sh`). To run this pipeline, configure:

| Credential / Key | Expected Location / Env Var | Used By |
| :--- | :--- | :--- |
| **Copernicus CDS API Key** | `CDSAPI_RC` / `~/.cdsapirc` | `24.ERA5_climate_data` & `ERA5_Wind_MSLP_CAPE` |
| **NASA Earthdata Login** | `~/.netrc` (`EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`) | `11.MODIS_VIIRS_BA` & `14.FireIgnitions` |
| **NASA FIRMS REST API Key** | `FIRMS_MAP_KEY` / `~/.firms_map_key` | `external/fireatlas/rasterise_outputs/download_firms_viirs.pbs` |
| **Google Earth Engine OAuth** | `~/.config/earthengine/credentials` | `25.kndvi/scripts/0_gee_export.py` |
| **`rclone` Google Drive OAuth** | `RCLONE_CONFIG` / `~/.config/rclone/rclone.conf` | `25.kndvi/scripts/submit_1_rclone_gdrive_copy_batch.pbs` |

### B. Python Environments & Compute Access (excluded)
- **NCI project access** (when running on Gadi): `ey42` (compute billing, `/scratch/ey42`, `/g/data/ey42`) and `iu04` (required to read `/g/data/iu04` for `13.AWRA-L`).
- **Python environments** (see `requirements.txt`, `14.FireIgnitions/firedpy/requirements.txt`, and `25.kndvi/scripts/requirements.txt`):
  - `firedpy` env: `11.MODIS_VIIRS_BA`, `13.AWRA-L`, `14.FireIgnitions`, `15.Lightning`, `21.TSF`
  - `fireatlas` env: `external/fireatlas/rasterise_outputs` (FEDS gap-fill)
  - `venv_era5` env: `24.ERA5_climate_data` & `ERA5_Wind_MSLP_CAPE`
  - `minicube` env: `25.kndvi`, `generate_predictor_reports.pbs`, `export_latest_two_months.pbs`

### C. Required Reference & Historical Data Files (excluded)
Because this pipeline performs **incremental monthly updates**, it expects the existing historical NetCDF cubes and reference layers to be present in their respective directories:
- Common 0.005° grid & land mask reference: `locations_layer.nc` (6800 lat × 9000 lon, EPSG:4326)
- Historical monthly NetCDF cubes for all 25 dynamic predictors
- Lightning infilling ingredients: `15.Lightning/3.Lightning_data_2000_2026_RFS/lightning_infill_ingredients.nc`
- kNDVI state & baseline files: 30m tile baselines, 500m pulse state arrays (`pulse_state_500m_*.npy`), and Australian coastline shapefile

---

## 3. Execution & Modes (`run_all_pipelines.sh`)

Run from a **Gadi login node** (not inside a compute job). The script sets `umask 002` for group-writable outputs and sends PBS email notifications to the submitting user by default (configurable via `PBS_MAIL_OPTS=ae|abe|n` and optional `PBS_EMAIL`).

### Mode A: Latency Gap-Fill + Official Refill (`latency_gap_fill=true`)
**When to run:** Around the **7th–10th of each month** (1–2 weeks after month end), when ERA5, AWRA-L, and HLS kNDVI are available for month $M-1$, while official NASA `VNP64A1` and `MCD64A1`/`FIREDpy` lag by ~1.5 months.

```bash
bash run_all_pipelines.sh latency_gap_fill=true
# Also accepts: bash run_all_pipelines.sh true  OR  bash run_all_pipelines.sh --latency_gap_fill
```

In a single run, `latency_gap_fill=true` queues a 3-stage PBS `depend=afterok` chain for fire & lightning alongside the independent climate/hydrology/vegetation branches:
1. **Stage 1 (Official Refill):** Runs `14.FireIgnitions/run_pipeline.sh` and `11.MODIS_VIIRS_BA/run_new_pipeline.pbs` to refill any previously FEDS gap-filled month(s) (e.g. $M-2$) with newly published official NASA products. *(Pass `SKIP_OFFICIAL_REFILL=1` to skip Stage 1.)*
2. **Stage 2 (FEDS Latency Gap-Fill):** Checks FIRMS VIIRS CSV coverage (submitting `download_firms_viirs.pbs` on `copyq` if dates are missing), then runs `run_feds_pipeline.pbs` (`depend=afterok` on Stage 1 + FIRMS download) to gap-fill month $M-1$ in both `11.MODIS_VIIRS_BA` and `14.FireIgnitions`.
3. **Stage 3 (`21.TSF` & `15.Lightning`):** Queued with `depend=afterok` after `run_feds_pipeline.pbs` to recompute TSF from any refilled month forward, append new gap-filled month(s), and extend infilled Lightning to the BA end month.

### Mode B: Official Data Only (`latency_gap_fill=false`, Default)
**When to run:** Whenever updating strictly with official satellite products (e.g. ~1.5 months after month end to replace FEDS gap-filled months without adding new FEDS proxy months).

```bash
bash run_all_pipelines.sh
# Or explicitly: bash run_all_pipelines.sh false  OR  bash run_all_pipelines.sh latency_gap_fill=false
```

### Dry-Run Mode & Verification
Preview exact `qsub` commands and PBS dependencies without submitting jobs:
```bash
DRY_RUN=1 bash run_all_pipelines.sh [latency_gap_fill=true|false]
```

After jobs complete, verify date coverage across all 25 cubes:
```bash
python3 check_cube_dates.py
cat check_cube_dates.txt
```

---

## 4. Pipeline Branches & Scripts (25 Dynamic Cubes)

### A. Independent Streams (Submitted Immediately in Parallel)

1. **`13.AWRA-L` (Hydrology — 7 cubes)**
   - **Scripts:** `13.AWRA-L/1_process_awra_direct.pbs` (`normal`, array `-J 1-7`) → `1_process_awra_direct.py`
   - **Process:** Reads AWRA-L v7 daily files directly from `/g/data/iu04/australian-water-outlook/historical/v1/AWRALv7/`, aggregates complete months, regrids to 0.005°, applies the land mask, and appends new months.
   - **Target Cubes:** `13.AWRA-L/2.monthly_cubes/AWRA_{DD,E0,ETOT,QTOT,S0,SD,SS}_monthly_500m.nc`

2. **`24.ERA5_climate_data` (ERA5-Land — 7 cubes)**
   - **Scripts:** `24.ERA5_climate_data/5_PBS_ERA5Land_monthly_update.sh` (`copyq`) → `2.ERA5Land_gap_CDS.py`, `3.ERA5Land_merge_all.py`
   - **Process:** Downloads complete missing months from Copernicus CDS (with dual-cycle 11 UTC + 23 UTC precipitation accumulation fix), regrids, masks, and appends.
   - **Target Cubes:** `24.ERA5_climate_data/era5land_{precip,tmax,tmean,tmin,vp3pm,vp9am,wind}_monthly_005_Aus.nc`

3. **`24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE` (ERA5 Atmospheric — 4 cubes)**
   - **Scripts:** `24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/5_PBS_ERA5_Wind_MSLP_CAPE_monthly_update.sh` (`copyq`) → `2_ERA5_Wind_MSLP_CAPE_gap_CDS.py`, `3_ERA5_Wind_MSLP_CAPE_merge.py`
   - **Process:** Downloads complete missing months from CDS (`reanalysis-era5-single-levels`), regrids, masks, and appends.
   - **Target Cubes:** `24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/era5_{cape_dmax,msl,u10,v10}_monthly_005_Aus.nc`

4. **`25.kndvi`, `26.pulse_magnitude`, `27.time_since_peak` (HLS Vegetation & Pulse Metrics — 3 cubes)**
   - **Orchestrator:** `25.kndvi/_update_dataset.sh` → `25.kndvi/scripts/submit_{0,0b,1,2,4,5,6,8,9}_*.pbs` + `submit_release_holds.pbs`
   - **Process:** Exports 16-day 30m HLS kNDVI tiles via GEE (`0_gee_export.py`), waits via self-rescheduling `submit_0b_gee_wait.pbs`, syncs from Google Drive via `rclone`, compresses to COG (`2_compress_tifs.py`), computes 500m monthly kNDVI (`4_process_kndvi_monthly_500m.py`) and stateful pulse metrics (`5_process_500m_pulse_tracking.py`), mosaics across 13 tiles (`6_assemble_500m_spatial_mosaic.py`), appends to the 3 cubes (`8_concat_hls.py`), generates kNDVI reports (`9_report.py`), and releases PBS holds on Steps 7 & 8 (`submit_release_holds.pbs`).
   - **Target Cubes:** `25.kndvi/kndvi_monthly_005_Aus.nc`, `26.pulse_magnitude/pulse_magnitude_monthly_005_Aus.nc`, `27.time_since_peak/time_since_peak_monthly_005_Aus.nc`

### B. Fire & Lightning Streams (Chained Execution)

5. **`14.FireIgnitions` (Monthly Fire Ignitions — 1 cube)**
   - **Official Scripts:** `14.FireIgnitions/run_pipeline.sh` (`get_years_to_run.py`, `download_aus_firedpy.pbs`/`download_firedpy.py`, `process_aus_firedpy.pbs`/`append_firedpy_events.py`, `10_PBS_Update_ignitions_monthly_Vfiredpy.sh`/`10_Update_ignitions_monthly_local_Vfiredpy.py`, `checking_ignitions.pbs`/`checking_ignitions.py`) using the bundled `14.FireIgnitions/firedpy/` package (includes automatic `MCD64A1` → `VNP64A1` fallback).
   - **FEDS Gap-Fill (`latency_gap_fill=true`):** `external/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` → `run_feds_pipeline.py`, `estimate_feds_ignitions.py`, `rasterise_feds_ignitions_gap_month.py`, `merge_ignitions_into_historical.py`.
   - **Target Cube:** `14.FireIgnitions/Ignitions_monthly_005_Aus.nc`

6. **`11.MODIS_VIIRS_BA` (Monthly Burned Area — 1 cube)**
   - **Official Scripts:** `11.MODIS_VIIRS_BA/run_new_pipeline.pbs` (`copyq`) → `run_new_pipeline.py`, `generic_ba_pipeline.py`, `modis_vnp_common.py`.
   - **FEDS Gap-Fill (`latency_gap_fill=true`):** `external/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` → `run_feds_ingest.py`, `rasterise_feds_ba_gap_month.py`, `merge_feds_into_historical.py`.
   - **Target Cube:** `11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc`

7. **`21.TSF` (Time Since Fire — 1 cube, `depend=afterok:$BA_JOB`)**
   - **Scripts:** `21.TSF/2_PBS_TSF_monthly_update.sh` (`normal`) → `2_TSF_monthly_update.py`
   - **Target Cube:** `21.TSF/TSF_nc_cube_005_Aus_Gaussian_Copula_native_vege.nc`

8. **`15.Lightning` (Infilled Monthly Lightning — 1 cube, `depend=afterok:$BA_JOB`)**
   - **Scripts:** `15.Lightning/3.Lightning_data_2000_2026_RFS/2_PBS_Lightning_monthly_update.sh` (`normal`) → `2_Lightning_monthly_update.py`
   - **Target Cube:** `15.Lightning/3.Lightning_data_2000_2026_RFS/Llightning_nc_005_Aus_RFS_pipeline.nc`

### C. Synchronized Downstream Jobs (Steps 7 & 8)

Both jobs are submitted with `-W depend=afterok:<Branches 1–5>` **and** a PBS user hold (`-h`), which is automatically released by `25.kndvi/scripts/submit_release_holds.pbs` once Step 8 (`8_concat_hls.py`) completes (or released immediately by `run_all_pipelines.sh` if `25.kndvi` is already up to date):

- **Step 7 — Predictor Reports:** `generate_predictor_reports.pbs` → `generate_predictor_reports.py` (13-month stats, spatial map of latest month, and trailing timeseries plots for all 25 cubes).
- **Step 8 — 2-Month Cube Export:** `export_latest_two_months.pbs` → `export_latest_two_months.py` (slices the latest 2 months from all 25 cubes preserving NetCDF4 structure, chunking, compression, and attributes, plus `export_manifest.txt`).

---

## 5. Static Predictors

Static datasets (`0.Lat_Lon_layer`, `1.Elevation`, `2.Slope`, `3.Aspect`, `4.Population`, `5.PowerTransmission`, `6.Railway`, `7.Roads`, `8.Vegetation`, `9.LandForm`, `17.pyroregions`) do not change monthly and are not modified by `run_all_pipelines.sh`.
