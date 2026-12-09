# Fire Ignitions Dataset Update Pipeline (`14.FireIgnitions`)

This directory contains the automated pipeline for updating the monthly 0.005° Australian fire ignitions cube (`Ignitions_monthly_005_Aus.nc`) from official MODIS `MCD64A1` (with automatic VIIRS `VNP64A1` fallback) events via a self-contained local `firedpy` package (`14.FireIgnitions/firedpy/`), as well as integrating near-real-time (NRT) `FEDS` gap-filled months during the satellite publication latency window.

## Pipeline Overview

**Usage:**
Triggered automatically by the master orchestrator (`run_all_pipelines.sh`), which runs `bash run_pipeline.sh` in this directory (and, when `latency_gap_fill=true`, chains the FEDS gap-fill pipeline after `10_PBS_Update_ignitions_monthly_Vfiredpy.sh` finishes).

To run the official FIREDpy update standalone:
```bash
cd /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions
bash run_pipeline.sh
```

---

## Step-by-Step Breakdown (`run_pipeline.sh`)

### Step 1: Determine Years to Run (`get_years_to_run.py`)
- Inspects `Ignitions_monthly_005_Aus.nc` to find the **last official `FIREDpy` month** (via the `last_firedpy_month` attribute, `source` coordinate, or `title`/`description`), ignoring any trailing `FEDS_NRT` latency gap-fill months.
- Outputs `START_YEAR END_YEAR` (including spin-up buffer when near the start of a year).

### Step 2: Download `MCD64A1` / Fallback `VNP64A1` HDF Granules (`download_aus_firedpy.pbs` $\rightarrow$ `download_firedpy.py`)
- Runs on the `copyq` queue (internet-enabled), using the local `14.FireIgnitions/firedpy/` package via `PYTHONPATH`.
- Automatically loads shared project `ey42` NASA Earthdata credentials via `../.credentials/setup_ey42_credentials.sh`.
- Searches NASA CMR (`earthaccess`) for `MCD64A1` (`061`) tiles first. For any `(tile, year, ordinal_day)` not covered by `MCD64A1` (e.g., if `MCD64A1` is delayed or discontinued), `firedpy` automatically falls back to VIIRS `VNP64A1` (`002`): first symlinking matching `VNP64A1` granules from `../11.MODIS_VIIRS_BA/0.Raw_VNP64A1/` (overridable via `VIIRS_RAW_DIR`) to avoid duplicate downloads, and querying Earthdata CMR for any remaining uncovered `VNP64A1` granules.

### Step 3: Build & Append FIREDpy Event Vectors (`process_aus_firedpy.pbs` $\rightarrow$ `firedpy` + `append_firedpy_events.py`)
- Runs on the `normal` queue (16 CPUs, 64 GB RAM), chained via `-W depend=afterok` after Step 2, using `14.FireIgnitions/firedpy/` via `PYTHONPATH`.
- Runs `firedpy` to build per-tile NetCDFs (deduplicating `(year, ordinal_day)` and preferring `MCD64A1` over `VNP64A1` if both exist) and cluster burned pixels into fire events and polygons (`--shape_type gpkg --skip_download`).
- Runs `append_firedpy_events.py` to append newly detected fire events after the previous cutoff date into the master historical GeoPackage (`fired_au_2024_2026_05_2024_to_2026_events.gpkg`).

### Step 4: Update & Refill Monthly Ignitions Cube (`10_PBS_Update_ignitions_monthly_Vfiredpy.sh` $\rightarrow$ `10_Update_ignitions_monthly_local_Vfiredpy.py`)
- Runs on the `normal` queue, chained via `-W depend=afterok` after Step 3.
- Starts at `next_month(last_firedpy_month)` and writes all months up to the latest complete month in the updated GeoPackage (`gpkg_last`):
  - **Refills FEDS Gap Months:** Any month `<= gpkg_last` that was previously gap-filled by `FEDS_NRT` is overwritten in-place with official `FIREDpy` ignition counts.
  - **Retains Newer FEDS Tail:** Any month `> gpkg_last` that is still inside the latency window remains intact as `FEDS_NRT`.
  - **Appends New Months:** Appends any new months beyond the cube's previous end month, applies the Australian land mask (`utils/landmask_utils.py`), and updates `last_firedpy_month`.

### Step 5: Verify Ignitions Cube (`checking_ignitions.pbs` $\rightarrow$ `checking_ignitions.py`)
- Runs on the `normal` queue after Step 4 and writes an updated summary of annual and recent monthly ignition counts to `checking_ignitions.txt`.

---

## Interaction with FEDS Latency Gap-Fill (`latency_gap_fill=true`)
When `run_all_pipelines.sh` is executed with `latency_gap_fill=true`, `/scratch/ey42/ik6014/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` (`merge_ignitions_into_historical.py`) runs **after** Step 4 (`10_PBS_Update_ignitions_monthly_Vfiredpy.sh`) completes. It preserves all official `FIREDpy` months (`<= last_firedpy_month`) and refreshes/appends any newer complete months from FEDS active-fire tracking.
