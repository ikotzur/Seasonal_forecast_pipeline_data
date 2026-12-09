# MODIS/VIIRS Burned Area Update Pipeline (`11.MODIS_VIIRS_BA`)

This directory manages the download, exact reprojection, and cube assembly for the Australian 0.005° monthly burned area predictor (`MODIS_VNP64A1_BA_005_Aus.nc`).

## Pipeline Overview

The final burned area cube combines two official NASA LP DAAC satellite products with a strict temporal handoff, and supports near-real-time (NRT) latency gap-filling via the FEDS active-fire pipeline during the ~1.5-month VIIRS BA publication latency window:
- **`MCD64A1` v061 (MODIS):** `2000-11` to `2012-02` (frozen; stored in `1.Monthly_nc_MCD64A1/`).
- **`VNP64A1` v002 (VIIRS):** `2012-03` to latest complete published month (stored in `1.Monthly_nc_VNP64A1/`).
- **`FEDS_NRT` (VIIRS Active Fire Proxy, optional latency tail):** Gap-filled months after the latest complete `VNP64A1` month, tagged with `source = "FEDS_NRT"`.

**Downstream dependencies:** Both `21.TSF` and `15.Lightning` depend on `MODIS_VNP64A1_BA_005_Aus.nc` and are queued with `-W depend=afterok:$BA_JOB` by `run_all_pipelines.sh`.

---

## Execution Modes (via `run_all_pipelines.sh`)

1. **Official Refill / Update (`run_new_pipeline.pbs`)**:
   - Executed on the `copyq` queue (requires internet access to NASA LP DAAC).
   - Automatically loads shared project `ey42` NASA Earthdata credentials via `../.credentials/setup_ey42_credentials.sh` and activates `/scratch/ey42/ik6014/conda_envs/firedpy` (or falls back to `~/venvs/elevation_env` + `gdal/3.6.4`).
   - Searches NASA CMR (`earthaccess`) for new `VNP64A1` granules after the latest month in `1.Monthly_nc_VNP64A1/`. A month is only processed once **all 25 Australian tiles** are published.
   - Rebuilds `MODIS_VNP64A1_BA_005_Aus.nc` from the official monthly files:
     - **Refills** any month `<= latest_vnp_month` that was previously gap-filled by `FEDS_NRT` with the official `VNP64A1` data.
     - **Preserves** any newer contiguous `FEDS_NRT` month(s) strictly after `latest_vnp_month` that are still inside the latency window (enforcing the Rule 2 rolling previous-month fuel mask at the official-to-FEDS boundary) so the cube never shrinks backward in time.

2. **Latency Gap-Fill (`latency_gap_fill=true` in `run_all_pipelines.sh`)**:
   - First runs `run_new_pipeline.pbs` to refill any newly available official `VNP64A1` months.
   - Automatically chains `/scratch/ey42/ik6014/fireatlas/rasterise_outputs/run_feds_pipeline.pbs` (`merge_feds_into_historical.py`) via `-W depend=afterok`, which backs up the official cube to `backup/MODIS_VNP64A1_BA_005_Aus.nc`, protects all official `MCD64A1`/`VNP64A1` bands, and appends/refreshes the trailing `FEDS_NRT` latency-gap month(s).

---

## Key Files

| File / Folder | Purpose |
| :--- | :--- |
| `run_new_pipeline.pbs` | PBS `copyq` job script for official `VNP64A1` download, processing, and cube rebuild |
| `run_new_pipeline.py` | Main orchestrator for official download, strict-handoff cube build, and FEDS refill/retention |
| `generic_ba_pipeline.py` | Shared NASA Earthdata (`earthaccess`) downloader and 25-tile completeness checker |
| `modis_vnp_common.py` | Exact `pyproj` sinusoidal-to-WGS84 reprojection onto `0.Lat_Lon_layer/locations_layer.nc` |
| `MODIS_VNP64A1_BA_005_Aus.nc` | Final land-masked burned area cube (`int8`: `1` = burned, `0` = unburned, `-128` = non-land fill; per-band `source` variable) |
| `1.Monthly_nc_MCD64A1/` | Per-month unmasked `MCD64A1` NetCDF files (`BA_YYYY-MM.nc`) |
| `1.Monthly_nc_VNP64A1/` | Per-month unmasked `VNP64A1` NetCDF files (`BA_YYYY-MM.nc`) |
| `Latest_data_availability/` | Utility (`check_latest_ba_availability.py`) to query NASA CMR for the latest published 25/25 tile month |
