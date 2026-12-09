#!/usr/bin/env python3
"""
Standalone script to rasterize FEDS active fire perimeters (GeoParquet)
onto a reference NetCDF grid, splitting multi-month data into separate 
bands within a 3D xarray dataset. Applies a rolling previous-month fuel 
mask to prevent double counting across months.

Requirements: geopandas, pyarrow, xarray, rasterio, numpy, shapely
"""

import os
import argparse
from datetime import datetime, date, timedelta
from pathlib import Path

CONDA_PROJ_PATH = "/scratch/ey42/ik6014/conda_envs/fireatlas/share/proj"
if os.path.isdir(CONDA_PROJ_PATH):
    os.environ["PROJ_DATA"] = CONDA_PROJ_PATH
    os.environ["PROJ_LIB"] = CONDA_PROJ_PATH

import geopandas as gpd
import pandas as pd
import xarray as xr
import numpy as np
from rasterio import features
from rasterio import Affine
from shapely import force_2d

REPO_ROOT = Path("/scratch/ey42/ik6014/fireatlas")
DEFAULT_FEDS_OUTPUT_ROOT = REPO_ROOT / "data" / "FEDSoutput-v3" / "Australia"
DEFAULT_REF_GRID = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer.nc")
DEFAULT_OUT_PATH = REPO_ROOT / "rasterise_outputs" / "rasters" / "BA_FEDS_Multimonth.nc"
DEFAULT_BURNED_AREA = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc")


def parse_date(date_str: str | None) -> date | None:
    if not date_str:
        return None
    date_str = date_str.strip()
    if len(date_str) == 7:
        return datetime.strptime(date_str + "-01", "%Y-%m-%d").date()
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def resolve_allfires_path(
    feds_path: Path | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    feds_output_root: Path = DEFAULT_FEDS_OUTPUT_ROOT,
) -> Path:
    """Locate the appropriate allfires_*.parq file for the requested date range."""
    if feds_path is not None:
        feds_path = Path(feds_path)
        if not feds_path.exists():
            raise FileNotFoundError(f"Specified allfires file does not exist: {feds_path}")
        return feds_path

    candidate_dirs = []
    if start_date is not None:
        candidate_dirs.append(feds_output_root / str(start_date.year))
    if end_date is not None and (start_date is None or end_date.year != start_date.year):
        candidate_dirs.append(feds_output_root / str(end_date.year))
    if not candidate_dirs and feds_output_root.exists():
        candidate_dirs = sorted(p for p in feds_output_root.iterdir() if p.is_dir())

    if end_date is not None:
        next_day = end_date + timedelta(days=1)
        candidate_names = [
            f"allfires_{end_date.strftime('%Y%m%d')}_PM.parq",
            f"allfires_{end_date.strftime('%Y%m%d')}_AM.parq",
            f"allfires_{next_day.strftime('%Y%m%d')}_AM.parq",
        ]
        for d in candidate_dirs:
            for name in candidate_names:
                p = d / name
                if p.exists():
                    return p

    all_matches = []
    for d in candidate_dirs:
        if d.exists():
            all_matches.extend(d.glob("allfires_*.parq"))
    if not all_matches and feds_output_root.exists():
        all_matches = list(feds_output_root.glob("**/allfires_*.parq"))

    if not all_matches:
        raise FileNotFoundError(f"No allfires_*.parq files found in {feds_output_root}")

    latest = max(all_matches, key=lambda p: p.stat().st_mtime)
    print(f"Resolved latest allfires file: {latest}")
    return latest


def rasterize_feds_gap_month(
    feds_parquet_path: str | Path,
    reference_grid_nc: str | Path,
    output_nc_path: str | Path,
    prev_month_nc: str | Path = None,
    land_mask: np.ndarray = None,
    fill_value: int = -128,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
):
    """
    Rasterizes a multi-month FEDS GeoParquet vector file to match a reference grid.
    Applies a rolling previous-month fuel mask to prevent double counting across months.
    Optionally filters output bands to [start_date, end_date].
    """
    feds_parquet_path = Path(feds_parquet_path)
    reference_grid_nc = Path(reference_grid_nc)
    output_nc_path = Path(output_nc_path)
    if isinstance(start_date, str):
        start_date = parse_date(start_date)
    if isinstance(end_date, str):
        end_date = parse_date(end_date)

    # ---------------------------------------------------------
    # 1. Load Reference Grid
    # ---------------------------------------------------------
    print(f"Loading reference grid from {reference_grid_nc}")
    with xr.open_dataset(reference_grid_nc) as ref_ds:
        lats = ref_ds["lat"].values
        lons = ref_ds["lon"].values

    TARGET_CRS = "EPSG:4326" 

    # ---------------------------------------------------------
    # 2. Vector CRS Validation & Reprojection
    # ---------------------------------------------------------
    print(f"Loading FEDS perimeters from {feds_parquet_path}")
    gdf = gpd.read_parquet(feds_parquet_path)
    
    if gdf.crs is None:
        raise ValueError("FEDS vector data has no CRS defined. Cannot guarantee alignment.")
        
    if gdf.crs != TARGET_CRS:
        print(f"CRS Mismatch detected. Reprojecting FEDS data from {gdf.crs} to {TARGET_CRS}")
        gdf = gdf.to_crs(TARGET_CRS)
    else:
        print(f"Vector CRS verified: {gdf.crs}")

    # Ensure geometries are 2D
    gdf.geometry = gdf.geometry.apply(force_2d)

    # ---------------------------------------------------------
    # 3. Extract Months & Group Geometries
    # ---------------------------------------------------------
    # FireAtlas typically stores start time in 't_st' as "[YYYY, M, D, 'AM/PM']" or datetime
    time_col = 't_st' if 't_st' in gdf.columns else ('t_ed' if 't_ed' in gdf.columns else None)
    
    if time_col:
        extracted = gdf[time_col].astype(str).str.extract(r'\[?(\d{4})[,\-]\s*(\d{1,2})')
        gdf['month_label'] = extracted[0] + '-' + extracted[1].str.zfill(2)
    else:
        print("Warning: No 't_st' or 't_ed' column found. Defaulting to 'unknown'.")
        gdf['month_label'] = 'unknown'

    available_months = sorted(m for m in gdf['month_label'].dropna().unique() if m != 'unknown')
    print(f"Found {len(available_months)} discrete month(s) in FEDS data: {available_months}")

    start_ym = start_date.strftime("%Y-%m") if start_date else (available_months[0] if available_months else None)
    end_ym = end_date.strftime("%Y-%m") if end_date else (available_months[-1] if available_months else None)

    if start_ym and end_ym:
        target_months = pd.period_range(start_ym, end_ym, freq="M").strftime("%Y-%m").tolist()
    else:
        target_months = available_months

    # Include any earlier spin-up months in FEDS so the rolling mask is warm before start_ym
    spinup_months = [m for m in available_months if start_ym and m < start_ym]
    all_process_months = spinup_months + target_months
    print(f"Target output month(s) ({len(target_months)}): {target_months}")
    if spinup_months:
        print(f"Spin-up month(s) used for rolling fuel mask only: {spinup_months}")

    # ---------------------------------------------------------
    # 4. Construct Affine Transform & Rolling Memory Mask
    # ---------------------------------------------------------
    res_x = (lons[-1] - lons[0]) / (len(lons) - 1)
    res_y = (lats[-1] - lats[0]) / (len(lats) - 1)
    
    affine_transform = (
        Affine.translation(lons[0] - (res_x / 2), lats[0] - (res_y / 2)) 
        * Affine.scale(res_x, res_y)
    )

    current_memory_mask = None

    if prev_month_nc and Path(prev_month_nc).exists():
        print(f"Loading initial historical fuel mask from {prev_month_nc}")
        with xr.open_dataset(prev_month_nc) as prev_ds:
            if not np.allclose(prev_ds["lat"].values, lats) or not np.allclose(prev_ds["lon"].values, lons):
                raise ValueError("Grid Mismatch between reference grid and prev_month_nc.")
            
            hist_bands = [str(b) for b in prev_ds["band"].values]
            first_ym = all_process_months[0] if all_process_months else None
            prev_ym = (
                (pd.Period(first_ym, freq="M") - 1).strftime("%Y-%m")
                if first_ym and first_ym != "unknown"
                else None
            )
            if prev_ym and prev_ym in hist_bands:
                current_memory_mask = prev_ds["burned_area"].sel(band=prev_ym).values > 0
                seed_label = prev_ym
            else:
                current_memory_mask = prev_ds["burned_area"].isel(band=-1).values > 0
                seed_label = hist_bands[-1] if hist_bands else "band=-1"
            print(f"  Historical mask loaded from {seed_label}: {current_memory_mask.sum():,} burned pixels.")

    # ---------------------------------------------------------
    # 5. Rasterize Chronologically
    # ---------------------------------------------------------
    raster_arrays = []

    for month in all_process_months:
        print(f"Rasterizing FEDS polygons for {month}...")
        month_gdf = gdf[gdf['month_label'] == month]
        
        if len(month_gdf) > 0:
            month_raster = features.rasterize(
                shapes=((geom, 1) for geom in month_gdf.geometry if geom is not None and not geom.is_empty),
                out_shape=(len(lats), len(lons)),
                transform=affine_transform,
                fill=0,
                dtype='int8'
            )
        else:
            month_raster = np.zeros((len(lats), len(lons)), dtype='int8')

        # Apply rolling memory mask to eliminate prior burns
        if current_memory_mask is not None:
            month_raster[current_memory_mask] = 0
            
        # Apply spatial land mask
        if land_mask is not None:
            month_raster[~land_mask] = fill_value
            
        if month in target_months:
            raster_arrays.append(month_raster)
        
        # Update the memory mask FOR THE NEXT MONTH iteration
        if current_memory_mask is not None:
            current_memory_mask = current_memory_mask | (month_raster > 0)
        else:
            current_memory_mask = (month_raster > 0)
            
        print(f"  {month} burned pixels processed. Memory mask expanded to {current_memory_mask.sum():,} pixels.")

    # ---------------------------------------------------------
    # 6. Export to 3D NetCDF
    # ---------------------------------------------------------
    print(f"Exporting 3D cube to {output_nc_path}")
    output_nc_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Stack the 2D arrays into a 3D array (band, lat, lon)
    stacked_rasters = np.stack(raster_arrays)
    
    ds_out = xr.Dataset(
        {"burned_area": (("band", "lat", "lon"), stacked_rasters)},
        coords={
            "band": target_months,
            "lat": lats, 
            "lon": lons
        }
    )
    
    ds_out["burned_area"].attrs = {
        "_FillValue": fill_value,
        "description": "FEDS NRT Active Fire converted to Burned Area proxy",
        "source": str(feds_parquet_path.name),
        "crs": TARGET_CRS
    }
    
    ds_out.to_netcdf(output_nc_path, encoding={"burned_area": {"zlib": True, "complevel": 5}})
    print(f"Done. Saved cube with bands: {ds_out['band'].values}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rasterize FEDS fire perimeters to 0.05 deg monthly NetCDF cube with rolling BA mask."
    )
    parser.add_argument(
        "--start-date",
        default=os.environ.get("START_DATE"),
        help="Start date (YYYY-MM-DD or YYYY-MM), e.g. 2025-09-01.",
    )
    parser.add_argument(
        "--end-date",
        default=os.environ.get("END_DATE"),
        help="End date (YYYY-MM-DD or YYYY-MM), e.g. 2026-09-30.",
    )
    parser.add_argument(
        "--feds-path",
        type=Path,
        default=os.environ.get("FEDS_PARQ_PATH"),
        help="Path to allfires_<YYYYMMDD>_<AM|PM>.parq (auto-detected from dates if omitted).",
    )
    parser.add_argument(
        "--ref-grid",
        type=Path,
        default=Path(os.environ.get("REF_GRID", DEFAULT_REF_GRID)),
        help=f"Reference NetCDF grid path (default: {DEFAULT_REF_GRID}).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(os.environ.get("BA_FEDS_OUT_PATH", DEFAULT_OUT_PATH)),
        help=f"Output NetCDF path (default: {DEFAULT_OUT_PATH}).",
    )
    parser.add_argument(
        "--prev-month-nc",
        type=Path,
        default=Path(os.environ.get("BURNED_AREA_HIST_NC", DEFAULT_BURNED_AREA)),
        help=f"Historical VIIRS burned area NetCDF for initial mask (default: {DEFAULT_BURNED_AREA}).",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    s_date = parse_date(args.start_date)
    e_date = parse_date(args.end_date)
    feds_path = resolve_allfires_path(
        feds_path=args.feds_path,
        start_date=s_date,
        end_date=e_date,
    )
    rasterize_feds_gap_month(
        feds_parquet_path=feds_path,
        reference_grid_nc=args.ref_grid,
        output_nc_path=args.output_path,
        prev_month_nc=args.prev_month_nc,
        start_date=s_date,
        end_date=e_date,
    )
