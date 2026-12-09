#!/usr/bin/env python3
"""
merge_feds_into_historical.py
Safely concatenates the NRT FEDS burned area cube onto the end of the 
historical MODIS/VIIRS burned area cube, excluding any incomplete current month
(or filtering to a user-specified [start_date, end_date] range).
"""

import os
import shutil
import argparse
import xarray as xr
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, date

DEFAULT_HISTORICAL_CUBE = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc"
DEFAULT_FEDS_CUBE = "/scratch/ey42/ik6014/fireatlas/rasterise_outputs/rasters/BA_FEDS_Multimonth.nc"
DEFAULT_LAND_MASK = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer_land_mask.nc"
DEFAULT_OUTPUT_CUBE = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/11.MODIS_VIIRS_BA/MODIS_VNP64A1_BA_005_Aus.nc"
DEFAULT_LIVE_MIRROR = "/scratch/ey42/ik6014/fireatlas/rasterise_outputs/updated_firecast_predictors/MODIS_VNP64A1_BA_005_Aus_LIVE.nc"


def parse_ym(date_str: str | date | None) -> str | None:
    if not date_str:
        return None
    if isinstance(date_str, date):
        return date_str.strftime("%Y-%m")
    date_str = date_str.strip()
    if len(date_str) == 7:
        return date_str
    return datetime.strptime(date_str, "%Y-%m-%d").strftime("%Y-%m")


def merge_burned_area_cubes(
    hist_path: str | Path,
    feds_path: str | Path,
    mask_path: str | Path,
    out_path: str | Path,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    replace_existing: bool = False,
):
    hist_path = Path(hist_path)
    feds_path = Path(feds_path)
    mask_path = Path(mask_path)
    out_path = Path(out_path)

    start_ym = parse_ym(start_date)
    end_ym = parse_ym(end_date)

    print(f"Loading historical cube: {hist_path.name}")
    # Use 'auto' to respect the native file chunks and avoid performance warnings
    hist_ds = xr.open_dataset(hist_path, chunks='auto') 
    
    print(f"Loading FEDS NRT cube: {feds_path.name}")
    feds_ds = xr.open_dataset(feds_path, chunks='auto')
    
    print(f"Loading Land Mask: {mask_path.name}")
    mask_ds = xr.open_dataset(mask_path, chunks='auto')
    is_land = mask_ds['location'] == 1
    
    hist_bands = [str(b) for b in hist_ds['band'].values.tolist()]
    hist_sources = (
        [str(s) for s in hist_ds['source'].values.tolist()]
        if 'source' in hist_ds.variables
        else ["VNP64A1"] * len(hist_bands)
    )
    feds_bands = [str(b) for b in feds_ds['band'].values.tolist()]

    official_hist_bands = {b for b, s in zip(hist_bands, hist_sources) if not s.startswith("FEDS")}
    feds_hist_bands = [b for b, s in zip(hist_bands, hist_sources) if s.startswith("FEDS")]

    print(f"Historical bands (last 5): {list(zip(hist_bands[-5:], hist_sources[-5:]))}")
    print(f"Available FEDS bands: {feds_bands}")

    # Save backup of pure official cube before first FEDS merge
    if not feds_hist_bands and hist_path == Path(DEFAULT_HISTORICAL_CUBE):
        backup_dir = hist_path.parent / "backup"
        backup_path = backup_dir / hist_path.name
        try:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hist_path, backup_path)
            print(f"Backed up official historical cube to {backup_path}")
        except Exception as exc:
            print(f"Note: could not update backup copy ({exc})")
    
    print("Aligning spatial coordinates...")
    feds_ds['lat'] = hist_ds['lat']
    feds_ds['lon'] = hist_ds['lon']
    is_land['lat'] = hist_ds['lat']
    is_land['lon'] = hist_ds['lon']
    
    current_ym = datetime.now().strftime("%Y-%m")
    max_ym = end_ym if end_ym is not None else current_ym

    candidate_bands = []
    for b in feds_bands:
        if start_ym is not None and b < start_ym:
            continue
        if end_ym is not None:
            if b > end_ym:
                continue
        else:
            if b >= current_ym:
                continue
        candidate_bands.append(b)

    if replace_existing:
        new_bands = candidate_bands
        kept_hist_bands = [b for b in hist_bands if b not in new_bands]
        if len(kept_hist_bands) != len(hist_bands):
            print(f"Replacing {len(hist_bands) - len(kept_hist_bands)} overlapping historical month(s) with FEDS.")
            hist_ds = hist_ds.sel(band=kept_hist_bands)
    else:
        # Never overwrite official MCD64A1/VNP64A1 bands, but refresh any existing FEDS bands in candidate_bands
        new_bands = [b for b in candidate_bands if b not in official_hist_bands]
        kept_hist_bands = [b for b in hist_bands if b not in new_bands]
        if len(kept_hist_bands) != len(hist_bands):
            refreshed = [b for b in hist_bands if b in new_bands]
            print(f"Refreshing {len(refreshed)} existing FEDS gap-filled month(s): {refreshed}")
            hist_ds = hist_ds.sel(band=kept_hist_bands)
    
    if not new_bands:
        print(f"\nNo new completed bands to append (upper bound is {max_ym}).")
        hist_ds.close()
        feds_ds.close()
        mask_ds.close()
        return
        
    print(f"\nExtracting FEDS bands to merge: {new_bands}")
    feds_ds_filtered = feds_ds.sel(band=new_bands)
    
    print("Applying ocean mask to FEDS data...")
    fill_value = np.int8(-128) 
    feds_ds_filtered['burned_area'] = feds_ds_filtered['burned_area'].where(is_land, fill_value).astype(np.int8)
    
    feds_ds_filtered['source'] = xr.DataArray(
        ["FEDS_NRT"] * len(new_bands), 
        dims=["band"],
        coords={"band": new_bands}
    )
    
    # Evaluate the small NRT slice into memory to break the massive Dask graph before concatenating
    print("Evaluating NRT data into memory to prevent Dask bottlenecks...")
    feds_ds_filtered = feds_ds_filtered.compute()
    
    print("Concatenating datasets...")
    combined_ds = xr.concat([hist_ds, feds_ds_filtered], dim="band", join="exact")
    combined_ds = combined_ds.sortby("band")
    
    combined_ds.attrs = hist_ds.attrs.copy()
    existing_desc = str(combined_ds.attrs.get("description", "")).split(" | Appended ")[0]
    all_feds_bands = [
        str(b) for b, s in zip(combined_ds['band'].values.tolist(), combined_ds['source'].values.tolist())
        if str(s).startswith("FEDS")
    ]
    if all_feds_bands:
        combined_ds.attrs["description"] = (
            existing_desc
            + f" | Appended {len(all_feds_bands)} NRT FEDS month(s) ({all_feds_bands[0]} to {all_feds_bands[-1]})."
        )
    else:
        combined_ds.attrs["description"] = existing_desc
    
    print(f"\nSaving merged cube to {out_path}...")
    encoding = {
        "burned_area": {
            "zlib": True, 
            "complevel": 5, 
            "dtype": "int8", 
            "_FillValue": fill_value
        }
    }
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    
    if tmp_path.exists():
        tmp_path.unlink()
        
    combined_ds.to_netcdf(tmp_path, encoding=encoding, engine='h5netcdf')
    final_first = str(combined_ds['band'].values[0])
    final_last = str(combined_ds['band'].values[-1])
    final_count = len(combined_ds['band'].values)
    combined_ds.close()
    hist_ds.close()
    feds_ds.close()
    mask_ds.close()

    tmp_path.replace(out_path)

    # Also keep updated_firecast_predictors/*_LIVE.nc in sync if writing to main pipeline path
    live_mirror = Path(DEFAULT_LIVE_MIRROR)
    if out_path.resolve() != live_mirror.resolve():
        try:
            live_mirror.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, live_mirror)
            print(f"Synced copy to {live_mirror}")
        except Exception as exc:
            print(f"Note: could not sync mirror copy to {live_mirror} ({exc})")
    
    print("Merge complete! Final cube range:")
    print(f"  {final_first} -> {final_last}")
    print(f"  Total bands: {final_count}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge FEDS burned area NetCDF cube into historical MODIS/VIIRS burned area cube."
    )
    parser.add_argument(
        "--start-date",
        default=os.environ.get("START_DATE"),
        help="Start date (YYYY-MM-DD or YYYY-MM) for FEDS bands to include.",
    )
    parser.add_argument(
        "--end-date",
        default=os.environ.get("END_DATE"),
        help="End date (YYYY-MM-DD or YYYY-MM) for FEDS bands to include.",
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="Replace overlapping months in historical cube with FEDS months instead of skipping them.",
    )
    parser.add_argument(
        "--hist-path",
        default=os.environ.get("BURNED_AREA_HIST_NC", DEFAULT_HISTORICAL_CUBE),
        help=f"Historical BA cube path (default: {DEFAULT_HISTORICAL_CUBE}).",
    )
    parser.add_argument(
        "--feds-path",
        default=os.environ.get("BA_FEDS_OUT_PATH", DEFAULT_FEDS_CUBE),
        help=f"FEDS BA cube path (default: {DEFAULT_FEDS_CUBE}).",
    )
    parser.add_argument(
        "--mask-path",
        default=os.environ.get("LAND_MASK_NC", DEFAULT_LAND_MASK),
        help=f"Australian land mask NetCDF path (default: {DEFAULT_LAND_MASK}).",
    )
    parser.add_argument(
        "--out-path",
        default=os.environ.get("BA_LIVE_OUT_PATH", DEFAULT_OUTPUT_CUBE),
        help=f"Merged output NetCDF path (default: {DEFAULT_OUTPUT_CUBE}).",
    )
    return parser


if __name__ == "__main__":
    from dask.distributed import Client, LocalCluster
    
    args = build_parser().parse_args()
    n_workers = int(os.environ.get('PBS_NCPUS', 1))
    dask_tmp_dir = os.environ.get('PBS_JOBFS', '/tmp')
    
    cluster = LocalCluster(
        n_workers=n_workers, 
        threads_per_worker=1, 
        memory_limit='auto',
        local_directory=dask_tmp_dir 
    )
    client = Client(cluster)
    print(f"Dask Dashboard link: {client.dashboard_link}")

    try:
        merge_burned_area_cubes(
            hist_path=args.hist_path,
            feds_path=args.feds_path,
            mask_path=args.mask_path,
            out_path=args.out_path,
            start_date=args.start_date,
            end_date=args.end_date,
            replace_existing=args.replace_existing,
        )
    finally:
        client.close()
        cluster.close()
