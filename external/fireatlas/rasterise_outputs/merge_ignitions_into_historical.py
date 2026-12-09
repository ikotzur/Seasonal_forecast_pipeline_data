#!/usr/bin/env python3
"""
merge_ignitions_into_historical.py
Safely concatenates the NRT FEDS ignitions cube onto the end of the 
historical FIREDpy ignitions cube, dropping incomplete current months
(or filtering to a user-specified [start_date, end_date] range)
and strictly applying the standard Australian land mask.
"""

import os
import shutil
import argparse
import netCDF4 as nc4
import xarray as xr
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, date

DEFAULT_HISTORICAL_CUBE = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/Ignitions_monthly_005_Aus.nc"
DEFAULT_FEDS_CUBE = "/scratch/ey42/ik6014/fireatlas/rasterise_outputs/rasters/Igntions_FEDS_Multimonth.nc"
DEFAULT_LAND_MASK = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer_land_mask.nc"
DEFAULT_OUTPUT_CUBE = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/Ignitions_monthly_005_Aus.nc"
DEFAULT_LIVE_MIRROR = "/scratch/ey42/ik6014/fireatlas/rasterise_outputs/updated_firecast_predictors/Ignitions_monthly_005_Aus_LIVE.nc"


def parse_month_dt64(date_str: str | date | None) -> np.datetime64 | None:
    if not date_str:
        return None
    if isinstance(date_str, date):
        ym = date_str.strftime("%Y-%m")
    else:
        date_str = date_str.strip()
        ym = date_str if len(date_str) == 7 else datetime.strptime(date_str, "%Y-%m-%d").strftime("%Y-%m")
    return np.datetime64(f"{ym}-01")


def merge_ignition_cubes(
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

    start_month = parse_month_dt64(start_date)
    end_month = parse_month_dt64(end_date)

    print(f"Loading historical cube: {hist_path.name}")
    # Check whether we can do a fast in-place netCDF4 append/update (seconds instead of hours)
    in_place_eligible = False
    if out_path.resolve() == hist_path.resolve() and hist_path.exists():
        with nc4.Dataset(str(hist_path), "r") as nc_chk:
            if "time" in nc_chk.dimensions and nc_chk.dimensions["time"].isunlimited():
                in_place_eligible = True

    if in_place_eligible:
        print(f"Loading FEDS NRT cube: {feds_path.name}")
        feds_ds = xr.open_dataset(feds_path)
        if 'band' in feds_ds.dims:
            feds_ds = feds_ds.rename_dims({'band': 'time'}).rename_vars({'band': 'time'})
        feds_ds['time'] = pd.to_datetime(feds_ds['time'].values + '-01')
        for old_name in ['burned_area', 'ignitions']:
            if old_name in feds_ds.data_vars:
                feds_ds = feds_ds.rename_vars({old_name: 'ignition'})

        print(f"Loading Land Mask: {mask_path.name}")
        with nc4.Dataset(str(mask_path), "r") as mask_nc:
            is_land = np.asarray(mask_nc.variables['location'][:]) == 1

        with nc4.Dataset(str(hist_path), "r") as nc_r:
            vt = nc_r.variables["time"]
            cal = getattr(vt, "calendar", "gregorian")
            hist_dts = nc4.num2date(vt[:], vt.units, cal)
            hist_ym_list = [f"{d.year}-{d.month:02d}" for d in hist_dts]
            hist_times = np.array([np.datetime64(f"{ym}-01") for ym in hist_ym_list])
            hist_ym_to_idx = {ym: idx for idx, ym in enumerate(hist_ym_list)}
            hist_attrs = {k: nc_r.getncattr(k) for k in nc_r.ncattrs()}
            hist_shape = nc_r.variables["ignition"].shape[1:]

        if feds_ds['ignition'].shape[1:] != hist_shape or is_land.shape != hist_shape:
            feds_ds.close()
            raise ValueError(
                f"Spatial shape mismatch: hist={hist_shape}, feds={feds_ds['ignition'].shape[1:]}, mask={is_land.shape}"
            )

        last_firedpy_ym = str(hist_attrs.get("last_firedpy_month", "")).strip()
        if last_firedpy_ym not in hist_ym_list:
            desc_str = str(hist_attrs.get("description", ""))
            title_str = str(hist_attrs.get("title", ""))
            if "FEDS" in desc_str and " to " in title_str:
                cand = title_str.split(" to ")[-1].strip()[:7]
                if cand in hist_ym_list:
                    last_firedpy_ym = cand
        if last_firedpy_ym not in hist_ym_list:
            last_firedpy_ym = hist_ym_list[-1]
        last_firedpy_dt64 = np.datetime64(f"{last_firedpy_ym}-01")
        official_hist_times = set(hist_times[hist_times <= last_firedpy_dt64])

        feds_times = feds_ds['time'].values
        current_month = np.datetime64(datetime.now().strftime('%Y-%m-01'))
        candidate_times = []
        for t in feds_times:
            if start_month is not None and t < start_month:
                continue
            if end_month is not None:
                if t > end_month:
                    continue
            else:
                if t >= current_month:
                    continue
            candidate_times.append(t)

        if replace_existing:
            new_times = sorted(candidate_times)
        else:
            new_times = sorted(t for t in candidate_times if t not in official_hist_times)

        if not new_times:
            bound_label = end_month if end_month is not None else current_month
            print(f"\nNo new completed months to append (upper bound is {bound_label}).")
            feds_ds.close()
            return

        # Verify all new_times either overwrite an existing slot or append after hist_times[-1]
        max_hist_time = hist_times[-1]
        can_append_inplace = all(
            (pd.to_datetime(t).strftime("%Y-%m") in hist_ym_to_idx) or (t > max_hist_time)
            for t in new_times
        )
        if can_append_inplace:
            print(f"\nUpdating {len(new_times)} month(s) in-place via netCDF4: {[pd.to_datetime(t).strftime('%Y-%m') for t in new_times]}")
            with nc4.Dataset(str(hist_path), "a") as nc_w:
                vt = nc_w.variables["time"]
                vi = nc_w.variables["ignition"]
                v_src = nc_w.variables["source"] if "source" in nc_w.variables else None
                cal = getattr(vt, "calendar", "gregorian")
                next_idx = len(vt)
                for t in new_times:
                    ym = pd.to_datetime(t).strftime("%Y-%m")
                    if ym in hist_ym_to_idx:
                        idx = hist_ym_to_idx[ym]
                        action = "refreshed"
                    else:
                        idx = next_idx
                        next_idx += 1
                        action = "appended"
                    arr = feds_ds['ignition'].sel(time=t).values.astype(np.float64)
                    arr = np.where(is_land, arr, np.nan)
                    vi[idx, :, :] = arr
                    vt[idx] = nc4.date2num(datetime(int(ym[:4]), int(ym[5:7]), 1), vt.units, cal)
                    if v_src is not None:
                        v_src[idx] = "FEDS_NRT"
                    n_land = int(np.nansum(arr > 0))
                    print(f"  {ym}: band {idx} ({action}) -- {n_land:,} land ignition cells")

                final_dts = nc4.num2date(vt[:], vt.units, cal)
                combined_ym = [f"{d.year}-{d.month:02d}" for d in final_dts]
                first_ym_str = combined_ym[0]
                last_ym_str = combined_ym[-1]
                total_steps = len(combined_ym)

                nc_w.last_firedpy_month = last_firedpy_ym
                feds_ym = [m for m in combined_ym if m > last_firedpy_ym]
                existing_desc = str(hist_attrs.get("description", "")).split(" | Appended ")[0]
                if feds_ym:
                    nc_w.description = (
                        existing_desc
                        + f" | Appended {len(feds_ym)} NRT FEDS ignition month(s) ({feds_ym[0]} to {feds_ym[-1]})."
                    )
                elif existing_desc:
                    nc_w.description = existing_desc
                elif "description" in nc_w.ncattrs():
                    nc_w.delncattr("description")

            feds_ds.close()

            live_mirror = Path(DEFAULT_LIVE_MIRROR)
            if out_path.resolve() == Path(DEFAULT_OUTPUT_CUBE).resolve() and out_path.resolve() != live_mirror.resolve():
                try:
                    live_mirror.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(out_path, live_mirror)
                    print(f"Synced copy to {live_mirror}")
                except Exception as exc:
                    print(f"Note: could not sync mirror copy to {live_mirror} ({exc})")

            print("Merge complete! Final cube range:")
            print(f"  {first_ym_str} -> {last_ym_str} (official FIREDpy through {last_firedpy_ym})")
            print(f"  Total time steps: {total_steps}")
            return

        feds_ds.close()

    # Fallback full-rewrite path (used when out_path != hist_path, time is not unlimited, or non-trailing months are dropped)
    hist_ds = xr.open_dataset(hist_path, chunks='auto') 
    
    print(f"Loading FEDS NRT cube: {feds_path.name}")
    # Use the same chunking strategy
    feds_ds = xr.open_dataset(feds_path, chunks={'band': 1})
    
    print(f"Loading Land Mask: {mask_path.name}")
    mask_ds = xr.open_dataset(mask_path, chunks='auto')
    # The mask variable is 'location' where 1 = land, NaN = ocean
    is_land = mask_ds['location'] == 1

    # --- ALIGN DIMENSIONS AND VARIABLES ---
    if 'band' in feds_ds.dims:
        feds_ds = feds_ds.rename_dims({'band': 'time'}).rename_vars({'band': 'time'})
        
    feds_ds['time'] = pd.to_datetime(feds_ds['time'].values + '-01')
    
    for old_name in ['burned_area', 'ignitions']:
        if old_name in feds_ds.data_vars:
            feds_ds = feds_ds.rename_vars({old_name: 'ignition'})
            
    feds_ds['ignition'] = feds_ds['ignition'].astype(np.float64)
    
    hist_times = hist_ds['time'].values
    time_encoding = hist_ds['time'].encoding.copy()
    feds_times = feds_ds['time'].values

    # Determine the last official FIREDpy month in hist_ds so official months are protected
    # while previously gap-filled FEDS months can be refreshed or extended.
    hist_ym_list = [pd.to_datetime(t).strftime("%Y-%m") for t in hist_times]
    last_firedpy_ym = str(hist_ds.attrs.get("last_firedpy_month", "")).strip()
    if last_firedpy_ym not in hist_ym_list:
        desc_str = str(hist_ds.attrs.get("description", ""))
        title_str = str(hist_ds.attrs.get("title", ""))
        if "FEDS" in desc_str and " to " in title_str:
            cand = title_str.split(" to ")[-1].strip()[:7]
            if cand in hist_ym_list:
                last_firedpy_ym = cand
    if last_firedpy_ym not in hist_ym_list:
        last_firedpy_ym = hist_ym_list[-1]
    last_firedpy_dt64 = np.datetime64(f"{last_firedpy_ym}-01")
    official_hist_times = set(hist_times[hist_times <= last_firedpy_dt64])
    
    # --- FIX SPATIAL ALIGNMENT (Prevents 3.5GB Outer Join Explosion) ---
    # Floating point precision can differ between the rasters. 
    # Force the FEDS coordinates and the mask coordinates to perfectly match historical.
    print("Aligning spatial coordinates...")
    feds_ds['lat'] = hist_ds['lat']
    feds_ds['lon'] = hist_ds['lon']
    is_land['lat'] = hist_ds['lat']
    is_land['lon'] = hist_ds['lon']
    
    # --- DEDUPLICATION & INCOMPLETE MONTH FILTER ---
    current_month = np.datetime64(datetime.now().strftime('%Y-%m-01'))

    candidate_times = []
    for t in feds_times:
        if start_month is not None and t < start_month:
            continue
        if end_month is not None:
            if t > end_month:
                continue
        else:
            if t >= current_month:
                continue
        candidate_times.append(t)

    if replace_existing:
        new_times = candidate_times
        kept_hist_times = [t for t in hist_times if t not in new_times]
        if len(kept_hist_times) != len(hist_times):
            print(f"Replacing {len(hist_times) - len(kept_hist_times)} overlapping historical month(s) with FEDS.")
            hist_ds = hist_ds.sel(time=kept_hist_times)
    else:
        # Never overwrite official FIREDpy months (<= last_firedpy_dt64), but refresh any existing FEDS months in candidate_times
        new_times = [t for t in candidate_times if t not in official_hist_times]
        kept_hist_times = [t for t in hist_times if t not in new_times]
        if len(kept_hist_times) != len(hist_times):
            refreshed = [pd.to_datetime(t).strftime("%Y-%m") for t in hist_times if t in new_times]
            print(f"Refreshing {len(refreshed)} existing FEDS gap-filled ignition month(s): {refreshed}")
            hist_ds = hist_ds.sel(time=kept_hist_times)
    
    if not new_times:
        bound_label = end_month if end_month is not None else current_month
        print(f"\nNo new completed months to append (upper bound is {bound_label}).")
        hist_ds.close()
        feds_ds.close()
        mask_ds.close()
        return
        
    print(f"\nExtracting FEDS months to merge: {new_times}")
    feds_ds_filtered = feds_ds.sel(time=new_times)
    
    # --- APPLY OCEAN MASK ---
    print("Applying ocean mask to FEDS ignitions...")
    fill_value = np.nan
    feds_ds_filtered['ignition'] = feds_ds_filtered['ignition'].where(is_land, fill_value).astype(np.float64)

    if 'source' in hist_ds.data_vars:
        feds_ds_filtered['source'] = xr.DataArray(
            ["FEDS_NRT"] * len(new_times), 
            dims=["time"],
            coords={"time": new_times}
        )
    
    print("Concatenating datasets along 'time' dimension...")
    # join='exact' ensures it will crash instantly if spatial alignment fails,
    # rather than creating a massive Cartesian product that crashes the node.
    combined_ds = xr.concat([hist_ds, feds_ds_filtered], dim="time", join="exact")
    combined_ds = combined_ds.sortby("time")
    
    combined_ds.attrs = hist_ds.attrs.copy()
    combined_ds.attrs["last_firedpy_month"] = last_firedpy_ym
    combined_ym = [pd.to_datetime(t).strftime("%Y-%m") for t in combined_ds['time'].values]
    feds_ym = [m for m in combined_ym if m > last_firedpy_ym]
    existing_desc = str(combined_ds.attrs.get("description", "")).split(" | Appended ")[0]
    if feds_ym:
        combined_ds.attrs["description"] = (
            existing_desc
            + f" | Appended {len(feds_ym)} NRT FEDS ignition month(s) ({feds_ym[0]} to {feds_ym[-1]})."
        )
    elif existing_desc:
        combined_ds.attrs["description"] = existing_desc
    elif "description" in combined_ds.attrs:
        del combined_ds.attrs["description"]
    
    print(f"\nSaving merged cube to {out_path}...")
    encoding = {
        "ignition": {
            "zlib": True, 
            "complevel": 5, 
            "_FillValue": np.nan
        },
        "time": {
            "units": time_encoding.get("units", "days since 2000-01-01"),
            "calendar": time_encoding.get("calendar", "gregorian"),
            "dtype": "float64",
        },
    }
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    
    if tmp_path.exists():
        tmp_path.unlink()
        
    # Use h5netcdf engine for stable parallel writes
    combined_ds.to_netcdf(tmp_path, encoding=encoding, engine='h5netcdf', unlimited_dims=['time'])
    first_ym_str = pd.to_datetime(combined_ds['time'].values[0]).strftime('%Y-%m')
    last_ym_str = pd.to_datetime(combined_ds['time'].values[-1]).strftime('%Y-%m')
    total_steps = len(combined_ds['time'].values)
    combined_ds.close()
    hist_ds.close()
    feds_ds.close()
    mask_ds.close()

    tmp_path.replace(out_path)

    # Also keep updated_firecast_predictors/*_LIVE.nc in sync if writing to main pipeline path
    live_mirror = Path(DEFAULT_LIVE_MIRROR)
    if out_path.resolve() == Path(DEFAULT_OUTPUT_CUBE).resolve() and out_path.resolve() != live_mirror.resolve():
        try:
            live_mirror.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, live_mirror)
            print(f"Synced copy to {live_mirror}")
        except Exception as exc:
            print(f"Note: could not sync mirror copy to {live_mirror} ({exc})")
    
    print("Merge complete! Final cube range:")
    print(f"  {first_ym_str} -> {last_ym_str} (official FIREDpy through {last_firedpy_ym})")
    print(f"  Total time steps: {total_steps}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge FEDS derived ignitions NetCDF cube into historical FIREDpy ignitions cube."
    )
    parser.add_argument(
        "--start-date",
        default=os.environ.get("START_DATE"),
        help="Start date (YYYY-MM-DD or YYYY-MM) for FEDS months to include.",
    )
    parser.add_argument(
        "--end-date",
        default=os.environ.get("END_DATE"),
        help="End date (YYYY-MM-DD or YYYY-MM) for FEDS months to include.",
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="Replace overlapping months in historical cube with FEDS months instead of skipping them.",
    )
    parser.add_argument(
        "--hist-path",
        default=os.environ.get("IGN_HIST_NC", DEFAULT_HISTORICAL_CUBE),
        help=f"Historical ignitions cube path (default: {DEFAULT_HISTORICAL_CUBE}).",
    )
    parser.add_argument(
        "--feds-path",
        default=os.environ.get("IGN_FEDS_OUT_PATH", DEFAULT_FEDS_CUBE),
        help=f"FEDS ignitions cube path (default: {DEFAULT_FEDS_CUBE}).",
    )
    parser.add_argument(
        "--mask-path",
        default=os.environ.get("LAND_MASK_NC", DEFAULT_LAND_MASK),
        help=f"Australian land mask NetCDF path (default: {DEFAULT_LAND_MASK}).",
    )
    parser.add_argument(
        "--out-path",
        default=os.environ.get("IGN_LIVE_OUT_PATH", DEFAULT_OUTPUT_CUBE),
        help=f"Merged output NetCDF path (default: {DEFAULT_OUTPUT_CUBE}).",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    merge_ignition_cubes(
        hist_path=args.hist_path,
        feds_path=args.feds_path,
        mask_path=args.mask_path,
        out_path=args.out_path,
        start_date=args.start_date,
        end_date=args.end_date,
        replace_existing=args.replace_existing,
    )
