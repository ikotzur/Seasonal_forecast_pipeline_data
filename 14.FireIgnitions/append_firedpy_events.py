#!/usr/bin/env python3
"""
append_firedpy_events.py
========================
Appends new fire events from the latest firedpy run to the historical fire events
GeoPackage and CSV table, extending the timeseries of fire events.

Features:
- Identifies the latest ignition date in the base dataset (cutoff date).
- Filters newly produced events strictly after the cutoff date (skipping spin-up overlap).
- Re-indexes event IDs continuously from the base dataset.
- Preserves CRS and all attribute column types.
- Appends both GeoPackage (*_events.gpkg) and CSV table (*_events.csv).
- Handles permission fallbacks gracefully.
"""

import os
import sys
import glob
import argparse
from datetime import datetime
import pandas as pd
import geopandas as gpd

# Ensure PROJ data path is configured for conda environment
if "PROJ_DATA" not in os.environ and os.path.exists("/scratch/ey42/ik6014/conda_envs/firedpy/share/proj"):
    os.environ["PROJ_DATA"] = "/scratch/ey42/ik6014/conda_envs/firedpy/share/proj"


def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def find_file(search_dirs, pattern):
    for d in search_dirs:
        d_exp = os.path.expanduser(d)
        matches = glob.glob(os.path.join(d_exp, pattern))
        if matches:
            return sorted(matches)[-1]
    return None


def get_base_files(base_dir=None):
    search_dirs = []
    if base_dir:
        search_dirs.extend([
            base_dir,
            os.path.join(base_dir, "outputs", "shapefiles"),
            os.path.join(base_dir, "shapefiles")
        ])
    # Known locations in Seasonal_forecast_pipeline_data
    search_dirs.extend([
        "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/firedpy_au_2024_2026_05/firedpy_au_2024_2026_05/outputs/shapefiles",
        "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/firedpy_au_2025_2026_06_30_corefix/firedpy_au_2025_2026_06_30_corefix/outputs/shapefiles",
    ])
    gpkg = find_file(search_dirs, "*_events.gpkg")

    # CSV counterpart
    csv_search_dirs = []
    if gpkg:
        parent = os.path.dirname(gpkg)
        csv_search_dirs.append(os.path.join(os.path.dirname(parent), "tables"))
        csv_search_dirs.append(parent)
    csv = find_file(csv_search_dirs, "*_events.csv")
    return gpkg, csv


def get_new_files(new_dir=None):
    search_dirs = []
    if new_dir:
        search_dirs.extend([
            new_dir,
            os.path.join(new_dir, "outputs", "shapefiles"),
            os.path.join(new_dir, "shapefiles")
        ])
    search_dirs.extend([
        "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/outputs/shapefiles",
        "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/shapefiles",
        os.path.expanduser("~/scratch/firedpy_aus/outputs/shapefiles"),
        "/scratch/ey42/ik6014/firedpy_aus/outputs/shapefiles"
    ])
    gpkg = find_file(search_dirs, "*_events.gpkg")

    csv_search_dirs = []
    if gpkg:
        parent = os.path.dirname(gpkg)
        csv_search_dirs.append(os.path.join(os.path.dirname(parent), "tables"))
        csv_search_dirs.append(parent)
    csv_search_dirs.extend([
        "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/outputs/tables",
        "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/tables",
        os.path.expanduser("~/scratch/firedpy_aus/outputs/tables"),
        "/scratch/ey42/ik6014/firedpy_aus/outputs/tables"
    ])
    csv = find_file(csv_search_dirs, "*_events.csv")
    return gpkg, csv


def append_events(base_gpkg, new_gpkg, base_csv, new_csv, output_dir=None, dry_run=False):
    log("=" * 70)
    log("FIREDpy: Appending new fire events to historical record")
    log("=" * 70)
    log(f"Base GPKG : {base_gpkg}")
    log(f"New GPKG  : {new_gpkg}")
    log(f"Base CSV  : {base_csv}")
    log(f"New CSV   : {new_csv}")

    if not base_gpkg or not os.path.exists(base_gpkg):
        raise FileNotFoundError(f"Base GeoPackage not found: {base_gpkg}")
    if not new_gpkg or not os.path.exists(new_gpkg):
        raise FileNotFoundError(f"New GeoPackage not found: {new_gpkg}")

    log(f"Loading base events from {os.path.basename(base_gpkg)} ...")
    base_gdf = gpd.read_file(base_gpkg)
    base_gdf["ig_date"] = pd.to_datetime(base_gdf["ig_date"])
    base_count = len(base_gdf)
    cutoff_date = base_gdf["ig_date"].max()
    max_id = int(base_gdf["id"].max()) if "id" in base_gdf.columns and len(base_gdf) > 0 else 0
    log(f"  Base dataset: {base_count:,} events; max id={max_id}; latest ignition date={cutoff_date.date()}")

    log(f"Loading new events from {os.path.basename(new_gpkg)} ...")
    new_gdf = gpd.read_file(new_gpkg)
    new_gdf["ig_date"] = pd.to_datetime(new_gdf["ig_date"])
    new_count = len(new_gdf)
    log(f"  New dataset : {new_count:,} events; date range: {new_gdf['ig_date'].min().date()} to {new_gdf['ig_date'].max().date()}")

    # Filter strictly after cutoff date (avoids spin-up duplicates)
    new_events = new_gdf[new_gdf["ig_date"] > cutoff_date].copy()
    num_to_append = len(new_events)
    log(f"  Events to append (ig_date > {cutoff_date.date()}): {num_to_append:,}")

    if num_to_append == 0:
        log("No new events to append. Base dataset is already up-to-date.")
        return

    # Re-index IDs so they are continuous and unique
    new_ids = range(max_id + 1, max_id + 1 + num_to_append)
    new_events["id"] = new_ids

    # Align columns and concatenate
    combined_gdf = gpd.GeoDataFrame(
        pd.concat([base_gdf, new_events], ignore_index=True),
        crs=base_gdf.crs
    )
    log(f"Combined dataset: {len(combined_gdf):,} total events (new date range: {combined_gdf['ig_date'].min().date()} to {combined_gdf['ig_date'].max().date()})")

    # CSV Handling
    combined_csv = None
    if base_csv and os.path.exists(base_csv) and new_csv and os.path.exists(new_csv):
        log(f"Processing CSV tables ...")
        base_df = pd.read_csv(base_csv)
        base_df["ig_date"] = pd.to_datetime(base_df["ig_date"])
        new_df = pd.read_csv(new_csv)
        new_df["ig_date"] = pd.to_datetime(new_df["ig_date"])
        new_df_filtered = new_df[new_df["ig_date"] > cutoff_date].copy()
        if len(new_df_filtered) == num_to_append:
            new_df_filtered["id"] = new_ids
            combined_csv = pd.concat([base_df, new_df_filtered], ignore_index=True)
            log(f"Combined CSV table: {len(combined_csv):,} total rows")
        else:
            log(f"Warning: CSV filtered row count ({len(new_df_filtered)}) differs from GeoPackage ({num_to_append}). Extracting attributes from GeoPackage instead.")
            combined_csv = pd.DataFrame(combined_gdf.drop(columns="geometry", errors="ignore"))

    if dry_run:
        log("DRY RUN: skipping file write.")
        return

    # Determine destination directories
    # Default target filename
    out_name = "fired_au_2024_2026_05_2024_to_2026_events"
    if output_dir:
        dest_shp_dir = os.path.join(output_dir, "outputs", "shapefiles") if "outputs" not in output_dir else os.path.join(output_dir, "shapefiles")
        dest_tbl_dir = os.path.join(output_dir, "outputs", "tables") if "outputs" not in output_dir else os.path.join(output_dir, "tables")
    else:
        dest_shp_dir = os.path.dirname(base_gpkg)
        dest_tbl_dir = os.path.dirname(base_csv) if base_csv else dest_shp_dir

    # Check if target is writable
    def is_writable(path):
        try:
            os.makedirs(path, exist_ok=True)
            test_file = os.path.join(path, ".perm_test")
            with open(test_file, "w") as f:
                f.write("test")
            os.remove(test_file)
            return True
        except Exception:
            return False

    can_write_dest = is_writable(dest_shp_dir)
    target_shp_dir = dest_shp_dir
    target_tbl_dir = dest_tbl_dir

    if not can_write_dest:
        fallback_shp = os.path.expanduser("~/scratch/firedpy_aus/outputs/shapefiles")
        fallback_tbl = os.path.expanduser("~/scratch/firedpy_aus/outputs/tables")
        log(f"WARNING: Destination '{dest_shp_dir}' is not writable. Falling back to '{fallback_shp}'.")
        target_shp_dir = fallback_shp
        target_tbl_dir = fallback_tbl
        os.makedirs(target_shp_dir, exist_ok=True)
        os.makedirs(target_tbl_dir, exist_ok=True)

    out_gpkg_path = os.path.join(target_shp_dir, f"{out_name}.gpkg")
    out_csv_path = os.path.join(target_tbl_dir, f"{out_name}.csv")

    log(f"Writing extended GeoPackage to: {out_gpkg_path} ...")
    combined_gdf.to_file(out_gpkg_path, driver="GPKG")
    log("  GeoPackage write complete.")

    if combined_csv is not None:
        log(f"Writing extended CSV table to: {out_csv_path} ...")
        combined_csv.to_csv(out_csv_path, index=False)
        log("  CSV write complete.")

    # Also keep a copy in ~/scratch/firedpy_aus/outputs/shapefiles if target was another directory
    local_shp = os.path.expanduser("~/scratch/firedpy_aus/outputs/shapefiles")
    if os.path.abspath(target_shp_dir) != os.path.abspath(local_shp):
        try:
            os.makedirs(local_shp, exist_ok=True)
            local_gpkg = os.path.join(local_shp, f"{out_name}.gpkg")
            log(f"Saving copy to local project directory: {local_gpkg} ...")
            combined_gdf.to_file(local_gpkg, driver="GPKG")
        except Exception as e:
            log(f"Note: local copy skipped ({e})")

    log("=" * 70)
    log("Append operation finished successfully.")
    log("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Append new firedpy events to historical dataset.")
    parser.add_argument("--base-dir", default="/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/firedpy_au_2024_2026_05/firedpy_au_2024_2026_05",
                        help="Base directory containing existing fire events.")
    parser.add_argument("--new-dir", default="/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data",
                        help="Directory containing new firedpy output.")
    parser.add_argument("--output-dir", default="/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/0.Raw_data/firedpy_au_2024_2026_05/firedpy_au_2024_2026_05",
                        help="Directory to save the appended GeoPackage and CSV.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and report without writing files.")

    args = parser.parse_args()

    base_gpkg, base_csv = get_base_files(args.base_dir)
    new_gpkg, new_csv = get_new_files(args.new_dir)

    append_events(base_gpkg, new_gpkg, base_csv, new_csv, output_dir=args.output_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
