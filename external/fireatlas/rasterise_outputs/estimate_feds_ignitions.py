#!/usr/bin/env python3
"""
estimate_feds_ignitions.py

Standalone Gadi script replacing notebooks/estimate_ignitions.ipynb (Step 2):
Estimates one ignition point per FEDS fire from allpixels_<YYYYMMDD>_<AM|PM>.csv
by taking the centroid (in EPSG:3577, reprojected back to EPSG:4326) of the
initial active fire pixels detected at each fire's earliest overpass timestamp.
"""

import os
import argparse
from datetime import datetime, date, timedelta
from pathlib import Path

# Set PROJ environment variables before importing geospatial libraries
CONDA_PROJ_PATH = "/scratch/ey42/ik6014/conda_envs/fireatlas/share/proj"
if os.path.isdir(CONDA_PROJ_PATH):
    os.environ["PROJ_DATA"] = CONDA_PROJ_PATH
    os.environ["PROJ_LIB"] = CONDA_PROJ_PATH

import pandas as pd
import geopandas as gpd

REPO_ROOT = Path("/scratch/ey42/ik6014/fireatlas")
DEFAULT_FEDS_OUTPUT_ROOT = REPO_ROOT / "data" / "FEDSoutput-v3" / "Australia"
DEFAULT_IGNITIONS_DIR = REPO_ROOT / "data" / "derived_ignitions"


def parse_date(date_str: str | None) -> date | None:
    if not date_str:
        return None
    date_str = date_str.strip()
    if len(date_str) == 7:
        return datetime.strptime(date_str + "-01", "%Y-%m-%d").date()
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def resolve_allpixels_path(
    allpixels_path: Path | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    feds_output_root: Path = DEFAULT_FEDS_OUTPUT_ROOT,
) -> Path:
    """Locate the appropriate allpixels_*.csv file for the requested date range."""
    if allpixels_path is not None:
        allpixels_path = Path(allpixels_path)
        if not allpixels_path.exists():
            raise FileNotFoundError(f"Specified allpixels file does not exist: {allpixels_path}")
        return allpixels_path

    candidate_dirs = []
    if start_date is not None:
        candidate_dirs.append(feds_output_root / str(start_date.year))
    if end_date is not None and (start_date is None or end_date.year != start_date.year):
        candidate_dirs.append(feds_output_root / str(end_date.year))
    if not candidate_dirs:
        candidate_dirs = sorted(p for p in feds_output_root.iterdir() if p.is_dir())

    if end_date is not None:
        next_day = end_date + timedelta(days=1)
        candidate_names = [
            f"allpixels_{end_date.strftime('%Y%m%d')}_PM.csv",
            f"allpixels_{end_date.strftime('%Y%m%d')}_AM.csv",
            f"allpixels_{next_day.strftime('%Y%m%d')}_AM.csv",
        ]
        for d in candidate_dirs:
            for name in candidate_names:
                p = d / name
                if p.exists():
                    return p

    # Fallback: latest modified allpixels_*.csv under candidate_dirs or feds_output_root
    all_matches = []
    for d in candidate_dirs:
        if d.exists():
            all_matches.extend(d.glob("allpixels_*.csv"))
    if not all_matches and feds_output_root.exists():
        all_matches = list(feds_output_root.glob("**/allpixels_*.csv"))

    if not all_matches:
        raise FileNotFoundError(f"No allpixels_*.csv files found in {feds_output_root}")

    latest = max(all_matches, key=lambda p: p.stat().st_mtime)
    print(f"Resolved latest allpixels file: {latest}")
    return latest


def estimate_ignitions(
    allpixels_path: str | Path,
    output_parquet_path: str | Path | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> Path:
    """
    Compute ignition centroids from FEDS allpixels CSV and write GeoParquet.
    """
    allpixels_path = Path(allpixels_path)
    if output_parquet_path is None:
        output_parquet_path = DEFAULT_IGNITIONS_DIR / f"derived_ignitions_{allpixels_path.stem}.parq"
    else:
        output_parquet_path = Path(output_parquet_path)

    print(f"Loading FEDS pixels from {allpixels_path}...")
    df = pd.read_csv(allpixels_path, low_memory=False)
    if "fid" in df.columns:
        df = df[df["fid"] >= 0].copy()

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["Lon"], df["Lat"]),
        crs="EPSG:4326",
    )

    # 1. Ensure datetime is a proper timestamp
    gdf["datetime"] = pd.to_datetime(gdf["datetime"])

    # 2. Keep all initial pixels matching the earliest detection timestamp per fire (fid)
    min_dt_per_fid = gdf.groupby("fid")["datetime"].transform("min")
    ignpixels_gdf = gdf[gdf["datetime"] == min_dt_per_fid]
    print(f"  Total pixels: {len(gdf):,} | Initial overpass pixels: {len(ignpixels_gdf):,}")

    # 3. Dissolve initial points per fid in Australian Albers (EPSG:3577) and take centroid
    avg_ign_gdf = ignpixels_gdf.to_crs("EPSG:3577").dissolve(by="fid").reset_index()
    avg_ign_gdf["geometry"] = avg_ign_gdf.geometry.centroid
    avg_ign_gdf = avg_ign_gdf.to_crs("EPSG:4326")

    # 4. Filter ignitions to requested output date range if provided
    if start_date is not None:
        avg_ign_gdf = avg_ign_gdf[avg_ign_gdf["datetime"].dt.date >= start_date]
    if end_date is not None:
        avg_ign_gdf = avg_ign_gdf[avg_ign_gdf["datetime"].dt.date <= end_date]

    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    avg_ign_gdf.to_parquet(output_parquet_path)
    print(f"Saved {len(avg_ign_gdf):,} derived fire ignitions to {output_parquet_path}")
    return output_parquet_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate fire ignition centroids from FEDS allpixels CSV output."
    )
    parser.add_argument(
        "--start-date",
        default=os.environ.get("START_DATE"),
        help="Start date (YYYY-MM-DD), e.g. 2025-09-01.",
    )
    parser.add_argument(
        "--end-date",
        default=os.environ.get("END_DATE"),
        help="End date (YYYY-MM-DD), e.g. 2026-09-30.",
    )
    parser.add_argument(
        "--allpixels-path",
        type=Path,
        default=os.environ.get("ALLPIXELS_PATH"),
        help="Explicit path to allpixels_<YYYYMMDD>_<AM|PM>.csv (auto-detected from dates if omitted).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=os.environ.get("IGNITIONS_PARQ_PATH"),
        help="Explicit output GeoParquet path (default: data/derived_ignitions/derived_ignitions_<allpixels_stem>.parq).",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    s_date = parse_date(args.start_date)
    e_date = parse_date(args.end_date)
    resolved_pixels = resolve_allpixels_path(
        allpixels_path=args.allpixels_path,
        start_date=s_date,
        end_date=e_date,
    )
    estimate_ignitions(
        allpixels_path=resolved_pixels,
        output_parquet_path=args.output_path,
        start_date=s_date,
        end_date=e_date,
    )

