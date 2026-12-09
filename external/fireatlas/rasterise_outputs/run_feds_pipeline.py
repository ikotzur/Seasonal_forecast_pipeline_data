#!/usr/bin/env python3
"""
run_feds_pipeline.py

End-to-end pipeline script for FEDS-derived substitute Burned Area & Ignitions
(Australia) on NCI Gadi, without using notebooks.

Steps executed:
  Step 1: Ingest FIRMS VIIRS CSVs, filter low-confidence pixels (Rule 1),
          and run FEDS FireMain.Fire_Forward over [start_date, end_date].
  Step 2: Estimate fire ignitions from FEDS allpixels output (centroid of
          earliest-detected pixels per fire in EPSG:3577 -> EPSG:4326).
  Step 3: Rasterize both burned area and ignitions onto the 0.05 deg reference
          grid with the rolling previous-month burned area mask (Rule 2).
  Step 4: Merge the rasterized FEDS cubes into the historical Burned Area and
          Ignitions cubes.
"""

import os
import sys
import argparse
from pathlib import Path

CONDA_PROJ_PATH = "/scratch/ey42/ik6014/conda_envs/fireatlas/share/proj"
if os.path.isdir(CONDA_PROJ_PATH):
    os.environ["PROJ_DATA"] = CONDA_PROJ_PATH
    os.environ["PROJ_LIB"] = CONDA_PROJ_PATH

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_feds_ingest import (
    parse_date,
    run_feds_ingest,
    DEFAULT_FIRMS_DIR,
    DEFAULT_DEA_LC_TIF,
)
from estimate_feds_ignitions import estimate_ignitions, resolve_allpixels_path
from rasterise_feds_ba_gap_month import (
    rasterize_feds_gap_month as rasterize_ba,
    resolve_allfires_path,
    DEFAULT_REF_GRID,
    DEFAULT_OUT_PATH as DEFAULT_BA_FEDS_NC,
    DEFAULT_BURNED_AREA as DEFAULT_BA_HIST_NC,
)
from rasterise_feds_ignitions_gap_month import (
    rasterize_feds_gap_month as rasterize_ignitions,
    resolve_derived_ignitions_path,
    DEFAULT_OUT_PATH as DEFAULT_IGN_FEDS_NC,
)
from merge_feds_into_historical import (
    merge_burned_area_cubes,
    DEFAULT_LAND_MASK,
    DEFAULT_OUTPUT_CUBE as DEFAULT_BA_LIVE_NC,
)
from merge_ignitions_into_historical import (
    merge_ignition_cubes,
    DEFAULT_HISTORICAL_CUBE as DEFAULT_IGN_HIST_NC,
    DEFAULT_OUTPUT_CUBE as DEFAULT_IGN_LIVE_NC,
)


from datetime import date, timedelta
import netCDF4 as nc4
from netCDF4 import num2date


def auto_detect_date_range(
    ba_hist_nc: Path = Path(DEFAULT_BA_HIST_NC),
    ign_hist_nc: Path = Path(DEFAULT_IGN_HIST_NC),
) -> tuple[date, date]:
    """
    Auto-detect (start_date, end_date) for FEDS latency gap-filling when not explicitly provided:
      - start_date: 1st of the earliest last-official month between BA and Ignitions
                    (provides 1 spin-up month before the first gap month).
      - end_date  : last day of the previous calendar month.
    """
    today = date.today()
    default_end = today.replace(day=1) - timedelta(days=1)

    last_ba_ym = None
    if ba_hist_nc.exists():
        try:
            with nc4.Dataset(str(ba_hist_nc), "r") as ds:
                bands = [b.decode() if isinstance(b, bytes) else str(b) for b in ds.variables["band"][:]]
                if "source" in ds.variables:
                    srcs = [s.decode() if isinstance(s, bytes) else str(s) for s in ds.variables["source"][:]]
                    off = [b for b, s in zip(bands, srcs) if not s.startswith("FEDS")]
                    last_ba_ym = off[-1] if off else bands[-1]
                elif bands:
                    last_ba_ym = bands[-1]
        except Exception:
            pass

    last_ign_ym = None
    if ign_hist_nc.exists():
        try:
            with nc4.Dataset(str(ign_hist_nc), "r") as ds:
                vt = ds.variables["time"]
                cal = getattr(vt, "calendar", "standard")
                labs = [f"{d.year}-{d.month:02d}" for d in num2date(vt[:], vt.units, cal)]
                if "last_firedpy_month" in ds.ncattrs() and str(ds.getncattr("last_firedpy_month")).strip() in labs:
                    last_ign_ym = str(ds.getncattr("last_firedpy_month")).strip()
                else:
                    desc = str(getattr(ds, "description", ""))
                    title = str(getattr(ds, "title", ""))
                    if "FEDS" in desc and " to " in title:
                        cand = title.split(" to ")[-1].strip()[:7]
                        if cand in labs:
                            last_ign_ym = cand
                if not last_ign_ym and labs:
                    last_ign_ym = labs[-1]
        except Exception:
            pass

    candidates = [ym for ym in (last_ba_ym, last_ign_ym) if ym]
    if candidates:
        earliest_ym = min(candidates)
        y, m = map(int, earliest_ym.split("-"))
        default_start = date(y, m, 1)
    else:
        default_start = date(default_end.year, max(1, default_end.month - 1), 1)

    return default_start, default_end


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full FEDS substitute Burned Area & Ignitions pipeline for a given date range."
    )
    parser.add_argument(
        "--start-date",
        default=os.environ.get("START_DATE") or None,
        help="Start date required in outputs (YYYY-MM-DD); auto-detected from official cubes if omitted.",
    )
    parser.add_argument(
        "--end-date",
        default=os.environ.get("END_DATE") or None,
        help="End date required in outputs (YYYY-MM-DD); defaults to end of previous month if omitted.",
    )
    parser.add_argument(
        "--firms-dir",
        type=Path,
        default=Path(os.environ.get("FIRMS_DIR", DEFAULT_FIRMS_DIR)),
        help=f"Directory containing FIRMS NRT/archive CSVs (default: {DEFAULT_FIRMS_DIR}).",
    )
    parser.add_argument(
        "--fire-source",
        choices=["SNPP", "NOAA20", "VIIRS"],
        default=os.environ.get("FIRE_SOURCE", None),
        help="Optional override for settings.FIRE_SOURCE.",
    )
    parser.add_argument(
        "--landcover-mode",
        choices=["dea", "none"],
        default=os.environ.get("LANDCOVER_MODE", "dea"),
        help="Landcover mode for FEDS tracking: 'dea' or 'none' (default: dea).",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip Step 1 (FEDS ingest/tracking) and use existing allfires/allpixels outputs.",
    )
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        help="Skip Step 4 (merging into historical NetCDF cubes).",
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="In Step 4, replace overlapping months in historical cubes with FEDS months.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Fire_Forward from saved checkpoint instead of restarting from tst.",
    )
    parser.add_argument(
        "--no-force-preprocess",
        action="store_true",
        help="Reuse existing regional half-day preprocessed files if present.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    auto_start, auto_end = auto_detect_date_range()
    start_date = parse_date(args.start_date) if args.start_date else auto_start
    end_date = parse_date(args.end_date) if args.end_date else auto_end

    print("=" * 72)
    print(f"FEDS Substitute BA & Ignitions Pipeline: {start_date} -> {end_date}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Step 1: Ingest FIRMS CSVs (Rule 1) & run FEDS Fire_Forward
    # ------------------------------------------------------------------
    if not args.skip_ingest:
        print("\n[Step 1/4] Running FEDS ingest & active fire tracking...")
        allfires_path, allpixels_path = run_feds_ingest(
            start_date=start_date,
            end_date=end_date,
            firms_dir=args.firms_dir,
            fire_source=args.fire_source,
            landcover_mode=args.landcover_mode,
            dea_lc_tif=DEFAULT_DEA_LC_TIF,
            force_preprocess=not args.no_force_preprocess,
            restart=not args.resume,
        )
    else:
        print("\n[Step 1/4] Skipping FEDS ingest; resolving existing allfires & allpixels...")
        allfires_path = resolve_allfires_path(start_date=start_date, end_date=end_date)
        allpixels_path = resolve_allpixels_path(start_date=start_date, end_date=end_date)

    # ------------------------------------------------------------------
    # Step 2: Estimate fire ignitions from FEDS allpixels
    # ------------------------------------------------------------------
    print("\n[Step 2/4] Estimating fire ignitions from FEDS allpixels...")
    derived_ignitions_path = estimate_ignitions(
        allpixels_path=allpixels_path,
        start_date=start_date,
        end_date=end_date,
    )

    # ------------------------------------------------------------------
    # Step 3: Rasterize Burned Area & Ignitions with rolling BA mask
    # ------------------------------------------------------------------
    print("\n[Step 3a/4] Rasterizing FEDS Burned Area...")
    rasterize_ba(
        feds_parquet_path=allfires_path,
        reference_grid_nc=DEFAULT_REF_GRID,
        output_nc_path=DEFAULT_BA_FEDS_NC,
        prev_month_nc=DEFAULT_BA_HIST_NC,
        start_date=start_date,
        end_date=end_date,
    )

    print("\n[Step 3b/4] Rasterizing FEDS Ignitions...")
    rasterize_ignitions(
        feds_parquet_path=derived_ignitions_path,
        reference_grid_nc=DEFAULT_REF_GRID,
        output_nc_path=DEFAULT_IGN_FEDS_NC,
        prev_month_nc=DEFAULT_BA_HIST_NC,
        start_date=start_date,
        end_date=end_date,
    )

    # ------------------------------------------------------------------
    # Step 4: Merge into historical cubes
    # ------------------------------------------------------------------
    if not args.skip_merge:
        from dask.distributed import Client, LocalCluster

        n_workers = int(os.environ.get("PBS_NCPUS", 1))
        dask_tmp_dir = os.environ.get("PBS_JOBFS", "/tmp")
        cluster = LocalCluster(
            n_workers=n_workers,
            threads_per_worker=1,
            memory_limit="auto",
            local_directory=dask_tmp_dir,
        )
        client = Client(cluster)
        print(f"\nDask Dashboard link: {client.dashboard_link}")

        try:
            print("\n[Step 4a/4] Merging FEDS Burned Area into historical cube...")
            merge_burned_area_cubes(
                hist_path=DEFAULT_BA_HIST_NC,
                feds_path=DEFAULT_BA_FEDS_NC,
                mask_path=DEFAULT_LAND_MASK,
                out_path=DEFAULT_BA_LIVE_NC,
                start_date=start_date,
                end_date=end_date,
                replace_existing=args.replace_existing,
            )

            print("\n[Step 4b/4] Merging FEDS Ignitions into historical cube...")
            merge_ignition_cubes(
                hist_path=DEFAULT_IGN_HIST_NC,
                feds_path=DEFAULT_IGN_FEDS_NC,
                mask_path=DEFAULT_LAND_MASK,
                out_path=DEFAULT_IGN_LIVE_NC,
                start_date=start_date,
                end_date=end_date,
                replace_existing=args.replace_existing,
            )
        finally:
            client.close()
            cluster.close()

    print("\n" + "=" * 72)
    print("Pipeline complete!")
    print(f"  FEDS BA Cube       : {DEFAULT_BA_FEDS_NC}")
    print(f"  FEDS Ignitions Cube: {DEFAULT_IGN_FEDS_NC}")
    if not args.skip_merge:
        print(f"  Merged BA Cube     : {DEFAULT_BA_LIVE_NC}")
        print(f"  Merged Ign Cube    : {DEFAULT_IGN_LIVE_NC}")
    print("=" * 72)


if __name__ == "__main__":
    main()
