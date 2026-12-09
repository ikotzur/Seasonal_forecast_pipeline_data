#!/usr/bin/env python3
"""
run_feds_ingest.py

Standalone Gadi script replacing notebooks/01_Ingest.ipynb (Step 1), optimized for
multi-month / multi-year continental Australia runs on NCI Gadi:
1. Applies Rule 1 (confidence filter: keep only 'n' and 'h' VIIRS pixels) to raw
   FIRMS CSVs in data/viirs_firm/ and writes *_confident.csv files (skipping
   already up-to-date *_confident.csv files).
2. Deduplicates and formats confident detections into half-day FEDSpreprocessed
   files for the requested date range [start_date, end_date].
3. Runs regional preprocessing and clustering (preprocess_region_t) in parallel
   across allocated PBS CPU cores.
4. Installs vectorized performance patches for FireMain / FireObj:
   - Replaces the O(N^2) per-coordinate loop in FireMain.adjust_coincident_pixels
     (which took >12 hours on 1M coincident points) with a vectorized NumPy pass (<0.1s).
   - Replaces the regex/groupby pass in FireMain.flag_and_remove_duplicate_pixels
     with a single vectorized drop_duplicates pass.
   - Replaces O(N_allpixels) full-table scans on Fire.pixels / newpixels / extpixels
     with O(k) per-fire row-position indexing and O(1) pre-grouped timestep lookups.
   - Batches Allfires.update_gdf chunks and heritage mergeid updates instead of
     concatenating and re-scanning the entire GeoDataFrame at every half-day step.
5. Runs FireMain.Fire_Forward across [start_date, end_date], filters fire events to 
   remove short/singl-pixel events to fires.loc[(fires['duration']>1)&(fires['farea']>0.141)], 
   and saves:
   - allfires_<YYYYMMDD>_<AM|PM>.parq
   - allpixels_<YYYYMMDD>_<AM|PM>.csv
"""

from __future__ import annotations

import os
import sys
import shutil
import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, date
from pathlib import Path

# Prevent BLAS/OpenMP thread oversubscription when running multiprocessing workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Set PROJ environment variables before importing geospatial libraries
CONDA_PROJ_PATH = "/scratch/ey42/ik6014/conda_envs/fireatlas/share/proj"
if os.path.isdir(CONDA_PROJ_PATH):
    os.environ["PROJ_DATA"] = CONDA_PROJ_PATH
    os.environ["PROJ_LIB"] = CONDA_PROJ_PATH

import geopandas as gpd
import numpy as np
import pandas as pd

REPO_ROOT = Path("/scratch/ey42/ik6014/fireatlas")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "landcover") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "landcover"))

# Ensure working directory is repo root so relative paths in FireAtlas resolve properly
os.chdir(REPO_ROOT)

from fireatlas import (
    settings,
    preprocess,
    postprocess,
    FireTime,
    FireMain,
    FireIO,
    FireFuncs,
    FireObj,
    FireVector,
)
from fireatlas.FireGpkg_sfs import getdd as singlefire_getdd
from fireatlas.FireLog import logger

AUSTRALIA_REGION = ("Australia", [109.9975, -44.0025, 154.9975, -10.0025])
EXPECTED_COLS = [
    "Lat", "Lon", "FRP", "Sat", "DT", "DS",
    "input_filename", "datetime", "ampm", "version",
]
SATELLITES = ["SNPP", "NOAA20", "NOAA21"]
DEFAULT_FIRMS_DIR = REPO_ROOT / "data" / "viirs_firm"
DEFAULT_DEA_LC_TIF = REPO_ROOT / "data" / "FEDSinput" / "DEA_LC" / "dea_lc_ftype_2025_480m_epsg3577.tif"


def parse_date(date_str: str) -> date:
    """Parse YYYY-MM-DD (or YYYY-MM) string into a datetime.date."""
    date_str = date_str.strip()
    if len(date_str) == 7:
        return datetime.strptime(date_str + "-01", "%Y-%m-%d").date()
    return datetime.strptime(date_str, "%Y-%m-%d").date()


# ==============================================================================
# Step 1a: Rule 1 Confidence Filter & Half-Day Formatting
# ==============================================================================
def filter_confident_firms_csvs(firms_dir: Path, force: bool = False) -> list[Path]:
    """
    Rule 1: Remove low-confidence active fire pixels from raw FIRMS CSVs,
    keeping only nominal ('n') and high ('h') confidence detections.
    Skips raw files whose *_confident.csv already exists and is newer.
    """
    raw_csvs = sorted(
        p for p in firms_dir.glob("*.csv")
        if not p.name.endswith("_confident.csv")
    )

    if raw_csvs:
        print(f"Checking Rule 1 (confidence filter 'n'/'h') on {len(raw_csvs)} raw CSV file(s) in {firms_dir}...")
        for csv_path in raw_csvs:
            out_path = csv_path.with_name(f"{csv_path.stem}_confident.csv")
            if not force and out_path.exists() and out_path.stat().st_mtime >= csv_path.stat().st_mtime:
                print(f"  [cached] {out_path.name} is up to date.")
                continue

            df = pd.read_csv(csv_path, low_memory=False)
            conf_col = next((c for c in df.columns if c.lower() == "confidence"), None)
            if conf_col is None:
                raise ValueError(f"No 'confidence' column found in {csv_path}")

            before_count = len(df)
            df = df.loc[df[conf_col].astype(str).str.lower().isin(["n", "h", "nominal", "high"]), :].copy()
            unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
            if unnamed_cols:
                df = df.drop(columns=unnamed_cols)
            df.to_csv(out_path, index=False)
            print(f"  {csv_path.name} -> {out_path.name}: kept {len(df):,}/{before_count:,} pixels")

    confident_csvs = sorted(firms_dir.glob("*_confident.csv"))
    if not confident_csvs:
        raise FileNotFoundError(f"No *_confident.csv files found in {firms_dir}")
    return confident_csvs


def infer_satellite(filename: str) -> str:
    """Infer VIIRS satellite name from FIRMS filename (ignoring the .csv extension)."""
    stem = Path(filename).stem.upper()
    if "J1V" in stem or "NOAA20" in stem:
        return "NOAA20"
    if "J2V" in stem or "NOAA21" in stem:
        return "NOAA21"
    if "SV" in stem or "SNPP" in stem:
        return "SNPP"
    raise ValueError(
        f"Unable to infer satellite from filename '{filename}'. "
        "Expected 'SV'/'SNPP', 'J1V'/'NOAA20', or 'J2V'/'NOAA21'."
    )


def format_csvs_to_feds(
    file_list: list[Path],
    start_date: date,
    end_date: date,
) -> int:
    """
    Parse filtered FIRMS CSVs, convert UTC timestamps to approximate local solar
    time (Lon / 15 hours offset), filter to [start_date, end_date], deduplicate
    overlapping CSV downloads, and write half-day files to
    data/FEDSpreprocessed/<SAT>/<YYYYMMDD>_<AM|PM>.txt.
    """
    print(f"Formatting confident FIRMS CSVs for local dates {start_date} to {end_date}...")
    sat_dfs: dict[str, list[pd.DataFrame]] = {sat: [] for sat in SATELLITES}

    for f in file_list:
        f = Path(f)
        sat = infer_satellite(f.name)
        df = pd.read_csv(f, low_memory=False)
        if df.empty:
            continue

        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["frp"] = pd.to_numeric(df["frp"], errors="coerce")
        df = df.dropna(subset=["latitude", "longitude", "acq_date", "acq_time"])

        acq_time_str = df["acq_time"].astype(int).astype(str).str.zfill(4)
        df["datetime"] = pd.to_datetime(
            df["acq_date"].astype(str) + " " + acq_time_str.str[:2] + ":" + acq_time_str.str[2:]
        )

        df = df.rename(columns={"latitude": "Lat", "longitude": "Lon", "frp": "FRP"})
        df["Sat"] = sat
        df["input_filename"] = f.name
        df["DT"] = "v"
        df["DS"] = 1
        if "version" not in df.columns:
            df["version"] = "NRT"

        df["local_datetime"] = pd.to_timedelta(df["Lon"] / 15.0, unit="hours") + df["datetime"]
        df["local_date"] = df["local_datetime"].dt.date
        df = df[(df["local_date"] >= start_date) & (df["local_date"] <= end_date)].copy()
        if df.empty:
            continue

        df["ampm"] = np.where(df["local_datetime"].dt.hour < 12, "AM", "PM")
        sat_dfs[sat].append(df)

    total_written = 0
    base_dir = Path(settings.get_path("local")) / settings.PREPROCESSED_DIR

    for sat, dfs in sat_dfs.items():
        if not dfs:
            print(f"  Warning: No detections in [{start_date}, {end_date}] for {sat}")
            continue
        sat_df = pd.concat(dfs, ignore_index=True)
        before_dedup = len(sat_df)
        # Deduplicate across overlapping CSV files in data/viirs_firm/
        sat_df = sat_df.drop_duplicates(subset=["Lat", "Lon", "datetime", "Sat"], keep="first")
        if len(sat_df) < before_dedup:
            print(f"  {sat}: deduplicated {before_dedup - len(sat_df):,} overlapping records across CSV files.")

        out_dir = base_dir / sat
        out_dir.mkdir(parents=True, exist_ok=True)

        for (local_d, ampm), group in sat_df.groupby(["local_date", "ampm"]):
            out_file = out_dir / f"{local_d.year}{local_d.month:02d}{local_d.day:02d}_{ampm}.txt"
            group[EXPECTED_COLS].to_csv(out_file, index=False)
            total_written += len(group)

        print(f"  {sat}: wrote {len(sat_df):,} unique detections across half-day files.")

    return total_written


def backfill_empty_satellite_files(list_of_ts: list[list]):
    """
    Ensure all satellites have a preprocessed .txt file for every timestep in
    list_of_ts so FireAtlas does not fail with FileNotFoundError.
    """
    base_dir = Path(settings.get_path("local")) / settings.PREPROCESSED_DIR
    header_line = ",".join(EXPECTED_COLS) + "\n"

    for sat in SATELLITES:
        out_dir = base_dir / sat
        out_dir.mkdir(parents=True, exist_ok=True)
        for year, month, day, ampm in list_of_ts:
            out_file = out_dir / f"{year}{month:02d}{day:02d}_{ampm}.txt"
            if not out_file.exists():
                out_file.write_text(header_line)


# ==============================================================================
# Step 1b: Parallel Regional Clustering Worker
# ==============================================================================
_WORKER_REGION_CACHE = {}


def _init_preprocess_worker(local_path: str, fire_source: str):
    """Initialize each multiprocessing worker with cached region geometry."""
    os.chdir(REPO_ROOT)
    settings.READ_LOCATION = "local"
    settings.LOCAL_PATH = local_path
    settings.FIRE_SOURCE = fire_source

    orig_read_region = preprocess.read_region

    def cached_read_region(region, location=None):
        key = (region[0], location)
        if key not in _WORKER_REGION_CACHE:
            _WORKER_REGION_CACHE[key] = orig_read_region(region, location=location)
        return _WORKER_REGION_CACHE[key]

    preprocess.read_region = cached_read_region


def _preprocess_region_t_task(args_tuple):
    t, force_preprocess = args_tuple
    return preprocess.preprocess_region_t(
        t, region=AUSTRALIA_REGION, read_location="local", force=force_preprocess
    )


def run_parallel_preprocess_region_t(
    list_of_ts: list[list],
    force_preprocess: bool,
    n_workers: int,
):
    """Run preprocess_region_t across all half-day steps using a process pool."""
    # Filter to only timesteps that actually need processing if force_preprocess is False
    if not force_preprocess:
        todo_ts = [
            t for t in list_of_ts
            if not os.path.exists(preprocess.preprocessed_filename(t, region=AUSTRALIA_REGION, location="local"))
        ]
    else:
        todo_ts = list_of_ts

    if not todo_ts:
        print(f"All {len(list_of_ts)} regional half-day files already exist; skipping clustering.")
        return

    n_workers = max(1, min(n_workers, len(todo_ts)))
    print(
        f"Running regional spatial clustering for {len(todo_ts)}/{len(list_of_ts)} half-day steps "
        f"(FIRE_SOURCE={settings.FIRE_SOURCE}, workers={n_workers})..."
    )

    if n_workers == 1:
        _init_preprocess_worker(settings.LOCAL_PATH, settings.FIRE_SOURCE)
        for i, t in enumerate(todo_ts, 1):
            preprocess.preprocess_region_t(
                t, region=AUSTRALIA_REGION, read_location="local", force=force_preprocess
            )
            if i % 100 == 0 or i == len(todo_ts):
                print(f"  Clustered {i}/{len(todo_ts)} half-day steps")
        return

    tasks = [(t, force_preprocess) for t in todo_ts]
    done_count = 0
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_preprocess_worker,
        initargs=(settings.LOCAL_PATH, settings.FIRE_SOURCE),
    ) as pool:
        futures = [pool.submit(_preprocess_region_t_task, task) for task in tasks]
        for fut in as_completed(futures):
            fut.result()
            done_count += 1
            if done_count % 100 == 0 or done_count == len(todo_ts):
                print(f"  Clustered {done_count}/{len(todo_ts)} half-day steps")


# ==============================================================================
# Step 1c: Vectorized FireMain & FireObj Performance Patches
# ==============================================================================
def fast_flag_and_remove_duplicate_pixels(allpixels: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized replacement for FireMain.flag_and_remove_duplicate_pixels.
    Always drops duplicate (y, x, Sat, datetime) records in one pass (~0.1s on 2.5M rows),
    preferring NRT over URT and newer versions when 'version' is present.
    """
    n_before = len(allpixels)
    if n_before <= 1:
        return allpixels

    if "version" in allpixels.columns:
        ver_str = allpixels["version"].astype(str)
        is_urt = ver_str.str.endswith("URT", na=False)
        allpixels = (
            allpixels.assign(_is_urt=is_urt)
            .sort_values("_is_urt", kind="mergesort")
            .drop(columns=["_is_urt"])
        )

    allpixels = allpixels.drop_duplicates(subset=["y", "x", "Sat", "datetime"], keep="first").copy()
    n_removed = n_before - len(allpixels)
    if n_removed > 0:
        logger.info(f"[fast_dedup] Removed {n_removed:,} duplicate (y, x, Sat, datetime) pixels ({len(allpixels):,} left).")
        print(f"  [fast_dedup] Removed {n_removed:,} duplicate (y, x, Sat, datetime) pixels ({len(allpixels):,} left).")
    return allpixels


def fast_adjust_coincident_pixels(allpixels: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized replacement for FireMain.adjust_coincident_pixels.
    The original implementation iterated in Python over every duplicate (y, x) pair
    and scanned the entire DataFrame twice per pair, taking >12 hours for 1M pairs.
    Furthermore, its 1e-6 m jitter was too close to float64 machine precision at
    Australian Albers (EPSG:3577) coordinates (~3e6 m), causing QhullError (flat
    simplex with facet distance ~1.9e-9 m < 2.5e-9 m roundoff) when 2 coincident
    pixels were paired with a 3rd pixel ~200 m away.
    Using 1e-2 m (1 cm) jitter resolves coincident coordinates in <0.1s while
    staying 10,000x above Qhull's float64 precision floor and 37,500x smaller
    than a 375 m VIIRS pixel.
    """
    if len(allpixels) <= 1:
        return allpixels

    dup_mask = allpixels.duplicated(subset=["y", "x"], keep=False).to_numpy()
    n_dup_rows = int(dup_mask.sum())
    if n_dup_rows == 0:
        logger.info("No coincident points detected.")
        return allpixels

    logger.info(f"[fast_jitter] Vectorized jittering of {n_dup_rows:,} coincident (y, x) records...")
    print(f"  [fast_jitter] Vectorized jittering of {n_dup_rows:,} coincident (y, x) records...")

    rng = np.random.default_rng(42)
    y_arr = allpixels["y"].to_numpy(dtype=np.float64, copy=True)
    x_arr = allpixels["x"].to_numpy(dtype=np.float64, copy=True)

    passes = 0
    while n_dup_rows > 0 and passes < 10:
        jitter = rng.normal(0.0, 1e-2, size=(n_dup_rows, 2))
        y_arr[dup_mask] += jitter[:, 0]
        x_arr[dup_mask] += jitter[:, 1]
        allpixels["y"] = y_arr
        allpixels["x"] = x_arr
        dup_mask = allpixels.duplicated(subset=["y", "x"], keep=False).to_numpy()
        n_dup_rows = int(dup_mask.sum())
        passes += 1

    logger.info(f"[fast_jitter] Resolved all coincident coordinates in {passes} vectorized pass(es).")
    return allpixels


def install_fast_feds_patches():
    """
    Install vectorized and per-fire DataFrame patches into FireMain and FireObj so
    multi-month / multi-year Australia runs complete in minutes rather than days:
      1. Vectorized duplicate & coincident pixel handling (FireMain).
      2. O(1) per-fire local DataFrame storage on Fire (self._df, self._new_df),
         completely eliminating all per-step scans and .loc writes on the multi-million
         row allpixels DataFrame during the tracking loop, syncing back once on save.
      3. O(1) active/sleeper fire filtering by pruning dead/invalidated fires from
         the active scan pool once they exceed settings.limoffdays.
      4. Deferred batching of Allfires.update_gdf chunks and heritage mergeid updates.
      5. Pre-grouped timestep lookup in Fire_Forward.
    """
    FireMain.flag_and_remove_duplicate_pixels = fast_flag_and_remove_duplicate_pixels
    FireMain.adjust_coincident_pixels = fast_adjust_coincident_pixels

    t2dt = FireTime.t2dt
    Fire = FireObj.Fire
    Allfires = FireObj.Allfires

    # --- Patch 1: Per-fire local DataFrame (_df) on FireObj.Fire ---
    orig_fire_init = Fire.__init__

    def fast_fire_init(self, id, t, allpixels):
        orig_fire_init(self, id, t, allpixels)
        self._df = allpixels.iloc[0:0]
        self._new_df = allpixels.iloc[0:0]
        self._new_t = None
        self._fline_df = allpixels.iloc[0:0]
        self._pending_ext = None

    def fast_get_pixels(self):
        return self._df

    def fast_set_pixels(self, pixels):
        df = pixels.copy()
        df["fid"] = self.fireID
        if self._pending_ext is not None:
            ext_idx, ext_dt = self._pending_ext
            df.loc[df.index.intersection(ext_idx), "ext_until"] = ext_dt
            self._pending_ext = None
        self._df = df
        cur_dt = t2dt(self.t)
        self._new_df = df[df["t"] == cur_dt]
        self._new_t = list(self.t)

    def fast_get_newpixels(self):
        if self._df.empty:
            return self._df
        if self._new_t == self.t:
            return self._new_df
        cur_dt = t2dt(self.t)
        self._new_df = self._df[self._df["t"] == cur_dt]
        self._new_t = list(self.t)
        return self._new_df

    def fast_get_ignpixels(self):
        if self._df.empty:
            return self._df
        return self._df[self._df["t"] == t2dt(self.t_st)]

    def fast_get_extpixels(self):
        if self._df.empty:
            return self._df
        t_ed_dt = t2dt(self.t_ed)
        t_dt = t2dt(self.t)
        return self._df[(self._df["ext_until"] >= t_ed_dt) | (self._df["t"] == t_dt)]

    def fast_set_extpixels(self, extpixels):
        cur_dt = t2dt(self.t)
        if not self._df.empty:
            common = self._df.index.intersection(extpixels.index)
            if len(common) > 0:
                self._df.loc[common, "ext_until"] = cur_dt
            if len(common) < len(extpixels.index):
                self._pending_ext = (extpixels.index, cur_dt)
        else:
            self._pending_ext = (extpixels.index, cur_dt)

    def fast_get_flinepixels(self):
        if self._new_t == self.t:
            return self._fline_df
        newp = self.newpixels
        if newp.empty:
            return newp
        return newp[newp["in_fline"] == True]

    def fast_set_flinepixels(self, flinepixels):
        self._fline_df = flinepixels
        if not self._df.empty and not flinepixels.empty:
            self._df.loc[flinepixels.index, "in_fline"] = True

    Fire.__init__ = fast_fire_init
    Fire.pixels = property(fast_get_pixels, fast_set_pixels)
    Fire.newpixels = property(fast_get_newpixels)
    Fire.ignpixels = property(fast_get_ignpixels)
    Fire.extpixels = property(fast_get_extpixels, fast_set_extpixels)
    Fire.flinepixels = property(fast_get_flinepixels, fast_set_flinepixels)

    # --- Patch 2: Fast Allfires live-fire tracking & batched update_gdf ---
    orig_allfires_init = Allfires.__init__

    def fast_allfires_init(self, t):
        orig_allfires_init(self, t)
        self._pending_rows: list[dict] = []
        self._gdf_dirty: bool = False
        self._dead_or_invalid_fids: set[int] = set()

    def fast_update_t_allfires(self, t):
        t_list = list(t)
        dead_set = self._dead_or_invalid_fids
        lim = settings.limoffdays
        for fid, f in self.fires.items():
            if fid in dead_set:
                continue
            f.t = t_list
            if f.invalid or FireTime.t_dif(f.t_ed, t_list) > lim:
                dead_set.add(fid)

    @property
    def fast_fids_active(self):
        dead_set = self._dead_or_invalid_fids
        return [i for i, f in self.fires.items() if (i not in dead_set) and f.isactive]

    @property
    def fast_burningfires(self):
        dead_set = self._dead_or_invalid_fids
        return {i: f for i, f in self.fires.items() if (i not in dead_set) and f.isburning}

    @property
    def fast_activefires(self):
        dead_set = self._dead_or_invalid_fids
        return {i: f for i, f in self.fires.items() if (i not in dead_set) and f.isactive}

    @property
    def fast_fids_sleeper(self):
        dead_set = self._dead_or_invalid_fids
        return [i for i, f in self.fires.items() if (i not in dead_set) and f.mayreactivate]

    dd_schema = singlefire_getdd("all")

    def fast_update_gdf(self):
        dt = t2dt(self.t)
        pending = self._pending_rows
        for fid, f in self.burningfires.items():
            row = {"fireID": fid, "t": dt}
            for k, tp in dd_schema.items():
                val = getattr(f, k)
                row[k] = t2dt(val) if tp == "datetime64[ns]" else val
            pending.append(row)
        if self.burningfires:
            self._gdf_dirty = True

    def finalize_gdf(self):
        if getattr(self, "_gdf_dirty", False) and self._pending_rows:
            gdf_updates = gpd.GeoDataFrame(
                self._pending_rows,
                geometry="hull",
                crs=f"epsg:{settings.EPSG_CODE}",
            ).set_index(["fireID", "t"])
            for k, tp in dd_schema.items():
                if tp == "geometry":
                    gdf_updates[k] = gpd.GeoSeries(gdf_updates[k], crs=gdf_updates.crs)
                else:
                    gdf_updates[k] = gdf_updates[k].astype(tp)
            self._pending_rows.clear()

            if hasattr(self, "_base_gdf") and len(self._base_gdf) > 0:
                self._base_gdf = pd.concat([self._base_gdf, gdf_updates], axis=0)
            else:
                self._base_gdf = gdf_updates

            if self.heritages:
                heritage_map = dict(self.heritages)
                fids_level = self._base_gdf.index.get_level_values("fireID")
                mapped = fids_level.map(heritage_map)
                has_map = mapped.notna()
                if has_map.any():
                    self._base_gdf.loc[has_map, "mergeid"] = mapped[has_map].astype(
                        self._base_gdf["mergeid"].dtype
                    ).to_numpy()
            self._gdf_dirty = False
        return getattr(self, "_base_gdf", None)

    def get_gdf_prop(self):
        finalize_gdf(self)
        return self._base_gdf

    def set_gdf_prop(self, val):
        self._base_gdf = val
        self._pending_rows = []
        self._gdf_dirty = False

    Allfires.__init__ = fast_allfires_init
    Allfires.update_t_allfires = fast_update_t_allfires
    Allfires.fids_active = fast_fids_active
    Allfires.burningfires = fast_burningfires
    Allfires.activefires = fast_activefires
    Allfires.fids_sleeper = fast_fids_sleeper
    Allfires.update_gdf = fast_update_gdf
    Allfires.gdf = property(get_gdf_prop, set_gdf_prop)

    # --- Patch 3: Pre-grouped tpixels lookup & RangeIndex in Fire_Forward ---
    def fast_Fire_Forward(tst, ted, restart=False, region=None, read_location=None, read_saved_location=None):
        from fireatlas.preprocess import read_preprocessed
        from fireatlas.postprocess import (
            get_t_of_last_allfires_run,
            read_allpixels,
            save_allfires_gdf,
            save_allpixels,
        )

        if read_saved_location is None:
            read_saved_location = read_location

        t_saved = None
        if restart is False:
            t_saved = get_t_of_last_allfires_run(
                tst, ted, region=region, location=read_saved_location
            )
            if t_saved is None:
                logger.warning("No saved version of allfires and allpixels")
            elif t_saved == ted:
                raise KeyError(
                    f"Nothing left to do. There is already a saved version "
                    f"of allfires and allpixels at {t_saved=}."
                )
        if t_saved:
            list_of_ts = list(FireTime.t_generator(FireTime.t_nb(t_saved, "next"), ted))
        else:
            list_of_ts = list(FireTime.t_generator(tst, ted))

        print(f"Reading {len(list_of_ts)} preprocessed half-day files...")
        list_of_allpixels = [
            read_preprocessed(t, region=region, location=read_location)
            for t in list_of_ts
        ]
        non_empty_dfs = [df for df in list_of_allpixels if not df.empty]
        if len(list_of_allpixels) > 0 and len(non_empty_dfs) == 0:
            logger.warning(f"There are no new pixels for {ted}")
            allpixels = list_of_allpixels[0]
        else:
            allpixels = pd.concat(non_empty_dfs)

        allpixels = FireMain.flag_and_remove_duplicate_pixels(allpixels)
        allpixels = FireMain.adjust_coincident_pixels(allpixels)

        allpixels["fid"] = -1
        allpixels["in_fline"] = False
        allpixels["ext_until"] = pd.NaT

        if t_saved:
            allpixels_saved = read_allpixels(
                tst, t_saved, region, location=read_saved_location
            )
            for col in allpixels_saved.columns:
                allpixels[col] = allpixels[col].astype(allpixels_saved[col].dtype)
            allpixels = pd.concat([allpixels_saved, allpixels])

        # Use a contiguous integer RangeIndex during tracking so Fire._df
        # slices and merges cleanly, then restore uuid index on save.
        allpixels = allpixels.reset_index()  # moves 'uuid' to a column

        if t_saved:
            allfires = Allfires.rehydrate(
                tst, t_saved, region, allpixels=allpixels,
                include_dead=True, read_location=read_saved_location,
            )
            for fid, f_obj in allfires.fires.items():
                f_obj._df = allpixels[allpixels["fid"] == fid].copy()
        else:
            allfires = Allfires(tst)

        # Pre-group allpixels by timestep 't' once so each half-day step is an O(1) dict lookup
        tpixels_by_t = {
            dt_key: grp for dt_key, grp in allpixels.groupby("t", sort=False)
        }
        empty_tpixels = allpixels.iloc[0:0]

        if settings.FTYP_OPT == "preset":
            cm = contextlib.nullcontext()
        else:
            cm = FireIO.load_landcover()

        total_steps = len(list_of_ts)
        print(f"Tracking fires across {total_steps} half-day steps ({ len(allpixels):,} total pixels)...")
        with cm as landcover:
            for step_i, t in enumerate(list_of_ts, 1):
                logger.info("--------------------")
                logger.info(f"Fire tracking at {t}")

                if FireTime.isyearst(t):
                    allfires.newyear_reset(region[0])

                fids_ea = allfires.fids_active
                allfires.cleanup(t)

                tpixels = tpixels_by_t.get(FireTime.t2dt(t), empty_tpixels)

                if len(tpixels) > 0:
                    allfires = FireMain.Fire_expand_rtree(allfires, allpixels, tpixels, fids_ea, landcover)
                    fids_ne = allfires.fids_ne
                    fids_ea = sorted(set(fids_ea + allfires.fids_new))
                    fids_sleep = allfires.fids_sleeper
                    if len(fids_ne) > 0:
                        allfires = FireMain.Fire_merge_rtree(allfires, fids_ne, fids_ea, fids_sleep, landcover)

                if settings.remove_static_small_fires:
                    allfires.invalidate_statfires()

                if len(allfires.heritages) > 0:
                    allfires.heritages = FireMain.correct_nested_ids(allfires.heritages)

                allfires.update_gdf()

                if step_i % 50 == 0 or step_i == total_steps:
                    print(
                        f"  Step {step_i}/{total_steps} ({t[0]}-{t[1]:02d}-{t[2]:02d} {t[3]}): "
                        f"total_fires={len(allfires.fires):,}, active={len(allfires.fids_active):,}"
                    )

        # Filter out fire events with duration of 1 day or less, and fire area 0.141 km2 or less (1 pixel)
        fires = allfires.gdf
        if fires is not None and not fires.empty:
            n_fires_before = len(fires)
            fires = fires.loc[(fires['duration']>1)&(fires['farea']>0.141)]
            allfires.gdf = fires
            valid_fids = set(fires.index.get_level_values("fireID").unique())
            logger.info(
                f"Filtered fire events (duration > 1 & farea > 0.141): "
                f"kept {len(fires):,}/{n_fires_before:,} rows ({len(valid_fids):,} unique fires)."
            )
            print(
                f"  Filtered fire events (duration > 1 & farea > 0.141): "
                f"kept {len(fires):,}/{n_fires_before:,} rows ({len(valid_fids):,} unique fires)."
            )
        else:
            valid_fids = set()

        # Sync fid, in_fline, and ext_until from all valid filtered fires back into allpixels in one pass
        valid_dfs = [
            f_obj._df[["fid", "in_fline", "ext_until"]]
            for fid, f_obj in allfires.fires.items()
            if not f_obj.invalid and not f_obj._df.empty and fid in valid_fids
        ]
        if valid_dfs:
            synced = pd.concat(valid_dfs)
            synced = synced[~synced.index.duplicated(keep="last")]
            allpixels.loc[synced.index, "fid"] = synced["fid"].to_numpy()
            allpixels.loc[synced.index, "in_fline"] = synced["in_fline"].to_numpy()
            allpixels.loc[synced.index, "ext_until"] = synced["ext_until"].to_numpy()
        if t_saved:
            allpixels.loc[~allpixels["fid"].isin(valid_fids), "fid"] = -1

        # Restore 'uuid' index before saving allpixels
        if "uuid" in allpixels.columns:
            allpixels = allpixels.set_index("uuid")

        print("Saving allpixels and allfires outputs...")
        save_allpixels(allpixels, tst, ted, region)
        save_allfires_gdf(fires, tst, ted, region)

        return allfires, allpixels, t_saved

    FireMain.Fire_Forward = fast_Fire_Forward


def configure_landcover(landcover_mode: str, dea_lc_tif: Path):
    """Configure Australian DEA landcover or disable NLCD landcover."""
    if landcover_mode == "dea" and dea_lc_tif.exists():
        from dea_landcover_patch import enable_dea_landcover
        enable_dea_landcover(str(dea_lc_tif))
    else:
        if landcover_mode == "dea":
            print(f"Warning: DEA landcover TIF not found at {dea_lc_tif}; falling back to FTYP_OPT='preset'.")
        else:
            print("Disabling landcover classification (FTYP_OPT='preset').")
        settings.FTYP_OPT = "preset"
        settings.CONT_OPT = "CA"
        FireIO.load_landcover = lambda: contextlib.nullcontext()
        FireFuncs.set_ftype = lambda fire, landcover: 0
        FireObj.set_ftype = lambda fire, landcover: 0


def run_feds_ingest(
    start_date: date,
    end_date: date,
    firms_dir: Path = DEFAULT_FIRMS_DIR,
    fire_source: str | None = None,
    landcover_mode: str = "dea",
    dea_lc_tif: Path = DEFAULT_DEA_LC_TIF,
    force_preprocess: bool = True,
    restart: bool = True,
    download_firms: bool = False,
    firms_map_key: str | None = None,
    n_workers: int | None = None,
) -> tuple[Path, Path]:
    """
    Execute Step 1 end-to-end for [start_date, end_date] and return
    (allfires_parquet_path, allpixels_csv_path).
    """
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    if n_workers is None:
        n_workers = int(os.environ.get("PBS_NCPUS", os.cpu_count() or 4))

    if download_firms:
        from download_firms_viirs import download_firms_for_date_range
        download_firms_for_date_range(
            start_date=start_date,
            end_date=end_date,
            map_key=firms_map_key or os.environ.get("FIRMS_MAP_KEY", ""),
            output_dir=Path(firms_dir),
        )

    settings.READ_LOCATION = "local"
    settings.LOCAL_PATH = str(REPO_ROOT / "data")
    if fire_source is not None:
        settings.FIRE_SOURCE = fire_source
    else:
        # Combine all three VIIRS satellites (SNPP, NOAA20, NOAA21) by default
        settings.FIRE_SOURCE = "VIIRS"

    # Disable newyear_reset so multi-year runs crossing Jan 1 (e.g. 2025-09-01 to
    # 2026-09-30) keep unique, continuous fireIDs without crashing on Fire.fireID.
    FireTime.isyearst = lambda t: False

    # Install vectorized FireMain & FireObj patches
    install_fast_feds_patches()

    configure_landcover(landcover_mode=landcover_mode, dea_lc_tif=dea_lc_tif)

    confident_files = filter_confident_firms_csvs(Path(firms_dir))
    total_pixels = format_csvs_to_feds(confident_files, start_date=start_date, end_date=end_date)
    if total_pixels == 0:
        raise RuntimeError(
            f"No fire detections found in {firms_dir} within date range {start_date} to {end_date}."
        )

    tst = [start_date.year, start_date.month, start_date.day, "AM"]
    ted = [end_date.year, end_date.month, end_date.day, "PM"]
    list_of_ts = list(FireTime.t_generator(tst, ted))

    print(f"Initializing regional mask for {AUSTRALIA_REGION[0]}...")
    preprocess.preprocess_region(AUSTRALIA_REGION, force=True)

    print(f"Backfilling empty satellite timesteps across {len(list_of_ts)} half-day steps...")
    backfill_empty_satellite_files(list_of_ts)

    run_parallel_preprocess_region_t(
        list_of_ts=list_of_ts,
        force_preprocess=force_preprocess,
        n_workers=n_workers,
    )

    print(f"Executing FireMain.Fire_Forward from {tst} to {ted} (restart={restart})...")
    FireMain.Fire_Forward(
        tst=tst,
        ted=ted,
        restart=restart,
        region=AUSTRALIA_REGION,
        read_location="local",
    )

    allfires_path = Path(postprocess.allfires_filepath(tst, ted, AUSTRALIA_REGION, location="local"))
    allpixels_path = Path(postprocess.allpixels_filepath(tst, ted, AUSTRALIA_REGION, location="local"))

    # FireAtlas stores outputs under the start year directory (tst[0]).
    # When a run spans multiple calendar years (e.g. 2025-09-01 to 2026-09-30),
    # also link/copy into the end year directory (ted[0]) for convenience.
    if tst[0] != ted[0]:
        ted_dir = Path(settings.get_path("local")) / settings.OUTPUT_DIR / AUSTRALIA_REGION[0] / str(ted[0])
        ted_dir.mkdir(parents=True, exist_ok=True)
        for src_path in (allfires_path, allpixels_path):
            dst_path = ted_dir / src_path.name
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()
            try:
                os.link(src_path, dst_path)
            except OSError:
                shutil.copy2(src_path, dst_path)
        print(f"Linked multi-year outputs into {ted_dir}:")
        print(f"  {ted_dir / allfires_path.name}")
        print(f"  {ted_dir / allpixels_path.name}")

    print("FEDS ingest & tracking complete:")
    print(f"  allfires : {allfires_path}")
    print(f"  allpixels: {allpixels_path}")
    return allfires_path, allpixels_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest FIRMS VIIRS CSVs, filter low-confidence pixels, and run FEDS Fire_Forward."
    )
    parser.add_argument(
        "--start-date",
        default=os.environ.get("START_DATE"),
        required=not bool(os.environ.get("START_DATE")),
        help="Start date (YYYY-MM-DD), e.g. 2025-09-01. Can also be set via START_DATE env var.",
    )
    parser.add_argument(
        "--end-date",
        default=os.environ.get("END_DATE"),
        required=not bool(os.environ.get("END_DATE")),
        help="End date (YYYY-MM-DD), e.g. 2026-09-30. Can also be set via END_DATE env var.",
    )
    parser.add_argument(
        "--firms-dir",
        type=Path,
        default=Path(os.environ.get("FIRMS_DIR", DEFAULT_FIRMS_DIR)),
        help=f"Directory containing FIRMS CSVs (default: {DEFAULT_FIRMS_DIR})",
    )
    parser.add_argument(
        "--fire-source",
        choices=["SNPP", "NOAA20", "VIIRS"],
        default=os.environ.get("FIRE_SOURCE", None),
        help="Override settings.FIRE_SOURCE (e.g. 'VIIRS' to combine SNPP+NOAA20+NOAA21, or 'SNPP').",
    )
    parser.add_argument(
        "--landcover-mode",
        choices=["dea", "none"],
        default=os.environ.get("LANDCOVER_MODE", "dea"),
        help="Landcover mode: 'dea' (Australian DEA landcover) or 'none' (default: dea).",
    )
    parser.add_argument(
        "--dea-lc-tif",
        type=Path,
        default=DEFAULT_DEA_LC_TIF,
        help=f"Path to DEA landcover ftype GeoTIFF (default: {DEFAULT_DEA_LC_TIF}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("PBS_NCPUS", os.cpu_count() or 4)),
        help="Number of parallel worker processes for regional half-day clustering (default: PBS_NCPUS).",
    )
    parser.add_argument(
        "--no-force-preprocess",
        action="store_true",
        help="Reuse existing regional half-day preprocessed files if present.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Fire_Forward from saved checkpoint instead of restarting from tst.",
    )
    parser.add_argument(
        "--download-firms",
        action="store_true",
        help="Download VIIRS detections from the NASA FIRMS API before running (requires internet / Gadi copyq).",
    )
    parser.add_argument(
        "--firms-map-key",
        default=os.environ.get("FIRMS_MAP_KEY"),
        help="NASA FIRMS API MAP_KEY (or set FIRMS_MAP_KEY env var) when using --download-firms.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    run_feds_ingest(
        start_date=parse_date(args.start_date),
        end_date=parse_date(args.end_date),
        firms_dir=args.firms_dir,
        fire_source=args.fire_source,
        landcover_mode=args.landcover_mode,
        dea_lc_tif=args.dea_lc_tif,
        force_preprocess=not args.no_force_preprocess,
        restart=not args.resume,
        download_firms=args.download_firms,
        firms_map_key=args.firms_map_key,
        n_workers=args.workers,
    )
