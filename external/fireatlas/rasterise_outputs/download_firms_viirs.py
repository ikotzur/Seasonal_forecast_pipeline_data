#!/usr/bin/env python3
"""
download_firms_viirs.py

Downloads VIIRS active fire detections (SNPP, NOAA-20, NOAA-21) for the
Australia bounding box from the NASA FIRMS Area REST API:
  https://firms.modaps.eosdis.nasa.gov/api/area/

Features:
- Accepts --start-date and --end-date (e.g. 2025-09-01 to 2026-09-30), padding
  by +/- 1 UTC day so local solar time (UTC + Lon/15h) covers the full boundary
  days in Australia.
- Automatically splits long date ranges into 5-day API requests (FIRMS API max
  DAY_RANGE per request).
- Checks the FIRMS data_availability endpoint (or queries both SP and NRT where
  needed) so requests spanning older archive dates + recent NRT dates seamlessly
  combine Standard Processing (SP) and Near Real-Time (NRT) records.
- Saves combined per-satellite CSVs into data/viirs_firm/ (and optionally writes
  Rule 1 *_confident.csv files directly).

Note for NCI Gadi:
  Outbound internet access is only available on login nodes or the `copyq` PBS
  queue (#PBS -q copyq). Use download_firms_viirs.pbs to run this on Gadi.
"""

import io
import os
import re
import sys
import time
import argparse
import urllib.request
import urllib.error
from datetime import datetime, date, timedelta
from pathlib import Path

import pandas as pd

REPO_ROOT = Path("/scratch/ey42/ik6014/fireatlas")
DEFAULT_FIRMS_DIR = REPO_ROOT / "data" / "viirs_firm"
DEFAULT_KEY_FILES = [
    Path.home() / ".firms_map_key",
    REPO_ROOT / ".firms_map_key",
    Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.credentials/firms_map_key"),
]
# Australia bbox: west,south,east,north
DEFAULT_BBOX = "109.9975,-44.0025,154.9975,-10.0025"
FIRMS_API_BASE = "https://firms.modaps.eosdis.nasa.gov/api"

# Satellite mapping: internal code -> (FIRMS file prefix, NRT source, SP source)
SAT_SOURCES = {
    "SNPP": ("SV-C2", "VIIRS_SNPP_NRT", "VIIRS_SNPP_SP"),
    "NOAA20": ("J1V-C2", "VIIRS_NOAA20_NRT", "VIIRS_NOAA20_SP"),
    "NOAA21": ("J2V-C2", "VIIRS_NOAA21_NRT", "VIIRS_NOAA21_SP"),
}


def load_firms_map_key(explicit_key: str | None = None) -> str | None:
    """
    Resolve the NASA FIRMS MAP_KEY in priority order:
      1. Explicit argument (--map-key)
      2. FIRMS_MAP_KEY environment variable
      3. ~/.firms_map_key
      4. /scratch/ey42/ik6014/fireatlas/.firms_map_key
    """
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    if env_key:
        return env_key
    for key_file in DEFAULT_KEY_FILES:
        try:
            if key_file.is_file():
                val = key_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
                if val:
                    return val
        except OSError:
            continue
    return None


def check_existing_firms_coverage(
    start_date: date,
    end_date: date,
    output_dir: Path = DEFAULT_FIRMS_DIR,
    sats: list[str] | None = None,
) -> tuple[bool, date | None]:
    """
    Inspect existing CSV files in output_dir (/scratch/ey42/ik6014/fireatlas/data/viirs_firm/)
    to determine whether [start_date, end_date] is already covered for all required VIIRS sensors.

    Returns:
      (is_fully_covered, earliest_missing_date)
      - If all days in [start_date, end_date] are covered for every satellite: (True, None)
      - Otherwise: (False, earliest_missing_date) where earliest_missing_date >= start_date
        is the first date not covered across all satellites.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return False, start_date

    if sats is None:
        sats = list(SAT_SOURCES.keys())

    total_days = (end_date - start_date).days + 1
    if total_days <= 0:
        return True, None

    range_re = re.compile(r"fire_nrt_([A-Za-z0-9\-]+)_(\d{8})_(\d{8})(?:_confident)?\.csv$")
    earliest_missing_overall: date | None = None

    for sat in sats:
        prefix, _, _ = SAT_SOURCES[sat]
        intervals: list[tuple[date, date]] = []

        for csv_path in sorted(output_dir.glob(f"fire_nrt_{prefix}_*.csv")):
            m = range_re.match(csv_path.name)
            if m and csv_path.stat().st_size > 100:
                try:
                    s_d = datetime.strptime(m.group(2), "%Y%m%d").date()
                    e_d = datetime.strptime(m.group(3), "%Y%m%d").date()
                    intervals.append((s_d, e_d))
                except ValueError:
                    continue

        # Check day-by-day coverage for this satellite across [start_date, end_date]
        sat_missing_first: date | None = None
        cursor = start_date
        while cursor <= end_date:
            if not any(s_d <= cursor <= e_d for s_d, e_d in intervals):
                sat_missing_first = cursor
                break
            cursor += timedelta(days=1)

        if sat_missing_first is not None:
            if earliest_missing_overall is None or sat_missing_first < earliest_missing_overall:
                earliest_missing_overall = sat_missing_first

    if earliest_missing_overall is None:
        return True, None
    return False, earliest_missing_overall


def parse_date(date_str: str) -> date:
    date_str = date_str.strip()
    if len(date_str) == 7:
        return datetime.strptime(date_str + "-01", "%Y-%m-%d").date()
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def _http_get_text(url: str, retries: int = 3, backoff: float = 2.0) -> str:
    """Fetch text from URL with simple retry/backoff."""
    req = urllib.request.Request(url, headers={"User-Agent": "FireAtlas-Gadi-Pipeline/1.0"})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {exc}") from exc
            wait = backoff * attempt
            print(f"  Request failed ({exc}); retrying in {wait:.1f}s ({attempt}/{retries})...")
            time.sleep(wait)
    return ""


def get_data_availability(map_key: str) -> dict[str, tuple[date, date]]:
    """
    Query https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{MAP_KEY}/ALL
    Returns dict mapping data_id -> (min_date, max_date).
    """
    url = f"{FIRMS_API_BASE}/data_availability/csv/{map_key}/ALL"
    try:
        text = _http_get_text(url)
        df = pd.read_csv(io.StringIO(text))
        avail = {}
        for _, row in df.iterrows():
            data_id = str(row["data_id"]).strip()
            min_d = datetime.strptime(str(row["min_date"]).strip(), "%Y-%m-%d").date()
            max_d = datetime.strptime(str(row["max_date"]).strip(), "%Y-%m-%d").date()
            avail[data_id] = (min_d, max_d)
        return avail
    except Exception as exc:
        print(f"Warning: Could not query data_availability endpoint ({exc}). Will try NRT/SP directly.")
        return {}


def fetch_area_chunk(
    map_key: str,
    source: str,
    bbox: str,
    chunk_start: date,
    day_range: int,
) -> pd.DataFrame:
    """Fetch a single 1..5 day chunk from the FIRMS Area CSV API."""
    date_str = chunk_start.strftime("%Y-%m-%d")
    url = f"{FIRMS_API_BASE}/area/csv/{map_key}/{source}/{bbox}/{day_range}/{date_str}"
    text = _http_get_text(url).strip()

    if not text:
        return pd.DataFrame()
    if "Invalid MAP_KEY" in text or "exceeded" in text.lower() or text.startswith("Error"):
        raise RuntimeError(f"FIRMS API error for {source} ({date_str}): {text[:200]}")

    df = pd.read_csv(io.StringIO(text), low_memory=False)
    return df


def choose_sources_for_chunk(
    sat: str,
    chunk_start: date,
    chunk_end: date,
    availability: dict[str, tuple[date, date]],
    source_mode: str = "auto",
) -> list[str]:
    """Determine whether to query NRT, SP, or both for a given date chunk."""
    _, nrt_src, sp_src = SAT_SOURCES[sat]
    if source_mode == "nrt":
        return [nrt_src]
    if source_mode == "sp":
        return [sp_src]

    # Auto mode: use data_availability table if available
    if availability:
        selected = []
        for src in (sp_src, nrt_src):
            if src in availability:
                min_d, max_d = availability[src]
                if chunk_start <= max_d and chunk_end >= min_d:
                    selected.append(src)
        if selected:
            return selected

    return [nrt_src, sp_src]


def download_firms_for_date_range(
    start_date: date,
    end_date: date,
    map_key: str | None = None,
    output_dir: Path = DEFAULT_FIRMS_DIR,
    bbox: str = DEFAULT_BBOX,
    sats: list[str] | None = None,
    chunk_days: int = 5,
    source_mode: str = "auto",
    pad_utc_days: int = 1,
    clean_old_csvs: bool = False,
    force_download: bool = False,
) -> list[Path]:
    """
    Download FIRMS VIIRS active fire detections for [start_date, end_date]
    (padded by +/- pad_utc_days in UTC) and write per-satellite CSV files
    into output_dir. Automatically skips already-covered dates in output_dir
    unless force_download or clean_old_csvs is True.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if sats is None:
        sats = list(SAT_SOURCES.keys())

    if clean_old_csvs:
        for old_csv in output_dir.glob("*.csv"):
            old_csv.unlink()
    elif not force_download:
        covered, missing_start = check_existing_firms_coverage(
            start_date=start_date,
            end_date=end_date,
            output_dir=output_dir,
            sats=sats,
        )
        if covered:
            print(
                f"FIRMS CSVs in {output_dir} already cover {start_date} to {end_date} "
                f"for {sats}. Skipping FIRMS API download."
            )
            return sorted(output_dir.glob("*_confident.csv"))
        if missing_start is not None and missing_start > start_date:
            print(
                f"Existing FIRMS CSVs in {output_dir} already cover {start_date} to "
                f"{missing_start - timedelta(days=1)}; downloading only missing window "
                f"{missing_start} to {end_date}."
            )
            start_date = missing_start

    map_key = load_firms_map_key(map_key)
    if not map_key:
        raise ValueError(
            "A NASA FIRMS API MAP_KEY is required. Pass --map-key, set FIRMS_MAP_KEY env var, "
            "or store it in ~/.firms_map_key or /scratch/ey42/ik6014/fireatlas/.firms_map_key. "
            "Get a free key at https://firms.modaps.eosdis.nasa.gov/api/map_key/"
        )
    if not (1 <= chunk_days <= 5):
        raise ValueError("FIRMS Area API requires chunk_days between 1 and 5.")

    # Pad UTC query range by 1 day on each side so Australian local time (UTC+8..+10)
    # covers all of start_date 00:00 through end_date 23:59.
    utc_start = start_date - timedelta(days=pad_utc_days)
    utc_end = end_date + timedelta(days=pad_utc_days)

    print(f"Checking FIRMS data availability for {sats}...")
    availability = get_data_availability(map_key)
    for src_id, (min_d, max_d) in sorted(availability.items()):
        if "VIIRS" in src_id:
            print(f"  {src_id}: {min_d} -> {max_d}")

    saved_paths: list[Path] = []
    range_tag = f"{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"

    for sat in sats:
        prefix, _, _ = SAT_SOURCES[sat]
        print(f"\nDownloading {sat} ({prefix}) for UTC {utc_start} to {utc_end} (chunk={chunk_days}d)...")
        sat_chunks: list[pd.DataFrame] = []

        cursor = utc_start
        while cursor <= utc_end:
            days_left = (utc_end - cursor).days + 1
            step = min(chunk_days, days_left)
            chunk_end = cursor + timedelta(days=step - 1)

            sources = choose_sources_for_chunk(sat, cursor, chunk_end, availability, source_mode=source_mode)
            for src in sources:
                try:
                    df_chunk = fetch_area_chunk(map_key, src, bbox, cursor, step)
                    if not df_chunk.empty:
                        if "version" not in df_chunk.columns:
                            df_chunk["version"] = "NRT" if src.endswith("_NRT") else "SP"
                        sat_chunks.append(df_chunk)
                        print(f"  [{src}] {cursor} (+{step}d): {len(df_chunk):,} detections")
                except Exception as exc:
                    print(f"  Warning: [{src}] {cursor} (+{step}d) failed: {exc}")
                # Polite pause to stay well under FIRMS rate limits
                time.sleep(0.25)

            cursor = chunk_end + timedelta(days=1)

        out_raw = output_dir / f"fire_nrt_{prefix}_{range_tag}.csv"
        out_conf = output_dir / f"fire_nrt_{prefix}_{range_tag}_confident.csv"

        if sat_chunks:
            sat_df = pd.concat(sat_chunks, ignore_index=True)
            # Deduplicate any overlapping SP/NRT or boundary records
            dedup_cols = [c for c in ["latitude", "longitude", "acq_date", "acq_time"] if c in sat_df.columns]
            if dedup_cols:
                sat_df = sat_df.drop_duplicates(subset=dedup_cols, keep="first")
            sat_df.to_csv(out_raw, index=False)

            conf_col = next((c for c in sat_df.columns if c.lower() == "confidence"), None)
            if conf_col:
                conf_df = sat_df[sat_df[conf_col].astype(str).str.lower().isin(["n", "h", "nominal", "high"])]
            else:
                conf_df = sat_df
            conf_df.to_csv(out_conf, index=False)
            print(
                f"Saved {sat}: {len(sat_df):,} raw -> {out_raw.name} | "
                f"{len(conf_df):,} confident ('n'/'h') -> {out_conf.name}"
            )
            saved_paths.append(out_conf)
        else:
            print(f"Warning: No detections returned for {sat} in {utc_start}..{utc_end}.")

    return saved_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download VIIRS active fire CSVs for Australia from the NASA FIRMS API."
    )
    parser.add_argument(
        "--start-date",
        default=os.environ.get("START_DATE"),
        required=not bool(os.environ.get("START_DATE")),
        help="Start date (YYYY-MM-DD), e.g. 2025-09-01.",
    )
    parser.add_argument(
        "--end-date",
        default=os.environ.get("END_DATE"),
        required=not bool(os.environ.get("END_DATE")),
        help="End date (YYYY-MM-DD), e.g. 2026-09-30.",
    )
    parser.add_argument(
        "--map-key",
        default=load_firms_map_key(),
        help="NASA FIRMS API MAP_KEY (or set FIRMS_MAP_KEY env var / ~/.firms_map_key).",
    )
    parser.add_argument(
        "--firms-dir",
        type=Path,
        default=Path(os.environ.get("FIRMS_DIR", DEFAULT_FIRMS_DIR)),
        help=f"Directory to save downloaded CSVs (default: {DEFAULT_FIRMS_DIR}).",
    )
    parser.add_argument(
        "--bbox",
        default=DEFAULT_BBOX,
        help=f"Bounding box 'west,south,east,north' (default: {DEFAULT_BBOX}).",
    )
    parser.add_argument(
        "--source-mode",
        choices=["auto", "nrt", "sp"],
        default="auto",
        help="Query mode: 'auto' (use SP+NRT based on date availability), 'nrt', or 'sp' (default: auto).",
    )
    parser.add_argument(
        "--clean-old-csvs",
        action="store_true",
        help="Remove existing *.csv files in --firms-dir before downloading.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download the full requested date range even if files in --firms-dir already cover it.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check if --firms-dir covers [start-date, end-date]; prints COVERED or MISSING:<YYYY-MM-DD> and exits.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    s_date = parse_date(args.start_date)
    e_date = parse_date(args.end_date)
    if args.check_only:
        covered, missing_start = check_existing_firms_coverage(
            start_date=s_date,
            end_date=e_date,
            output_dir=args.firms_dir,
        )
        if covered:
            print(f"COVERED:{s_date}:{e_date}")
        else:
            print(f"MISSING:{missing_start}:{e_date}")
        sys.exit(0)

    download_firms_for_date_range(
        start_date=s_date,
        end_date=e_date,
        map_key=args.map_key,
        output_dir=args.firms_dir,
        bbox=args.bbox,
        source_mode=args.source_mode,
        clean_old_csvs=args.clean_old_csvs,
        force_download=args.force_download,
    )

