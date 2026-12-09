#!/usr/bin/env python3
"""
generic_ba_pipeline.py — download + process a MODIS/VIIRS-family
burned-area product (MCD64A1 or VNP64A1) using the validated
modis_vnp_common reprojection core.

Self-diagnosing on the version string, same as the VNP64A1 pipeline:
tries the given version first, and if zero granules come back, queries
CMR directly for what's actually available and retries. This is exactly
the mechanism that caught the "2" vs "002" issue earlier.

MONTHLY-UPDATE CHANGES (marked  # <- UPDATE):
  - download_granules(diagnose_if_empty=False): when checking for NEW
    months, zero granules is normal (NASA hasn't published the next month
    yet). In that case it just reports "nothing new" instead of retrying
    with no version filter, which could pull in granules from a different
    product version.
  - process_months(require_complete=True): a month is only processed once
    ALL of its tiles are present. Without this, a month NASA had only
    partly published would be saved with missing tiles and then skipped
    forever as "already exists". Incomplete months are left for the next run.
"""

import os
import re
import logging
from pathlib import Path
from datetime import date
from collections import defaultdict

from modis_vnp_common import (
    mosaic_and_regrid_month,
    month_label_from_filename,
    save_monthly_nc,
)


def earthdata_login(logger):
    import earthaccess
    auth = earthaccess.login(strategy="environment" if "EARTHDATA_USERNAME" in os.environ
                              else "netrc")
    if not auth.authenticated:
        logger.error("Earthdata authentication failed — check .netrc or "
                      "EARTHDATA_USERNAME/EARTHDATA_PASSWORD.")
        raise SystemExit(1)
    logger.info("  Earthdata Login OK.")
    return auth


def discover_collections(short_name, logger):
    import earthaccess
    datasets = earthaccess.search_datasets(short_name=short_name)
    logger.info(f"  CMR collections matching short_name='{short_name}': {len(datasets)}")
    versions_found = []
    for ds in datasets:
        try:
            version = ds["umm"]["Version"]
            title = ds["umm"].get("EntryTitle", "?")
        except (KeyError, TypeError):
            version, title = "?", "?"
        versions_found.append(version)
        logger.info(f"    version='{version}'  title='{title}'")
    return versions_found


def download_granules(short_name, version, bbox_wsen, start_date, end_date,
                       raw_dir: Path, logger, diagnose_if_empty=True):
    import earthaccess

    logger.info("=" * 65)
    logger.info(f"DOWNLOAD — {short_name} v{version}")
    logger.info(f"  BBOX  : {bbox_wsen}")
    logger.info(f"  Range : {start_date} -> {end_date}")
    logger.info("=" * 65)

    earthdata_login(logger)
    raw_dir.mkdir(parents=True, exist_ok=True)

    results = earthaccess.search_data(
        short_name=short_name, version=version, bounding_box=bbox_wsen,
        temporal=(start_date.isoformat(), end_date.isoformat()),
    )
    logger.info(f"  Found {len(results)} granules with version='{version}'.")

    if not results and not diagnose_if_empty:                          # <- UPDATE
        logger.info("  No new granules published yet for this period -- "
                    "nothing to download.")                            # <- UPDATE
        return []                                                      # <- UPDATE

    if not results:
        logger.warning("  No granules found — checking what collections actually exist...")
        available_versions = discover_collections(short_name, logger)
        logger.warning("  Retrying with NO version filter...")
        results = earthaccess.search_data(
            short_name=short_name, bounding_box=bbox_wsen,
            temporal=(start_date.isoformat(), end_date.isoformat()),
        )
        logger.info(f"  Found {len(results)} granules without a version filter.")
        if results and available_versions:
            logger.warning(f"  FIX NEEDED: correct version is likely one of "
                            f"{sorted(set(available_versions))} — update the caller.")

    if not results:
        logger.error("  Still 0 granules. Check LP DAAC Data Pool access, bbox, date range.")
        return []

    downloaded = earthaccess.download(results, str(raw_dir))
    logger.info(f"  Download complete. {len(downloaded)} files present in {raw_dir}.")
    return downloaded


def tile_from_filename(fname: str) -> str:
    """Tile id (e.g. 'h29v11') from a MODIS/VIIRS granule filename."""  # <- UPDATE
    m = re.search(r"\.(h\d{2}v\d{2})\.", fname)
    if not m:
        raise ValueError(f"Could not parse tile from filename: {fname}")
    return m.group(1)


def expected_tiles(by_month):
    """
    <- UPDATE: the full tile set for this product over Australia = every tile
    that appears in at least half of the months on disk. Using "most months"
    rather than "any month" stops one odd historical file from blocking
    every future month.
    """
    counts = {}
    for paths in by_month.values():
        for t in {tile_from_filename(p.name) for p in paths}:
            counts[t] = counts.get(t, 0) + 1
    n_months = len(by_month)
    return {t for t, c in counts.items() if c >= n_months / 2}


def process_months(raw_dir: Path, monthly_dir: Path, source_label: str,
                    lats, lons, logger, start_label=None, end_label=None,
                    require_complete=False):
    """Group all granules in raw_dir by month and process each into a
    monthly binary layer, skipping months already saved.

    require_complete=True (<- UPDATE): only process a month once every
    expected tile is present; otherwise leave it for the next run."""
    import gc as gc_module

    all_granules = sorted(raw_dir.glob("*.h*v*.*.hdf")) or sorted(raw_dir.glob("*.h*v*.*.h5"))
    if not all_granules:
        logger.error(f"No granules found in {raw_dir}")
        return

    by_month = {}
    for g in all_granules:
        label = month_label_from_filename(g.name)
        if start_label and label < start_label:
            continue
        if end_label and label > end_label:
            continue
        by_month.setdefault(label, []).append(g)

    existing_labels = {f.stem.replace("BA_", "") for f in monthly_dir.glob("BA_????-??.nc")}

    full_tile_set = expected_tiles(by_month) if require_complete else set()  # <- UPDATE
    if require_complete:
        logger.info(f"  Complete month = all {len(full_tile_set)} tiles present "
                    f"(tiles seen in at least half of the {len(by_month)} months on disk)")

    logger.info("=" * 65)
    logger.info(f"PROCESS — {source_label}: {len(by_month)} months found in {raw_dir}")
    logger.info("=" * 65)

    for i, (label, granule_paths) in enumerate(sorted(by_month.items()), 1):
        if label in existing_labels:
            logger.info(f"  [{i}/{len(by_month)}] {label} — already exists, skipping.")
            continue
        if require_complete:                                           # <- UPDATE
            have = {tile_from_filename(p.name) for p in granule_paths}
            missing = sorted(full_tile_set - have)
            if missing:
                logger.warning(f"  [{i}/{len(by_month)}] {label} — INCOMPLETE: "
                               f"{len(have)}/{len(full_tile_set)} tiles, missing "
                               f"{missing}. Not processed; will retry next run.")
                continue
        logger.info(f"  [{i}/{len(by_month)}] {label} — {len(granule_paths)} tile(s)")
        try:
            layer = mosaic_and_regrid_month(granule_paths, lats, lons, logger)
        except Exception as e:
            logger.error(f"    Failed to process {label}: {e}")
            continue
        save_monthly_nc(layer, lats, lons, label, source_label, monthly_dir, logger)
        del layer
        if i % 12 == 0:
            gc_module.collect()

    logger.info(f"Process ({source_label}) complete.")
