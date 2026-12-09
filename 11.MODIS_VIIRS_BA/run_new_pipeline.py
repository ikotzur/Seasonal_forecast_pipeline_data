#!/usr/bin/env python3
"""
run_new_pipeline.py — fresh rebuild of the MODIS+VIIRS burned-area cube
in 11.MODIS_VIIRS_BA, using the validated exact-pyproj reprojection
method throughout (no rasterio.warp.reproject/GDAL approximate
transformer anywhere in this pipeline).

Design:
  - Reference grid loaded DIRECTLY from locations_layer.nc.

  - FINAL CUBE uses the strict handoff:
        MCD64A1 (MODIS)  for 2000-11 .. 2012-01
        VNP64A1 (VIIRS)  for 2012-02 .. present

  - BUT both products are downloaded and processed across their FULL
    available ranges, into SEPARATE monthly directories:
        1.Monthly_nc_MCD64A1/   (2000-11 .. latest MCD64A1 available)
        1.Monthly_nc_VNP64A1/   (2012-02 .. latest VNP64A1 available)
    This preserves the full MCD64A1/VNP64A1 OVERLAP PERIOD (2012-02
    onward, wherever both exist) so the two products can be compared
    against each other directly.

    Keeping them in separate folders (rather than one shared folder)
    matters: in a shared folder, both products want the same
    BA_YYYY-MM.nc filename for overlap months, so one would silently
    overwrite or skip the other and the overlap would be lost.

  - VNP64A1's raw granules are REUSED from 10.MODIS_VIIRS_BA/0.Raw_VNP64A1
    (already downloaded, already verified) via a symlink — no re-download.

MONTHLY-UPDATE + LAND-MASK CHANGES (marked  # <- UPDATE / # <- MASK):
  - MCD64A1 is FROZEN at 2000-11 .. 2012-02 (all the cube uses). It is only
    downloaded/processed if any of those months is missing (first build).
    New MCD64A1 months are no longer fetched.
  - VNP64A1 is checked for NEW granules on every run, starting from the
    month after the latest processed VNP64A1 month up to today. Already
    downloaded files are skipped by earthaccess. (Previously the download
    was skipped whenever the symlinked raw folder existed, and the end date
    was fixed at 2026-06-30, so the cube could not grow.)
  - A month is only processed once ALL its tiles are published (see
    generic_ba_pipeline.process_months). A partly published month waits
    for the next run instead of being saved with missing areas.
  - The cube only contains an unbroken run of months: if a month is missing
    or incomplete, the cube stops at the month before it (with a warning),
    so band order always equals calendar order.
  - Land mask: non-land cells are written as the fill value -128 (read as
    NaN by xarray), using the shared landmask_utils.get_land_mask(). Only
    the final cube is masked; the monthly BA_YYYY-MM.nc files stay
    unmasked, so validate_overlap.py / regional_overlay_maps.py are unaffected.
  - The cube is written to a temporary file and renamed at the end, so a
    crash mid-write never leaves you without a cube.
"""

import sys
import logging
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parent))

import xarray as xr
import numpy as np

from generic_ba_pipeline import download_granules, process_months

# <- MASK: shared land-mask helper (same one used by all other predictors)
UTILS_DIR = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/utils"
sys.path.insert(0, UTILS_DIR)
from landmask_utils import get_land_mask                             # <- MASK

# =============================================================================
# CONFIG
# =============================================================================

BASE_DIR = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/11.MODIS_VIIRS_BA")
LOCATIONS_LAYER = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/0.Lat_Lon_layer/locations_layer.nc")

OLD_VNP_RAW_DIR = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/10.MODIS_VIIRS_BA/0.Raw_VNP64A1")

RAW_MCD_DIR = BASE_DIR / "0.Raw_MCD64A1"
RAW_VNP_DIR = BASE_DIR / "0.Raw_VNP64A1"          # symlink to OLD_VNP_RAW_DIR

# Separate monthly dirs so the overlap period is preserved for both products
MONTHLY_MCD_DIR = BASE_DIR / "1.Monthly_nc_MCD64A1"
MONTHLY_VNP_DIR = BASE_DIR / "1.Monthly_nc_VNP64A1"

OUTPUT_CUBE = BASE_DIR / "MODIS_VNP64A1_BA_005_Aus.nc"

BBOX_WSEN = (110.0, -44.0, 155.0, -10.0)

MCD64A1_SHORT_NAME = "MCD64A1"
MCD64A1_VERSION = "061"   # self-diagnosing fallback will report the correct
                          # value if this is wrong
VNP64A1_SHORT_NAME = "VNP64A1"
VNP64A1_VERSION = "002"

# Download/process ranges.
# <- UPDATE: MCD64A1 frozen at its cube range; VNP64A1 has no end date --
# each run looks for new months up to today.
MCD64A1_START = date(2000, 11, 1)
MCD64A1_END = date(2012, 2, 29)            # <- UPDATE (was date.today())
VNP64A1_START = date(2012, 2, 1)
# VNP64A1_END removed                      # <- UPDATE (was 2026-06-30)

FILL_VALUE = np.int8(-128)                 # <- MASK: non-land cells in the cube

# THE STRICT HANDOFF for the final merged cube:
MODIS_END_LABEL = "2012-02"       # MCD64A1 used up to and including this month
VIIRS_START_LABEL = "2012-03"     # VNP64A1 used from this month onward


def setup_logging():
    logger = logging.getLogger("new_pipeline")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                                            datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(handler)
    return logger


def load_reference_grid(logger):
    logger.info(f"Loading reference grid directly from: {LOCATIONS_LAYER}")
    ds = xr.open_dataset(LOCATIONS_LAYER)
    lats = ds["lat"].values
    lons = ds["lon"].values
    logger.info(f"  {len(lats)} lats ({lats[0]} -> {lats[-1]}), "
                f"{len(lons)} lons ({lons[0]} -> {lons[-1]})")
    return lats, lons


def link_existing_vnp64a1_raw(logger):
    """Reuse already-downloaded, already-verified VNP64A1 granules from the
    old folder via symlink instead of re-downloading 5.8GB."""
    if RAW_VNP_DIR.exists() or RAW_VNP_DIR.is_symlink():
        logger.info(f"  {RAW_VNP_DIR} already exists — leaving as-is.")
        return True
    if not OLD_VNP_RAW_DIR.exists():
        logger.warning(f"  {OLD_VNP_RAW_DIR} not found — VNP64A1 will need downloading.")
        return False
    RAW_VNP_DIR.symlink_to(OLD_VNP_RAW_DIR)
    n_files = len(list(RAW_VNP_DIR.glob("*.hdf")))
    logger.info(f"  Symlinked {RAW_VNP_DIR} -> {OLD_VNP_RAW_DIR} "
                f"({n_files} files, no re-download)")
    return True


def month_labels(start_label, end_label):
    """<- UPDATE: all 'YYYY-MM' labels from start to end inclusive."""
    y, m = map(int, start_label.split("-"))
    ye, me = map(int, end_label.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def next_month_start(label):
    """<- UPDATE: first day of the month after 'YYYY-MM'."""
    y, m = map(int, label.split("-"))
    return date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)


def missing_mcd_months():
    """<- UPDATE: MCD64A1 months the cube needs (2000-11..2012-02) that have
    no monthly file yet. Empty after the first build."""
    have = {f.stem.replace("BA_", "") for f in MONTHLY_MCD_DIR.glob("BA_????-??.nc")}
    need = month_labels(f"{MCD64A1_START.year}-{MCD64A1_START.month:02d}", MODIS_END_LABEL)
    return [l for l in need if l not in have]


def latest_vnp_month():
    """<- UPDATE: latest processed VNP64A1 month ('YYYY-MM'), or None."""
    labels = sorted(f.stem.replace("BA_", "") for f in MONTHLY_VNP_DIR.glob("BA_????-??.nc"))
    return labels[-1] if labels else None


def build_final_cube(lats, lons, logger):
    """Build the merged cube using the STRICT handoff:
    MCD64A1 for <= MODIS_END_LABEL, VNP64A1 for >= VIIRS_START_LABEL.
    Writes incrementally (one band at a time) to stay within 8GB RAM —
    loading all 307 bands at once requires ~9GB+ with Python overhead."""
    import netCDF4 as nc4

    logger.info("=" * 65)
    logger.info("BUILDING FINAL CUBE (strict handoff, incremental write)")
    logger.info(f"  MCD64A1 : 2000-11 .. {MODIS_END_LABEL}")
    logger.info(f"  VNP64A1 : {VIIRS_START_LABEL} .. present")
    logger.info("=" * 65)

    mcd_files = {f.stem.replace("BA_", ""): f
                 for f in MONTHLY_MCD_DIR.glob("BA_????-??.nc")}
    vnp_files = {f.stem.replace("BA_", ""): f
                 for f in MONTHLY_VNP_DIR.glob("BA_????-??.nc")}

    selected = []  # (label, path, source)
    for label in sorted(mcd_files):
        if label <= MODIS_END_LABEL:
            selected.append((label, mcd_files[label], "MCD64A1"))
    for label in sorted(vnp_files):
        if label >= VIIRS_START_LABEL:
            selected.append((label, vnp_files[label], "VNP64A1"))

    selected.sort(key=lambda t: t[0])

    if not selected:
        logger.error("No monthly files selected for the cube — nothing to build.")
        return

    # <- UPDATE: keep only an unbroken run of months from the start, so band
    # position always equals calendar month (a gap would silently shift
    # every later month by one).
    expected = month_labels(selected[0][0], selected[-1][0])
    have = [t[0] for t in selected]
    if have != expected:
        first_gap = next(e for e, h in zip(expected, have + [None] * len(expected)) if e != h)
        selected = [t for t in selected if t[0] < first_gap]
        logger.warning(f"  Month {first_gap} is missing -- cube stops at "
                       f"{selected[-1][0]}. Later months will be added once "
                       f"{first_gap} is available.")

    n_mcd = sum(1 for _, _, s in selected if s == "MCD64A1")
    n_vnp = sum(1 for _, _, s in selected if s == "VNP64A1")
    logger.info(f"  Selected {len(selected)} official bands: {n_mcd} MCD64A1 + {n_vnp} VNP64A1")
    logger.info(f"  Official range: {selected[0][0]} -> {selected[-1][0]}")

    # Check if OUTPUT_CUBE currently contains FEDS gap-filled months:
    # - Any FEDS month <= selected[-1][0] is now superseded (refilled) by official VNP64A1.
    # - Any contiguous FEDS month(s) > selected[-1][0] still in the latency window are retained
    #   at the tail so the cube does not shrink backward before official VNP64A1 catches up.
    trailing_feds = []   # list of (label, int8_layer)
    refilled_feds = []
    if OUTPUT_CUBE.exists():
        try:
            with nc4.Dataset(str(OUTPUT_CUBE), "r") as old_ds:
                old_ds.set_auto_mask(False)
                if "band" in old_ds.variables and "source" in old_ds.variables:
                    old_bands = [b.decode() if isinstance(b, bytes) else str(b)
                                 for b in old_ds.variables["band"][:]]
                    old_srcs = [s.decode() if isinstance(s, bytes) else str(s)
                                for s in old_ds.variables["source"][:]]
                    last_off = selected[-1][0]
                    expect_next = f"{next_month_start(last_off).year}-{next_month_start(last_off).month:02d}"
                    for idx_old, (b_old, s_old) in enumerate(zip(old_bands, old_srcs)):
                        if str(s_old).startswith("FEDS"):
                            if b_old <= last_off:
                                refilled_feds.append(b_old)
                            elif b_old == expect_next:
                                arr = np.asarray(old_ds.variables["burned_area"][idx_old, :, :], dtype=np.int8).copy()
                                trailing_feds.append((b_old, arr))
                                nxt_d = next_month_start(b_old)
                                expect_next = f"{nxt_d.year}-{nxt_d.month:02d}"
        except Exception as exc:
            logger.warning(f"  Could not inspect existing cube for FEDS bands ({exc}); rebuilding from official only.")

    if refilled_feds:
        logger.info(f"  Refilling {len(refilled_feds)} FEDS gap-filled month(s) with official VNP64A1: {refilled_feds}")
    if trailing_feds:
        logger.info(f"  Preserving {len(trailing_feds)} trailing FEDS latency-gap month(s) after {selected[-1][0]}: "
                    f"{[t[0] for t in trailing_feds]}")

    # Report overlap
    overlap_labels = sorted(set(mcd_files) & set(vnp_files))
    if overlap_labels:
        logger.info(f"  OVERLAP available for comparison: {len(overlap_labels)} months "
                    f"({overlap_labels[0]} -> {overlap_labels[-1]})")
        logger.info(f"    MCD64A1 monthly files: {MONTHLY_MCD_DIR}")
        logger.info(f"    VNP64A1 monthly files: {MONTHLY_VNP_DIR}")
    else:
        logger.warning("  No overlap months found between the two products.")

    # <- MASK: land mask on the reference grid (True = land); stops if grids differ
    land_mask = get_land_mask(lats, lons)                             # <- MASK
    logger.info(f"  Land mask loaded: {int(land_mask.sum()):,} land cells "
                f"({land_mask.mean()*100:.2f}%); non-land -> {int(FILL_VALUE)}")

    # Write incrementally via netCDF4 directly — one band per iteration,
    # never holding more than one 6800x9000 int8 array in RAM at once.
    # <- UPDATE: write to a temporary file, then rename when complete.
    n_lat, n_lon = len(lats), len(lons)
    total_bands = len(selected) + len(trailing_feds)
    tmp_cube = OUTPUT_CUBE.with_name(OUTPUT_CUBE.name + ".tmp")
    if tmp_cube.exists():
        tmp_cube.unlink()

    with nc4.Dataset(str(tmp_cube), "w", format="NETCDF4") as dst:
        dst.createDimension("band", total_bands)
        dst.createDimension("lat", n_lat)
        dst.createDimension("lon", n_lon)

        v_band = dst.createVariable("band", str, ("band",))
        v_lat  = dst.createVariable("lat", "f8", ("lat",))
        v_lon  = dst.createVariable("lon", "f8", ("lon",))
        v_ba   = dst.createVariable("burned_area", "i1", ("band", "lat", "lon"),
                                     zlib=True, complevel=5,
                                     fill_value=FILL_VALUE)           # <- MASK
        v_src  = dst.createVariable("source", str, ("band",))

        v_lat[:] = lats
        v_lon[:] = lons

        dst.title = "MODIS (MCD64A1) + VIIRS (VNP64A1) burned area, Australia"
        base_desc = (
            f"MCD64A1 for 2000-11..{MODIS_END_LABEL}; VNP64A1 for {VIIRS_START_LABEL} "
            "onward. Reprojected via exact pyproj + Affine inversion onto "
            "locations_layer.nc reference grid. Source per band in 'source' variable. "
            f"Land-masked: non-land cells = {int(FILL_VALUE)} (_FillValue, NaN in xarray)."
        )
        if trailing_feds:
            base_desc += (f" | Appended {len(trailing_feds)} NRT FEDS month(s) "
                          f"({trailing_feds[0][0]} to {trailing_feds[-1][0]}).")
        dst.description = base_desc

        last_layer = None
        for i, (label, path, source) in enumerate(selected):
            ds = xr.open_dataset(path)
            layer = ds["burned_area"].values.astype("int8")
            ds.close()
            layer[~land_mask] = FILL_VALUE                            # <- MASK
            v_ba[i, :, :] = layer
            v_band[i] = label
            v_src[i] = source
            if i == len(selected) - 1:
                last_layer = layer
            if (i + 1) % 20 == 0:
                logger.info(f"    Written {i+1}/{total_bands} bands ...")

        # Write any retained trailing FEDS bands (enforcing Rule 2 rolling fuel mask from refilled official band)
        prev_burned = (last_layer == 1) if (last_layer is not None and refilled_feds) else None
        for k, (f_label, f_layer) in enumerate(trailing_feds):
            idx = len(selected) + k
            if prev_burned is not None:
                f_layer[(f_layer == 1) & prev_burned] = 0
                prev_burned = prev_burned | (f_layer == 1)
            f_layer[~land_mask] = FILL_VALUE
            v_ba[idx, :, :] = f_layer
            v_band[idx] = f_label
            v_src[idx] = "FEDS_NRT"
            logger.info(f"    Retained trailing FEDS band {idx+1}/{total_bands} ({f_label})")

    tmp_cube.replace(OUTPUT_CUBE)                                     # <- UPDATE
    size_mb = OUTPUT_CUBE.stat().st_size / 1e6
    end_label_final = trailing_feds[-1][0] if trailing_feds else selected[-1][0]
    logger.info(f"  Final cube saved: {OUTPUT_CUBE}  ({size_mb:.1f} MB)")
    logger.info(f"  Cube range: {selected[0][0]} -> {end_label_final}  "
                f"({total_bands} bands)")


def main():
    logger = setup_logging()
    logger.info("NEW PIPELINE (11.MODIS_VIIRS_BA) — start")

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    MONTHLY_MCD_DIR.mkdir(parents=True, exist_ok=True)
    MONTHLY_VNP_DIR.mkdir(parents=True, exist_ok=True)

    lats, lons = load_reference_grid(logger)

    # --- MCD64A1: frozen at 2000-11 .. 2012-02 (<- UPDATE) ---
    # Only fetched/processed if a month the cube needs is missing (first build).
    mcd_missing = missing_mcd_months()
    if mcd_missing:
        logger.info(f"MCD64A1: {len(mcd_missing)} cube month(s) missing "
                    f"({mcd_missing[0]} .. {mcd_missing[-1]}) -- downloading/processing.")
        download_granules(MCD64A1_SHORT_NAME, MCD64A1_VERSION, BBOX_WSEN,
                           MCD64A1_START, MCD64A1_END, RAW_MCD_DIR, logger)
        process_months(RAW_MCD_DIR, MONTHLY_MCD_DIR, "MCD64A1", lats, lons, logger,
                       end_label=MODIS_END_LABEL, require_complete=True)
    else:
        logger.info(f"MCD64A1: all cube months 2000-11 .. {MODIS_END_LABEL} present "
                    f"-- nothing to do (frozen).")

    # --- VNP64A1: look for NEW months every run (<- UPDATE) ---
    link_existing_vnp64a1_raw(logger)
    RAW_VNP_DIR.mkdir(parents=True, exist_ok=True)
    last_vnp = latest_vnp_month()
    search_start = next_month_start(last_vnp) if last_vnp else VNP64A1_START
    today = date.today()
    logger.info(f"VNP64A1: latest processed month = {last_vnp or 'none'}; "
                f"searching for new granules {search_start} -> {today}")
    if search_start <= today:
        download_granules(VNP64A1_SHORT_NAME, VNP64A1_VERSION, BBOX_WSEN,
                           search_start, today, RAW_VNP_DIR, logger,
                           diagnose_if_empty=(last_vnp is None))
    process_months(RAW_VNP_DIR, MONTHLY_VNP_DIR, "VNP64A1", lats, lons, logger,
                   require_complete=True)

    build_final_cube(lats, lons, logger)

    logger.info("NEW PIPELINE — complete.")
    logger.info(f"Output cube : {OUTPUT_CUBE}")
    logger.info(f"MCD64A1 months: {MONTHLY_MCD_DIR}")
    logger.info(f"VNP64A1 months: {MONTHLY_VNP_DIR}")


if __name__ == "__main__":
    main()
