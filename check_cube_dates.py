#!/usr/bin/env python3
"""
check_cube_dates.py -- show the first and last month of every temporal
netCDF cube in the seasonal-forecast pipeline folders.

Usage (login node is fine -- it only reads the time coordinate):
    module load python3/3.11.7
    source ~/venvs/elevation_env/bin/activate
    python3 check_cube_dates.py

Only .nc files directly inside each folder below are checked (not
subfolders), so the per-month folders like 1.Monthly_nc_VNP64A1 are skipped.
Edit FOLDERS if a cube lives somewhere else.

The table is printed and also saved to
    Seasonal_forecast_pipeline_data/check_cube_dates.txt
(overwritten each run).
"""

import warnings
from datetime import datetime
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
import xarray as xr

BASE = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data")

FOLDERS = [
    "11.MODIS_VIIRS_BA",
    "13.AWRA-L/2.monthly_cubes",
    "14.FireIgnitions",
    "15.Lightning/3.Lightning_data_2000_2026_RFS",
    "21.TSF",
    "24.ERA5_climate_data",
    "24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE",
    "25.kndvi",
    "26.pulse_magnitude",
    "27.time_since_peak",
]

# These cubes stamp each month with the first day of the FOLLOWING month
# (e.g. Sep 2026 is stored as 2026-10-01), so one month is subtracted here.
STAMPED_NEXT_MONTH = () # ("25.kndvi", "26.pulse_magnitude", "27.time_since_peak")

OUT_TXT = BASE / "check_cube_dates.txt"   # summary saved here on every run

TIME_NAMES = ("time", "valid_time", "band", "month", "date", "t")


def as_month(v):
    """Turn one time value (datetime, cftime, string, bytes) into 'YYYY-MM'."""
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, str):
        return v[:7].replace("_", "-")
    if isinstance(v, np.datetime64):
        return str(v.astype("datetime64[M]"))
    if hasattr(v, "year") and hasattr(v, "month"):          # cftime / datetime
        return f"{v.year}-{v.month:02d}"
    return str(v)


def prev_month(label):
    """'YYYY-MM' -> the month before."""
    y, m = int(label[:4]), int(label[5:7])
    return f"{y - 1}-12" if m == 1 else f"{y}-{m - 1:02d}"


def find_time_coord(ds):
    """Pick the time-like coordinate: a datetime coord first, then a known name."""
    for name in list(ds.coords) + list(ds.variables):
        if np.issubdtype(ds[name].dtype, np.datetime64) and ds[name].ndim == 1:
            return name
    for name in TIME_NAMES:
        if name in ds.variables and ds[name].ndim == 1:
            return name
    return None


def check(path):
    try:
        ds = xr.open_dataset(path, use_cftime=True)
    except Exception:
        ds = xr.open_dataset(path, decode_times=False)
    with ds:
        tname = find_time_coord(ds)
        if tname is None:
            return None, None, None, f"no time coordinate (dims: {dict(ds.sizes)})"
        vals = ds[tname].values
        if len(vals) == 0:
            return 0, None, None, f"'{tname}' is empty"
        units = ds[tname].attrs.get("units", "")
        if units.startswith("nanoseconds since 1970-01-01") and np.issubdtype(vals.dtype, np.integer):
            vals = vals.astype("datetime64[ns]")
            units = ""
        note = f"'{tname}'" + (f" [{units}] -- not decoded" if units and
                               np.issubdtype(vals.dtype, np.number) else "")
        return len(vals), as_month(vals[0]), as_month(vals[-1]), note


def main():
    rows = []
    for folder in FOLDERS:
        d = BASE / folder
        if not d.is_dir():
            rows.append((folder, "-", "", "", "", "folder not found"))
            continue
        files = sorted(d.glob("*.nc"))
        if not files:
            rows.append((folder, "-", "", "", "", "no .nc files"))
        for f in files:
            try:
                n, first, last, note = check(f)
            except Exception as e:
                n, first, last, note = None, None, None, f"ERROR: {e}"
            if folder in STAMPED_NEXT_MONTH and first and last:
                first, last = prev_month(first), prev_month(last)
                note += " (stored as start of next month; shifted back 1)"
            rows.append((folder, f.name, "" if n is None else str(n),
                         first or "", last or "", note))

    out = [f"Cube date check -- {datetime.now():%Y-%m-%d %H:%M}", ""]
    w = [max(len(r[i]) for r in rows + [("Folder", "File", "N", "First", "Last", "")])
         for i in range(5)]
    hdr = ("Folder", "File", "N", "First", "Last", "Note")
    out.append("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr[:5])) + "  Note")
    out.append("-" * (sum(w) + 10 + 20))
    for r in rows:
        out.append("  ".join(r[i].ljust(w[i]) for i in range(5)) + "  " + r[5])

    old_copy = ("backup", "original", "_to_")
    current = [r for r in rows if r[4][:4].isdigit()
               and not any(k in r[1] for k in old_copy)]
    if current:
        newest = max(r[4] for r in current)
        behind = [r for r in current if r[4] < newest]
        out.append("")
        out.append(f"Newest month across cubes: {newest}  "
                   "(backup/old copies ignored)")
        if behind:
            out.append("Behind that (burned area, TSF and Lightning normally "
                       "lag ERA5 by 1-2 months):")
            for r in behind:
                out.append(f"  {r[0]}/{r[1]}  ends {r[4]}")
        else:
            out.append("All current cubes end at that month.")

    text = "\n".join(out) + "\n"
    print(text, end="")
    try:
        OUT_TXT.write_text(text)
        print(f"\nSaved to {OUT_TXT}")
    except OSError as e:
        print(f"\nCould not save {OUT_TXT}: {e}")

if __name__ == "__main__":
    main()
