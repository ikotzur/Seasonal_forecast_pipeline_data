#!/usr/bin/env python3
"""
generate_predictor_reports.py
======================================================================
Generates inspection reports and diagnostic plots for all 25 dynamic
predictor NetCDF cubes updated by run_all_pipelines.sh.

For each predictor cube, produces:
  1. reports/<name>_report.txt
     - Dataset overview, variables, coordinates, spatial extent, global attrs
     - Temporal coverage (first month, last month, total months)
     - Last 13 months statistics: min, mean, max, and NaN/fill pixel count
  2. reports/<name>_summary.png
     - Left panel : Spatial map of the most recent month
     - Right panel: 13-month timeseries of spatial mean (with min/max range or
                    monthly mean markers), ending at the latest updated month
  3. reports/all_predictors_summary.txt
     - Master summary table across all 25 cubes (coverage + latest month stats)

Usage:
    python3 generate_predictor_reports.py [--months 13] [--only SUBSTR]
"""

import argparse
import os
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

BASE = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data")
REPORTS_DIR = BASE / "reports"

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

IGNORE_SUBSTRINGS = ("backup", "original", "_to_", "ingredients")
TIME_NAMES = ("time", "band", "valid_time", "month", "date", "t")


def as_month(v) -> str:
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, str):
        return v[:7].replace("_", "-")
    if isinstance(v, np.datetime64):
        return str(v.astype("datetime64[M]"))
    if hasattr(v, "year") and hasattr(v, "month"):
        return f"{v.year}-{v.month:02d}"
    return str(v)


def find_time_coord(ds: xr.Dataset) -> str | None:
    for name in list(ds.coords) + list(ds.variables):
        if np.issubdtype(ds[name].dtype, np.datetime64) and ds[name].ndim == 1:
            return name
    for name in TIME_NAMES:
        if name in ds.variables and ds[name].ndim == 1:
            return name
    return None


def find_spatial_var(ds: xr.Dataset, tdim: str) -> str:
    candidates = [
        v for v, da in ds.data_vars.items()
        if da.ndim == 3 and tdim in da.dims and "lat" in da.dims and "lon" in da.dims
    ]
    if candidates:
        return candidates[0]
    candidates = [v for v, da in ds.data_vars.items() if da.ndim >= 2]
    if candidates:
        return candidates[0]
    return list(ds.data_vars)[0]


def discover_cubes(only: str | None = None) -> list[tuple[str, Path]]:
    cubes: list[tuple[str, Path]] = []
    for folder in FOLDERS:
        d = BASE / folder
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.nc")):
            if any(k in f.name.lower() for k in IGNORE_SUBSTRINGS):
                continue
            if only and only.lower() not in f.name.lower() and only.lower() not in folder.lower():
                continue
            cubes.append((folder, f))
    return cubes


def open_cube(path: Path) -> xr.Dataset:
    for engine in ("h5netcdf", "netcdf4"):
        try:
            return xr.open_dataset(path, engine=engine, use_cftime=True)
        except Exception:
            continue
    return xr.open_dataset(path, decode_times=False)


def process_cube(folder: str, path: Path, n_months: int = 13) -> dict:
    stem = path.stem
    out_txt = REPORTS_DIR / f"{stem}_report.txt"
    out_png = REPORTS_DIR / f"{stem}_summary.png"

    ds = open_cube(path)
    try:
        tdim = find_time_coord(ds)
        if tdim is None:
            raise RuntimeError(f"No time coordinate found in {path}")
        vname = find_spatial_var(ds, tdim)
        da = ds[vname]

        t_vals = ds[tdim].values
        units = ds[tdim].attrs.get("units", "")
        if units.startswith("nanoseconds since 1970-01-01") and np.issubdtype(t_vals.dtype, np.integer):
            t_vals = t_vals.astype("datetime64[ns]")

        months_all = [as_month(v) for v in t_vals]
        n_total = len(months_all)
        first_ym, last_ym = months_all[0], months_all[-1]

        lat = ds["lat"].values
        lon = ds["lon"].values
        total_pixels = len(lat) * len(lon)

        # Slice last N months one by one to keep RAM low (~1-2 GB max)
        start_idx = max(0, n_total - n_months)
        sel_indices = list(range(start_idx, n_total))
        sel_months = [months_all[i] for i in sel_indices]

        stats_rows = []
        last_slice = None
        for idx in sel_indices:
            arr = np.asarray(da.isel({tdim: idx}).values, dtype=np.float64)
            valid = np.isfinite(arr)
            n_nan = int(total_pixels - valid.sum())
            pct_nan = (n_nan / total_pixels) * 100.0
            if valid.any():
                vals = arr[valid]
                mean_v = float(vals.mean())
                min_v = float(vals.min())
                max_v = float(vals.max())
            else:
                mean_v = min_v = max_v = np.nan
            stats_rows.append((months_all[idx], mean_v, min_v, max_v, n_nan, pct_nan))
            if idx == sel_indices[-1]:
                last_slice = arr

        # Write per-predictor text report (kndvi_report.txt style)
        lines = [
            "=" * 74,
            f"{vname} NetCDF Inspection Report",
            f"File   : {path}",
            f"Folder : {folder}",
            f"Run at : {datetime.now():%Y-%m-%d %H:%M:%S}",
            "=" * 74,
            "",
            "[1] DATASET OVERVIEW",
            "-" * 40,
            str(ds),
            "",
            "[2] DATA VARIABLE",
            "-" * 40,
            f"  Variable : {vname}",
            f"  Dims     : {da.dims}",
            f"  Shape    : {da.shape}",
            f"  Dtype    : {da.dtype}",
            f"  Attrs    : {da.attrs}",
            "",
            "[3] TEMPORAL & SPATIAL COVERAGE",
            "-" * 40,
            f"  Time coord : {tdim} ({n_total} months: {first_ym} -> {last_ym})",
            f"  Latitude   : {float(lat.min()):.4f} to {float(lat.max()):.4f} (n={len(lat)})",
            f"  Longitude  : {float(lon.min()):.4f} to {float(lon.max()):.4f} (n={len(lon)})",
            f"  Resolution : ~{abs(float(np.diff(lat).mean())):.5f} deg x {abs(float(np.diff(lon).mean())):.5f} deg",
            "",
            f"[4] LAST {len(stats_rows)} MONTHS STATISTICS (mean, min, max, NaN count)",
            "-" * 40,
        ]
        for ym, mean_v, min_v, max_v, n_nan, pct_nan in stats_rows:
            m_s = f"{mean_v:.4f}" if np.isfinite(mean_v) else "NaN"
            mn_s = f"{min_v:.4f}" if np.isfinite(min_v) else "NaN"
            mx_s = f"{max_v:.4f}" if np.isfinite(max_v) else "NaN"
            lines.append(
                f"  t={ym}  | Mean: {m_s:>11} | Min: {mn_s:>11} | Max: {mx_s:>11} | "
                f"NaN pixels: {n_nan:,} ({pct_nan:5.2f}%)"
            )

        lines.extend(["", "[5] GLOBAL ATTRIBUTES", "-" * 40])
        if ds.attrs:
            for k, v in ds.attrs.items():
                lines.append(f"  {k}: {v}")
        else:
            lines.append("  (none)")
        lines.extend(["", "=" * 74, "End of report.", "=" * 74])

        out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Plot 2-panel summary: Spatial map of latest month + 13-month mean timeseries
        fig, (ax_map, ax_ts) = plt.subplots(
            1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]}
        )

        # Panel 1: Spatial map (downsample 4x for fast, crisp rendering)
        step = max(1, len(lat) // 1700)
        sub_map = last_slice[::step, ::step]
        sub_lat = lat[::step]
        sub_lon = lon[::step]
        valid_map = sub_map[np.isfinite(sub_map)]
        if valid_map.size > 0:
            vmin = float(np.nanpercentile(valid_map, 2))
            vmax = float(np.nanpercentile(valid_map, 98))
            if vmin == vmax:
                vmin, vmax = float(valid_map.min()), float(valid_map.max())
        else:
            vmin, vmax = 0.0, 1.0

        im = ax_map.imshow(
            sub_map,
            origin="lower" if sub_lat[0] < sub_lat[-1] else "upper",
            extent=[float(sub_lon.min()), float(sub_lon.max()), float(sub_lat.min()), float(sub_lat.max())],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        fig.colorbar(im, ax=ax_map, shrink=0.82, pad=0.02, label=f"{vname} ({da.attrs.get('units', '')})".strip())
        ax_map.set_title(f"{stem}\nLatest Month: {last_ym}", fontsize=12, fontweight="bold")
        ax_map.set_xlabel("Longitude (°E)")
        ax_map.set_ylabel("Latitude (°N)")

        # Panel 2: 13-month spatial-mean timeseries
        ts_means = [r[1] for r in stats_rows]
        x_idx = np.arange(len(sel_months))
        ax_ts.plot(x_idx, ts_means, marker="o", linewidth=2, color="#1f77b4", label="Spatial Mean")
        ax_ts.scatter([x_idx[-1]], [ts_means[-1]], color="#d62728", zorder=5, s=60, label=f"Latest ({last_ym})")
        ax_ts.set_xticks(x_idx)
        ax_ts.set_xticklabels(sel_months, rotation=45, ha="right", fontsize=9)
        ax_ts.set_title(f"Spatial Mean — Last {len(sel_months)} Months ({sel_months[0]} to {last_ym})", fontsize=12, fontweight="bold")
        ax_ts.set_ylabel(f"Mean {vname}")
        ax_ts.grid(True, linestyle="--", alpha=0.4)
        ax_ts.legend(loc="best", fontsize=9)

        plt.tight_layout()
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close(fig)

        latest = stats_rows[-1]
        return {
            "folder": folder,
            "file": path.name,
            "var": vname,
            "n_months": n_total,
            "first": first_ym,
            "last": last_ym,
            "mean": latest[1],
            "min": latest[2],
            "max": latest[3],
            "status": "OK",
        }
    finally:
        ds.close()


def main():
    parser = argparse.ArgumentParser(description="Generate inspection reports and plots for all pipeline predictors.")
    parser.add_argument("--months", type=int, default=13, help="Number of trailing months in timeseries/stats (default: 13).")
    parser.add_argument("--only", default=None, help="Optional case-insensitive substring filter on folder/filename.")
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cubes = discover_cubes(only=args.only)
    print(f"Found {len(cubes)} predictor cube(s). Writing reports to {REPORTS_DIR} ...")

    summary_rows = []
    for folder, path in cubes:
        print(f"  Processing {folder}/{path.name} ...", flush=True)
        try:
            res = process_cube(folder, path, n_months=args.months)
            summary_rows.append(res)
            print(f"    -> {res['first']}..{res['last']} ({res['n_months']} mo) | "
                  f"mean={res['mean']:.4f}, min={res['min']:.4f}, max={res['max']:.4f}", flush=True)
        except Exception as exc:
            print(f"    -> ERROR: {exc}", flush=True)
            summary_rows.append({
                "folder": folder, "file": path.name, "var": "-",
                "n_months": 0, "first": "-", "last": "-",
                "mean": np.nan, "min": np.nan, "max": np.nan,
                "status": f"ERROR: {exc}",
            })

    # Write master summary
    master_path = REPORTS_DIR / "all_predictors_summary.txt"
    lines = [
        f"All Dynamic Predictors Report Summary -- {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Trailing window: {args.months} months | Output dir: {REPORTS_DIR}",
        "",
        f"{'Predictor File':<56} {'N':>4} {'Coverage':<17} {'Mean':>11} {'Min':>11} {'Max':>11}  Status",
        "-" * 124,
    ]
    for r in summary_rows:
        cov = f"{r['first']}..{r['last']}"
        m_s = f"{r['mean']:.4f}" if np.isfinite(r["mean"]) else "NaN"
        mn_s = f"{r['min']:.4f}" if np.isfinite(r["min"]) else "NaN"
        mx_s = f"{r['max']:.4f}" if np.isfinite(r["max"]) else "NaN"
        lines.append(
            f"{r['file']:<56} {r['n_months']:>4} {cov:<17} {m_s:>11} {mn_s:>11} {mx_s:>11}  {r['status']}"
        )
    master_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Master summary saved: {master_path}")


if __name__ == "__main__":
    main()
