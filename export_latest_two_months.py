#!/usr/bin/env python3
"""
export_latest_two_months.py
======================================================================
Slices the final N months (default: 2 — typically the latest gap-filled
month plus the preceding refilled/updated month) from each of the 25
dynamic predictor NetCDF cubes updated by run_all_pipelines.sh.

Each sliced NetCDF is written to:
    /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/latest_2month_export/<relative_path>

preserving the exact directory layout, filename, NetCDF4 data model,
dimensions (including unlimited time/band where present), variable names,
dtypes, _FillValue, compression/filter settings, chunking, coordinate
encodings, extra variables (e.g. 'source', 'spatial_ref'), and all global
and variable attributes so the 2-month update files can be transferred to
another modelling machine and appended directly to the historical archive.

Usage:
    python3 export_latest_two_months.py [--months 2] [--out-dir DIR] [--only SUBSTR]
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import netCDF4 as nc4
import numpy as np

BASE = Path("/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data")
DEFAULT_OUT_DIR = BASE / "latest_2month_export"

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
TIME_DIM_CANDIDATES = ("time", "band", "valid_time", "month", "date", "t")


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


def find_time_dim(ds: nc4.Dataset) -> str:
    for name in TIME_DIM_CANDIDATES:
        if name in ds.dimensions:
            return name
    raise RuntimeError(f"Could not find a time/band dimension in dimensions {list(ds.dimensions)}")


def format_time_label(var: nc4.Variable, raw_val) -> str:
    if isinstance(raw_val, bytes):
        return raw_val.decode()
    if isinstance(raw_val, str):
        return raw_val
    units = getattr(var, "units", None)
    if units:
        if str(units).startswith("nanoseconds since 1970-01-01") and np.issubdtype(np.asarray(raw_val).dtype, np.integer):
            return str(np.datetime64(int(raw_val), "ns").astype("datetime64[M]"))
        try:
            cal = getattr(var, "calendar", "standard")
            dt = nc4.num2date(raw_val, units=units, calendar=cal)
            return f"{dt.year:04d}-{dt.month:02d}"
        except Exception:
            pass
    return str(raw_val)


def export_slice(src_path: Path, dst_path: Path, n_months: int = 2) -> dict:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        with nc4.Dataset(str(src_path), "r") as src:
            src.set_auto_maskandscale(False)
            tdim = find_time_dim(src)
            n_total = len(src.dimensions[tdim])
            if n_total == 0:
                raise RuntimeError(f"Dimension '{tdim}' is empty in {src_path}")

            start_idx = max(0, n_total - n_months)
            end_idx = n_total
            n_out = end_idx - start_idx

            # Record human-readable labels for the exported slices
            exported_labels: list[str] = []
            if tdim in src.variables:
                tvar = src.variables[tdim]
                tvar.set_auto_maskandscale(False)
                for idx in range(start_idx, end_idx):
                    exported_labels.append(format_time_label(tvar, tvar[idx]))

            with nc4.Dataset(str(tmp_path), "w", format=src.data_model) as dst:
                # 1. Copy global attributes verbatim
                for attr_name in src.ncattrs():
                    dst.setncattr(attr_name, src.getncattr(attr_name))

                # 2. Copy dimensions (preserving unlimited status; sizing fixed tdim to n_out)
                out_dim_sizes: dict[str, int] = {}
                for dim_name, dim in src.dimensions.items():
                    if dim.isunlimited():
                        dst.createDimension(dim_name, None)
                        out_dim_sizes[dim_name] = n_out if dim_name == tdim else len(dim)
                    elif dim_name == tdim:
                        dst.createDimension(dim_name, n_out)
                        out_dim_sizes[dim_name] = n_out
                    else:
                        dst.createDimension(dim_name, len(dim))
                        out_dim_sizes[dim_name] = len(dim)

                # 3. Copy variables with identical dtype, fill_value, filters, chunks, and attrs
                for vname, svar in src.variables.items():
                    svar.set_auto_maskandscale(False)
                    v_attrs = svar.ncattrs()
                    fill_value = svar.getncattr("_FillValue") if "_FillValue" in v_attrs else None

                    create_kwargs: dict = {}
                    if fill_value is not None:
                        create_kwargs["fill_value"] = fill_value

                    is_vlen_str = (
                        svar.dtype is str
                        or svar.datatype is str
                        or getattr(svar.dtype, "kind", None) in ("U", "O")
                    )
                    var_dtype = str if is_vlen_str else svar.datatype
                    if not is_vlen_str:
                        flts = svar.filters() or {}
                        if flts.get("zlib"):
                            create_kwargs["zlib"] = True
                            create_kwargs["complevel"] = int(flts.get("complevel", 4))
                        if flts.get("shuffle"):
                            create_kwargs["shuffle"] = True
                        if flts.get("fletcher32"):
                            create_kwargs["fletcher32"] = True

                    ch = svar.chunking()
                    if isinstance(ch, (list, tuple)) and len(ch) == len(svar.dimensions) and len(ch) > 0:
                        adj_chunks = []
                        for c, dname in zip(ch, svar.dimensions):
                            dlen = out_dim_sizes[dname]
                            if dname == tdim:
                                adj_chunks.append(max(1, min(int(c), n_out)))
                            else:
                                adj_chunks.append(max(1, min(int(c), dlen)))
                        create_kwargs["chunksizes"] = tuple(adj_chunks)

                    dvar = dst.createVariable(vname, var_dtype, svar.dimensions, **create_kwargs)
                    dvar.set_auto_maskandscale(False)

                    for attr_name in v_attrs:
                        if attr_name == "_FillValue":
                            continue
                        dvar.setncattr(attr_name, svar.getncattr(attr_name))

                    # 4. Copy data (slice along tdim one step at a time to keep RAM low)
                    if svar.ndim == 0:
                        dvar.assignValue(svar.getValue())
                    elif tdim in svar.dimensions:
                        t_axis = svar.dimensions.index(tdim)
                        if svar.ndim == 1:
                            if is_vlen_str:
                                for out_i, src_i in enumerate(range(start_idx, end_idx)):
                                    dvar[out_i] = svar[src_i]
                            else:
                                dvar[:] = svar[start_idx:end_idx]
                        else:
                            for out_i, src_i in enumerate(range(start_idx, end_idx)):
                                src_slc = [slice(None)] * svar.ndim
                                dst_slc = [slice(None)] * svar.ndim
                                src_slc[t_axis] = src_i
                                dst_slc[t_axis] = out_i
                                dvar[tuple(dst_slc)] = svar[tuple(src_slc)]
                    else:
                        if is_vlen_str:
                            for i in range(len(svar)):
                                dvar[i] = svar[i]
                        else:
                            dvar[:] = svar[:]

        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    size_mb = dst_path.stat().st_size / (1024 * 1024)
    return {
        "src": str(src_path),
        "dst": str(dst_path),
        "tdim": tdim,
        "n_total": n_total,
        "n_exported": n_out,
        "months": exported_labels,
        "size_mb": size_mb,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export the final N months of all dynamic predictor NetCDF cubes."
    )
    parser.add_argument(
        "--months",
        type=int,
        default=2,
        help="Number of trailing months to export from each cube (default: 2).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Destination root directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Optional case-insensitive substring filter on folder or filename.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List cubes that would be exported without writing files.",
    )
    args = parser.parse_args()

    if args.months < 1:
        print("ERROR: --months must be >= 1", file=sys.stderr)
        return 1

    cubes = discover_cubes(only=args.only)
    if not cubes:
        print("ERROR: No predictor cubes matched.", file=sys.stderr)
        return 1

    print("=" * 76)
    print(f"Exporting final {args.months} month(s) of {len(cubes)} predictor cube(s)")
    print(f"Source root : {BASE}")
    print(f"Output root : {args.out_dir}")
    print(f"Started     : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 76)

    if args.dry_run:
        for folder, src_path in cubes:
            dst_path = args.out_dir / folder / src_path.name
            print(f"[dry run] {src_path} -> {dst_path}")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    failures: list[tuple[str, str]] = []

    for i, (folder, src_path) in enumerate(cubes, 1):
        dst_path = args.out_dir / folder / src_path.name
        print(f"\n[{i:02d}/{len(cubes):02d}] {folder}/{src_path.name}", flush=True)
        try:
            info = export_slice(src_path, dst_path, n_months=args.months)
            results.append(info)
            months_str = ", ".join(info["months"]) if info["months"] else "(unknown)"
            print(
                f"  OK  | {info['tdim']}={info['n_exported']}/{info['n_total']} "
                f"| months=[{months_str}] | {info['size_mb']:.1f} MB -> {dst_path}",
                flush=True,
            )
        except Exception as exc:
            failures.append((f"{folder}/{src_path.name}", str(exc)))
            print(f"  FAIL | {exc}", file=sys.stderr, flush=True)

    # Write manifest summary
    manifest_path = args.out_dir / "export_manifest.txt"
    lines = [
        f"Latest {args.months}-Month Predictor Export Manifest -- {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Source root : {BASE}",
        f"Output root : {args.out_dir}",
        f"Exported    : {len(results)}/{len(cubes)} cube(s)",
        "",
        f"{'Relative Path':<72} {'Months':<24} {'Size(MB)':>9}",
        "-" * 108,
    ]
    total_mb = 0.0
    for r in results:
        rel = str(Path(r["dst"]).relative_to(args.out_dir))
        m_str = ", ".join(r["months"])
        total_mb += r["size_mb"]
        lines.append(f"{rel:<72} {m_str:<24} {r['size_mb']:>9.1f}")
    lines.append("-" * 108)
    lines.append(f"{'TOTAL':<97} {total_mb:>9.1f}")
    if failures:
        lines.extend(["", "FAILURES:"])
        for name, err in failures:
            lines.append(f"  - {name}: {err}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 76)
    print(f"Finished : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Exported : {len(results)}/{len(cubes)} cube(s) ({total_mb:.1f} MB total)")
    print(f"Manifest : {manifest_path}")
    if failures:
        print(f"FAILED   : {len(failures)} cube(s):", file=sys.stderr)
        for name, err in failures:
            print(f"  - {name}: {err}", file=sys.stderr)
        print("=" * 76)
        return 1
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
