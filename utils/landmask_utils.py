#!/usr/bin/env python3
"""
landmask_utils.py
-----------------
Shared land-masking helper for the seasonal fire forecast predictor cubes.

It applies exactly the same masking rules as the standalone apply_land_mask.py,
but to an in-memory xarray Dataset just before it is saved, so no separate
masking job is needed.

Two ways to use it:

1) Scripts that build an xarray Dataset and save it once (static predictors):

    from landmask_utils import apply_land_mask

    ds = apply_land_mask(ds)
    ds.to_netcdf(output_path)

2) Scripts that write a cube one layer at a time with netCDF4 (e.g. AWRA-L):

    from landmask_utils import get_land_mask

    land = get_land_mask(lat_values, lon_values)   # True = land, once per run
    ...
    layer[~land] = np.nan                           # for every layer before writing

Works for:
    - static 2D layers        (lat, lon)
    - temporal cubes          (time, lat, lon)
    - a single new month      (time=1, lat, lon)  -> for the monthly updater

Masking rules (identical to apply_land_mask.py):
    - land cells  = mask variable 'location' == 1   -> values kept
    - other cells                                  -> fill value
    - float data  -> NaN
    - integer data -> existing _FillValue, or the dtype's min (signed) / max (unsigned)
    - the variable's data type is never changed
"""

import functools

import numpy as np
import xarray as xr

# Default mask file (same one used by apply_land_mask.sh)
DEFAULT_MASK_FILE = (
    "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/"
    "0.Lat_Lon_layer/locations_layer_land_mask.nc"
)

# Tolerance for checking that the data grid and the mask grid line up (degrees).
# Well under half a 0.005-degree cell, but loose enough to ignore float32 rounding.
COORD_TOLERANCE = 1e-4

# Encoding keys carried over to the saved file (same list as apply_land_mask.py)
KEYS_TO_KEEP = [
    "zlib", "complevel", "chunksizes",
    "dtype", "scale_factor", "add_offset",
    "calendar", "units", "_FillValue",
]


@functools.lru_cache(maxsize=4)
def _load_mask(mask_file):
    """Read the mask once per file and reuse it (useful when masking many cubes)."""
    with xr.open_dataset(mask_file) as m:
        loc = m["location"]
        if loc.ndim != 2:
            raise ValueError(
                f"Mask variable 'location' should be 2D (lat, lon) but has dims {loc.dims}"
            )
        land = loc.values == 1
        mask_lat = m[loc.dims[0]].values.astype("float64")
        mask_lon = m[loc.dims[1]].values.astype("float64")
    land.setflags(write=False)  # protect the cached copy
    return land, mask_lat, mask_lon


def _check_grid(ds, land, mask_lat, mask_lon, lat_name, lon_name):
    """Stop with a clear message if the data grid and the mask grid don't match."""
    _check_coords(ds[lat_name].values, ds[lon_name].values, land, mask_lat, mask_lon)


def _check_coords(data_lat, data_lon, land, mask_lat, mask_lon):
    """Same check as _check_grid, but for plain lat/lon arrays."""
    data_lat = np.asarray(data_lat, dtype="float64")
    data_lon = np.asarray(data_lon, dtype="float64")

    data_shape = (data_lat.size, data_lon.size)
    if data_shape != land.shape:
        raise ValueError(
            f"Grid size mismatch: data is {data_shape} (lat, lon) "
            f"but the mask is {land.shape}."
        )

    if not np.allclose(data_lat, mask_lat, atol=COORD_TOLERANCE):
        if np.allclose(data_lat, mask_lat[::-1], atol=COORD_TOLERANCE):
            raise ValueError(
                "Latitude runs in the opposite direction in the data and the mask "
                "(one is north-to-south, the other south-to-north). "
                "The mask would be applied upside down."
            )
        raise ValueError("Latitude values of the data and the mask do not match.")

    if not np.allclose(data_lon, mask_lon, atol=COORD_TOLERANCE):
        raise ValueError("Longitude values of the data and the mask do not match.")


def _fill_values(var, enc):
    """
    Decide the in-memory fill value and make sure the saved file has a _FillValue.
    Same logic as apply_land_mask.py. Modifies `enc` in place.
    """
    dtype = var.dtype
    has_fill = "_FillValue" in enc or "_FillValue" in var.attrs

    if np.issubdtype(dtype, np.floating):
        mem_fill = np.array(np.nan, dtype=dtype)
        if not has_fill:
            on_disk = np.dtype(enc.get("dtype", dtype))
            if np.issubdtype(on_disk, np.integer):
                info = np.iinfo(on_disk)
                enc["_FillValue"] = info.max if info.min == 0 else info.min
            else:
                enc["_FillValue"] = on_disk.type(np.nan)
    else:
        if "_FillValue" in enc:
            mem_fill = np.array(enc["_FillValue"], dtype=dtype)
        elif "_FillValue" in var.attrs:
            mem_fill = np.array(var.attrs["_FillValue"], dtype=dtype)
        else:
            info = np.iinfo(dtype)
            mem_fill = np.array(info.max if info.min == 0 else info.min, dtype=dtype)
            enc["_FillValue"] = mem_fill.item()

    return mem_fill


def get_land_mask(lat, lon, mask_file=None, check_grid=True):
    """
    Return the land mask as a plain True/False numpy array (True = land),
    for scripts that write one layer at a time instead of a whole Dataset.

    Parameters
    ----------
    lat, lon   : 1D latitude and longitude values of the grid being written.
    mask_file  : path to the land mask NetCDF (default: DEFAULT_MASK_FILE).
    check_grid : if True, stop when the grid doesn't line up with the mask.

    The array has shape (len(lat), len(lon)) in the same order as lat/lon,
    so `layer[~land] = np.nan` masks a layer on that grid.
    """
    if mask_file is None:
        mask_file = DEFAULT_MASK_FILE
    land, mask_lat, mask_lon = _load_mask(mask_file)
    if check_grid:
        _check_coords(lat, lon, land, mask_lat, mask_lon)
    return land.copy()   # a writable copy; the cached original stays protected


def apply_land_mask(ds, mask_file=DEFAULT_MASK_FILE, lat_name="lat", lon_name="lon",
                    check_grid=True, verbose=True):
    """
    Return a copy of `ds` with every non-land cell set to the fill value.

    Parameters
    ----------
    ds         : xarray.Dataset to mask (2D or with a time dimension).
    mask_file  : path to the land mask NetCDF (variable 'location', 1 = land).
    lat_name   : name of the latitude dimension in `ds`.
    lon_name   : name of the longitude dimension in `ds`.
    check_grid : if True, stop when the data grid doesn't line up with the mask.
    verbose    : print which variables were masked or skipped.
    """
    land, mask_lat, mask_lon = _load_mask(mask_file)

    if check_grid:
        _check_grid(ds, land, mask_lat, mask_lon, lat_name, lon_name)

    # Put the mask on the data's own lat/lon (avoids float32 vs float64 coordinate mismatches)
    mask_da = xr.DataArray(
        land,
        dims=(lat_name, lon_name),
        coords={lat_name: ds[lat_name], lon_name: ds[lon_name]},
    )

    ds_masked = ds.copy()

    # ---- 1. Mask the data variables ----------------------------------------
    for name, var in ds.data_vars.items():
        enc = {k: var.encoding[k] for k in KEYS_TO_KEEP if k in var.encoding}

        if lat_name not in var.dims or lon_name not in var.dims:
            # e.g. time_bnds or a CRS variable: nothing spatial to mask
            if verbose:
                print(f"  [landmask] skipped '{name}' (no {lat_name}/{lon_name} dims)")
            ds_masked.variables[name].encoding = enc
            continue

        if not (np.issubdtype(var.dtype, np.floating) or np.issubdtype(var.dtype, np.integer)):
            if verbose:
                print(f"  [landmask] skipped '{name}' (non-numeric dtype {var.dtype})")
            ds_masked.variables[name].encoding = enc
            continue

        mem_fill = _fill_values(var, enc)

        # The old masking step wrote files with h5netcdf, which does not use the
        # HDF5 'shuffle' filter. Match that so compressed cubes come out the same.
        if enc.get("zlib"):
            enc["shuffle"] = False

        # If the data is dask-chunked, chunk the mask the same way
        this_mask = mask_da
        if var.chunks:
            mask_chunks = {d: var.chunks[var.dims.index(d)] for d in (lat_name, lon_name)}
            this_mask = mask_da.chunk(mask_chunks)

        masked = var.where(this_mask, other=mem_fill).astype(var.dtype)
        masked = masked.transpose(*var.dims)   # keep the original dimension order
        masked.attrs = var.attrs.copy()

        ds_masked[name] = masked
        ds_masked.variables[name].encoding = enc

        if verbose:
            print(f"  [landmask] masked '{name}' {var.dims}, fill = {mem_fill.item()}")

    # ---- 2. Tidy encoding of coordinates (same as apply_land_mask.py) -------
    for name in ds_masked.coords:
        v = ds_masked.variables[name]
        enc = {k: v.encoding[k] for k in KEYS_TO_KEEP if k in v.encoding}
        if name in ds_masked.dims:
            enc.pop("_FillValue", None)   # CF: no _FillValue on coordinate variables
        v.encoding = enc

    # ---- 3. Make sure chunk sizes never exceed the array size ---------------
    for name, v in ds_masked.variables.items():
        chunks = v.encoding.get("chunksizes")
        if "chunksizes" in v.encoding:
            if chunks is not None and len(chunks) == len(v.shape):
                v.encoding["chunksizes"] = tuple(min(c, s) for c, s in zip(chunks, v.shape))
            else:
                del v.encoding["chunksizes"]

    return ds_masked
