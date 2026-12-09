import sys
import xarray as xr
import numpy as np
import os
import matplotlib.pyplot as plt

# --- Config ---
var_name = sys.argv[1] if len(sys.argv) > 1 else 'kNDVI'

if var_name == 'pulse_magnitude':
    out_dir = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/26.pulse_magnitude"
elif var_name == 'time_since_peak':
    out_dir = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/27.time_since_peak"
else:
    out_dir = "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/25.kndvi"
    var_name = 'kNDVI'

clean_var = var_name.lower()
nc_path = os.path.join(out_dir, f"{clean_var}_monthly_005_Aus.nc")
out_txt = os.path.join(out_dir, f"{clean_var}_report.txt")
out_png = os.path.join(out_dir, f"{clean_var}_last_month.png")

# --- Open dataset with chunks for memory efficiency ---
# Using chunks='auto' lets xarray/dask determine the optimal chunk sizes based on the on-disk storage
ds = xr.open_dataset(nc_path, chunks='auto', engine='h5netcdf')

lines = []
lines.append("=" * 70)
lines.append(f"{var_name} NetCDF Inspection Report")
lines.append(f"File: {nc_path}")
lines.append("=" * 70)

# --- Global dataset info ---
lines.append("\n[1] DATASET OVERVIEW")
lines.append("-" * 40)
lines.append(str(ds))

# --- Variables ---
lines.append("\n[2] VARIABLES")
lines.append("-" * 40)
for var in ds.data_vars:
    da = ds[var]
    lines.append(f"  Variable : {var}")
    lines.append(f"  Dims     : {da.dims}")
    lines.append(f"  Shape    : {da.shape}")
    lines.append(f"  Dtype    : {da.dtype}")
    lines.append(f"  Attrs    : {da.attrs}")
    lines.append("")

# --- Coordinates ---
lines.append("\n[3] COORDINATES")
lines.append("-" * 40)
for coord in ds.coords:
    c = ds[coord]
    lines.append(f"  Coord  : {coord}")
    if c.ndim > 0:
        lines.append(f"  Length : {len(c)}")
    else:
        lines.append(f"  Length : scalar")
    lines.append(f"  Dtype  : {c.dtype}")
    if coord in ("lat", "lon"):
        lines.append(f"  Min    : {float(c.min().compute()):.4f}")
        lines.append(f"  Max    : {float(c.max().compute()):.4f}")
        lines.append(f"  Step   : {float(c.diff(coord).mean().compute()):.6f}")
    elif coord == "time":
        lines.append(f"  First  : {c.values[0]}")
        lines.append(f"  Last   : {c.values[-1]}")
        lines.append(f"  N steps: {len(c)}")
    lines.append("")

# --- Spatial extent ---
lines.append("\n[4] SPATIAL EXTENT")
lines.append("-" * 40)
lat = ds["lat"].values
lon = ds["lon"].values
lines.append(f"  Latitude  : {lat.min():.4f} to {lat.max():.4f}  (n={len(lat)})")
lines.append(f"  Longitude : {lon.min():.4f} to {lon.max():.4f}  (n={len(lon)})")
lines.append(f"  Resolution: ~{abs(float(np.diff(lat).mean())):.5f} deg (lat) x {abs(float(np.diff(lon).mean())):.5f} deg (lon)")

# --- Per-timestep statistics ---
lines.append("\n[5] PER-TIMESTEP STATISTICS (mean, min, max, and NaN count)")
lines.append("-" * 40)
time_vals = ds["time"].values

# Efficient computation using Dask
# Fallback to the first data variable if exactly var_name isn't found (though it should be)
actual_var_name = var_name if var_name in ds.data_vars else list(ds.data_vars)[0]
da = ds[actual_var_name]
lines.append("  Computing time-series statistics via Dask (this might take a moment)...")

# Compute the mean, min, max, and nan_count across the spatial dimensions
mean_vals = da.mean(dim=['lat', 'lon']).compute().values
min_vals = da.min(dim=['lat', 'lon']).compute().values
max_vals = da.max(dim=['lat', 'lon']).compute().values
nan_counts = da.isnull().sum(dim=['lat', 'lon']).compute().values

total_pixels_per_step = len(lat) * len(lon)

for i, t_val in enumerate(time_vals):
    # Check if mean is NaN
    m = mean_vals[i]
    m_str = f"{m:.4f}" if not np.isnan(m) else "NaN"
    min_v = min_vals[i]
    min_str = f"{min_v:.4f}" if not np.isnan(min_v) else "NaN"
    max_v = max_vals[i]
    max_str = f"{max_v:.4f}" if not np.isnan(max_v) else "NaN"
    n_nan = int(nan_counts[i])
    pct_nan = (n_nan / total_pixels_per_step) * 100
    
    lines.append(f"  t={str(t_val)[:10]}  | Mean {var_name}: {m_str:>8} | Min: {min_str:>8} | Max: {max_str:>8} | NaN pixels: {n_nan:,} ({pct_nan:5.2f}%)")

# --- Global attributes ---
lines.append("\n[6] GLOBAL ATTRIBUTES")
lines.append("-" * 40)
if ds.attrs:
    for k, v in ds.attrs.items():
        lines.append(f"  {k}: {v}")
else:
    lines.append("  (none)")

lines.append("\n" + "=" * 70)
lines.append("End of report.")
lines.append("=" * 70)

# --- Write output ---
os.makedirs(os.path.dirname(out_txt), exist_ok=True)
with open(out_txt, "w") as f:
    f.write("\n".join(lines))

print(f"✅ Report saved: {out_txt}")

# --- Generate Map Figure for Last Timestep ---
print("Generating map figure for the last timestep...")
last_timestep_da = da.isel(time=-1).compute()

fig, ax = plt.subplots(figsize=(12, 10))
# Plot with robust color limits to handle outliers
last_timestep_da.plot(ax=ax, cmap='viridis', robust=True)
t_val_last = str(time_vals[-1])[:10]
ax.set_title(f"{var_name} - Last Available Month ({t_val_last})", fontsize=16)
ax.set_aspect('equal')
plt.tight_layout()

plt.savefig(out_png, dpi=300, bbox_inches='tight')
print(f"✅ Figure saved: {out_png}")

ds.close()
