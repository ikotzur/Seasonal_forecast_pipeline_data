# checking_ignitions.py
import xarray as xr
import numpy as np
import dask
from dask.distributed import Client, LocalCluster
import sys
from contextlib import redirect_stdout

def main():
    # Initialize a Dask cluster using the cores provided by the PBS job
    cluster = LocalCluster()
    client = Client(cluster)
    print(f"Dask Dashboard link: {client.dashboard_link}")

    # Load the NetCDF file lazily using Dask chunks
    netcdf_path = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/Ignitions_monthly_005_Aus.nc'
    output_text_path = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/checking_ignitions.txt'
    
    # chunks='auto' distributes the data across Dask workers
    ds = xr.open_dataset(netcdf_path, chunks='auto')

    with open(output_text_path, 'w') as f:
        with redirect_stdout(f):  
            ds.info()
            
        # Dataset Metadata & Variables
        f.write("\n--- Dataset Metadata ---\n")
        f.write(f"Path: {netcdf_path}\n")
        f.write(f"Title: {ds.attrs.get('title', 'N/A')}\n")
        f.write(f"Institution: {ds.attrs.get('institution', 'N/A')}\n")
        f.write(f"CRS: {ds.attrs.get('CRS', 'Unknown')}\n")
        
        f.write("\n--- Variables in the dataset ---\n")
        for var_name, var_data in ds.data_vars.items():
            f.write(f"{var_name}: {var_data.dims} {var_data.dtype} {var_data.shape}\n")
            
        lat_range = (ds.lat.min().compute().item(), ds.lat.max().compute().item())
        lon_range = (ds.lon.min().compute().item(), ds.lon.max().compute().item())
        time_values = ds.time.values
        
        f.write("\n--- Spatial and Temporal Information ---\n")
        f.write(f"Latitude range: {lat_range}\n")
        f.write(f"Longitude range: {lon_range}\n")
        
        # Create lazy boolean masks for ignitions and non-ignitions
        is_ignition = (ds['ignition'] == 1)
        is_non_ignition = (ds['ignition'] == 0)

        # --- Ignition Statistics per Year (Dask Accelerated) ---
        f.write("\n--- Ignition Statistics per Year ---\n")
        
        # Group by year and sum across all spatial dimensions
        yearly_ign = is_ignition.groupby('time.year').sum(dim=xr.ALL_DIMS)
        yearly_non_ign = is_non_ignition.groupby('time.year').sum(dim=xr.ALL_DIMS)
        
        # Trigger the parallel computation in one go
        yearly_ign_computed, yearly_non_ign_computed = dask.compute(yearly_ign, yearly_non_ign)
        
        for year in yearly_ign_computed.year.values:
            ign_count = int(yearly_ign_computed.sel(year=year).item())
            non_ign_count = int(yearly_non_ign_computed.sel(year=year).item())
            f.write(f"Year {year}: {ign_count} ignitions, {non_ign_count} non-ignitions\n")

        # --- Ignition Statistics for the Last 6 Months (Dask Accelerated) ---
        f.write("\n--- Ignition Statistics for the Last 6 Months ---\n")
        
        num_months = min(6, len(time_values))
        last_6_times = time_values[-num_months:]
        
        # Slice the last 6 months lazily
        last_6_ign_mask = is_ignition.sel(time=last_6_times)
        last_6_non_ign_mask = is_non_ignition.sel(time=last_6_times)
        
        # Sum spatially for each time step
        recent_ign = last_6_ign_mask.sum(dim=[d for d in ds['ignition'].dims if d != 'time'])
        recent_non_ign = last_6_non_ign_mask.sum(dim=[d for d in ds['ignition'].dims if d != 'time'])
        
        # Compute the last 6 months in one go
        recent_ign_computed, recent_non_ign_computed = dask.compute(recent_ign, recent_non_ign)
        
        for t in last_6_times:
            ign_count = int(recent_ign_computed.sel(time=t).item())
            non_ign_count = int(recent_non_ign_computed.sel(time=t).item())
            t_str = str(t).split('T')[0]
            f.write(f"{t_str}: {ign_count} ignitions, {non_ign_count} non-ignitions\n")

    print(f"Output written to {output_text_path}")
    client.close()

if __name__ == "__main__":
    main()