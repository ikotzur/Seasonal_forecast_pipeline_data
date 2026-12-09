#!/usr/bin/env python3
import netCDF4 as nc4
from netCDF4 import num2date
import datetime

def main():
    nc_path = '/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/Ignitions_monthly_005_Aus.nc'
    try:
        with nc4.Dataset(nc_path, 'r') as ds:
            times = ds.variables['time'][:]
            units = ds.variables['time'].units
            calendar = getattr(ds.variables['time'], 'calendar', 'standard')
            dates = num2date(times, units=units, calendar=calendar)
            labs = [f"{d.year}-{d.month:02d}" for d in dates]

            # Determine the last official FIREDpy month (ignoring any trailing FEDS gap-fill months)
            last_lab = labs[-1]
            if 'source' in ds.variables:
                srcs = [v.decode() if isinstance(v, bytes) else str(v) for v in ds.variables['source'][:]]
                official = [lab for lab, s in zip(labs, srcs) if not s.startswith('FEDS')]
                if official:
                    last_lab = official[-1]
            elif 'last_firedpy_month' in ds.ncattrs() and str(ds.getncattr('last_firedpy_month')).strip() in labs:
                last_lab = str(ds.getncattr('last_firedpy_month')).strip()
            else:
                desc = str(getattr(ds, 'description', ''))
                title = str(getattr(ds, 'title', ''))
                if 'FEDS' in desc and ' to ' in title:
                    cand = title.split(' to ')[-1].strip()[:7]
                    if cand in labs:
                        last_lab = cand

            last_year, last_month = int(last_lab[:4]), int(last_lab[5:7])
            # Since the spinup is 2 months, rerun the year of last_lab
            # (or the year before if last_month <= 2).
            start_year = last_year if last_month > 2 else last_year - 1
            current_year = datetime.datetime.now().year

            print(f"{start_year} {current_year}")
    except Exception as e:
        # Fallback if something fails
        print(f"2024 {datetime.datetime.now().year}")

if __name__ == '__main__':
    main()
