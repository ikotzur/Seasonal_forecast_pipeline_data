#!/bin/bash
# Usage from within 25.kndvi/: _update_dataset.sh
#   #   This script will update the kNDVI dataset with the latest data from Earth Engine and calculate the 2 pulse meterics for the updated months.
#   Optionally include specific dates to update, e.g.: _update_dataset.sh 2026-12-15 2027-01-15
# Active Earth Engine authenitcation and session required in Step 0, currently hardcoded for Ivan Kotzur's GEE project 'hip-cyclist-303802', to setup with new GEE project, run: earthengine authenticate
# Active Google Drive storage required in Step 0, currently hardcoded for Ivan Kotzur's Google Drive. To setup with new drive run: rclone config
# The default NCI project used for PBS jobs in pipeline is "ey42".
# README.md contained in scripts/

START_DATE_ARG=$1
END_DATE_ARG=$2
NCI_PROJECT=${3:-ey42}

# Load minicube to safely extract date via xarray and run datetime calculations
source /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.envs/miniforge3/etc/profile.d/conda.sh
conda activate /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.envs/conda_envs/minicube

# Run Python script to determine the start and end dates based on requirements
DATES=$(python3 -c "
import sys
import os
import pandas as pd
import xarray as xr

start_arg = '$START_DATE_ARG'
end_arg = '$END_DATE_ARG'

nc_path = os.path.join(os.path.dirname('$0'), 'kndvi_monthly_005_Aus.nc')
try:
    # Use h5netcdf engine for faster metadata loading on large files if possible
    ds = xr.open_dataset(nc_path, engine='h5netcdf')
except:
    ds = xr.open_dataset(nc_path)

last_date = pd.to_datetime(ds.time.values[-1])
# Start updating from the 1st of the next month after the last recorded date in the dataset
timeseries_start = (last_date + pd.offsets.MonthBegin(1))

# Default end date: last day of the previous month from today
today = pd.Timestamp.today()
default_end = today.replace(day=1) - pd.Timedelta(days=1)

start_dt = pd.to_datetime(start_arg) if start_arg else timeseries_start
end_dt = pd.to_datetime(end_arg) if end_arg else default_end

# Must follow the existing timeseries
start_dt = max(start_dt, timeseries_start)

# Must not exceed the last complete month (last day of previous month)
end_dt = min(end_dt, default_end)

# Snap to the complete months within the range
if not start_dt.is_month_start:
    start_dt = (start_dt + pd.offsets.MonthBegin(1))

if not end_dt.is_month_end:
    end_dt = end_dt.replace(day=1) - pd.Timedelta(days=1)

if start_dt > end_dt:
    print('ERROR: No valid complete months to update in the given range.')
    sys.exit(1)

print(f\"{start_dt.strftime('%Y-%m-%d')},{end_dt.strftime('%Y-%m-%d')}\")
")

if [ $? -ne 0 ]; then
    echo "$DATES"
    exit 1
fi

START_DATE=$(echo "$DATES" | cut -d',' -f1)
END_DATE=$(echo "$DATES" | cut -d',' -f2)

START_YEAR=$(echo $START_DATE | cut -d'-' -f1)
END_YEAR=$(echo $END_DATE | cut -d'-' -f1)

echo "Queueing HLS kNDVI Pipeline for $START_DATE to $END_DATE"
echo "Project code: $NCI_PROJECT"

echo "=========================================================="
echo "Step 0 (GEE Export): Submitting PBS jobs..."
echo "=========================================================="

cd "$(dirname "$0")/scripts" || exit 1

# Submit Step 0a (GEE Start)
JOB0a=$(qsub -P $NCI_PROJECT -l storage=scratch/$NCI_PROJECT+scratch/ey42+gdata/ey42 -v START_DATE=$START_DATE,END_DATE=$END_DATE submit_0_gee_export.pbs)
echo "Step 0a (GEE Start) Submitted: $JOB0a"

# Submit Step 0b (GEE Wait), dependent on Step 0a
JOB0b_VARS="START_DATE=$START_DATE,END_DATE=$END_DATE,NCI_PROJECT=$NCI_PROJECT"
if [ -n "${HOLD_JOBS:-}" ]; then
    JOB0b_VARS="${JOB0b_VARS},HOLD_JOBS=${HOLD_JOBS}"
fi
JOB0b=$(qsub -P $NCI_PROJECT -l storage=scratch/$NCI_PROJECT+scratch/ey42+gdata/ey42 -v "$JOB0b_VARS" -W depend=afterok:$JOB0a submit_0b_gee_wait.pbs)
echo "Step 0b (GEE Wait) Submitted: $JOB0b"
[ -n "${HOLD_JOBS:-}" ] && echo "Downstream held jobs registered for release after Step 8: $HOLD_JOBS"

echo "✅ Step 0 Jobs queued successfully. The remainder of the pipeline will be automatically submitted when Earth Engine finishes."