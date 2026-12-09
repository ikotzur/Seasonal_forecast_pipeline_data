#!/bin/bash
#PBS -P ey42
#PBS -q copyq
#PBS -l walltime=10:00:00
#PBS -l ncpus=1
#PBS -l mem=16GB
#PBS -l storage=scratch/ey42
#PBS -N era5land_monthly
#PBS -o /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/pbs_monthly_output.log
#PBS -e /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/pbs_monthly_error.log
#PBS -l wd

# ---------------------------------------------------------------
# MONTHLY UPDATE of the 7 ERA5-Land cubes.
#   Script 2: downloads from CDS every month after the latest one in the
#             interim files, up to last month -- only months CDS has in
#             full (it usually runs ~1 week behind).
#   Script 3: appends those month(s) to the 7 cubes, land-masked.
# copyq is needed for the CDS download (internet). Appending is light,
# so Script 3 runs in the same job.
#
# Script 1 (zz93 history) is NOT part of the monthly update. It is only
# needed to rebuild the history from scratch (use 4_PBS_ERA5Land.sh).
# ---------------------------------------------------------------

set -euo pipefail

echo "=============================================="
echo "PBS Job: ERA5-Land monthly update"
echo "Queue   : copyq (internet-enabled)"
echo "Started : $(date)"
echo "Node    : $(hostname)"
echo "=============================================="

module load python3/3.11.7
source /scratch/ey42/aw1142/venv_era5/bin/activate

if [ -f "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.credentials/setup_ey42_credentials.sh" ]; then
    source "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.credentials/setup_ey42_credentials.sh"
fi

python3 -c "import cdsapi, xarray, numpy, scipy, netCDF4; print('All packages OK')"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export CDSAPI_RC=/scratch/ey42/aw1142/.cdsapirc

SCRIPT_DIR="/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data"

echo ""
echo "----------------------------------------------"
echo "STEP 1: Script 2 -- download + process new month(s) from CDS"
echo "----------------------------------------------"
python3 -u ${SCRIPT_DIR}/2.ERA5Land_gap_CDS.py
echo "Script 2 complete: $(date)"

echo ""
echo "----------------------------------------------"
echo "STEP 2: Script 3 -- append new month(s) to the 7 cubes (land-masked)"
echo "----------------------------------------------"
python3 -u ${SCRIPT_DIR}/3.ERA5Land_merge_all.py
echo "Script 3 complete: $(date)"

echo ""
echo "=============================================="
echo "Monthly update complete: $(date)"
ls -lh ${SCRIPT_DIR}/era5land_*.nc 2>/dev/null || echo "No output files found"
echo "=============================================="
