#!/bin/bash
#PBS -P ey42
#PBS -q copyq
#PBS -l walltime=10:00:00
#PBS -l ncpus=1
#PBS -l mem=32GB
#PBS -l jobfs=20GB
#PBS -l storage=scratch/ey42+gdata/ey42
#PBS -N era5_wmc_monthly
#PBS -o /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/pbs_monthly_output.log
#PBS -e /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE/pbs_monthly_error.log
#PBS -l wd

# ================================================================
# MONTHLY UPDATE of the 4 ERA5 cubes (u10, v10, msl, cape_dmax).
#   Script 2: for each variable, downloads from CDS every month after
#             its latest interim month, up to last month -- only months
#             CDS has in full (it usually runs ~1 week behind).
#   Script 3: appends the month(s) that ALL 4 variables now have to the
#             cubes, land-masked.
# copyq is needed for the CDS download (internet). Appending is light,
# so Script 3 runs in the same job.
#
# Script 1 (rt52 history) is NOT part of the monthly update. It is only
# needed to rebuild the history from scratch (4_PBS_ERA5_Wind_MSLP_CAPE.sh).
# ================================================================

set -euo pipefail

WORK_DIR="/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE"

echo "=============================================="
echo "PBS copyq Job: ERA5 Wind, MSLP & CAPE -- monthly update"
echo "Started : $(date)"
echo "Node    : $(hostname)"
echo "Job ID  : ${PBS_JOBID}"
echo "=============================================="

module load python3/3.11.7
source /scratch/ey42/aw1142/venv_era5/bin/activate

if [ -f "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.credentials/setup_ey42_credentials.sh" ]; then
    source "/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.credentials/setup_ey42_credentials.sh"
fi

python3 -c "import xarray, numpy, scipy, netCDF4, cdsapi; print('All packages OK')"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TMPDIR="${PBS_JOBFS}"
export HDF5_USE_FILE_LOCKING=FALSE
export CDSAPI_RC=/scratch/ey42/aw1142/.cdsapirc

mkdir -p "${WORK_DIR}/cds_downloads"

echo ""
echo "----------------------------------------------"
echo "STEP 1: Script 2 -- download + process new month(s) from CDS"
echo "----------------------------------------------"
python3 -u "${WORK_DIR}/2_ERA5_Wind_MSLP_CAPE_gap_CDS.py"
echo "Script 2 complete: $(date)"

echo ""
echo "----------------------------------------------"
echo "STEP 2: Script 3 -- append new month(s) to the 4 cubes (land-masked)"
echo "----------------------------------------------"
python3 -u "${WORK_DIR}/3_ERA5_Wind_MSLP_CAPE_merge.py"
echo "Script 3 complete: $(date)"

echo ""
echo "=============================================="
echo "Monthly update complete: $(date)"
ls -lh "${WORK_DIR}"/era5_*.nc 2>/dev/null || echo "No output .nc files found."
echo "=============================================="
