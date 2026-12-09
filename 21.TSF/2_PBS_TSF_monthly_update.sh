#!/bin/bash
#PBS -P ey42
#PBS -q normal
#PBS -l walltime=04:00:00
#PBS -l ncpus=1
#PBS -l mem=16GB
#PBS -l storage=scratch/ey42+gdata/ey42
#PBS -N tsf_monthly_update
#PBS -o /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/21.TSF/pbs_tsf_update_output.log
#PBS -e /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/21.TSF/pbs_tsf_update_error.log
#PBS -l wd

# ================================================================
# MONTHLY UPDATE of the Time-Since-Fire cube (no re-simulation).
# Run AFTER the burned-area update (run_new_pipeline.pbs) has finished:
# TSF appends the BA months it doesn't have yet.
#
# First run only: also converts the existing cube to the extendable,
# land-masked format (copies every month; nothing is recomputed). That
# first run takes longer; later monthly runs take minutes.
# ================================================================

set -euo pipefail

echo "=============================================="
echo "PBS Job: TSF monthly update"
echo "Started : $(date)"
echo "Node    : $(hostname)"
echo "=============================================="

if [ -f /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.envs/miniforge3/etc/profile.d/conda.sh ] && [ -d /scratch/ey42/ik6014/conda_envs/firedpy ]; then
    source /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/.envs/miniforge3/etc/profile.d/conda.sh
    conda activate /scratch/ey42/ik6014/conda_envs/firedpy
    export PROJ_DATA=/scratch/ey42/ik6014/conda_envs/firedpy/share/proj
elif [ -f ~/venvs/elevation_env/bin/activate ]; then
    module load python3/3.11.7
    source ~/venvs/elevation_env/bin/activate
fi
python3 -c "import numpy, netCDF4, xarray; print('All packages OK')"

export OMP_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

python3 -u /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/21.TSF/2_TSF_monthly_update.py

echo "=============================================="
echo "TSF monthly update complete: $(date)"
echo "=============================================="
