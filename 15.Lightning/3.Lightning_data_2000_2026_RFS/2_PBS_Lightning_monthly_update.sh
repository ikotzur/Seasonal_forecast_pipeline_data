#!/bin/bash
#PBS -P ey42
#PBS -q normal
#PBS -l walltime=06:00:00
#PBS -l ncpus=1
#PBS -l mem=32GB
#PBS -l storage=scratch/ey42+gdata/ey42
#PBS -N lightning_monthly_update
#PBS -o /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/15.Lightning/3.Lightning_data_2000_2026_RFS/pbs_lightning_update_output.log
#PBS -e /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/15.Lightning/3.Lightning_data_2000_2026_RFS/pbs_lightning_update_error.log
#PBS -l wd

# ================================================================
# MONTHLY UPDATE of the lightning cube (no full pipeline rerun).
# Appends infilled months up to the LAST month of the burned-area cube,
# so run it AFTER the burned-area update (run_new_pipeline.pbs).
#
# First run only: rebuilds and checks the infill ingredients from the
# current unmasked cube, saves them, and converts the cube to the
# extendable, land-masked format. That first run takes longer (reads
# ~226 observed months + copies the whole cube); later runs take minutes.
# ================================================================

set -euo pipefail

echo "=============================================="
echo "PBS Job: Lightning monthly update"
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
python3 -c "import numpy, scipy, netCDF4, xarray; print('All packages OK')"

export OMP_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

python3 -u /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/15.Lightning/3.Lightning_data_2000_2026_RFS/2_Lightning_monthly_update.py

echo "=============================================="
echo "Lightning monthly update complete: $(date)"
echo "=============================================="
