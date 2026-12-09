#!/bin/bash
#PBS -P ey42
#PBS -q normal
#PBS -l walltime=04:00:00
#PBS -l ncpus=4
#PBS -l mem=32GB
#PBS -l storage=scratch/ey42+gdata/ey42
#PBS -N ignitions_update
#PBS -o /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/pbs_ignitions_update_output.log
#PBS -e /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/pbs_ignitions_update_error.log
#PBS -l wd

set -euo pipefail

echo "=============================================="
echo "PBS Job: Ignitions update"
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

python3 -c "import numpy, pandas, geopandas, pyproj, scipy, netCDF4, xarray; print('All packages OK')"

export HDF5_USE_FILE_LOCKING=FALSE

python3 -u /scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions/10_Update_ignitions_monthly_local_Vfiredpy.py

echo "=============================================="
echo "Ignitions update complete: $(date)"
echo "=============================================="
