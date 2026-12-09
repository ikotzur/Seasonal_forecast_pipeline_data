#!/bin/bash
# Auto-detect missing years
# Use the firedpy env's python: system python3 has no netCDF4
PYTHON=/scratch/ey42/ik6014/conda_envs/firedpy/bin/python3
SCRIPT_DIR=/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data/14.FireIgnitions
DRY_RUN="${DRY_RUN:-0}"

YEARS=$($PYTHON $SCRIPT_DIR/get_years_to_run.py)
START_YEAR=$(echo $YEARS | awk '{print $1}')
END_YEAR=$(echo $YEARS | awk '{print $2}')
if [[ ! "$START_YEAR" =~ ^[0-9]{4}$ || ! "$END_YEAR" =~ ^[0-9]{4}$ ]]; then
    echo "ERROR: could not determine years to run (got: '$YEARS'). Aborting." >&2
    exit 1
fi
echo "Running firedpy for years: $START_YEAR to $END_YEAR"

MAIL_ARGS=()
[ -n "${PBS_MAIL_OPTS:-ae}" ] && MAIL_ARGS+=(-m "${PBS_MAIL_OPTS:-ae}")
[ -n "${PBS_EMAIL:-}" ] && MAIL_ARGS+=(-M "$PBS_EMAIL")

if [ "$DRY_RUN" = "1" ]; then
    echo "    [dry run] (qsub ${MAIL_ARGS[*]} -v START_YEAR=$START_YEAR,END_YEAR=$END_YEAR $SCRIPT_DIR/download_aus_firedpy.pbs)"
    echo "    [dry run] (qsub ${MAIL_ARGS[*]} -v START_YEAR=$START_YEAR,END_YEAR=$END_YEAR -W depend=afterok:DRYRUN.download_aus_firedpy.pbs $SCRIPT_DIR/process_aus_firedpy.pbs)"
    echo "    [dry run] (qsub ${MAIL_ARGS[*]} -W depend=afterok:DRYRUN.process_aus_firedpy.pbs $SCRIPT_DIR/10_PBS_Update_ignitions_monthly_Vfiredpy.sh)"
    echo "Submitted ignition update job: DRYRUN.10_PBS_Update_ignitions_monthly_Vfiredpy.sh"
    exit 0
fi

# Submit the download job
# Note: The user account executing the download job on Gadi must have an
#       active NASA Earthdata credentials file (~/.netrc)
#       for earthaccess to authenticate and download MODIS tiles.
DOWNLOAD_JOB_ID=$(qsub "${MAIL_ARGS[@]}" -v START_YEAR=$START_YEAR,END_YEAR=$END_YEAR $SCRIPT_DIR/download_aus_firedpy.pbs)
echo "Submitted download job: $DOWNLOAD_JOB_ID"

# Submit the processing job, dependent on the download job. This also appends data to existing outputs
PROCESS_JOB_ID=$(qsub "${MAIL_ARGS[@]}" -v START_YEAR=$START_YEAR,END_YEAR=$END_YEAR -W depend=afterok:$DOWNLOAD_JOB_ID $SCRIPT_DIR/process_aus_firedpy.pbs)
echo "Submitted processing job: $PROCESS_JOB_ID"

IGNITION_JOB_ID=$(qsub "${MAIL_ARGS[@]}" -W depend=afterok:$PROCESS_JOB_ID $SCRIPT_DIR/10_PBS_Update_ignitions_monthly_Vfiredpy.sh)
echo "Submitted ignition update job: $IGNITION_JOB_ID"

CHECKING_JOB_ID=$(qsub "${MAIL_ARGS[@]}" -W depend=afterok:$IGNITION_JOB_ID $SCRIPT_DIR/checking_ignitions.pbs)
echo "Submitted checking job: $CHECKING_JOB_ID"

echo "Pipeline submitted successfully."
