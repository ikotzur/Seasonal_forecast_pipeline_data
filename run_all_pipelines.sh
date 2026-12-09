#!/bin/bash
# =============================================================================
# run_all_pipelines.sh - Master Orchestrator for Updating of Dynamic Predictors
# Run this from the LOGIN NODE:
#   Standard mode (official VIIRS BA & FIREDpy ignitions, ~1.5 months after month end):
#     bash run_all_pipelines.sh
#     bash run_all_pipelines.sh false
#     bash run_all_pipelines.sh latency_gap_fill=false
#
#   Latency gap-fill mode (FEDS NRT gap-fill for BA & Ignitions, within weeks of month end):
#     bash run_all_pipelines.sh true
#     bash run_all_pipelines.sh latency_gap_fill=true
#     bash run_all_pipelines.sh --latency_gap_fill
#     LATENCY_GAP_FILL=1 bash run_all_pipelines.sh
#
#   Dry run (prints what would be submitted, submits nothing):
#     DRY_RUN=1 bash run_all_pipelines.sh [true|false]
#
# Best run:
#   - With latency_gap_fill=true around the 7th-10th of each month (CDS/ERA5 needs
#     ~1 week to publish the previous month; FEDS gap-fills burned area & ignitions
#     during the ~1.5-month VIIRS BA / MCD64A1 official product latency window).
#   - Without latency_gap_fill (default false) once official VIIRS BA & MCD64A1
#     become available (~1.5 months after month end) to refill the FEDS gap months
#     with the official products and recompute TSF.
#
# ORDER
#   Independent (submitted straight away, run in parallel):
#     13.AWRA-L          process directly from GDATA (array)
#     24.ERA5-Land       monthly update (copyq)
#     24.ERA5 wind/MSLP/CAPE monthly update (copyq)
#     25.kndvi           internally submits chained jobs to update 25.kndvi, 26.pulse_magnitude 
#                        and 27.time_since_peak
#   Fire Ignitions & Burned Area -> TSF and Lightning:
#     If latency_gap_fill=false (default):
#       14.FireIgnitions   run_pipeline.sh (download -> firedpy -> 10_PBS_Update_ignitions_monthly_Vfiredpy.sh)
#       11.MODIS_VIIRS_BA  run_new_pipeline.pbs (copyq)
#         -> 21.TSF        time since fire   (starts only if BA succeeded; recomputes refilled months)
#         -> 15.Lightning  infilled lightning (starts only if BA succeeded)
#     If latency_gap_fill=true:
#       Stage 1 (Official Refill, unless SKIP_OFFICIAL_REFILL=1):
#         14.FireIgnitions   run_pipeline.sh (refills any newly available official FIREDpy months)
#         11.MODIS_VIIRS_BA  run_new_pipeline.pbs (refills any newly available official VNP64A1 months)
#       Stage 2 (FEDS Latency Gap-Fill, chained via afterok after Stage 1 + optional FIRMS download):
#         FEDS pipeline      ik6014/fireatlas/rasterise_outputs/run_feds_pipeline.pbs
#                            (gap-fills remaining latency-window months in BA & Ignitions)
#       Stage 3 (Dependent Cubes, chained via afterok after Stage 2):
#         -> 21.TSF        time since fire   (recomputes refilled months + appends FEDS gap months)
#         -> 15.Lightning  infilled lightning (extends to BA end month)
#
# Static predictors (elevation, slope, aspect, population, distances,
# vegetation, landform, pyroregions) are not updated monthly.
# =============================================================================

set -u
umask 002

BASE_DIR="/scratch/ey42/aw1142/Seasonal_forecast_pipeline_data"
FEDS_DIR="/scratch/ey42/ik6014/fireatlas/rasterise_outputs"
DRY_RUN="${DRY_RUN:-0}"
# PBS email notifications go to the submitting user's NCI email by default
# (override with PBS_EMAIL=you@domain and/or PBS_MAIL_OPTS=abe|ae|n)
export PBS_MAIL_OPTS="${PBS_MAIL_OPTS:-ae}"
export PBS_EMAIL="${PBS_EMAIL:-}"
FAILED=()
REPORT_DEPS=()

# Bootstrap shared project ey42 credentials (CDS, Earthdata, FIRMS, GEE, rclone)
if [ -f "$BASE_DIR/.credentials/setup_ey42_credentials.sh" ]; then
    # shellcheck disable=SC1091
    source "$BASE_DIR/.credentials/setup_ey42_credentials.sh"
fi

# Parse latency_gap_fill from CLI args or environment variables
RAW_LATENCY="${LATENCY_GAP_FILL:-${latency_gap_fill:-false}}"
for arg in "$@"; do
    case "$arg" in
        true|TRUE|1|--latency_gap_fill|--latency-gap-fill|latency_gap_fill=true|latency_gap_fill=1|--latency_gap_fill=true|--latency-gap-fill=true)
            RAW_LATENCY="true"
            ;;
        false|FALSE|0|--no-latency_gap_fill|--no-latency-gap-fill|latency_gap_fill=false|latency_gap_fill=0|--latency_gap_fill=false|--latency-gap-fill=false)
            RAW_LATENCY="false"
            ;;
        *)
            echo "ERROR: Unrecognized argument '$arg'. Usage: bash run_all_pipelines.sh [true|false|latency_gap_fill=true|latency_gap_fill=false]" >&2
            exit 1
            ;;
    esac
done

if [[ "$RAW_LATENCY" == "true" || "$RAW_LATENCY" == "TRUE" || "$RAW_LATENCY" == "1" ]]; then
    LATENCY_GAP_FILL=1
else
    LATENCY_GAP_FILL=0
fi

# submit <folder> <pbs file> [extra qsub options...]  -> prints the job id
submit () {
    local dir="$1"; local pbs="$2"; shift 2
    if [ ! -f "$dir/$pbs" ]; then
        echo "    ERROR: $dir/$pbs not found" >&2
        return 1
    fi
    local mail_args=()
    [ -n "${PBS_MAIL_OPTS:-}" ] && mail_args+=(-m "$PBS_MAIL_OPTS")
    [ -n "${PBS_EMAIL:-}" ] && mail_args+=(-M "$PBS_EMAIL")
    if [ "$DRY_RUN" = "1" ]; then
        echo "DRYRUN.$(basename "$pbs")"
        echo "    [dry run] (cd $dir && qsub ${mail_args[*]} $* $pbs)" >&2
        return 0
    fi
    local id
    id=$(cd "$dir" && qsub "${mail_args[@]}" "$@" "$pbs") || return 1
    echo "$id"
}

echo "============================================================"
echo " Master update -- $(date)"
if [ "$LATENCY_GAP_FILL" = "1" ]; then
    echo " Mode: LATENCY GAP-FILL (latency_gap_fill=true -> FEDS pipeline for BA & Ignitions)"
else
    echo " Mode: OFFICIAL REFILL/UPDATE (latency_gap_fill=false -> VIIRS VNP64A1 BA & FIREDpy Ignitions)"
fi
[ "$DRY_RUN" = "1" ] && echo " DRY RUN: nothing will be submitted"
echo "============================================================"

# -----------------------------------------------------------------------------
# 1. AWRA-L  (Process directly from GDATA)
# -----------------------------------------------------------------------------
echo ""
echo "Submitting 13.AWRA-L ..."
AWRA_DIR="$BASE_DIR/13.AWRA-L"
if AWRA_PR_JOB=$(submit "$AWRA_DIR" 1_process_awra_direct.pbs); then
    echo "    process  : $AWRA_PR_JOB"
    REPORT_DEPS+=("$AWRA_PR_JOB")
else
    FAILED+=("AWRA-L process")
fi

# -----------------------------------------------------------------------------
# 2. ERA5-Land  (7 cubes; one copyq job: CDS download + append)
#    (replaces 4b_PBS_ERA5Land_CDS_gap_v2.sh + 4.PBS_ERA5Land.sh, which are
#     now only for a full rebuild)
# -----------------------------------------------------------------------------
echo ""
echo "Submitting 24.ERA5_climate_data (ERA5-Land) ..."
if ERA5_LAND_JOB=$(submit "$BASE_DIR/24.ERA5_climate_data" 5_PBS_ERA5Land_monthly_update.sh); then
    echo "    job : $ERA5_LAND_JOB"
    REPORT_DEPS+=("$ERA5_LAND_JOB")
else
    FAILED+=("ERA5-Land")
fi

# -----------------------------------------------------------------------------
# 3. ERA5 wind / MSLP / CAPE  (4 cubes; one copyq job: CDS download + append)
#    (replaces the 2_ / 4_ gap + rebuild jobs; the old ERA5_Wind_MSLP folder
#     is not part of the pipeline)
# -----------------------------------------------------------------------------
echo ""
echo "Submitting 24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE ..."
if ERA5_ATM_JOB=$(submit "$BASE_DIR/24.ERA5_climate_data/ERA5_Wind_MSLP_CAPE" 5_PBS_ERA5_Wind_MSLP_CAPE_monthly_update.sh); then
    echo "    job : $ERA5_ATM_JOB"
    REPORT_DEPS+=("$ERA5_ATM_JOB")
else
    FAILED+=("ERA5 wind/MSLP/CAPE")
fi

# -----------------------------------------------------------------------------
# 4 & 5. Fire Ignitions and Burned Area -> TSF and Lightning
#   - Stage 1: Submit official 14.FireIgnitions (run_pipeline.sh) and
#              11.MODIS_VIIRS_BA (run_new_pipeline.pbs) to refill/append any
#              newly published official NASA MCD64A1/VNP64A1 months (unless
#              SKIP_OFFICIAL_REFILL=1 is set when latency_gap_fill=true).
#   - Stage 2 (when latency_gap_fill=true): Queue FEDS gap-fill pipeline
#              (download_firms_viirs.pbs if needed -> run_feds_pipeline.pbs)
#              with -W depend=afterok on the Stage 1 official BA & Ignitions
#              update jobs so it runs right after official refill completes.
#   - Stage 3: Queue 21.TSF and 15.Lightning with -W depend=afterok on the
#              final Burned Area job (FEDS job if latency_gap_fill=true,
#              else official BA job).
# -----------------------------------------------------------------------------
OFF_BA_JOB=""
IGN_UPD_JOB=""

if [ "$LATENCY_GAP_FILL" = "0" ] || [ "${SKIP_OFFICIAL_REFILL:-0}" != "1" ]; then
    echo ""
    echo "Submitting 14.FireIgnitions (official FIREDpy refill/update) ..."
    if IGN_OUT=$(cd "$BASE_DIR/14.FireIgnitions" && DRY_RUN="$DRY_RUN" bash run_pipeline.sh); then
        echo "$IGN_OUT" | sed 's/^/    /'
        IGN_UPD_JOB=$(echo "$IGN_OUT" | awk '/Submitted ignition update job:/ {print $NF}' | tail -n 1)
    else
        echo "$IGN_OUT" | sed 's/^/    /' >&2
        FAILED+=("FireIgnitions")
    fi

    echo ""
    echo "Submitting 11.MODIS_VIIRS_BA (official VNP64A1 burned area refill/update) ..."
    if OFF_BA_JOB=$(submit "$BASE_DIR/11.MODIS_VIIRS_BA" run_new_pipeline.pbs); then
        echo "    official burned area : $OFF_BA_JOB"
    else
        FAILED+=("Official Burned Area")
    fi
fi

if [ "$LATENCY_GAP_FILL" = "1" ]; then
    echo ""
    echo "Submitting FEDS latency gap-fill pipeline (chained after official refill) ..."
    FEDS_QSUB_ARGS=()
    FEDS_DEPS=()
    [ -n "$OFF_BA_JOB" ] && FEDS_DEPS+=("$OFF_BA_JOB")
    [ -n "$IGN_UPD_JOB" ] && FEDS_DEPS+=("$IGN_UPD_JOB")

    # 1. Automatically retrieve FIRMS_MAP_KEY if not already set in environment
    if [ -z "${FIRMS_MAP_KEY:-}" ]; then
        if [ -f "${HOME}/.firms_map_key" ]; then
            FIRMS_MAP_KEY="$(head -n 1 "${HOME}/.firms_map_key" | tr -d '[:space:]')"
        elif [ -f "$FEDS_DIR/../.firms_map_key" ]; then
            FIRMS_MAP_KEY="$(head -n 1 "$FEDS_DIR/../.firms_map_key" | tr -d '[:space:]')"
        fi
    fi

    # 2. Resolve target [FEDS_START, FEDS_END] and check if /scratch/ey42/ik6014/fireatlas/data/viirs_firm/ already covers it
    FIREATLAS_PY="/scratch/ey42/ik6014/conda_envs/fireatlas/bin/python3"
    FEDS_START="${START_DATE:-}"
    FEDS_END="${END_DATE:-}"
    if [ -x "$FIREATLAS_PY" ] && { [ -z "$FEDS_START" ] || [ -z "$FEDS_END" ]; }; then
        AUTO_RANGE=$("$FIREATLAS_PY" -c "import sys; sys.path.insert(0, '$FEDS_DIR'); from run_feds_pipeline import auto_detect_date_range; s, e = auto_detect_date_range(); print(f'{s},{e}')" 2>/dev/null || true)
        if [ -n "$AUTO_RANGE" ]; then
            [ -z "$FEDS_START" ] && FEDS_START="${AUTO_RANGE%,*}"
            [ -z "$FEDS_END" ] && FEDS_END="${AUTO_RANGE#*,}"
        fi
    fi

    NEED_FIRMS_DL=1
    DL_START="$FEDS_START"
    if [ -x "$FIREATLAS_PY" ] && [ -n "$FEDS_START" ] && [ -n "$FEDS_END" ]; then
        COV_STATUS=$("$FIREATLAS_PY" "$FEDS_DIR/download_firms_viirs.py" --check-only --start-date "$FEDS_START" --end-date "$FEDS_END" 2>/dev/null || true)
        if [[ "$COV_STATUS" == COVERED:* ]]; then
            NEED_FIRMS_DL=0
            echo "  FIRMS CSVs in /scratch/ey42/ik6014/fireatlas/data/viirs_firm/ already cover $FEDS_START -> $FEDS_END -- skipping FIRMS download."
        elif [[ "$COV_STATUS" == MISSING:* ]]; then
            DL_START="$(echo "$COV_STATUS" | cut -d':' -f2)"
            echo "  FIRMS CSVs missing coverage for $DL_START -> $FEDS_END (target window $FEDS_START -> $FEDS_END)."
        fi
    fi

    if [ "$NEED_FIRMS_DL" = "1" ] && [ "${SKIP_INGEST:-0}" != "1" ]; then
        if [ -n "${FIRMS_MAP_KEY:-}" ]; then
            echo "  Submitting FIRMS VIIRS download (copyq) for ${DL_START:-auto} -> ${FEDS_END:-auto} ..."
            DL_VARS="FIRMS_MAP_KEY=${FIRMS_MAP_KEY}"
            [ -n "$DL_START" ] && DL_VARS="${DL_VARS},START_DATE=${DL_START}"
            [ -n "$FEDS_END" ] && DL_VARS="${DL_VARS},END_DATE=${FEDS_END}"
            if FIRMS_DL_JOB=$(submit "$FEDS_DIR" download_firms_viirs.pbs -v "$DL_VARS"); then
                echo "    FIRMS download       : $FIRMS_DL_JOB"
                FEDS_DEPS+=("$FIRMS_DL_JOB")
            else
                FAILED+=("FIRMS download")
            fi
        else
            echo "  WARNING: FIRMS download needed for ${DL_START:-auto} -> ${FEDS_END:-auto}, but FIRMS_MAP_KEY was not found in env or ~/.firms_map_key!" >&2
        fi
    fi

    if [ ${#FEDS_DEPS[@]} -gt 0 ]; then
        IFS=:; DEP_STR="${FEDS_DEPS[*]}"; unset IFS
        FEDS_QSUB_ARGS+=(-W "depend=afterok:$DEP_STR")
    fi

    # Only pass START_DATE to run_feds_pipeline.pbs if explicitly requested by caller;
    # otherwise let run_feds_pipeline.py auto-detect START_DATE at runtime AFTER official refill finishes.
    FEDS_VARS=()
    [ -n "${START_DATE:-}" ] && FEDS_VARS+=("START_DATE=${START_DATE}")
    [ -n "${END_DATE:-}" ] && FEDS_VARS+=("END_DATE=${END_DATE}")
    [ -n "${SKIP_INGEST:-}" ] && FEDS_VARS+=("SKIP_INGEST=${SKIP_INGEST}")
    [ -n "${EXTRA_ARGS:-}" ] && FEDS_VARS+=("EXTRA_ARGS=${EXTRA_ARGS}")
    if [ ${#FEDS_VARS[@]} -gt 0 ]; then
        IFS=,; FEDS_QSUB_ARGS+=(-v "${FEDS_VARS[*]}"); unset IFS
    fi

    if BA_JOB=$(submit "$FEDS_DIR" run_feds_pipeline.pbs "${FEDS_QSUB_ARGS[@]}"); then
        echo "    FEDS BA & Ignitions  : $BA_JOB"
        REPORT_DEPS+=("$BA_JOB")

        echo "Submitting 21.TSF (after FEDS burned area) ..."
        if TSF_JOB=$(submit "$BASE_DIR/21.TSF" 2_PBS_TSF_monthly_update.sh -W depend=afterok:$BA_JOB); then
            echo "    TSF                  : $TSF_JOB"
            REPORT_DEPS+=("$TSF_JOB")
        else
            FAILED+=("TSF")
        fi

        echo "Submitting 15.Lightning (after FEDS burned area) ..."
        if LGT_JOB=$(submit "$BASE_DIR/15.Lightning/3.Lightning_data_2000_2026_RFS" 2_PBS_Lightning_monthly_update.sh -W depend=afterok:$BA_JOB); then
            echo "    Lightning            : $LGT_JOB"
            REPORT_DEPS+=("$LGT_JOB")
        else
            FAILED+=("Lightning")
        fi
    else
        FAILED+=("FEDS BA & Ignitions (TSF and Lightning not submitted)")
    fi
else
    [ -n "$IGN_UPD_JOB" ] && REPORT_DEPS+=("$IGN_UPD_JOB")
    if [ -n "$OFF_BA_JOB" ]; then
        REPORT_DEPS+=("$OFF_BA_JOB")
        echo "Submitting 21.TSF (after official burned area) ..."
        if TSF_JOB=$(submit "$BASE_DIR/21.TSF" 2_PBS_TSF_monthly_update.sh -W depend=afterok:$OFF_BA_JOB); then
            echo "    TSF                  : $TSF_JOB"
            REPORT_DEPS+=("$TSF_JOB")
        else
            FAILED+=("TSF")
        fi

        echo "Submitting 15.Lightning (after official burned area) ..."
        if LGT_JOB=$(submit "$BASE_DIR/15.Lightning/3.Lightning_data_2000_2026_RFS" 2_PBS_Lightning_monthly_update.sh -W depend=afterok:$OFF_BA_JOB); then
            echo "    Lightning            : $LGT_JOB"
            REPORT_DEPS+=("$LGT_JOB")
        else
            FAILED+=("Lightning")
        fi
    else
        FAILED+=("Burned area (TSF and Lightning not submitted)")
    fi
fi

# -----------------------------------------------------------------------------
# 7 & 8. Downstream Jobs: Predictor Reports & 2-Month Export
#    Submitted with BOTH:
#      -W depend=afterok:<Branches 1-5>  (wait for all non-kNDVI branches)
#      -h                                (PBS user hold; released automatically
#                                         by 25.kndvi after Step 8 concat_hls
#                                         finishes, or released immediately if
#                                         25.kndvi is already up to date)
# -----------------------------------------------------------------------------
REP_ARGS=()
if [ ${#REPORT_DEPS[@]} -gt 0 ]; then
    IFS=:; REP_DEP_STR="${REPORT_DEPS[*]}"; unset IFS
    REP_ARGS+=(-W "depend=afterok:$REP_DEP_STR")
fi
REP_ARGS+=(-h)

HELD_JOBS=()

echo ""
echo "Submitting generate_predictor_reports.pbs (held until Branches 1-5 & 25.kndvi finish) ..."
if REP_JOB=$(submit "$BASE_DIR" generate_predictor_reports.pbs "${REP_ARGS[@]}"); then
    echo "    reports  : $REP_JOB"
    HELD_JOBS+=("$REP_JOB")
else
    FAILED+=("Predictor reports")
fi

echo ""
echo "Submitting export_latest_two_months.pbs (held until Branches 1-5 & 25.kndvi finish) ..."
[ "$DRY_RUN" != "1" ] && mkdir -p "$BASE_DIR/latest_2month_export"
if EXP_JOB=$(submit "$BASE_DIR" export_latest_two_months.pbs "${REP_ARGS[@]}"); then
    echo "    export   : $EXP_JOB"
    HELD_JOBS+=("$EXP_JOB")
else
    FAILED+=("2-month predictor export")
fi

HOLD_STR=""
if [ ${#HELD_JOBS[@]} -gt 0 ]; then
    IFS=:; HOLD_STR="${HELD_JOBS[*]}"; unset IFS
fi

# -----------------------------------------------------------------------------
# 6. kNDVI -- Updates kNDVI, pulse_magnitude, and time_since_peak from GEE.
#    Receives HOLD_JOBS so submit_0b_gee_wait.pbs queues submit_release_holds.pbs
#    (afterok on Step 8 concat_hls) to run `qrls` on Steps 7 & 8.
#    If 25.kndvi is already up to date, the user hold is released immediately.
# -----------------------------------------------------------------------------
echo ""
echo "Submitting 25.kndvi..."
if [ "$DRY_RUN" = "1" ]; then
    echo "    [dry run] (cd $BASE_DIR/25.kndvi && HOLD_JOBS=\"$HOLD_STR\" bash _update_dataset.sh)"
else
    KNDVI_OUT=$(cd "$BASE_DIR/25.kndvi" && HOLD_JOBS="$HOLD_STR" bash _update_dataset.sh 2>&1)
    KNDVI_RC=$?
    echo "$KNDVI_OUT" | sed 's/^/    /'
    if [ "$KNDVI_RC" -eq 0 ]; then
        if [ -n "$HOLD_STR" ]; then
            echo "    Downstream jobs held until 25.kndvi Step 8 finishes: $HOLD_STR"
        fi
    elif echo "$KNDVI_OUT" | grep -q "No valid complete months to update"; then
        echo "    25.kndvi is already up to date -- releasing user hold on downstream jobs..."
        for jid in "${HELD_JOBS[@]}"; do
            echo "    qrls $jid"
            qrls "$jid" || echo "    WARNING: qrls $jid failed" >&2
        done
    else
        FAILED+=("25.kndvi")
        if [ ${#HELD_JOBS[@]} -gt 0 ]; then
            echo "    WARNING: 25.kndvi failed to submit; downstream jobs remain on user hold (-h)." >&2
            echo "    To release them manually once resolved, run:  qrls ${HELD_JOBS[*]}" >&2
        fi
    fi
fi

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo ""
echo "============================================================"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo " Master Pipeline submission complete! All jobs submitted."
else
    echo " Master Pipeline submission finished WITH PROBLEMS:"
    for f in "${FAILED[@]}"; do echo "   - $f"; done
fi
echo " Monitor with:  qstat -u $USER"
echo "============================================================"
