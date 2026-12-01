#!/bin/bash
#SBATCH --job-name=smwst_gate
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2GB
#
# Gate validator for SMwST prep chain.
# Verifies the previous stage produced clean output on every node, then
# submits the next stage + a follow-on gate (or stops the chain).
#
# Each gate runs after the previous stage ends and decides from the output
# files and logs.
#
# To run 03 -> 04 -> 05 unattended (from the project root, after 01 and 02):
#   jid=$(sbatch --parsable --array=0-<num_images-1> --time=<HH:MM:SS> \
#       scripts/SMwST/prep/03_submit_minimize.sh <PATH_ROOT> <CONFIG>)
#   sbatch --dependency=afterany:${jid%%;*} scripts/SMwST/prep/_gate_validate.sh \
#       <PATH_ROOT> <CONFIG> min 04_submit_equilibrate.sh
# The gate then submits 04 and its own follow-on gate, which submits 05.
# Wall times for 04/05 come from prep.slurm.time_equilibrate / time_cv_equil.
#
# Validation per node (all must pass):
#   1. <node>_<suffix>.coor exists and is non-empty
#   2. <node>_<suffix>.vel exists
#   3. <node>_<suffix>.xsc exists
#   4. Per-node NAMD log ends with "End of program" (clean NAMD shutdown)
#   5. Per-node NAMD log has no "FATAL ERROR" line
#
# Usage:
#   sbatch --dependency=afterany:<PREV_JOB> _gate_validate.sh \
#       <PATH_ROOT> <CONFIG> <STAGE_SUFFIX> <NEXT_STAGE>
#
# STAGE_SUFFIX maps to output suffix and log basename:
#   min  -> *_min.{coor,vel,xsc}  and  node_NN_minimize.log
#   eq   -> *_eq.{coor,vel,xsc}   and  node_NN_equilibrate.log
#   cveq -> *_cveq.{coor,vel,xsc} and  node_NN_cv_equil.log
#
# NEXT_STAGE: filename in scripts/SMwST/prep/ to submit next, or NONE.
#
set -uo pipefail

PATH_ROOT="${1:?PATH_ROOT required}"
CONFIG="${2:?CONFIG required}"
STAGE="${3:?STAGE required (min|eq|cveq)}"
NEXT_STAGE="${4:-NONE}"

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f "$PROJECT_ROOT/pyproject.toml" ] || { echo "ERROR: submit from the repo root (no pyproject.toml in $PROJECT_ROOT)" >&2; exit 2; }
PYTHON="${AFPATH_PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python '$PYTHON' not found; set AFPATH_PYTHON" >&2; exit 1; }
echo "Python: $(command -v "$PYTHON")"
case "$CONFIG" in /*) CONFIG_FILE="$CONFIG" ;; *) CONFIG_FILE="$PROJECT_ROOT/$CONFIG" ;; esac

# Map STAGE -> log basename
case "$STAGE" in
    min)  LOG_BASE="minimize" ;;
    eq)   LOG_BASE="equilibrate" ;;
    cveq) LOG_BASE="cv_equil" ;;
    *)    echo "FAIL: unknown STAGE=$STAGE"; exit 4 ;;
esac

NUM_NODES=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG_FILE')); print(c['smwst']['num_images'])")
STRUCT_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/inputs/nodes"
PREP_LOG_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/logs/prep"
GATE_LOG="$PREP_LOG_DIR/gate_${STAGE}.log"
mkdir -p "$PREP_LOG_DIR"

{
echo "============================================"
echo " GATE  stage=$STAGE  log_base=$LOG_BASE  next=$NEXT_STAGE"
echo " path=$PATH_ROOT"
echo " time=$(date)"
echo "============================================"

FAILURES=()
for i in $(seq 0 $((NUM_NODES - 1))); do
    label=$(printf "node_%02d" $i)
    coor="$STRUCT_DIR/${label}_${STAGE}.coor"
    vel="$STRUCT_DIR/${label}_${STAGE}.vel"
    xsc="$STRUCT_DIR/${label}_${STAGE}.xsc"
    log="$PREP_LOG_DIR/${label}_${LOG_BASE}.log"

    reasons=""
    if [ ! -s "$coor" ]; then reasons="$reasons missing/empty:.coor"; fi
    if [ ! -f "$vel"  ]; then reasons="$reasons missing:.vel"; fi
    if [ ! -f "$xsc"  ]; then reasons="$reasons missing:.xsc"; fi

    if [ -f "$log" ]; then
        if ! grep -q "End of program" "$log"; then
            reasons="$reasons no-End-of-program"
        fi
        if grep -q "FATAL ERROR" "$log"; then
            reasons="$reasons FATAL-in-log"
        fi
    else
        reasons="$reasons missing-log"
    fi

    if [ -n "$reasons" ]; then
        FAILURES+=("$label:$reasons")
    fi
done

if [ ${#FAILURES[@]} -gt 0 ]; then
    echo "FAIL: ${#FAILURES[@]}/${NUM_NODES} nodes failed validation; chain stops"
    for f in "${FAILURES[@]}"; do echo "  $f"; done
    exit 2
fi
echo "OK: all ${NUM_NODES} nodes pass validation"
echo "  (coor+vel+xsc present, NAMD 'End of program' marker found, no FATAL ERROR)"

if [ "$NEXT_STAGE" = "NONE" ]; then
    echo "Chain complete: no further stages."
    exit 0
fi

NEXT_SBATCH="$PROJECT_ROOT/scripts/SMwST/prep/$NEXT_STAGE"
if [ ! -f "$NEXT_SBATCH" ]; then
    echo "FAIL: next sbatch not found: $NEXT_SBATCH"
    exit 3
fi

ARRAY_SPEC="0-$((NUM_NODES - 1))"

case "$NEXT_STAGE" in
    *minimize*)    TIME_KEY="time_minimize" ;;
    *equilibrate*) TIME_KEY="time_equilibrate" ;;
    *cv_equil*)    TIME_KEY="time_cv_equil" ;;
    *)             TIME_KEY="" ;;
esac
NEXT_TIME=""
if [ -n "$TIME_KEY" ]; then
    NEXT_TIME=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG_FILE')); print(c.get('prep',{}).get('slurm',{}).get('$TIME_KEY',''))")
fi
TIME_FLAG=()
[ -n "$NEXT_TIME" ] && TIME_FLAG=(--time="$NEXT_TIME")

echo "Submitting next stage: $NEXT_STAGE  --array=$ARRAY_SPEC ${TIME_FLAG[*]}"
NEXT_JOB=$(sbatch --parsable --array="$ARRAY_SPEC" "${TIME_FLAG[@]}" \
    "$NEXT_SBATCH" "$PATH_ROOT" "$CONFIG")
NEXT_JOB_ID="${NEXT_JOB%%;*}"
echo "  submitted: $NEXT_JOB_ID"

case "$NEXT_STAGE" in
    *equilibrate*) NEXT_STAGE_SUFFIX="eq"   ; FOLLOW_ON="05_submit_cv_equil.sh" ;;
    *cv_equil*)    NEXT_STAGE_SUFFIX="cveq" ; FOLLOW_ON="NONE" ;;
    *minimize*)    NEXT_STAGE_SUFFIX="min"  ; FOLLOW_ON="04_submit_equilibrate.sh" ;;
    *)             NEXT_STAGE_SUFFIX="unknown" ; FOLLOW_ON="NONE" ;;
esac

GATE_SCRIPT="$PROJECT_ROOT/scripts/SMwST/prep/_gate_validate.sh"
GATE_JOB=$(sbatch --parsable --dependency=afterany:"$NEXT_JOB_ID" \
    "$GATE_SCRIPT" "$PATH_ROOT" "$CONFIG" "$NEXT_STAGE_SUFFIX" "$FOLLOW_ON")
GATE_JOB_ID="${GATE_JOB%%;*}"
echo "  follow-on gate: $GATE_JOB_ID (will check stage=$NEXT_STAGE_SUFFIX, then submit $FOLLOW_ON)"
echo "Done."
} 2>&1 | tee -a "$GATE_LOG"
