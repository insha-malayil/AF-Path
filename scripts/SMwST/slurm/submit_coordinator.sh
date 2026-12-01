#!/bin/bash
# =============================================================================
# submit_coordinator.sh - Submit the SMwST coordinator as a CPU SLURM job
#
# The coordinator submits the per-node GPU jobs. Clusters and partitions come
# from the config (slurm.coordinator, slurm.node_job) when set there, else from
# AFPATH_CPU_CLUSTER/AFPATH_CPU_PARTITION (coordinator) and AFPATH_GPU_CLUSTER/
# AFPATH_GPU_PARTITION (node jobs); an empty value omits the flag. The account is
# slurm.account when set, else sbatch's SBATCH_ACCOUNT. See configs/site.example.sh.
# Run after the prep chain (prep/01-05) has written
# <PATH_ROOT>/SMwST/inputs/nodes/node_NN_cveq.*.
#
# Usage (paths relative to the project root):
#   bash scripts/SMwST/slurm/submit_coordinator.sh <PATH_ROOT> <CONFIG> [MAX_ITER]
#
# Example:
#   bash scripts/SMwST/slurm/submit_coordinator.sh <run_dir> configs/<protein>/<variant>/<path>.yaml
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
COORDINATOR="$SCRIPT_DIR/../smwst_coordinator.py"
PYTHON="${AFPATH_PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python '$PYTHON' not found; set AFPATH_PYTHON" >&2; exit 1; }

PATH_ROOT="${1:?ERROR: PATH_ROOT argument required (e.g., results/adk/apo/Path_A)}"
shift
CONFIG="${1:?ERROR: CONFIG argument required (e.g., configs/<protein>/<variant>/<path>.yaml)}"
shift
# MAX_ITER: optional CLI override. If omitted, the coordinator uses smwst.max_iter
# from the config.
MAX_ITER=${1:-}

# Optional SLURM dependency passthrough (e.g. COORD_DEPENDENCY=afterany:123:456).
# When set, the coordinator job is held until the listed jobs terminate, e.g. to
# start this run only after other runs have finished.
DEP_ARG=""
if [ -n "${COORD_DEPENDENCY:-}" ]; then DEP_ARG="--dependency=${COORD_DEPENDENCY}"; fi

# Read coordinator SLURM config from YAML
case "$CONFIG" in /*) CONFIG_PATH="$CONFIG" ;; *) CONFIG_PATH="$PROJECT_ROOT/$CONFIG" ;; esac
# cluster/partition/account: resolved by af_path.utils.site.coordinator_site (the same
# code the Python side uses): non-null config value, else AFPATH_CPU_CLUSTER /
# AFPATH_CPU_PARTITION (the account: sbatch's SBATCH_ACCOUNT), else no flag. Null, empty
# and the text "None"/"null" all count as unset. One flag per output line.
SITE_OUT=$("$PYTHON" -m af_path.utils.site coordinator-flags "$CONFIG_PATH") \
    || { echo "ERROR: could not resolve the coordinator site flags from $CONFIG_PATH" >&2; exit 1; }
SITE_FLAGS=()
[ -n "$SITE_OUT" ] && mapfile -t SITE_FLAGS <<< "$SITE_OUT"
COORD_CLUSTER=""; COORD_PARTITION=""; ACCOUNT=""
for flag in "${SITE_FLAGS[@]}"; do
    case "$flag" in
        --cluster=*)   COORD_CLUSTER="${flag#--cluster=}" ;;
        --partition=*) COORD_PARTITION="${flag#--partition=}" ;;
        --account=*)   ACCOUNT="${flag#--account=}" ;;
    esac
done
COORD_TIME=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG_PATH')); print(c['slurm']['coordinator']['time'])")
COORD_CPUS=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG_PATH')); print(c['slurm']['coordinator'].get('cpus', 1))")
CONFIG_MAX_ITER=$($PYTHON -c "import yaml; c=yaml.safe_load(open('$CONFIG_PATH')); print(c['smwst'].get('max_iter', '(unset)'))")

# Iteration count: smwst.max_iter from the config; a CLI arg overrides it.
if [ -n "$MAX_ITER" ]; then
    MAXITER_ARG="--max-iter $MAX_ITER"
    EFFECTIVE_MAX="$MAX_ITER (CLI override)"
else
    MAXITER_ARG=""
    EFFECTIVE_MAX="$CONFIG_MAX_ITER (from config smwst.max_iter)"
fi

LOG_DIR="$PROJECT_ROOT/$PATH_ROOT/SMwST/logs/smwst"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo " SMwST Coordinator Submission"
echo "============================================================"
echo " Path root : $PATH_ROOT"
echo " Config : $CONFIG"
echo " Max iterations : $EFFECTIVE_MAX"
echo " Coordinator : ${COORD_CLUSTER:-<login cluster>} / ${COORD_PARTITION:-<default partition>}"
echo " Wall time : $COORD_TIME"
echo " Account : ${ACCOUNT:-${SBATCH_ACCOUNT:-<sbatch default>}}"
echo " Python : $(command -v "$PYTHON")"
echo "============================================================"

CLUSTER_HINT=""
[ -n "$COORD_CLUSTER" ] && CLUSTER_HINT="--cluster=$COORD_CLUSTER "

# The --wrap command runs under /bin/sh in the job, so the site hook is sourced the POSIX
# way: `set -- namd` sets the role argument, then `.` (arguments to `.` are not POSIX).
# \$AFPATH_SITE_SETUP is expanded in the job (the job inherits this environment).
JOB_ID=$(sbatch --parsable \
    "${SITE_FLAGS[@]}" \
    $DEP_ARG \
    --time="$COORD_TIME" \
    --cpus-per-task="$COORD_CPUS" \
    --nodes=1 \
    --ntasks=1 \
    --job-name="smwst_coord" \
    --output="$LOG_DIR/coordinator_%j.out" \
    --error="$LOG_DIR/coordinator_%j.err" \
    --wrap="cd $PROJECT_ROOT && if [ -n \"\${AFPATH_SITE_SETUP:-}\" ]; then set -- namd; . \"\$AFPATH_SITE_SETUP\"; fi && $PYTHON $COORDINATOR --config $CONFIG --path-root $PATH_ROOT $MAXITER_ARG")
# With --cluster (or SBATCH_CLUSTERS), `sbatch --parsable` prints "jobid;cluster": keep
# the job id, and use the reported cluster for the monitor/cancel hints.
SUBMIT_CLUSTER=""
case "$JOB_ID" in *";"*) SUBMIT_CLUSTER="${JOB_ID#*;}" ;; esac
JOB_ID=${JOB_ID%%;*}
[ -n "$SUBMIT_CLUSTER" ] && CLUSTER_HINT="--cluster=$SUBMIT_CLUSTER "

echo ""
echo "Coordinator submitted: job $JOB_ID on ${SUBMIT_CLUSTER:-${COORD_CLUSTER:-<login cluster>}}/${COORD_PARTITION:-<default partition>}"
echo "Monitor: squeue ${CLUSTER_HINT}-j $JOB_ID"
echo "Logs: $LOG_DIR/coordinator_${JOB_ID}.out"
echo "Cancel: scancel ${CLUSTER_HINT}$JOB_ID"
