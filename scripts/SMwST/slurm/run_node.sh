#!/bin/bash
# =============================================================================
# run_node.sh - Per-node GPU job for SMwST
#
# Runs the ramped-bias equilibration to the current string node, then (interior
# nodes only) the unbiased swarms from that equilibrated state.
# All parameters are passed via a sourced environment file.
#
# Usage (called by smwst_coordinator.py via sbatch):
#   sbatch [slurm flags] run_node.sh <ENV_FILE>
# =============================================================================

#SBATCH --job-name=smwst_node
# Fallback log location (the coordinator overrides --output/--error per node).
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1

set -e

ENV_FILE="${1:?ERROR: ENV_FILE argument required}"

if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: Environment file not found: $ENV_FILE"
    exit 1
fi

source "$ENV_FILE"

# Validate required variables
: "${NODE_IDX:?NODE_IDX not set}"
: "${OUTPUT_DIR:?OUTPUT_DIR not set}"
: "${COLVARS_EQUIL_CONF:?COLVARS_EQUIL_CONF not set}"
: "${TOPPAR_DIR:?TOPPAR_DIR not set}"
: "${STRUCT_DIR:?STRUCT_DIR not set}"

NODE_LABEL=$(printf "node_%02d" "$NODE_IDX")

# Site environment (role: namd) and NAMD binary; see configs/site.example.sh.
if [ -n "${AFPATH_SITE_SETUP:-}" ]; then source "$AFPATH_SITE_SETUP" namd; fi
NAMD="${AFPATH_NAMD:-namd3}"
command -v "$NAMD" >/dev/null 2>&1 || { echo "ERROR: NAMD '$NAMD' not found; set AFPATH_NAMD" >&2; exit 1; }
# NAMD threads = the CPUs of this job (slurm.node_job.cpus_per_task in the config).
NAMD_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "=== SMwST per-node job: $NODE_LABEL ==="
echo " NAMD : $(command -v "$NAMD") (+p$NAMD_THREADS)"
echo " Job ID : $SLURM_JOB_ID"
echo " Node : $SLURM_JOB_NODELIST"
echo " GPU : ${CUDA_VISIBLE_DEVICES:-unknown}"
echo " Endpoint : ${IS_ENDPOINT:-0}"
echo " Start time: $(date)"

mkdir -p "$OUTPUT_DIR"

# A phase is complete when every output file is non-empty and the log has no
# "FATAL ERROR" and either reaches "End of program" or prints the phase's completion
# marker followed by NAMD's final velocity write. The NAMD exit code is not used.
namd_output_problems() {
    local log="$1" marker="$2"
    shift 2
    local reasons=""
    for f in "$@"; do
        if [ ! -s "$f" ]; then reasons="$reasons missing/empty:${f##*/}"; fi
    done
    if [ -f "$log" ]; then
        if grep -q "FATAL ERROR" "$log"; then reasons="$reasons FATAL-in-log"; fi
        if ! grep -q "End of program" "$log" && ! MARKER="$marker" awk 'index($0, ENVIRON["MARKER"]) {s = 1}
                s && /WRITING VELOCITIES TO OUTPUT FILE AT STEP/ {v = 1} END {exit !v}' "$log"; then
            reasons="$reasons run-not-finished"
        fi
    else
        reasons="$reasons missing-log"
    fi
    echo "$reasons"
}

# ----------------------------------------------------------
# Phase 1: Equilibration (ramped-bias restraints to the current string node)
# Starts from the previous iteration's equil output (INPUT_COOR/VEL/XSC).
# ----------------------------------------------------------
echo "--- Phase 1: Equilibration (ramped-bias) ---"

export COLVARS_CONF="$COLVARS_EQUIL_CONF"

set +e
$NAMD +p"$NAMD_THREADS" +setcpuaffinity "$NAMD_EQUIL_SCRIPT" \
    > "$OUTPUT_DIR/equil.out" 2> "$OUTPUT_DIR/equil.err"
EQUIL_RC=$?
set -e
EQUIL_PROBLEMS=$(namd_output_problems "$OUTPUT_DIR/equil.out" \
    "=== SMwST equilibration complete for $NODE_LABEL ===" \
    "$OUTPUT_DIR/equil.coor" "$OUTPUT_DIR/equil.vel" "$OUTPUT_DIR/equil.xsc")
if [ -n "$EQUIL_PROBLEMS" ]; then
    echo "ERROR: Equil phase failed for $NODE_LABEL (rc=$EQUIL_RC):$EQUIL_PROBLEMS"
    exit 1
fi
echo "--- Equil phase complete (NAMD rc=$EQUIL_RC) ---"

# ----------------------------------------------------------
# Phase 2: Swarm (skip for endpoint nodes), launched from this iteration's
# equilibrated state so the string update uses the current string.
# ----------------------------------------------------------
if [ "${IS_ENDPOINT:-0}" -eq 0 ]; then
    echo "--- Phase 2: Swarm (unbiased, $NUM_SWARMS trajectories) ---"

    export COLVARS_CONF="$COLVARS_SWARM_CONF"
    export INPUT_COOR="$OUTPUT_DIR/equil.coor"
    export INPUT_VEL="$OUTPUT_DIR/equil.vel"
    export INPUT_XSC="$OUTPUT_DIR/equil.xsc"

    set +e
    $NAMD +p"$NAMD_THREADS" +setcpuaffinity "$NAMD_SWARM_SCRIPT" \
        > "$OUTPUT_DIR/swarm.out" 2> "$OUTPUT_DIR/swarm.err"
    SWARM_RC=$?
    set -e
    SWARM_PROBLEMS=$(namd_output_problems "$OUTPUT_DIR/swarm.out" \
        "=== Swarm phase complete for $NODE_LABEL:" "$OUTPUT_DIR/swarm_cvs.dat")
    # swarm_cvs.dat: one header line, then one row per swarm trajectory
    N_ROWS=$(grep -c -v '^#' "$OUTPUT_DIR/swarm_cvs.dat" 2>/dev/null || true)
    if [ "${N_ROWS:-0}" -ne "$NUM_SWARMS" ]; then
        SWARM_PROBLEMS="$SWARM_PROBLEMS swarm_cvs.dat-rows:${N_ROWS:-0}/$NUM_SWARMS"
    fi
    if [ -n "$SWARM_PROBLEMS" ]; then
        echo "ERROR: Swarm phase failed for $NODE_LABEL (rc=$SWARM_RC):$SWARM_PROBLEMS"
        exit 1
    fi
    echo "--- Swarm phase complete (NAMD rc=$SWARM_RC) ---"
else
    echo "--- Phase 2: Swarm SKIPPED (endpoint node) ---"
fi

# ----------------------------------------------------------
# Completion marker
# ----------------------------------------------------------
touch "$OUTPUT_DIR/.done"

echo "=== $NODE_LABEL complete ==="
echo " End time: $(date)"
