"""Per-node ColabFold sbatch coordinator.

Submits one ColabFold sbatch job per prediction directory (via
scripts/Node_Preparation/slurm/per_node_colabfold.sh), polls sacct every
poll_interval_s seconds, resubmits failed jobs with a fresh seed up to
max_retries times, and raises if any still fail. This process does no GPU
work itself.
"""

import logging
import os
import random
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Tuple

from af_path.utils.config import resolve_project_root
from af_path.utils.site import (
    GPU_CLUSTER_ENV,
    GPU_PARTITION_ENV,
    parse_sbatch_parsable,
    resolve,
    sacct_cluster_flags,
    sbatch_flags,
)

logger = logging.getLogger(__name__)

# Set to use a different per-node script (an absolute path).
PER_NODE_SCRIPT: Optional[str] = None


def per_node_script() -> str:
    """Absolute path of the per-node ColabFold sbatch script: PER_NODE_SCRIPT when set, else the repository's."""
    if PER_NODE_SCRIPT:
        return PER_NODE_SCRIPT
    return str(resolve_project_root() / "scripts" / "Node_Preparation" / "slurm" / "per_node_colabfold.sh")

# Stop polling after this many sacct failures in a row
MAX_CONSECUTIVE_SACCT_FAILURES = 10


def _gpu_cluster() -> Optional[str]:
    """Cluster for the child jobs: $AFPATH_GPU_CLUSTER at call time, or None (login cluster).

    The same value goes to sbatch and sacct (sacct does not read SLURM_CLUSTERS).
    """
    return resolve(None, GPU_CLUSTER_ENV)


def _gpu_partition() -> Optional[str]:
    """Partition for the child jobs: $AFPATH_GPU_PARTITION at call time, or None (site default)."""
    return resolve(None, GPU_PARTITION_ENV)


def _generate_random_seed() -> int:
    return random.randint(1, 2**31 - 1)


def _submit_one_reporting(
    pred_dir: str,
    num_models: int,
    num_seeds: int,
    num_recycle: int,
    random_seed: int,
) -> Tuple[str, Optional[str]]:
    """Submit one sbatch; return (job id, cluster to poll).

    The cluster is the one sbatch reports (``--parsable`` prints "<jobid>;<cluster>"
    when the job went to another cluster, e.g. via ``SBATCH_CLUSTERS``), else the
    resolved ``AFPATH_GPU_CLUSTER``, else None (local cluster).
    """
    cmd = [
        "sbatch", "--parsable",
        *sbatch_flags(_gpu_cluster(), _gpu_partition()),
        per_node_script(),
        pred_dir,
        str(num_models),
        str(num_seeds),
        str(num_recycle),
        str(random_seed),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    job_id, reported_cluster = parse_sbatch_parsable(result.stdout)
    return job_id, reported_cluster or _gpu_cluster()


def _append_seed_log(seed_log_path: str, lines: List[str]) -> None:
    """Append (pred_dir, job_id, seed) rows; the header is written only when the file is new."""
    if os.path.dirname(seed_log_path):
        os.makedirs(os.path.dirname(seed_log_path), exist_ok=True)
    new_file = not os.path.exists(seed_log_path)
    with open(seed_log_path, "a") as fh:
        if new_file:
            fh.write("pred_dir\tjob_id\trandom_seed\n")
        fh.write("\n".join(lines) + "\n")


def _check_job_states(
    job_ids: Sequence[str], cluster: Optional[str],
) -> Optional[Dict[str, str]]:
    """Return {job_id: state_string} using sacct (works for completed jobs too),
    or None if the sacct query failed. Jobs sacct does not list yet are absent.
    States: PENDING, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT, NODE_FAIL, ...

    ``cluster`` is the cluster to query (None = local).
    """
    if not job_ids:
        return {}
    cmd = [
        "sacct",
        *sacct_cluster_flags(cluster),
        "-j", ",".join(job_ids),
        "-X",  # only the job, not job steps
        "--noheader",
        "--parsable2",
        "--format=JobID,State",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning("sacct query failed: %s", result.stderr)
        return None
    states = {}
    for line in result.stdout.strip().splitlines():
        parts = line.split("|")
        if len(parts) >= 2:
            jid, state = parts[0], parts[1]
            # State may be "CANCELLED by NNN": keep first word
            states[jid] = state.split()[0]
    return states


def _check_job_states_by_cluster(
    job_ids: Sequence[str], job_cluster: Dict[str, Optional[str]],
) -> Optional[Dict[str, str]]:
    """Poll each job on the cluster it was submitted to (one sacct call per cluster).

    Returns the merged states, or None if any sacct call failed.
    """
    groups: Dict[Optional[str], List[str]] = {}
    for jid in job_ids:
        groups.setdefault(job_cluster.get(jid), []).append(jid)
    merged: Dict[str, str] = {}
    for cluster, ids in groups.items():
        states = _check_job_states(ids, cluster)
        if states is None:
            return None
        merged.update(states)
    return merged


def submit_and_wait(
    pred_dirs: List[str],
    num_models: int,
    num_seeds: int,
    num_recycle: int,
    poll_interval_s: int = 60,
    max_retries: int = 2,
    seed_log_path: Optional[str] = None,
) -> List[int]:
    """Submit one ColabFold sbatch per pred_dir, wait for all to finish.

    Returns the list of random seeds used (one per pred_dir, in input order).
    The seeds list holds the first-submission seed for each pred_dir; retry
    seeds are not returned.
    If seed_log_path is given, one (pred_dir, job_id, seed) row per sbatch
    submission, retries included, is appended to it (the header is written only
    when the file is new).

    Per-job retry: if a child job ends in a terminal-bad state (FAILED,
    NODE_FAIL, TIMEOUT, PREEMPTED, ...), it is resubmitted with a fresh random
    seed up to ``max_retries`` times before being recorded as a final failure.
    Raises FileNotFoundError if the per-node sbatch script is missing,
    CalledProcessError if an initial sbatch submission fails, and RuntimeError
    after polling if any job still failed after retries or if sacct failed
    MAX_CONSECUTIVE_SACCT_FAILURES times in a row.
    """
    if not pred_dirs:
        logger.warning("submit_and_wait called with empty pred_dirs")
        return []
    script = per_node_script()
    if not os.path.isfile(script):
        raise FileNotFoundError(f"Per-node ColabFold sbatch script not found: {script}")

    seeds = [_generate_random_seed() for _ in pred_dirs]
    job_ids = []
    job_cluster: Dict[str, Optional[str]] = {}   # job id -> cluster sbatch put it on
    seed_log_lines = []

    for pred_dir, seed in zip(pred_dirs, seeds):
        try:
            jid, job_cluster_now = _submit_one_reporting(
                pred_dir, num_models, num_seeds, num_recycle, seed)
        except subprocess.CalledProcessError as e:
            logger.error("sbatch failed for %s: %s", pred_dir, e.stderr)
            raise
        job_ids.append(jid)
        job_cluster[jid] = job_cluster_now
        seed_log_lines.append(f"{pred_dir}\t{jid}\t{seed}")
        logger.info("Submitted %s -> job %s (seed=%d)", pred_dir, jid, seed)

    if seed_log_path:
        _append_seed_log(seed_log_path, seed_log_lines)
        logger.info("Seed log written: %s", seed_log_path)

    logger.info(
        "Submitted %d ColabFold jobs (cluster=%s). Polling every %ds.",
        len(job_ids),
        ",".join(sorted({c or "<login cluster>" for c in job_cluster.values()})),
        poll_interval_s,
    )

    terminal_ok = {"COMPLETED"}
    terminal_bad = {
        "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL",
        "PREEMPTED", "DEADLINE", "REVOKED",
    }

    # Track retries: pred_dir -> retry count (0 means original submission)
    pred_dir_for_job = dict(zip(job_ids, pred_dirs))   # job_id -> pred_dir
    retries = {pred_dir: 0 for pred_dir in pred_dirs}
    final_failures = []  # list of (pred_dir, last_state)
    sacct_failures = 0

    pending = set(job_ids)
    while pending:
        states = _check_job_states_by_cluster(list(pending), job_cluster)
        if states is None:
            sacct_failures += 1
            if sacct_failures >= MAX_CONSECUTIVE_SACCT_FAILURES:
                raise RuntimeError(
                    f"sacct failed {sacct_failures} times in a row; stopped waiting for "
                    f"{len(pending)} ColabFold jobs (they may still be running): "
                    + ", ".join(sorted(pending))
                )
            states = {}
        else:
            sacct_failures = 0
        finished_now = []
        for jid in list(pending):
            state = states.get(jid)
            if state in terminal_ok:
                finished_now.append(jid)
            elif state in terminal_bad:
                pred_dir = pred_dir_for_job[jid]
                if retries[pred_dir] < max_retries:
                    retries[pred_dir] += 1
                    new_seed = _generate_random_seed()
                    logger.warning(
                        "Job %s for %s ended in %s; retry %d/%d (new seed=%d)",
                        jid, pred_dir, state, retries[pred_dir], max_retries, new_seed,
                    )
                    try:
                        new_jid, new_cluster = _submit_one_reporting(
                            pred_dir, num_models, num_seeds, num_recycle, new_seed,
                        )
                    except subprocess.CalledProcessError as e:
                        logger.error("Retry sbatch failed for %s: %s", pred_dir, e.stderr)
                        final_failures.append((pred_dir, f"sbatch_retry_failed:{state}"))
                        finished_now.append(jid)
                        continue
                    if seed_log_path:
                        _append_seed_log(seed_log_path, [f"{pred_dir}\t{new_jid}\t{new_seed}"])
                    pred_dir_for_job[new_jid] = pred_dir
                    job_cluster[new_jid] = new_cluster
                    pending.add(new_jid)
                    finished_now.append(jid)
                else:
                    logger.error(
                        "Job %s for %s ended in %s; exhausted retries (%d/%d)",
                        jid, pred_dir, state, retries[pred_dir], max_retries,
                    )
                    final_failures.append((pred_dir, state))
                    finished_now.append(jid)

        for jid in finished_now:
            pending.discard(jid)

        if pending:
            logger.info(
                "  %d/%d still pending or running...",
                len(pending), len(job_ids) + sum(retries.values()),
            )
            time.sleep(poll_interval_s)

    if final_failures:
        raise RuntimeError(
            f"{len(final_failures)} ColabFold pred_dirs failed after retries: " +
            ", ".join(f"{pred_dir}={state}" for pred_dir, state in final_failures)
        )

    logger.info("All %d ColabFold jobs completed (with retries: %d).",
                len(pred_dirs), sum(retries.values()))
    return seeds
