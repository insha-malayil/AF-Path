"""Site settings (SLURM cluster/partition/account) resolved at call time.

A setting is taken, in this order, from:

1. a non-empty config value (e.g. ``slurm.node_job.cluster`` in a path YAML),
2. an ``AFPATH_*`` environment variable (for the account: sbatch's own
   ``SBATCH_ACCOUNT``),
3. nothing: the flag is omitted and Slurm uses its own default.

A non-null config value is always passed to ``sbatch`` as a command-line flag, so it
beats ``SBATCH_ACCOUNT`` (``man sbatch``: command-line options override environment
variables, which override ``#SBATCH`` lines). This holds for the SMwST coordinator,
``submit_coordinator.sh`` (via :func:`coordinator_site` / ``python -m af_path.utils.site``)
and ``setup_us.py`` / ``equil_images.py``. The ColabFold coordinator has no config and
reads only the environment.

Environment variables read by AF-Path code:

``AFPATH_GPU_CLUSTER`` / ``AFPATH_GPU_PARTITION``
    GPU-class jobs: SMwST node jobs, ColabFold child jobs, rendered US/equil
    array and validate scripts.
``AFPATH_CPU_CLUSTER`` / ``AFPATH_CPU_PARTITION``
    The SMwST coordinator job (read by ``submit_coordinator.sh``).

``sacct`` does not read ``SBATCH_CLUSTERS``/``SLURM_CLUSTERS``, so a coordinator that
polls its jobs must give ``sacct`` the cluster the job actually went to. sbatch may
route a job by those variables even when no ``--cluster`` flag was given, so
coordinators submit with ``--parsable`` and poll the cluster that sbatch reports
(:func:`parse_sbatch_parsable`), falling back to the resolved value.

Command line (used by ``scripts/SMwST/slurm/submit_coordinator.sh``)::

    python -m af_path.utils.site coordinator-flags <config.yaml>

prints the coordinator's ``--cluster``/``--partition``/``--account`` flags, one per line
(nothing for unset values).
"""

import logging
import os
import sys
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

GPU_CLUSTER_ENV = "AFPATH_GPU_CLUSTER"
GPU_PARTITION_ENV = "AFPATH_GPU_PARTITION"
CPU_CLUSTER_ENV = "AFPATH_CPU_CLUSTER"
CPU_PARTITION_ENV = "AFPATH_CPU_PARTITION"


def _clean(value: object) -> Optional[str]:
    """Return ``str(value).strip()``, or None for None, empty strings and the text "None"/"null"."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("none", "null"):
        if text:
            logger.debug("site value %r treated as unset", value)
        return None
    return text


def resolve(cfg_value: object, env_name: str) -> Optional[str]:
    """Return the config value if set, else ``$env_name`` if set, else None.

    The environment is read when this is called (not at import), so tests can
    monkeypatch it. Empty strings, None and the literal text "None"/"null" count
    as unset, so a null YAML key never becomes ``--flag=None``.
    """
    value = _clean(cfg_value)
    if value is not None:
        return value
    return _clean(os.environ.get(env_name))


def gpu_job_site(config: Optional[dict]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (cluster, partition, account) for GPU-class jobs of a path config.

    cluster/partition: ``slurm.node_job.{cluster,partition}``, else
    ``AFPATH_GPU_CLUSTER`` / ``AFPATH_GPU_PARTITION``, else None.
    account: ``slurm.account`` if set, else None (sbatch then reads ``SBATCH_ACCOUNT``).
    Missing ``slurm`` / ``node_job`` sections count as all-null.
    """
    slurm = (config or {}).get("slurm") or {}
    node_job = slurm.get("node_job") or {}
    return (
        resolve(node_job.get("cluster"), GPU_CLUSTER_ENV),
        resolve(node_job.get("partition"), GPU_PARTITION_ENV),
        _clean(slurm.get("account")),
    )


def coordinator_site(config: Optional[dict]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (cluster, partition, account) for the SMwST coordinator job of a path config.

    cluster/partition: ``slurm.coordinator.{cluster,partition}``, else
    ``AFPATH_CPU_CLUSTER`` / ``AFPATH_CPU_PARTITION``, else None.
    account: ``slurm.account`` if set, else None (sbatch then reads ``SBATCH_ACCOUNT``).
    Missing ``slurm`` / ``coordinator`` sections count as all-null.
    """
    slurm = (config or {}).get("slurm") or {}
    coord = slurm.get("coordinator") or {}
    return (
        resolve(coord.get("cluster"), CPU_CLUSTER_ENV),
        resolve(coord.get("partition"), CPU_PARTITION_ENV),
        _clean(slurm.get("account")),
    )


def sbatch_flags(
    cluster: Optional[str],
    partition: Optional[str],
    account: Optional[str] = None,
) -> List[str]:
    """Return ``--cluster``/``--partition``/``--account`` sbatch flags for the values that are set.

    Unset (None/empty) values give no flag, so sbatch falls back to the login
    cluster, the site's partition routing and ``SBATCH_ACCOUNT``.
    """
    flags = []
    for name, value in (("cluster", cluster), ("partition", partition), ("account", account)):
        value = _clean(value)
        if value is not None:
            flags.append(f"--{name}={value}")
    return flags


def sacct_cluster_flags(cluster: Optional[str]) -> List[str]:
    """Return ``["--cluster=<cluster>"]`` for sacct, or ``[]`` when the cluster is unset."""
    value = _clean(cluster)
    return [f"--cluster={value}"] if value is not None else []


def parse_sbatch_parsable(stdout: str) -> Tuple[str, Optional[str]]:
    """Split ``sbatch --parsable`` output ``"<jobid>"`` or ``"<jobid>;<cluster>"``.

    Returns (job_id, cluster), with cluster None when sbatch did not report one
    (the job went to the local cluster).
    """
    job_id, _, cluster = stdout.strip().partition(";")
    return job_id.strip(), _clean(cluster)


def sbatch_header_lines(
    cluster: Optional[str],
    partition: Optional[str],
    account: Optional[str] = None,
) -> str:
    """Return ``#SBATCH`` lines (newline-terminated) for the flags that are set, or ``""``."""
    return "".join(f"#SBATCH {flag}\n" for flag in sbatch_flags(cluster, partition, account))


def _main(argv: List[str]) -> int:
    if len(argv) != 2 or argv[0] != "coordinator-flags":
        print("usage: python -m af_path.utils.site coordinator-flags <config.yaml>", file=sys.stderr)
        return 2
    import yaml
    with open(argv[1]) as fh:
        config = yaml.safe_load(fh)
    for flag in sbatch_flags(*coordinator_site(config)):
        print(flag)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
