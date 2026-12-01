"""GPU executor factory for ColabFold structure prediction.

Provides create_executor() which returns a ColabFoldExecutor that dispatches
ColabFold predictions across multiple GPUs concurrently.

Supports both single-node (local CUDA_VISIBLE_DEVICES) and multi-node
(srun dispatch) execution. Multi-node is auto-detected from SLURM environment.
"""

import os
import queue
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from .logging_utils import get_logger

logger = get_logger(__name__)


def _get_slurm_slots(gpus_per_node: int) -> Optional[List[Tuple[str, int]]]:
    """Detect multi-node SLURM and return (hostname, gpu_id) slots.

    Returns None if not in a multi-node SLURM job.
    """
    num_nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
    if num_nodes <= 1:
        return None

    nodelist = os.environ.get("SLURM_JOB_NODELIST", "")
    if not nodelist:
        return None

    result = subprocess.run(
        ["scontrol", "show", "hostname", nodelist],
        capture_output=True, text=True, check=True,
    )
    nodes = result.stdout.strip().split("\n")

    slots = []
    for node in nodes:
        for gpu_id in range(gpus_per_node):
            slots.append((node, gpu_id))
    return slots


class ColabFoldExecutor:
    """Runs ColabFold batch predictions across GPUs.

    In single-node mode, uses CUDA_VISIBLE_DEVICES to pin jobs to local GPUs.
    In multi-node mode (auto-detected from SLURM), uses srun to dispatch
    jobs to specific nodes and GPUs.
    """

    def __init__(
        self,
        cuda_visible_devices: str,
        num_models: int = 1,
        num_seeds: int = 1,
        num_recycle: int = 3,
        random_seed: Optional[int] = None,
    ):
        self.gpu_ids = [g.strip() for g in cuda_visible_devices.split(",") if g.strip()]
        self.num_models = num_models
        self.num_seeds = num_seeds
        self.num_recycle = num_recycle
        self.random_seed = random_seed

        if not self.gpu_ids:
            raise ValueError("No GPU IDs provided in cuda_visible_devices")

        gpus_per_node = len(self.gpu_ids)

        # Auto-detect multi-node SLURM
        self.slurm_slots = _get_slurm_slots(gpus_per_node)
        if self.slurm_slots:
            self.total_gpus = len(self.slurm_slots)
            nodes = sorted(set(n for n, _ in self.slurm_slots))
            logger.info(
                "ColabFoldExecutor: MULTI-NODE, %d nodes × %d GPUs = %d total slots (%s)",
                len(nodes), gpus_per_node, self.total_gpus,
                ", ".join(nodes),
            )
        else:
            self.total_gpus = gpus_per_node
            logger.info(
                "ColabFoldExecutor: single-node, %d GPUs (%s)",
                self.total_gpus, cuda_visible_devices,
            )

        logger.info(
            "  models=%d, seeds=%d, recycle=%d",
            num_models, num_seeds, num_recycle,
        )

    def _build_colabfold_args(self, folder: str) -> List[str]:
        """Build the common colabfold_batch argument list."""
        cmd = [
            "colabfold_batch",
            folder,
            folder,  # output to same directory
            "--num-models", str(self.num_models),
            "--num-seeds", str(self.num_seeds),
            "--num-recycle", str(self.num_recycle),
        ]
        if self.random_seed is not None:
            cmd.extend(["--random-seed", str(self.random_seed)])
        return cmd

    def _run_single_folder(
        self, folder: str, slot_index: int, job_id: str
    ) -> dict:
        """Run ColabFold on a single folder using one GPU slot."""

        if self.slurm_slots:
            # Multi-node: dispatch via srun
            node, gpu_id = self.slurm_slots[slot_index]
            cf_args = self._build_colabfold_args(folder)
            cmd = [
                "srun",
                "--nodes=1", "--ntasks=1",
                f"--nodelist={node}",
                "--gpus=1",
                f"--export=ALL,CUDA_VISIBLE_DEVICES={gpu_id}",
            ] + cf_args
            slot_label = f"{node}:GPU{gpu_id}"

            logger.info(
                "[%s] Starting ColabFold on %s: %s", job_id, slot_label, folder
            )

            try:
                subprocess.run(
                    cmd, capture_output=True, text=True, check=True,
                )
                logger.info("[%s] Completed successfully on %s", job_id, slot_label)
                return {
                    "job_id": job_id,
                    "folder": folder,
                    "slot": slot_label,
                    "status": "success",
                }
            except subprocess.CalledProcessError as e:
                logger.error(
                    "[%s] Failed on %s: %s\nSTDERR: %s",
                    job_id, slot_label, e, e.stderr[:500] if e.stderr else "",
                )
                return {
                    "job_id": job_id,
                    "folder": folder,
                    "slot": slot_label,
                    "status": "failed",
                    "error": str(e),
                }
        else:
            # Single-node: local CUDA_VISIBLE_DEVICES
            gpu_id = self.gpu_ids[slot_index]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            cmd = self._build_colabfold_args(folder)

            logger.info(
                "[%s] Starting ColabFold on GPU %s: %s", job_id, gpu_id, folder
            )

            try:
                subprocess.run(
                    cmd, env=env, capture_output=True, text=True, check=True,
                )
                logger.info("[%s] Completed successfully", job_id)
                return {
                    "job_id": job_id,
                    "folder": folder,
                    "gpu_id": gpu_id,
                    "status": "success",
                }
            except subprocess.CalledProcessError as e:
                logger.error(
                    "[%s] Failed on GPU %s: %s\nSTDERR: %s",
                    job_id, gpu_id, e, e.stderr[:500] if e.stderr else "",
                )
                return {
                    "job_id": job_id,
                    "folder": folder,
                    "gpu_id": gpu_id,
                    "status": "failed",
                    "error": str(e),
                }

    def process_folders_concurrently(
        self,
        folders: List[str],
        job_ids: List[str],
        max_workers: Optional[int] = None,
    ) -> List[dict]:
        """Run ColabFold on multiple folders, distributing across GPU slots.

        Args:
            folders: List of input directories containing .a3m files.
            job_ids: Unique identifiers for each job (same length as folders).
            max_workers: Max concurrent jobs. Defaults to total GPU count.

        Returns:
            List of result dicts with status for each job.
        """
        if len(folders) != len(job_ids):
            raise ValueError(
                f"folders ({len(folders)}) and job_ids ({len(job_ids)}) "
                "must have same length"
            )

        n_workers = max_workers or self.total_gpus

        logger.info(
            "Processing %d folders with %d workers across %d GPU slots",
            len(folders), n_workers, self.total_gpus,
        )

        # Slot pool: each worker takes a free GPU slot when it runs a job
        # (slots are not pre-assigned at submission time).
        slot_pool: queue.Queue[int] = queue.Queue()
        for s in range(self.total_gpus):
            slot_pool.put(s)

        def _run_with_slot(folder: str, job_id: str) -> dict:
            slot_index = slot_pool.get()
            try:
                return self._run_single_folder(folder, slot_index, job_id)
            finally:
                slot_pool.put(slot_index)

        results = []
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {}
            for folder, job_id in zip(folders, job_ids):
                future = executor.submit(_run_with_slot, folder, job_id)
                futures[future] = job_id

            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                if result["status"] == "failed":
                    logger.warning(
                        "Job %s failed: %s",
                        result["job_id"], result.get("error", "unknown"),
                    )

        n_success = sum(1 for r in results if r["status"] == "success")
        n_failed = sum(1 for r in results if r["status"] == "failed")
        logger.info(
            "Processing complete: %d succeeded, %d failed", n_success, n_failed
        )

        return results


def create_executor(
    config: Dict,
    num_models: int = 1,
    num_seeds: int = 1,
    num_recycle: int = 3,
    random_seed: Optional[int] = None,
) -> ColabFoldExecutor:
    """Create a ColabFoldExecutor from configuration.

    Args:
        config: Dict with key "local_gpu" containing "cuda_visible_devices".
        num_models: Number of AlphaFold models to use.
        num_seeds: Number of random seeds.
        num_recycle: Number of recycling iterations.
        random_seed: Optional fixed random seed.

    Returns:
        Configured ColabFoldExecutor instance.
    """
    gpu_config = config.get("local_gpu", {})
    cuda_devices = gpu_config.get("cuda_visible_devices", "0")

    return ColabFoldExecutor(
        cuda_visible_devices=cuda_devices,
        num_models=num_models,
        num_seeds=num_seeds,
        num_recycle=num_recycle,
        random_seed=random_seed,
    )
