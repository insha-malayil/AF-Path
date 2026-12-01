"""Enrichment logic: RMSD to target structures, convergence, and A3M mapping.

Structures are scored by CA-atom RMSD to each target PDB, superposed with Kabsch over
the residues both share. Convergence is reached when min RMSD falls below the
configured threshold or the mean RMSD plateaus.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..utils.cv_provider import select_chain
from ..utils.kabsch import kabsch_rmsd
from ..utils.logging_utils import get_logger
from ..utils.sequence_processing import group_a3m_path
from ..utils.structure_analysis import default_n_jobs

from .config import ConvergenceConfig, TargetState

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CA-atom extraction
# ---------------------------------------------------------------------------

def _get_ca_coords_dict(
    pdb_path: str, residue_start: int, residue_end: int
) -> Optional[Dict[int, np.ndarray]]:
    """Extract CA atom coordinates from chain A (or the first chain) as {residue_id: (3,) array}.

    Only residues residue_start..residue_end are kept. Returns None if the file
    cannot be parsed, has no chain, or yields fewer than 10 CA atoms.
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("s", pdb_path)
    except Exception:
        return None

    chain = select_chain(structure[0])
    if chain is None:
        return None

    expected_indices = set(range(residue_start, residue_end + 1))
    ca_coords = {}
    for residue in chain:
        rid = residue.id[1]
        if rid in expected_indices and "CA" in residue:
            ca_coords[rid] = residue["CA"].get_vector().get_array()

    if len(ca_coords) < 10:
        return None

    return ca_coords


def _compute_single_rmsd(
    pdb_path: str,
    ref_ca_dict: Dict[int, np.ndarray],
    residue_start: int,
    residue_end: int,
) -> Tuple[str, float]:
    """Compute CA-RMSD of one PDB against reference using common residues."""
    coords_dict = _get_ca_coords_dict(pdb_path, residue_start, residue_end)
    if coords_dict is None:
        return pdb_path, float("nan")

    common_rids = sorted(set(ref_ca_dict.keys()) & set(coords_dict.keys()))
    if len(common_rids) < 10:
        return pdb_path, float("nan")

    ref_arr = np.array([ref_ca_dict[r] for r in common_rids], dtype=np.float64)
    tgt_arr = np.array([coords_dict[r] for r in common_rids], dtype=np.float64)
    rmsd = kabsch_rmsd(tgt_arr, ref_arr)
    return pdb_path, rmsd


# ---------------------------------------------------------------------------
# RMSD computation for a batch of structures
# ---------------------------------------------------------------------------

def compute_rmsd_to_target(
    metrics_df: pd.DataFrame,
    target: TargetState,
    residue_start: int,
    residue_end: int,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Compute CA-RMSD from each structure to the target PDB.

    Uses common-residue alignment: structures missing a few residues are
    still scored. ``n_jobs`` None means
    default_n_jobs() ($SLURM_CPUS_PER_TASK, else 4).

    Returns:
        1D array of RMSD values (Angstroms). NaN for failures.
    """
    ref_ca_dict = _get_ca_coords_dict(target.pdb_path, residue_start, residue_end)
    if ref_ca_dict is None:
        raise ValueError(
            f"Could not extract CA coords from target PDB: {target.pdb_path}"
        )
    logger.info(
        "Reference '%s': %d CA atoms extracted", target.name, len(ref_ca_dict)
    )

    pdb_paths = metrics_df["PDB"].tolist()
    results = Parallel(n_jobs=default_n_jobs(n_jobs), verbose=0)(
        delayed(_compute_single_rmsd)(p, ref_ca_dict, residue_start, residue_end)
        for p in pdb_paths
    )

    rmsd_map = {pdb: rmsd for pdb, rmsd in results}
    rmsd_arr = np.array([rmsd_map[p] for p in pdb_paths], dtype=np.float64)

    n_failed = np.isnan(rmsd_arr).sum()
    if n_failed > 0:
        logger.warning(
            "RMSD computation failed for %d / %d structures",
            n_failed, len(pdb_paths),
        )

    return rmsd_arr


# ---------------------------------------------------------------------------
# Convergence check
# ---------------------------------------------------------------------------

def check_convergence(
    min_rmsd: float,
    convergence: ConvergenceConfig,
    history: Optional[List[Dict]] = None,
) -> bool:
    """Check if enrichment toward a target has converged.

    Returns True when EITHER condition is met:
      1. min RMSD falls below rmsd_threshold, OR
      2. mean RMSD has changed by less than mean_rmsd_delta (in absolute
         value) between consecutive rounds, for the last stable_rounds
         rounds (plateau).

    Neither condition can fire before ``convergence.min_rounds`` completed
    rounds (default 0 = no floor).
    """
    # Minimum-rounds floor: never converge before min_rounds completed rounds.
    min_rounds = convergence.min_rounds
    if min_rounds and history:
        current_round = history[-1].get("round", len(history))
        if current_round < min_rounds:
            logger.info(
                "Not converged: round %d < min_rounds=%d (enforced floor)",
                current_round, min_rounds,
            )
            return False

    # Condition 1: absolute threshold
    if min_rmsd < convergence.rmsd_threshold:
        logger.info(
            "Converged: min_rmsd=%.4f A < threshold=%.2f A",
            min_rmsd,
            convergence.rmsd_threshold,
        )
        return True

    # Condition 2: plateau detection
    if history and len(history) >= convergence.stable_rounds + 1:
        recent = history[-(convergence.stable_rounds + 1):]
        deltas = [
            recent[i]["mean_rmsd"] - recent[i + 1]["mean_rmsd"]
            for i in range(len(recent) - 1)
        ]
        if all(abs(d) < convergence.mean_rmsd_delta for d in deltas):
            logger.info(
                "Converged (plateau): mean RMSD changed by less than "
                "%.4f A for %d consecutive rounds (deltas: %s)",
                convergence.mean_rmsd_delta,
                convergence.stable_rounds,
                [round(d, 4) for d in deltas],
            )
            return True

    logger.info(
        "Not converged: min_rmsd=%.4f A (threshold=%.2f A)",
        min_rmsd,
        convergence.rmsd_threshold,
    )
    return False


# ---------------------------------------------------------------------------
# Structure-to-MSA mapping
# ---------------------------------------------------------------------------

def map_structures_to_groups(
    selected_df: pd.DataFrame,
) -> List[str]:
    """Map selected PDB structures back to their source A3M group files.

    Looks for A3M files alongside each PDB (same parent directory).
    Naming convention: "group_1_unrelaxed_rank_001.pdb" -> "group_1.a3m"
    """
    a3m_paths = set()

    for pdb_path_str in selected_df["PDB"]:
        a3m_path = group_a3m_path(pdb_path_str)
        if a3m_path is None:
            logger.warning(
                "PDB file '%s' does not follow expected naming convention. Skipping.",
                pdb_path_str,
            )
            continue

        if os.path.exists(a3m_path):
            a3m_paths.add(a3m_path)
        else:
            logger.warning(
                "Expected A3M file '%s' does not exist. Skipping.", a3m_path
            )

    result = sorted(a3m_paths)
    logger.info(
        "Mapped %d selected structures to %d unique A3M group files",
        len(selected_df),
        len(result),
    )
    return result
