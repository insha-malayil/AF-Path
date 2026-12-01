"""Directed node selection for SMwST.

Phase 1 of the node selection pipeline (called by PhasedVGPipeline._phase1_vg).
Selects nodes using three criteria applied as a tiered filter:

1. pLDDT hard gate (>= threshold)
2. CV-space annular ring: candidates whose CV distance from the current node is
   within [inner, outer] x the adaptive target step and that move toward the
   target (path-specific CVs: geometric, PCA, or RMSD); relaxed-ring,
   forward-nearest and last-resort fallbacks apply when the ring is empty
3. Ca-space vector dot product: among ring candidates, pick the one
   whose step best aligns with the direction toward the target (endpoint B),
   computed in full C-alpha coordinate space (3 x n_ca dimensions)

KNN density is used as a tiebreaker among top-scoring candidates.

Key design:
- CV space defines the local candidate pool (ring) -> path-specific nodes
- Full Ca space defines the scoring (dot product) -> structural quality
- Step-by-step local walk from endpoint A to endpoint B
"""

import dataclasses
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from ..utils.logging_utils import get_logger
from ..utils.cv_provider import (
    get_ca_coords,
    align_one_pdb,
)
from .config import CV_SCALING_MODES, DEFAULT_RING_WIDTH, node_dir_name

logger = get_logger(__name__)


@dataclass
class VGStepDetail:
    """Per-step metadata from directed node selection."""
    step_index: int
    node_index: int
    cv_distance: float
    ca_dot_score: float
    density_score: float
    fallback_level: str       # "ring" | "relaxed_ring" | "forward_nearest" | "last_resort" | "endpoint"
    n_candidates: int
    backward_rejected: int


@dataclass
class VGResult:
    """Result from directed node selection."""
    path: list                                    # ca_matrix rows (walk) or pool rows (entry point); empty on resume
    step_details: list = field(default_factory=list)  # List[VGStepDetail]
    nodes_df: object = None                       # pd.DataFrame


# ---------------------------------------------------------------------------
# Ca coordinate loading + Kabsch alignment
# ---------------------------------------------------------------------------

def load_ca_coords(
    pdb_files: List[str],
    ref_pdb: str,
    n_ca: int,
    cache_path: Optional[str] = None,
    n_jobs: int = -1,
) -> Tuple[np.ndarray, List[int]]:
    """Kabsch-align all PDBs to reference and return coordinate matrix.

    n_ca = 0 uses every CA of ref_pdb. If cache_path holds a cache built from
    the same PDB list and reference, it is loaded from the cache.

    Returns
    -------
    coords_matrix : np.ndarray, shape (M, n_ca*3)
        Kabsch-aligned, flattened Ca coordinates for successfully loaded structures.
    valid_indices : list of int
        Indices into the original pdb_files list that loaded successfully.
    """
    # Reference coordinates; n_ca == 0 means use every CA of the reference
    ref_coords = get_ca_coords(ref_pdb, n_ca or None)
    if ref_coords is None:
        raise ValueError(
            f"Reference PDB {ref_pdb} does not have {n_ca} CA atoms"
            if n_ca else f"Could not read CA atoms from reference PDB {ref_pdb}"
        )
    if n_ca == 0:
        n_ca = len(ref_coords)
        logger.info("Auto-detected n_ca = %d from %s", n_ca, ref_pdb)

    # Reuse the cache only if it was built from the same PDB list and reference
    if cache_path and os.path.isfile(cache_path):
        try:
            data = np.load(cache_path)
            if all(k in data for k in ("coords", "valid_indices", "pdb_files", "ref_pdb")):
                coords = data["coords"]
                valid = data["valid_indices"].tolist()
                if (coords.shape[1] == n_ca * 3
                        and data["pdb_files"].tolist() == list(pdb_files)
                        and str(data["ref_pdb"]) == ref_pdb):
                    logger.info(
                        "Loaded cached Ca coords: %d structures from %s",
                        len(valid), cache_path,
                    )
                    return coords, valid
            logger.info(
                "Cache does not match the current PDB list or reference, regenerating."
            )
        except Exception as e:
            logger.warning("Cache load failed (%s), regenerating.", e)

    # Process all PDBs in parallel
    logger.info(
        "Loading and aligning %d PDB files (n_ca=%d, n_jobs=%d)",
        len(pdb_files), n_ca, n_jobs,
    )
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(align_one_pdb)(pdb, ref_coords, n_ca)
        for pdb in pdb_files
    )

    # Collect valid results
    valid_indices = []
    vectors = []
    for i, vec in enumerate(results):
        if vec is not None:
            valid_indices.append(i)
            vectors.append(vec)

    if not vectors:
        raise ValueError("No PDB files could be loaded successfully")

    coords_matrix = np.array(vectors, dtype=np.float64)
    logger.info(
        "Successfully loaded %d / %d structures (shape: %s)",
        len(valid_indices), len(pdb_files), coords_matrix.shape,
    )

    # Cache
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(
            cache_path,
            coords=coords_matrix,
            valid_indices=np.array(valid_indices),
            pdb_files=np.array(pdb_files),
            ref_pdb=np.array(ref_pdb),
        )
        logger.info("Cached Ca coords to %s", cache_path)

    return coords_matrix, valid_indices


# ---------------------------------------------------------------------------
# KNN density computation (robust in high dimensions)
# ---------------------------------------------------------------------------

def compute_knn_density(
    coords_matrix: np.ndarray,
    k: int = 10,
    n_jobs: int = -1,
) -> np.ndarray:
    """Compute k-nearest-neighbor density scores.

    Density = 1 / (average distance to k nearest neighbors in Ca space).
    Normalized to [0, 1].
    """
    from sklearn.neighbors import NearestNeighbors

    N = len(coords_matrix)
    k_eff = min(k, N - 1)

    logger.info("Computing KNN density (k=%d, N=%d, D=%d)", k_eff, N, coords_matrix.shape[1])

    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=n_jobs)
    nn.fit(coords_matrix)
    distances, _ = nn.kneighbors(coords_matrix)

    # distances[:, 0] is self (=0), distances[:, 1:] are the k neighbors
    avg_dist = distances[:, 1:].mean(axis=1)
    density = 1.0 / (avg_dist + 1e-12)

    # Normalize to [0, 1]
    d_min, d_max = density.min(), density.max()
    if d_max - d_min > 1e-12:
        density_norm = (density - d_min) / (d_max - d_min)
    else:
        density_norm = np.ones_like(density) * 0.5
        logger.warning("KNN density is uniform; all scores set to 0.5")

    return density_norm


# ---------------------------------------------------------------------------
# Directed local walk: CV-space annular ring + Ca-space scoring
# ---------------------------------------------------------------------------

def run_vector_greedy_path(
    ca_matrix: np.ndarray,
    cv_coords: np.ndarray,
    src_idx: int,
    tgt_idx: int,
    n_nodes: int,
    density_scores: np.ndarray,
    density_top_k: int = 5,
    ring_width: Tuple[float, float] = DEFAULT_RING_WIDTH,
) -> VGResult:
    """Select nodes by directed node selection (adaptive local walk).

    Uses an adaptive annular ring in CV space to ensure even spacing:
    at each step, candidates must be near the target step distance in
    CV space (not too close, not too far). Within the ring, the Ca-space
    vector scoring selects the structurally best candidate.

    Parameters
    ----------
    ca_matrix : np.ndarray, shape (N, D)
        Kabsch-aligned Ca coordinate matrix.
    cv_coords : np.ndarray, shape (N, 2)
        2D CV coordinates (path-specific).
    src_idx, tgt_idx : int
        Indices of endpoint A / endpoint B in ca_matrix.
    n_nodes : int
        Total nodes including both endpoints.
    density_scores : np.ndarray, shape (N,)
        Normalized KNN density scores.
    density_top_k : int
        Number of top vector-scored candidates to consider for density tiebreak.
    ring_width : tuple of (inner_fraction, outer_fraction)
        Annular ring as fractions of target step. Default DEFAULT_RING_WIDTH
        (0.85, 1.15), the node_selection config default.
        Candidates must be between inner*target_step and outer*target_step
        away from the current node in CV space.
    """
    r_target_ca = ca_matrix[tgt_idx]
    total_direction_ca = r_target_ca - ca_matrix[src_idx]
    cv_target = cv_coords[tgt_idx]

    path = [src_idx]
    used = {src_idx, tgt_idx}
    n_intermediate = n_nodes - 2

    # Pre-compute CV distance from every point to the target endpoint (B)
    cv_dist_to_target = np.linalg.norm(cv_coords - cv_target, axis=1)

    total_cv_dist = np.linalg.norm(cv_coords[src_idx] - cv_target)
    logger.info(
        "Total CV distance A->B: %.3f, target step: %.3f",
        total_cv_dist, total_cv_dist / (n_intermediate + 1),
    )

    step_details: list = []

    for step_k in range(n_intermediate):
        current_idx = path[-1]
        fallback_level = "ring"
        r_current_ca = ca_matrix[current_idx]
        cv_current = cv_coords[current_idx]

        # Remaining steps including this one + final endpoint
        n_remaining = n_intermediate - step_k + 1  # +1 for the endpoint step
        cv_dist_current_to_target = np.linalg.norm(cv_current - cv_target)

        # Adaptive target step: divide remaining CV distance evenly
        target_step = cv_dist_current_to_target / n_remaining

        # Annular ring
        ring_inner = ring_width[0] * target_step
        ring_outer = ring_width[1] * target_step

        # CV distance from current node to all candidates
        cv_dists_from_current = np.linalg.norm(cv_coords - cv_current, axis=1)

        # Ring mask: right distance from current
        ring_mask = (cv_dists_from_current >= ring_inner) & (cv_dists_from_current <= ring_outer)

        # Forward progress mask: candidate must be closer to target than current
        forward_mask = cv_dist_to_target < cv_dist_current_to_target

        # Combined mask
        combined_mask = ring_mask & forward_mask

        # Exclude already-used nodes
        for idx in used:
            combined_mask[idx] = False

        candidates = np.where(combined_mask)[0]

        # Fallback 1: relaxed ring (inner - 0.25, floored at 0.1; outer + 0.5)
        if len(candidates) == 0:
            relaxed_inner = max(0.1, ring_width[0] - 0.25) * target_step
            relaxed_outer = (ring_width[1] + 0.5) * target_step
            ring_mask2 = (cv_dists_from_current >= relaxed_inner) & \
                         (cv_dists_from_current <= relaxed_outer)
            combined_mask2 = ring_mask2 & forward_mask
            for idx in used:
                combined_mask2[idx] = False
            candidates = np.where(combined_mask2)[0]
            if len(candidates) > 0:
                fallback_level = "relaxed_ring"
                logger.info(
                    "Step %d/%d: relaxed ring to [%.2f, %.2f]",
                    step_k + 1, n_intermediate,
                    relaxed_inner, relaxed_outer,
                )

        # Fallback 2: up to 50 unused forward candidates whose distance is closest to
        # target_step (taking every forward candidate would let the dot-product
        # score jump to the far end of the pool)
        if len(candidates) == 0:
            forward_only = forward_mask.copy()
            for idx in used:
                forward_only[idx] = False
            forward_indices = np.where(forward_only)[0]
            if len(forward_indices) > 0:
                # Sort by how close their CV distance is to target_step
                dist_to_ideal = np.abs(cv_dists_from_current[forward_indices] - target_step)
                nearest_to_ideal = np.argsort(dist_to_ideal)[:50]
                candidates = forward_indices[nearest_to_ideal]
                fallback_level = "forward_nearest"
                logger.warning(
                    "Step %d/%d: ring empty, using %d forward candidates "
                    "nearest to target_step=%.3f",
                    step_k + 1, n_intermediate, len(candidates), target_step,
                )

        # Fallback 3: nearest unused to target_step distance
        if len(candidates) == 0:
            unused_mask = np.ones(len(cv_coords), dtype=bool)
            for idx in used:
                unused_mask[idx] = False
            unused_indices = np.where(unused_mask)[0]
            if len(unused_indices) > 0:
                dist_to_ideal = np.abs(cv_dists_from_current[unused_indices] - target_step)
                nearest = np.argsort(dist_to_ideal)[:50]
                candidates = unused_indices[nearest]
            fallback_level = "last_resort"
            logger.warning(
                "Step %d/%d: no forward candidates, using %d nearest to target_step",
                step_k + 1, n_intermediate, len(candidates),
            )

        if len(candidates) == 0:
            logger.error("Step %d/%d: no candidates at all", step_k + 1, n_intermediate)
            break

        # --- Ca-space vector scoring ---
        V_to_target = r_target_ca - r_current_ca

        scores = np.empty(len(candidates))
        for ci, j in enumerate(candidates):
            V_ij = ca_matrix[j] - r_current_ca
            scores[ci] = np.dot(V_to_target, V_ij)

        # --- Density tiebreaker with backward rejection ---
        all_sorted_ci = np.argsort(scores)[::-1]  # best score first
        top_k = min(density_top_k, len(candidates))
        top_indices = all_sorted_ci[:top_k]

        best_ci = None
        best_density = -1.0
        n_backward_rejected = 0

        # Try forward candidates in top-k first (density tiebreak)
        forward_top = [ci for ci in top_indices if scores[ci] >= 0]
        if forward_top:
            for ci in forward_top:
                d = density_scores[candidates[ci]]
                if d > best_density:
                    best_density = d
                    best_ci = ci
            n_backward_rejected = len(top_indices) - len(forward_top)
        else:
            # All top-k backward; find any forward candidate
            forward_all = [ci for ci in all_sorted_ci if scores[ci] >= 0]
            if forward_all:
                best_ci = forward_all[0]
                best_density = float(density_scores[candidates[best_ci]])
                n_backward_rejected = len(all_sorted_ci) - len(forward_all)
            else:
                # ALL candidates backward: accept best-scoring
                best_ci = int(all_sorted_ci[0])
                best_density = float(density_scores[candidates[best_ci]])
                n_backward_rejected = len(all_sorted_ci)
                logger.warning(
                    "Step %d/%d: ALL %d candidates backward in Ca-space, "
                    "accepting best-scoring",
                    step_k + 1, n_intermediate, len(candidates),
                )

        best_idx = int(candidates[best_ci])
        best_score = float(scores[best_ci])

        path.append(best_idx)
        used.add(best_idx)

        if step_k % 5 == 0 or step_k == n_intermediate - 1:
            logger.info(
                "Step %d/%d: node=%d, dot=%.1f, density=%.3f, "
                "candidates=%d, cv_step=%.3f (target=%.3f)",
                step_k + 1, n_intermediate, best_idx, best_score,
                best_density, len(candidates),
                cv_dists_from_current[best_idx], target_step,
            )

        step_details.append(VGStepDetail(
            step_index=step_k,
            node_index=best_idx,
            cv_distance=float(cv_dists_from_current[best_idx]),
            ca_dot_score=float(best_score),
            density_score=float(best_density),
            fallback_level=fallback_level,
            n_candidates=len(candidates),
            backward_rejected=n_backward_rejected,
        ))

    # Append target endpoint
    path.append(tgt_idx)

    # Endpoint step detail
    last_cv_dist = float(np.linalg.norm(cv_coords[path[-1]] - cv_coords[path[-2]]))
    step_details.append(VGStepDetail(
        step_index=n_intermediate,
        node_index=tgt_idx,
        cv_distance=last_cv_dist,
        ca_dot_score=0.0,
        density_score=0.0,
        fallback_level="endpoint",
        n_candidates=0,
        backward_rejected=0,
    ))

    # Validate forward progress in Ca space
    n_backward = 0
    for k in range(len(path) - 1):
        step = ca_matrix[path[k + 1]] - ca_matrix[path[k]]
        progress = np.dot(step, total_direction_ca)
        if progress < 0:
            n_backward += 1

    if n_backward > 0:
        logger.warning(
            "%d / %d steps have negative Ca-space forward progress",
            n_backward, len(path) - 1,
        )
    else:
        logger.info("All %d steps have positive Ca-space forward progress", len(path) - 1)

    # Log CV-space step statistics
    cv_steps = []
    for k in range(len(path) - 1):
        d = np.linalg.norm(cv_coords[path[k + 1]] - cv_coords[path[k]])
        cv_steps.append(d)
    cv_steps = np.array(cv_steps)
    logger.info(
        "CV step sizes: min=%.3f, max=%.3f, mean=%.3f, std=%.3f",
        cv_steps.min(), cv_steps.max(), cv_steps.mean(), cv_steps.std(),
    )

    return VGResult(path=path, step_details=step_details)


# ---------------------------------------------------------------------------
# CV scaling
# ---------------------------------------------------------------------------

def endpoint_span_scale(
    cv_coords: np.ndarray,
    src_idx: int,
    tgt_idx: int,
    cv_names: List[str],
) -> np.ndarray:
    """Per-CV divisors that make every CV change by exactly 1.0 between the endpoints.

    Each CV is divided by its own |endpoint_A - endpoint_B|, so the result has no units
    and CVs of any kind (distances, angles, dihedrals, RMSDs, PCA scores, contact counts)
    weigh equally in the selection metric. CV values must be continuous across the pool:
    a periodic CV that wraps between structures has to be unwrapped upstream.
    """
    span = np.abs(
        np.asarray(cv_coords[src_idx], dtype=float)
        - np.asarray(cv_coords[tgt_idx], dtype=float)
    )
    bad = [name for name, s in zip(cv_names, span) if not np.isfinite(s) or s == 0.0]
    if bad:
        raise ValueError(
            "cv_scaling='endpoint_span' needs every CV to differ between the endpoints; "
            f"zero or undefined difference for {bad}"
        )
    return span


# ---------------------------------------------------------------------------
# Node table construction
# ---------------------------------------------------------------------------

def build_node_table(
    df: pd.DataFrame,
    selected_indices: List[int],
    cv_columns: List[str],
    pdb_column: str = "PDB",
    plddt_column: str = "plddt",
) -> pd.DataFrame:
    """Build the node table from selected data-point indices."""
    n_total = len(selected_indices)
    records = []

    for i, data_iloc in enumerate(selected_indices):
        row = df.iloc[data_iloc]

        if i == 0:
            label = "A"
        elif i == n_total - 1:
            label = "B"
        else:
            label = str(i)

        record = {
            "node_idx": i,
            "node_label": label,
        }
        for cv in cv_columns:
            record[f"{cv}_actual"] = float(row[cv])
        record["plddt"] = float(row[plddt_column]) if plddt_column in row.index else 0.0
        record["pdb_source"] = row[pdb_column]
        record["pdb_dest"] = f"{node_dir_name(i, label)}.pdb"
        records.append(record)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Endpoint insertion
# ---------------------------------------------------------------------------

def _find_pdb_iloc(df: pd.DataFrame, pdb_path: str, pdb_column: str) -> Optional[int]:
    """Row position of pdb_path in df: same absolute path first, then a unique file name.

    Raises ValueError if the file-name fallback matches more than one row, since
    ColabFold file names repeat across batches.
    """
    pdb_abs = os.path.abspath(pdb_path)
    paths = df[pdb_column].astype(str)
    mask = paths.map(os.path.abspath) == pdb_abs
    if not mask.any():
        mask = paths.map(os.path.basename) == os.path.basename(pdb_abs)
        if mask.sum() > 1:
            raise ValueError(
                f"{pdb_path} matches {int(mask.sum())} rows of the pool by file name only; "
                "give its path as it appears in the pool (or an absolute path)"
            )
    hits = np.where(mask.values)[0]
    return int(hits[0]) if len(hits) else None


def ensure_endpoint_in_df(
    df: pd.DataFrame,
    pdb_path: str,
    cv_values: dict,
    cv_columns: List[str],
    pdb_column: str = "PDB",
    plddt_column: str = "plddt",
) -> Tuple[pd.DataFrame, int]:
    """Ensure endpoint PDB is present in the DataFrame.

    If not found, insert as a synthetic row with plddt=100.
    Returns (updated_df, iloc_index_of_endpoint).
    """
    pdb_abs = os.path.abspath(pdb_path)

    iloc = _find_pdb_iloc(df, pdb_path, pdb_column)
    if iloc is not None:
        logger.info("Endpoint %s found at iloc %d", pdb_path, iloc)
        return df, iloc

    # Insert synthetic row
    new_row = {pdb_column: pdb_abs, plddt_column: 100.0}
    for cv in cv_columns:
        if cv in cv_values:
            new_row[cv] = cv_values[cv]

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    iloc = len(df) - 1
    logger.info("Endpoint %s inserted as synthetic row at iloc %d", pdb_path, iloc)
    return df, iloc


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_vector_greedy_node_selection(
    metrics_csv: str,
    endpoint_A_pdb: str,
    endpoint_B_pdb: str,
    endpoint_A_cvs: dict,
    endpoint_B_cvs: dict,
    cv_columns: List[str],
    num_intermediate_nodes: int,
    ref_open_pdb: str,
    n_ca: int,
    output_dir: str,
    plddt_threshold: float = 85.0,
    density_top_k: int = 5,
    pdb_column: str = "PDB",
    plddt_column: str = "plddt",
    axis_labels: Optional[dict] = None,
    n_jobs: int = -1,
    ring_width: Tuple[float, float] = DEFAULT_RING_WIDTH,
    cv_scaling: Optional[str] = None,
) -> VGResult:
    """Run the full directed node selection step (Phase 1).

    Called by PhasedVGPipeline._phase1_vg. If <output_dir>/nodes.csv exists, it is
    loaded and returned without re-running.

    cv_scaling : None or "endpoint_span"
        "endpoint_span" divides each CV by its endpoint-to-endpoint difference before
        the CV-space walk, so CVs with different units weigh equally. nodes.csv and the
        landscape plot stay in real units; step_details.csv cv_distance, the run
        summary's CV_dist column and the walk's CV-distance log lines are in scaled
        units. cv_scaling.yaml records the spans used.
        The run summary's Total CV arc-length is always in real (unscaled) units.
    """
    if cv_scaling is not None and cv_scaling not in CV_SCALING_MODES:
        raise ValueError(
            f"Unknown cv_scaling {cv_scaling!r}; expected one of {CV_SCALING_MODES} or None"
        )
    os.makedirs(output_dir, exist_ok=True)

    # Resume check
    nodes_csv_path = os.path.join(output_dir, "nodes.csv")
    if os.path.isfile(nodes_csv_path):
        existing_nodes_df = pd.read_csv(nodes_csv_path)
        expected_actual_cols = [f"{cv}_actual" for cv in cv_columns[:2]]
        missing_actual_cols = [
            c for c in expected_actual_cols if c not in existing_nodes_df.columns
        ]
        if missing_actual_cols:
            raise ValueError(
                f"Resume nodes.csv {nodes_csv_path} is missing column(s) "
                f"{missing_actual_cols} for cv_columns={cv_columns}; it was likely "
                f"written with a different cv_columns configuration. Move that "
                f"output_dir aside so Phase 1 can re-run."
            )
        scaling_yaml = os.path.join(output_dir, "cv_scaling.yaml")
        previous_scaling = None
        if os.path.isfile(scaling_yaml):
            with open(scaling_yaml) as f:
                previous_scaling = (yaml.safe_load(f) or {}).get("mode")
        if previous_scaling != cv_scaling:
            raise ValueError(
                f"Resume nodes.csv {nodes_csv_path} was written with "
                f"cv_scaling={previous_scaling!r}, but the config now has "
                f"cv_scaling={cv_scaling!r}. Move that output_dir aside so Phase 1 "
                f"can re-run."
            )
        logger.info("Resume: loading existing nodes from %s", nodes_csv_path)
        return VGResult(path=[], step_details=[], nodes_df=existing_nodes_df)

    # Load data
    df = pd.read_csv(metrics_csv)
    logger.info("Loaded %d structures from %s", len(df), metrics_csv)

    # Drop rows with NaN in CV columns
    cv_2d = cv_columns[:2]
    if len(cv_columns) > 2:
        logger.warning(
            "Only the first two CVs %s drive node selection; ignoring %s",
            cv_2d, cv_columns[2:],
        )
    n_before = len(df)
    df = df.dropna(subset=cv_2d).reset_index(drop=True)
    if len(df) < n_before:
        logger.info("Dropped %d rows with NaN in %s", n_before - len(df), cv_2d)

    # Ensure endpoints are in DataFrame
    df, src_iloc = ensure_endpoint_in_df(
        df, endpoint_A_pdb, endpoint_A_cvs, cv_columns, pdb_column, plddt_column,
    )
    df, tgt_iloc = ensure_endpoint_in_df(
        df, endpoint_B_pdb, endpoint_B_cvs, cv_columns, pdb_column, plddt_column,
    )

    # --- Tier 1: pLDDT hard gate (keep endpoints regardless) ---
    if plddt_column in df.columns:
        plddt_mask = df[plddt_column] >= plddt_threshold
        plddt_mask.iloc[src_iloc] = True
        plddt_mask.iloc[tgt_iloc] = True
        n_before_filter = len(df)
        df = df[plddt_mask].reset_index(drop=True)

        # Re-find endpoint ilocs after filtering
        src_iloc = _find_pdb_iloc(df, endpoint_A_pdb, pdb_column)
        tgt_iloc = _find_pdb_iloc(df, endpoint_B_pdb, pdb_column)

        logger.info(
            "pLDDT filter (>= %.1f): %d -> %d structures",
            plddt_threshold, n_before_filter, len(df),
        )
    else:
        logger.warning(
            "No %r column in %s; pLDDT gate skipped", plddt_column, metrics_csv,
        )

    # Load and align Ca coordinates (resolve to absolute paths for joblib)
    pdb_files = [os.path.abspath(p) for p in df[pdb_column].tolist()]
    ref_open_pdb_abs = os.path.abspath(ref_open_pdb)
    cache_path = os.path.join(output_dir, "ca_coords_cache.npz")
    ca_matrix, valid_indices = load_ca_coords(
        pdb_files, ref_open_pdb_abs, n_ca, cache_path, n_jobs,
    )

    # Build mapping: ca_matrix row <-> df iloc
    valid_set = set(valid_indices)
    if src_iloc not in valid_set or tgt_iloc not in valid_set:
        raise ValueError(
            "Endpoint PDB(s) failed to load Ca coordinates. "
            f"src_iloc={src_iloc} in valid={src_iloc in valid_set}, "
            f"tgt_iloc={tgt_iloc} in valid={tgt_iloc in valid_set}"
        )

    iloc_to_ca = {df_iloc: ca_row for ca_row, df_iloc in enumerate(valid_indices)}
    ca_src = iloc_to_ca[src_iloc]
    ca_tgt = iloc_to_ca[tgt_iloc]

    # CV coordinates of the structures whose Ca coordinates loaded
    cv_all = df[cv_2d].values.astype(np.float64)
    cv_coords_valid = cv_all[valid_indices]

    # Selection metric only; everything written below reads the raw df
    cv_metric = cv_coords_valid
    if cv_scaling == "endpoint_span":
        span = endpoint_span_scale(cv_all, src_iloc, tgt_iloc, cv_2d)
        cv_metric = cv_coords_valid / span
        logger.info(
            "cv_scaling=endpoint_span: %s",
            ", ".join(f"{cv} / {s:.6g}" for cv, s in zip(cv_2d, span)),
        )
        with open(os.path.join(output_dir, "cv_scaling.yaml"), "w") as f:
            yaml.safe_dump(
                {"mode": cv_scaling,
                 "spans": {cv: float(s) for cv, s in zip(cv_2d, span)}},
                f,
                default_flow_style=False,
            )

    # Compute KNN density
    logger.info("Computing KNN density...")
    density_scores = compute_knn_density(ca_matrix, n_jobs=n_jobs)

    # Run the directed local walk
    n_total = num_intermediate_nodes + 2
    logger.info(
        "Running directed node selection: N=%d structures, n_nodes=%d (adaptive ring)",
        len(ca_matrix), n_total,
    )
    vg_result = run_vector_greedy_path(
        ca_matrix=ca_matrix,
        cv_coords=cv_metric,
        src_idx=ca_src,
        tgt_idx=ca_tgt,
        n_nodes=n_total,
        density_scores=density_scores,
        density_top_k=density_top_k,
        ring_width=ring_width,
    )
    ca_path = vg_result.path

    # Map ca_matrix indices back to df ilocs
    selected_ilocs = [valid_indices[ca_idx] for ca_idx in ca_path]

    # Build node table
    nodes_df = build_node_table(df, selected_ilocs, cv_columns, pdb_column, plddt_column)

    # Copy PDB files
    structures_dir = os.path.join(output_dir, "structures")
    os.makedirs(structures_dir, exist_ok=True)
    for _, row in nodes_df.iterrows():
        src = row["pdb_source"]
        dst = os.path.join(structures_dir, row["pdb_dest"])
        if os.path.isfile(str(src)):
            shutil.copy2(src, dst)
        else:
            logger.warning("PDB not found: %s", src)

    # Save nodes CSV
    nodes_df.to_csv(nodes_csv_path, index=False)
    logger.info("Nodes CSV saved: %s", nodes_csv_path)

    # Save summary
    node_coords_2d = cv_all[selected_ilocs]
    _save_summary(
        output_dir, nodes_df, cv_columns, n_total,
        node_coords_2d, plddt_threshold,
        step_details=vg_result.step_details,
    )

    # Save step details CSV
    details_records = [dataclasses.asdict(sd) for sd in vg_result.step_details]
    pd.DataFrame(details_records).to_csv(
        os.path.join(output_dir, "step_details.csv"), index=False,
    )

    # Plot landscape
    try:
        from .plotting import plot_landscape_with_path
        plot_path = os.path.join(output_dir, "landscape_with_nodes.png")
        plot_landscape_with_path(
            df, cv_columns, node_coords_2d, nodes_df, plot_path,
            title="Directed Node Selection",
            axis_labels=axis_labels,
        )
    except Exception as e:
        logger.warning("Could not generate landscape plot: %s", e)

    logger.info("Directed node selection complete: %d nodes", len(nodes_df))
    return VGResult(
        path=selected_ilocs,
        step_details=vg_result.step_details,
        nodes_df=nodes_df,
    )


def _save_summary(
    output_dir: str,
    nodes_df: pd.DataFrame,
    cv_columns: List[str],
    n_nodes: int,
    node_coords: np.ndarray,
    plddt_threshold: float,
    step_details: Optional[list] = None,
) -> None:
    """Write run_summary.txt."""
    diffs = np.diff(node_coords, axis=0)
    total_arc = float(np.sum(np.sqrt((diffs ** 2).sum(axis=1))))

    lines = [
        "Directed Node Selection Run Summary",
        "=" * 50,
        f"Timestamp: {datetime.now().isoformat()}",
        "Method: Adaptive ring walk with Ca-space vector dot product",
        f"CV columns: {', '.join(cv_columns)}",
        f"pLDDT threshold: {plddt_threshold}",
        f"Total nodes: {n_nodes}",
        "",
        "Path Statistics",
        "-" * 40,
        f"Total CV arc-length: {total_arc:.2f}",
        "",
        "Nodes",
        "-" * 40,
    ]

    for _, row in nodes_df.iterrows():
        cv_vals = ", ".join(
            f"{cv}={row[f'{cv}_actual']:.2f}" for cv in cv_columns
        )
        plddt_val = row.get("plddt", 0.0)
        lines.append(
            f"  {row['pdb_dest']}: {cv_vals}, plddt={plddt_val:.1f}"
        )

    if step_details:
        lines.append("")
        lines.append("Per-Step Details")
        lines.append("-" * 90)
        lines.append(f"  {'Step':>4}  {'CV_dist':>8}  {'Ca_dot':>10}  {'Density':>8}  "
                      f"{'Fallback':>16}  {'Cands':>5}  {'BwdRej':>6}")
        for sd in step_details:
            lines.append(
                f"  {sd.step_index+1:>4}  {sd.cv_distance:>8.3f}  "
                f"{sd.ca_dot_score:>10.1f}  {sd.density_score:>8.3f}  "
                f"{sd.fallback_level:>16}  {sd.n_candidates:>5}  "
                f"{sd.backward_rejected:>6}"
            )
        fb_counts = Counter(
            sd.fallback_level for sd in step_details
            if sd.fallback_level != "endpoint"
        )
        lines.append("")
        lines.append("Fallback Usage Summary")
        lines.append("-" * 40)
        for level in ["ring", "relaxed_ring", "forward_nearest", "last_resort"]:
            lines.append(f"  {level}: {fb_counts.get(level, 0)}")

    out_path = os.path.join(output_dir, "run_summary.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Summary saved: %s", out_path)
