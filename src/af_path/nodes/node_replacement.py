"""Final node replacement (Phase 4): closest candidate in CV space, with uniqueness guard.

Each intermediate directed-selection anchor is matched to the candidate with minimum
Euclidean CV distance (each CV difference divided by that CV's range over the
sampling pool, or by 1.0 in native units: node_selection.cv_normalisation).
If ``uniqueness=True``, each PDB is
used at most once; an already-used PDB is skipped for the next-closest candidate.
pLDDT breaks CV ties (higher pLDDT preferred).

A small ``same_cluster_tiebreak`` penalty is added to every candidate that is
not from the anchor's own purified cluster (hybrids included). This
breaks near-ties in favor of the anchor's own cluster without affecting
candidates that are closer by more than the penalty.
"""
import re
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

_PURIFIED_IDX_RE = re.compile(r"^purified\[node_(\d+)_")


def _range_normalised_distance(
    anchor_cv: np.ndarray, candidate_cv: np.ndarray, ranges: np.ndarray,
) -> np.ndarray:
    """Per-candidate range-normalized Euclidean distances (vectorized)."""
    delta = (candidate_cv - anchor_cv[None, :]) / ranges[None, :]
    return np.sqrt((delta ** 2).sum(axis=1))


def parse_purified_cluster_idx(source_cluster: str) -> Optional[int]:
    """Extract the integer cluster index from ``purified[node_NN_L]``.

    Returns ``None`` for hybrid sources, empty strings, or unrecognized
    labels.
    """
    m = _PURIFIED_IDX_RE.match(str(source_cluster))
    if m is None:
        return None
    return int(m.group(1))


def replace_nodes_by_closest_cv(
    vg_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    cv_columns: List[str],
    cv_ranges: Dict[str, float],
    plddt_threshold: float = 90.0,
    uniqueness: bool = True,
    same_cluster_tiebreak: float = 0.0,
) -> pd.DataFrame:
    """Replace each intermediate directed-selection anchor with its closest pool prediction.

    Args:
        vg_df: intermediate directed-selection anchors with ``node_idx``, ``node_label`` and, per CV,
            ``{cv}_actual`` (falls back to ``{cv}``); every anchor CV value must be
            finite. ``pdb_source`` (falls back to ``PDB``) is recorded as
            ``vg_anchor_pdb``.
        pool_df: candidate predictions with ``PDB``, ``plddt``, ``source_cluster``
            and one column per CV.
        cv_columns: CV names; only the first two are used.
        cv_ranges: {cv: range over the sampling pool}; each must be positive.
        plddt_threshold: candidates below this pLDDT are dropped.
        uniqueness: if True, each PDB is used for at most one anchor.
        same_cluster_tiebreak: penalty added to candidates outside the anchor's own
            purified cluster. The pipeline passes node_replacement.same_cluster_tiebreak
            from the config.

    Returns:
        One row per anchor, in node_idx order, with columns ``node_idx, node_label,
        vg_anchor_pdb, replaced_pdb, source_cluster, plddt, cv_distance_to_anchor,
        fallback_rank, same_cluster, cv_distance_to_prev``.
    """
    cv_2d = cv_columns[:2]
    ranges = np.array([float(cv_ranges[cv]) for cv in cv_2d], dtype=float)
    if not np.all(np.isfinite(ranges) & (ranges > 0)):
        raise ValueError(
            f"cv_ranges must be positive and finite for {cv_2d}; got {ranges.tolist()}"
        )

    pool = pool_df.copy()
    pool["plddt"] = pd.to_numeric(pool["plddt"], errors="coerce")
    pool = pool[pool["plddt"] >= plddt_threshold].reset_index(drop=True)

    if pool.empty:
        raise ValueError("No candidates in pool after pLDDT filter")

    pool_cv = pool[cv_2d].to_numpy(dtype=float)
    pool_cluster_idx = pool["source_cluster"].astype(str).map(
        parse_purified_cluster_idx
    ).to_numpy()
    neg_plddt = -pool["plddt"].to_numpy()

    used_pdbs: set = set()
    rows = []
    chosen_cvs: List[np.ndarray] = []

    vg_sorted = vg_df.sort_values("node_idx").reset_index(drop=True)
    for _, vg in vg_sorted.iterrows():
        node_idx = int(vg["node_idx"])
        anchor_cv = np.array(
            [vg.get(f"{cv}_actual", vg.get(cv, float("nan"))) for cv in cv_2d],
            dtype=float,
        )
        if not np.all(np.isfinite(anchor_cv)):
            raise ValueError(
                f"directed-selection anchor node_idx={node_idx} has non-finite CV values "
                f"{dict(zip(cv_2d, anchor_cv.tolist()))}"
            )
        dists = _range_normalised_distance(anchor_cv, pool_cv, ranges)

        # Penalize candidates whose purified cluster index differs from the
        # anchor's node_idx (hybrids and mismatches both incur the penalty).
        same_cluster_mask = np.asarray(pool_cluster_idx == node_idx, dtype=bool)
        effective = dists + same_cluster_tiebreak * (~same_cluster_mask)

        # Stable sort: effective distance asc, pLDDT desc
        order = np.lexsort((neg_plddt, effective))

        chosen_row_idx: Optional[int] = None
        fallback_rank = 0
        for rank, candidate_row in enumerate(order):
            pdb = str(pool.at[candidate_row, "PDB"])
            if uniqueness and pdb in used_pdbs:
                continue
            chosen_row_idx = int(candidate_row)
            fallback_rank = rank
            break

        if chosen_row_idx is None:
            raise RuntimeError(
                f"Uniqueness guard exhausted pool for node_idx={node_idx}"
            )

        chosen = pool.iloc[chosen_row_idx]
        used_pdbs.add(str(chosen["PDB"]))
        chosen_cvs.append(pool_cv[chosen_row_idx])
        rows.append({
            "node_idx": node_idx,
            "node_label": str(vg["node_label"]),
            "vg_anchor_pdb": str(vg.get("pdb_source", vg.get("PDB", ""))),
            "replaced_pdb": str(chosen["PDB"]),
            "source_cluster": str(chosen["source_cluster"]),
            "plddt": float(chosen["plddt"]),
            "cv_distance_to_anchor": float(dists[chosen_row_idx]),
            "fallback_rank": int(fallback_rank),
            "same_cluster": bool(same_cluster_mask[chosen_row_idx]),
        })

    df = pd.DataFrame(rows)

    prev_dists: List[float] = []
    for i, this_cv in enumerate(chosen_cvs):
        if i == 0:
            prev_dists.append(float("nan"))
        else:
            prev_dists.append(float(
                _range_normalised_distance(chosen_cvs[i - 1], this_cv[None, :], ranges)[0]
            ))
    df["cv_distance_to_prev"] = prev_dists
    return df
