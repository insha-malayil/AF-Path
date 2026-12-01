"""Gap detection for sequence-space interpolation (Phase 3): find CV-space gaps
between purified node predictions.

Given the directed-selection nodes and their purified predictions, flags adjacent node pairs for
hybrid-MSA filling when either (a) the CV distance (range-normalized or native
units, node_selection.cv_normalisation) between the two cluster representatives
(mean or best-pLDDT prediction) is unusually large, or (b) a node's
representative has drifted far from its directed-selection anchor.
"""

import os
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from ..utils.logging_utils import get_logger
from .config import node_dir_name

logger = get_logger(__name__)


def _normalised_distance(
    vals_a: List[object],
    vals_b: List[object],
    ranges: List[float],
) -> float:
    """Euclidean distance with each CV difference divided by its range.

    A CV is skipped if its range is <= 0 or either value is None/NaN.
    Returns NaN if no CV is usable.
    """
    d_sq = 0.0
    any_valid = False
    for va, vb, rng in zip(vals_a, vals_b, ranges):
        if (rng <= 0 or va is None or vb is None
                or (isinstance(va, float) and np.isnan(va))
                or (isinstance(vb, float) and np.isnan(vb))):
            continue
        d_sq += ((float(va) - float(vb)) / float(rng)) ** 2
        any_valid = True
    return float(np.sqrt(d_sq)) if any_valid else float("nan")


def compute_cluster_representative_cvs(
    nodes_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    cv_columns: List[str],
    min_plddt: float = 70.0,
    representative: str = "mean",
) -> pd.DataFrame:
    """Compute per-node CV representative (mean or best-pLDDT).

    Also records per-CV cluster std (columns '{cv}_std') for downstream
    diagnostics. Only the first two CVs are used.

    Args:
        nodes_df: nodes with ``node_idx`` and ``node_label``. Predictions are
            matched on ``pred_df["node"] == f"node_{node_idx:02d}_{node_label}"``.
        pred_df: purified predictions with ``node``, ``plddt`` and one column
            per CV.
        cv_columns: CV names; first two are used.
        min_plddt: predictions below this pLDDT are dropped first. A node with
            no remaining predictions gets NaN in every output column.
        representative: "mean" (default) or "best_plddt".

    Returns:
        DataFrame with ``node_idx``, ``node_label``, ``{cv}_purified``,
        ``{cv}_std`` (population std, ddof=0) and ``best_plddt`` (highest
        pLDDT among the kept predictions).
    """
    cv_2d = cv_columns[:2]
    has_predictions = not pred_df.empty and "node" in pred_df.columns
    records = []
    for _, node_row in nodes_df.iterrows():
        node_name = node_dir_name(node_row["node_idx"], node_row["node_label"])
        if has_predictions:
            node_preds = pred_df[pred_df["node"] == node_name]
        else:
            node_preds = pred_df.iloc[0:0]  # every node gets NaN below
        if "plddt" in node_preds.columns:
            node_preds = node_preds[node_preds["plddt"] >= min_plddt]

        record = {
            "node_idx": int(node_row["node_idx"]),
            "node_label": node_row["node_label"],
        }
        if node_preds.empty:
            for cv in cv_2d:
                record[f"{cv}_purified"] = float("nan")
                record[f"{cv}_std"] = float("nan")
            record["best_plddt"] = float("nan")
            records.append(record)
            continue

        if representative == "mean":
            values = {cv: node_preds[cv].mean() for cv in cv_2d}
            best_plddt = node_preds["plddt"].max()
        elif representative == "best_plddt":
            best = node_preds.sort_values("plddt", ascending=False).iloc[0]
            values = {cv: best[cv] for cv in cv_2d}
            best_plddt = best["plddt"]
        else:
            raise ValueError(f"unknown representative: {representative}")

        for cv in cv_2d:
            record[f"{cv}_purified"] = float(values[cv])
            record[f"{cv}_std"] = float(node_preds[cv].std(ddof=0))
        record["best_plddt"] = float(best_plddt)
        records.append(record)
    return pd.DataFrame(records)


def detect_cv_gaps(
    anchors_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    cv_columns: List[str],
    cv_ranges: Dict[str, float],
    cluster_gap_k: float = 1.0,
    drift_k: float = 1.0,
    min_purified_plddt: float = 70.0,
    representative: str = "mean",
    output_path: str = "",
) -> List[Tuple[int, int]]:
    """Detect pairs flagged by cluster-gap OR drift detector.

    cluster-gap (pair-level): CV distance (range-normalized or native units,
        node_selection.cv_normalisation) between adjacent cluster
        representatives > mean + cluster_gap_k * std.
    drift (node-level): the same CV distance between anchor and cluster rep
        > mean + drift_k * std. For each drifted node i, flags pairs
        (i-1, i) and (i, i+1).
    Endpoints (node_label in {"A", "B"}) are excluded from drift checks.

    Args:
        anchors_df: directed-selection nodes, endpoints included, with ``node_idx``,
            ``node_label`` and ``{cv}_actual`` columns.
        pred_df: purified predictions (see compute_cluster_representative_cvs).
        cv_columns: CV names; first two are used.
        cv_ranges: mapping {cv_name: raw_pool_range} for range normalization;
            a CV missing here or with range <= 0 is skipped.
        cluster_gap_k: std multiplier for the cluster-gap threshold.
        drift_k: std multiplier for the drift threshold.
        min_purified_plddt: pLDDT floor applied to predictions.
        representative: "mean" or "best_plddt".
        output_path: if set, the per-pair table is written here as CSV.

    Returns sorted list of unique (node_idx_a, node_idx_b) pairs.
    """
    cv_2d = cv_columns[:2]
    ranges_2d = [cv_ranges.get(cv, 0.0) for cv in cv_2d]

    rep_df = compute_cluster_representative_cvs(
        anchors_df, pred_df, cv_columns,
        min_plddt=min_purified_plddt, representative=representative,
    ).sort_values("node_idx").reset_index(drop=True)

    # Cluster-gap (pair-level; each CV difference divided by cv_ranges)
    pair_records: List[dict] = []
    pair_dists: List[float] = []
    for i in range(len(rep_df) - 1):
        a, b = rep_df.iloc[i], rep_df.iloc[i + 1]
        d = _normalised_distance(
            [a.get(f"{cv}_purified") for cv in cv_2d],
            [b.get(f"{cv}_purified") for cv in cv_2d],
            ranges_2d,
        )
        pair_dists.append(d)
        pair_records.append({
            "node_a_idx": int(a["node_idx"]),
            "node_b_idx": int(b["node_idx"]),
            "node_a_label": a["node_label"],
            "node_b_label": b["node_label"],
            "cv_distance": d,
        })
    pair_arr = np.array([d for d in pair_dists if not np.isnan(d)])
    if len(pair_arr) > 0:
        mean_step = float(pair_arr.mean())
        std_step = float(pair_arr.std(ddof=0))
        cluster_gap_thr = mean_step + cluster_gap_k * std_step
    else:
        mean_step = std_step = cluster_gap_thr = float("nan")

    # Drift (node-level, intermediates only)
    # "A"/"B" are the endpoint labels set in selection_algorithm.build_node_table
    intermediates = anchors_df[
        ~anchors_df["node_label"].astype(str).isin(["A", "B"])
    ].copy()
    drift_df = compute_drift_flags(
        intermediates, rep_df, cv_columns, cv_ranges, threshold_k=drift_k,
    )
    drifted_nodes: Set[int] = set()
    drift_thr = float("nan")
    if len(drift_df) > 0:
        drifted_nodes = set(
            drift_df[drift_df["is_drifted"]]["node_idx"].astype(int).tolist()
        )
        if not drift_df["drift_threshold"].isna().all():
            drift_thr = float(drift_df["drift_threshold"].iloc[0])

    # Union of flagged pairs (a NaN distance or threshold never exceeds)
    cluster_gap_pairs: Set[Tuple[int, int]] = {
        (rec["node_a_idx"], rec["node_b_idx"])
        for rec in pair_records
        if rec["cv_distance"] > cluster_gap_thr
    }
    flagged: Set[Tuple[int, int]] = set(cluster_gap_pairs)
    lo = int(anchors_df["node_idx"].min())
    hi = int(anchors_df["node_idx"].max())
    for node_idx in drifted_nodes:
        if node_idx - 1 >= lo:
            flagged.add((node_idx - 1, node_idx))
        if node_idx + 1 <= hi:
            flagged.add((node_idx, node_idx + 1))

    # Build per-node lookup tables for CSV enrichment
    drift_lookup: Dict[int, float] = {}
    if len(drift_df) > 0:
        for _, r in drift_df.iterrows():
            drift_lookup[int(r["node_idx"])] = float(r["drift_distance"])

    std_lookup: Dict[int, float] = {}
    for _, r in rep_df.iterrows():
        vals = [
            float(s) for s in (r.get(f"{cv}_std", float("nan")) for cv in cv_2d)
            if not (isinstance(s, float) and np.isnan(s))
        ]
        std_lookup[int(r["node_idx"])] = max(vals) if vals else float("nan")

    # Enrich pair records with drift/std columns and flag_reason
    for rec in pair_records:
        rec["drift_a"] = drift_lookup.get(rec["node_a_idx"], float("nan"))
        rec["drift_b"] = drift_lookup.get(rec["node_b_idx"], float("nan"))
        rec["std_max_a"] = std_lookup.get(rec["node_a_idx"], float("nan"))
        rec["std_max_b"] = std_lookup.get(rec["node_b_idx"], float("nan"))
        rec["mean_step"] = mean_step
        rec["std_step"] = std_step
        rec["cluster_gap_threshold"] = cluster_gap_thr
        rec["drift_threshold"] = drift_thr
        pair_tuple = (rec["node_a_idx"], rec["node_b_idx"])
        reasons = []
        if pair_tuple in cluster_gap_pairs:
            reasons.append("cluster_gap")
        if rec["node_a_idx"] in drifted_nodes:
            reasons.append("drift_a")
        if rec["node_b_idx"] in drifted_nodes:
            reasons.append("drift_b")
        rec["is_gap"] = pair_tuple in flagged
        rec["flag_reason"] = ",".join(reasons)

    logger.info(
        "Gap detection: %d adjacent pairs, mean_step=%.3f, std_step=%.3f, "
        "cluster_gap_threshold=%.3f, drifted_nodes=%d, flagged_pairs=%d",
        len(pair_records), mean_step, std_step, cluster_gap_thr,
        len(drifted_nodes), len(flagged),
    )

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        pd.DataFrame(pair_records).to_csv(output_path, index=False)
        logger.info("Gap detection table saved: %s", output_path)

    return sorted(flagged)


def compute_drift_flags(
    anchors_df: pd.DataFrame,
    representative_df: pd.DataFrame,
    cv_columns: List[str],
    cv_ranges: Dict[str, float],
    threshold_k: float = 1.0,
) -> pd.DataFrame:
    """Flag nodes whose anchor CV differs from cluster representative by
    more than mean + threshold_k * std (CV distance with each CV difference divided
    by cv_ranges: range-normalized or native units, node_selection.cv_normalisation).

    Args:
        anchors_df: must contain ``node_idx``, ``node_label``, and
            ``{cv}_actual`` columns for each CV.
        representative_df: must contain ``node_idx``, ``node_label``, and
            ``{cv}_purified`` columns for each CV.
        cv_columns: list of CV names; first two are used.
        cv_ranges: mapping {cv_name: raw_pool_range} for range normalization.
        threshold_k: sigma multiplier for drift threshold.

    Returns:
        DataFrame with columns: node_idx, node_label, drift_distance,
        is_drifted, drift_threshold.
    """
    cv_2d = cv_columns[:2]
    ranges_2d = [cv_ranges.get(cv, 0.0) for cv in cv_2d]
    out_cols = ["node_idx", "node_label", "drift_distance", "is_drifted", "drift_threshold"]

    if len(anchors_df) == 0 or len(representative_df) == 0:
        return pd.DataFrame(columns=out_cols)

    merged = anchors_df.merge(
        representative_df, on=["node_idx", "node_label"], suffixes=("", "_rep"),
    )
    drifts = []
    for _, r in merged.iterrows():
        drifts.append(_normalised_distance(
            [r.get(f"{cv}_actual") for cv in cv_2d],
            [r.get(f"{cv}_purified") for cv in cv_2d],
            ranges_2d,
        ))
    merged["drift_distance"] = drifts

    valid = np.array([d for d in drifts if not np.isnan(d)])
    if len(valid) == 0:
        merged["drift_threshold"] = float("nan")
        merged["is_drifted"] = False
        return merged[out_cols].reset_index(drop=True)

    thr = float(valid.mean() + threshold_k * valid.std(ddof=0))
    merged["drift_threshold"] = thr
    merged["is_drifted"] = [d > thr for d in drifts]  # NaN drift is never flagged
    return merged[out_cols].reset_index(drop=True)
