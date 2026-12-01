"""Post-voting prediction: ColabFold on voted sequences + metric analysis."""

import glob
import os
import re
import shutil
from typing import Dict, List, Tuple

import pandas as pd

from ..utils.colabfold_coordinator import submit_and_wait
from ..utils.cv_provider import CVProvider
from ..utils.logging_utils import get_logger

from .config import node_dir_name

logger = get_logger(__name__)

# ColabFold output structures (no relax step is run)
UNRELAXED_PDB_PATTERN = "*_unrelaxed_rank_*.pdb"


# ---------------------------------------------------------------------------
# Prediction directories and analysis
# ---------------------------------------------------------------------------

def collect_node_shuffled_a3ms(node_voting_dir: str) -> Dict[str, List[str]]:
    """Find per-node list of pure_sequences_shuffle_*.a3m files.

    Returns dict mapping node_name -> sorted list of shuffle a3m paths.
    """
    seq_dir = os.path.join(node_voting_dir, "node_sequences")
    if not os.path.isdir(seq_dir):
        logger.error("Node sequences directory not found: %s", seq_dir)
        return {}

    node_a3ms: Dict[str, List[str]] = {}
    for node_name in sorted(os.listdir(seq_dir)):
        node_dir = os.path.join(seq_dir, node_name)
        if not os.path.isdir(node_dir):
            continue
        shuffle_files = sorted(glob.glob(
            os.path.join(node_dir, "pure_sequences_shuffle_*.a3m")
        ))
        if shuffle_files:
            node_a3ms[node_name] = shuffle_files
            logger.info("Found %s: %d shuffle files", node_name, len(shuffle_files))

    if not node_a3ms:
        logger.warning("No shuffled a3m files found in %s", seq_dir)
    return node_a3ms


def setup_prediction_dirs_shuffled(
    node_shuffled_a3ms: Dict[str, List[str]],
    predictions_dir: str,
) -> Dict[str, str]:
    """Create prediction sub-directories per (node, shuffle).

    Returns dict mapping composite_key 'node_NN_L__shuffle_XX' -> pred_dir_path.
    The composite key is used so that ``run_predictions`` can dispatch one
    sbatch per shuffle; downstream analysis parses the key to recover the
    node name.
    """
    pred_dirs: Dict[str, str] = {}
    for node_name, shuffle_a3ms in node_shuffled_a3ms.items():
        node_root = os.path.join(predictions_dir, node_name)
        for a3m_path in shuffle_a3ms:
            m = re.search(r"pure_sequences_shuffle_(\d+)\.a3m$", os.path.basename(a3m_path))
            if not m:
                logger.warning("Skipping unrecognized a3m filename: %s", a3m_path)
                continue
            shuffle_id = m.group(1)  # e.g. "01"
            shuffle_dir = os.path.join(node_root, f"shuffle_{shuffle_id}")
            os.makedirs(shuffle_dir, exist_ok=True)
            dest_a3m = os.path.join(shuffle_dir, "pure_sequences.a3m")
            if not os.path.exists(dest_a3m):
                shutil.copy2(a3m_path, dest_a3m)
            composite_key = f"{node_name}__shuffle_{shuffle_id}"
            pred_dirs[composite_key] = shuffle_dir
    return pred_dirs


def analyze_predictions_shuffled(
    pred_dirs: Dict[str, str],
    nodes_df: pd.DataFrame,
    cv_provider: CVProvider,
    cv_names: List[str],
    predictions_dir: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute CV metrics for each (node, shuffle) prediction dir and build the
    per-node table.

    - Accepts pred_dirs keyed by ``node_NN_L__shuffle_XX`` (composite keys).
    - The returned pred_df ``node`` column contains just the node name
      (e.g. ``node_05_5``), so all shuffles' predictions aggregate under a
      single node label.
    - An additional ``shuffle`` column is recorded for traceability.
    - A ``metrics.csv`` already in a prediction dir is reused.

    Returns (pred_df, node_df); node_df holds each node's own CV values and
    is written to ``predictions_dir/node_metrics.csv`` when predictions_dir is set.
    """
    all_pred_rows = []
    for composite_key, pred_dir in pred_dirs.items():
        node_name, _, shuffle_id = composite_key.partition("__shuffle_")

        metrics_path = os.path.join(pred_dir, "metrics.csv")
        if os.path.exists(metrics_path):
            df = pd.read_csv(metrics_path)
            stale_cvs = [cv for cv in cv_names if cv not in df.columns]
            if stale_cvs:
                logger.warning(
                    "Cached %s has no column for CV(s) %s; delete it to recompute the metrics",
                    metrics_path, stale_cvs,
                )
            df["node"] = node_name
            df["shuffle"] = shuffle_id
            all_pred_rows.append(df)
            logger.info(
                "Loaded existing metrics for %s (shuffle %s): %d structures",
                node_name, shuffle_id, len(df),
            )
            continue

        # Same rule as count_predicted_pdbs, so analysis and completeness agree
        pdb_files = sorted(glob.glob(os.path.join(pred_dir, UNRELAXED_PDB_PATTERN)))
        if not pdb_files:
            logger.warning("No PDB files in %s", pred_dir)
            continue

        logger.info(
            "Analyzing %d structures for %s (shuffle %s)",
            len(pdb_files), node_name, shuffle_id,
        )
        df = cv_provider.compute_batch(pdb_files)
        if not df.empty:
            df["node"] = node_name
            df["shuffle"] = shuffle_id
            df.to_csv(metrics_path, index=False)
            all_pred_rows.append(df)

    pred_df = (
        pd.concat(all_pred_rows, ignore_index=True)
        if all_pred_rows else pd.DataFrame()
    )

    # Build node_df from the initial nodes table
    missing_actual = [cv for cv in cv_names if f"{cv}_actual" not in nodes_df.columns]
    if missing_actual:
        logger.warning(
            "Nodes table has no {cv}_actual column for CV(s) %s; they are left out of "
            "node_metrics.csv and the comparison summary", missing_actual,
        )
    node_rows = []
    for _, row in nodes_df.iterrows():
        node_name = node_dir_name(row["node_idx"], row["node_label"])
        record = {"node": node_name, "PDB": row.get("pdb_source", "")}
        for cv in cv_names:
            col = f"{cv}_actual"
            if col in row.index:
                record[cv] = row[col]
        if "plddt" in row.index:
            record["plddt"] = row["plddt"]
        node_rows.append(record)
    node_df = pd.DataFrame(node_rows) if node_rows else pd.DataFrame()

    if not node_df.empty and predictions_dir:
        node_metrics_path = os.path.join(predictions_dir, "node_metrics.csv")
        node_df.to_csv(node_metrics_path, index=False)
        logger.info("Saved node metrics from initial nodes: %d nodes", len(node_df))

    return pred_df, node_df


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def count_predicted_pdbs(pred_dir: str) -> int:
    """Count unrelaxed PDB files in a prediction directory."""
    return len(glob.glob(os.path.join(pred_dir, UNRELAXED_PDB_PATTERN)))


def run_predictions(
    pred_dirs: Dict[str, str],
    num_models: int,
    num_seeds: int,
    num_recycle: int,
    seed_log_path: str,
) -> None:
    """Run ColabFold predictions for all nodes.

    Dispatches one sbatch job per prediction directory via
    ``colabfold_coordinator.submit_and_wait`` and blocks until all complete.
    The (pred_dir, job_id, seed) log is written to ``seed_log_path``.
    """
    expected_pdbs = num_models * num_seeds

    dirs_to_predict = []
    for node_name, pred_dir in pred_dirs.items():
        existing = count_predicted_pdbs(pred_dir)
        if existing >= expected_pdbs:
            logger.info(
                "Prediction complete for %s: %d PDBs found",
                node_name, existing,
            )
            continue
        dirs_to_predict.append(os.path.abspath(pred_dir))
        logger.info(
            "Need prediction for %s: %d/%d PDBs",
            node_name, existing, expected_pdbs,
        )

    if not dirs_to_predict:
        logger.info("All predictions already complete")
        return

    logger.info(
        "Dispatching ColabFold: %d prediction dirs "
        "(%d models x %d seeds, recycle=%d)",
        len(dirs_to_predict), num_models, num_seeds, num_recycle,
    )
    submit_and_wait(
        pred_dirs=dirs_to_predict,
        num_models=num_models,
        num_seeds=num_seeds,
        num_recycle=num_recycle,
        seed_log_path=seed_log_path,
    )
    logger.info("All predictions completed")


def generate_comparison_summary(
    pred_df: pd.DataFrame,
    node_df: pd.DataFrame,
    cv_names: List[str],
    output_dir: str,
) -> None:
    """Generate per-node comparison: mean predicted CV vs original node."""
    analysis_dir = os.path.join(output_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    if pred_df.empty:
        logger.warning("No predicted metrics to summarize")
        return

    missing_pred = [cv for cv in cv_names if cv not in pred_df.columns]
    if missing_pred:
        logger.warning(
            "Predictions have no column for CV(s) %s; comparison_summary.csv will "
            "have no pred_/delta_ columns for them", missing_pred,
        )

    rows = []
    for node_name in sorted(pred_df["node"].unique()):
        pred_subset = pred_df[pred_df["node"] == node_name]

        row: dict = {
            "node": node_name,
            "n_predicted": len(pred_subset),
        }

        for cv in cv_names:
            if cv in pred_subset.columns:
                row[f"pred_{cv}_mean"] = pred_subset[cv].mean()
                row[f"pred_{cv}_std"] = pred_subset[cv].std()

        if "plddt" in pred_subset.columns:
            row["pred_plddt_mean"] = pred_subset["plddt"].mean()

        # Match against original node
        if not node_df.empty:
            node_match = node_df[node_df["node"] == node_name]
            if not node_match.empty:
                for cv in cv_names:
                    if cv in node_match.columns:
                        row[f"orig_{cv}"] = node_match[cv].iloc[0]
                        if f"pred_{cv}_mean" in row:
                            row[f"delta_{cv}"] = abs(
                                row[f"pred_{cv}_mean"] - row[f"orig_{cv}"]
                            )

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_path = os.path.join(analysis_dir, "comparison_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    logger.info("Saved comparison summary to %s", summary_path)
