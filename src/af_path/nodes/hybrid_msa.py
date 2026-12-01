"""Hybrid MSA generation: mix sequences from adjacent nodes at ratios.

For each gap pair and A:B ratio, writes num_shuffles_per_ratio MSAs mixing
randomly drawn purified sequences from the two nodes, runs ColabFold on them,
and computes CVs for the predictions.
"""

import fnmatch
import os
import random
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from ..utils.colabfold_coordinator import submit_and_wait
from ..utils.cv_provider import CVProvider
from ..utils.logging_utils import get_logger

from .node_voting import read_a3m_headers, read_source_sequences, write_msa
from .post_voting import UNRELAXED_PDB_PATTERN, collect_node_shuffled_a3ms, count_predicted_pdbs

logger = get_logger(__name__)

MANIFEST_COLUMNS = [
    "pair", "node_a", "node_b", "n_from_a", "n_from_b",
    "ratio", "shuffle", "a3m_path", "pred_dir", "shuffle_seed",
]


def node_index(node_name: str) -> int:
    """Node index from a node directory name such as ``node_05_5``."""
    return int(node_name.split("_")[1])


# ---------------------------------------------------------------------------
# Ratio generation
# ---------------------------------------------------------------------------

def compute_hybrid_ratios(
    top_k: int,
    ratios: Sequence[float],
) -> list[tuple[int, int]]:
    """Generate hybrid MSA ratios as (n_from_A, n_from_B) tuples.

    Each float in ratios (e.g. [0.25, 0.5, 0.75]) is the fraction of top_k
    sequences drawn from node A. The remainder comes from node B.
    E.g. top_k=16, ratios=[0.25, 0.5, 0.75] -> [(4,12), (8,8), (12,4)]
    """
    result = []
    for r in ratios:
        n_a = max(1, round(r * top_k))
        n_b = top_k - n_a
        if n_b > 0:
            result.append((n_a, n_b))
    return result


# ---------------------------------------------------------------------------
# A3M generation
# ---------------------------------------------------------------------------

def read_node_pool_headers(a3m_files: Sequence[str]) -> List[str]:
    """Return a node's purified sequence pool: the union of non-query headers
    over its ``pure_sequences_shuffle_*.a3m`` files (in the sorted order
    ``collect_node_shuffled_a3ms`` lists them), in first-seen order (each
    shuffle is a random draw from the same voting pool)."""
    seen: dict = {}
    for a3m in a3m_files:
        for h in read_a3m_headers(a3m):
            seen.setdefault(h, None)
    return list(seen.keys())


def write_hybrid_a3m(
    output_path: str,
    query_header: str,
    query_seq: str,
    headers_a: List[str],
    headers_b: List[str],
    n_a: int,
    n_b: int,
    all_sequences: Dict[str, str],
) -> None:
    """Write a hybrid MSA: the query, the first n_a headers of A, then those of
    the first n_b headers of B not already taken from A.

    headers_a and headers_b should already be shuffled. Headers missing from
    all_sequences are skipped.
    """
    selected_a = headers_a[:n_a]
    taken = set(selected_a)
    selected_b = [h for h in headers_b[:n_b] if h not in taken]
    write_msa(output_path, query_header, query_seq, selected_a + selected_b, all_sequences)


def write_shuffled_hybrid_a3m(
    output_path: str,
    seed: int,
    query_header: str,
    query_seq: str,
    pool_a: List[str],
    pool_b: List[str],
    n_a: int,
    n_b: int,
    all_sequences: Dict[str, str],
) -> None:
    """Shuffle both node pools with ``random.Random(seed)``, then write the MSA.

    Calling this with the ``shuffle_seed`` recorded in manifest.csv and the
    pools from ``read_node_pool_headers`` rebuilds the same file.
    """
    rng = random.Random(seed)
    h_a = list(pool_a)
    h_b = list(pool_b)
    rng.shuffle(h_a)
    rng.shuffle(h_b)
    write_hybrid_a3m(
        output_path, query_header, query_seq, h_a, h_b, n_a, n_b, all_sequences,
    )


def _check_manifest_matches(
    manifest: pd.DataFrame,
    pairs: List[Tuple[str, str]],
    ratios: List[Tuple[int, int]],
    num_shuffles_per_ratio: int,
    manifest_path: str,
) -> None:
    """Raise if an existing manifest was written for a different request."""
    expected = {
        (f"pair_{node_a}__{node_b}", n_a, n_b, shuf_idx)
        for node_a, node_b in pairs
        for n_a, n_b in ratios
        for shuf_idx in range(1, num_shuffles_per_ratio + 1)
    }
    recorded = {
        (str(p), int(n_a), int(n_b), int(s))
        for p, n_a, n_b, s in zip(
            manifest["pair"], manifest["n_from_a"],
            manifest["n_from_b"], manifest["shuffle"],
        )
    }
    if recorded != expected:
        raise ValueError(
            f"{manifest_path} was written for different gap pairs, ratios or "
            f"shuffle count ({len(recorded)} MSAs recorded, {len(expected)} requested; "
            f"{len(expected - recorded)} missing, {len(recorded - expected)} extra). "
            "Move that output_dir aside to regenerate hybrid MSAs."
        )


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

def generate_hybrid_msas(
    node_voting_dir: str,
    source_a3m: str,
    output_dir: str,
    top_k: int,
    num_shuffles_per_ratio: int,
    ratio_fractions: Sequence[float],
    target_pairs: Sequence[Sequence[int]] | None = None,
    seed_base: int = 42,
) -> pd.DataFrame:
    """Generate hybrid MSAs for node pairs.

    If ``output_dir/manifest.csv`` already exists it is returned unchanged
    (resume) and nothing is regenerated; a ValueError is raised if it was
    written for different pairs, ratios or shuffle count.

    Args:
        node_voting_dir: Phase 2 voting dir; purified sequences are read from
            ``node_sequences/<node>/pure_sequences_shuffle_*.a3m``.
        source_a3m: MSA providing the query and the full sequences.
        output_dir: where pair/ratio/shuffle A3Ms and manifest.csv are written.
        top_k: total non-query sequences per hybrid MSA (split between A and B).
        num_shuffles_per_ratio: random MSAs written per pair and ratio.
        ratio_fractions: fractions of top_k drawn from node A (e.g.
            [0.25, 0.5, 0.75]), converted to integer counts via top_k.
        target_pairs: If provided, only generate for these specific pairs
            (e.g. [(4, 5), (9, 10)], adjacent node_idx pairs from gap
            analysis). Otherwise all adjacent pairs.
        seed_base: the shuffle seeds of a pair's MSAs are drawn from
            ``random.Random(seed_base + <index of the pair's first node>)``, so
            the same request writes the same MSAs.

    Returns manifest DataFrame of all generated A3M paths, with the
    ``shuffle_seed`` used for each.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Nodes with purified sequences (endpoints without shuffle files are left out)
    seq_dir = os.path.join(node_voting_dir, "node_sequences")
    if not os.path.isdir(seq_dir):
        raise FileNotFoundError(f"Node sequences directory not found: {seq_dir}")
    node_a3ms = collect_node_shuffled_a3ms(node_voting_dir)
    nodes = [n for n in node_a3ms if n.startswith("node_")]
    logger.info("Found %d nodes with pure sequences", len(nodes))

    ratios = compute_hybrid_ratios(top_k, ratios=ratio_fractions)
    logger.info("Hybrid ratios for top_k=%d: %s", top_k, ratios)

    # Build pair list: targeted pairs or all adjacent
    if target_pairs is not None:
        # Map index prefix (e.g. "node_05") to full name (e.g. "node_05_5")
        prefix_to_name = {}
        for n in nodes:
            prefix = "_".join(n.split("_")[:2])  # "node_05_5" -> "node_05"
            prefix_to_name[prefix] = n
        pairs = []
        for pair in target_pairs:
            a_prefix = f"node_{pair[0]:02d}"
            b_prefix = f"node_{pair[1]:02d}"
            a_name = prefix_to_name.get(a_prefix)
            b_name = prefix_to_name.get(b_prefix)
            if a_name is None or b_name is None:
                logger.warning(
                    "Skipping target pair [%d, %d]: %s or %s not found in nodes",
                    pair[0], pair[1], a_prefix, b_prefix,
                )
                continue
            pairs.append((a_name, b_name))
        logger.info("Using %d targeted pairs: %s", len(pairs), pairs)
    else:
        pairs = [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]

    manifest_path = os.path.join(output_dir, "manifest.csv")
    if os.path.exists(manifest_path):
        logger.info("Resume: loading existing manifest from %s", manifest_path)
        manifest = pd.read_csv(manifest_path)
        _check_manifest_matches(
            manifest, pairs, ratios, num_shuffles_per_ratio, manifest_path,
        )
        return manifest

    # Load source MSA for sequences
    all_sequences = read_source_sequences(source_a3m)
    query_header = next(iter(all_sequences))
    query_seq = all_sequences[query_header]

    node_headers: Dict[str, List[str]] = {}
    for node in nodes:
        node_headers[node] = read_node_pool_headers(node_a3ms[node])
        logger.info("%s: %d unique sequences from %d shuffle files",
                    node, len(node_headers[node]), len(node_a3ms[node]))

    logger.info(
        "Generating %d pairs x %d ratios x %d shuffles",
        len(pairs), len(ratios), num_shuffles_per_ratio,
    )

    summary_rows = []
    for node_a, node_b in pairs:
        pair_name = f"pair_{node_a}__{node_b}"
        pair_dir = os.path.join(output_dir, pair_name)
        pair_rng = random.Random(seed_base + node_index(node_a))

        for n_a, n_b in ratios:
            ratio_name = f"ratio_{n_a:02d}_{n_b:02d}"
            ratio_dir = os.path.join(pair_dir, ratio_name)
            os.makedirs(ratio_dir, exist_ok=True)

            for shuf_idx in range(1, num_shuffles_per_ratio + 1):
                shuffle_name = f"shuffle_{shuf_idx:02d}"
                a3m_path = os.path.join(
                    ratio_dir, f"{shuffle_name}.a3m"
                )

                seed = pair_rng.randint(1, 2**31 - 1)
                write_shuffled_hybrid_a3m(
                    a3m_path, seed, query_header, query_seq,
                    node_headers[node_a], node_headers[node_b],
                    n_a, n_b, all_sequences,
                )

                summary_rows.append({
                    "pair": pair_name,
                    "node_a": node_a,
                    "node_b": node_b,
                    "n_from_a": n_a,
                    "n_from_b": n_b,
                    "ratio": ratio_name,
                    "shuffle": shuf_idx,
                    "a3m_path": a3m_path,
                    "pred_dir": ratio_dir,
                    "shuffle_seed": seed,
                })

    manifest = pd.DataFrame(summary_rows, columns=MANIFEST_COLUMNS)
    manifest.to_csv(manifest_path, index=False)
    logger.info("Saved manifest: %d hybrid MSAs", len(manifest))

    return manifest


def run_hybrid_predictions(
    output_dir: str,
    num_models: int,
    num_seeds: int,
    num_recycle: int,
) -> None:
    """Run ColabFold on all hybrid MSA directories.

    Dispatches one sbatch job per ratio directory via
    ``colabfold_coordinator.submit_and_wait`` and blocks until all complete.
    Each ratio dir may contain several .a3m shuffles; ColabFold batches them
    in one child job.
    """
    # Find all ratio directories that contain .a3m files
    dirs_to_predict = set()
    for root, _dirs, files in os.walk(output_dir):
        for f in files:
            if f.endswith(".a3m"):
                dirs_to_predict.add(root)

    # Filter to dirs that need prediction
    expected_pdbs = num_models * num_seeds
    pending = []
    for d in sorted(dirs_to_predict):
        n_a3m = len([f for f in os.listdir(d) if f.endswith(".a3m")])
        n_pdb = count_predicted_pdbs(d)
        if n_pdb < n_a3m * expected_pdbs:
            pending.append(os.path.abspath(d))

    if not pending:
        logger.info("All hybrid predictions complete")
        return

    seed_log_path = os.path.join(output_dir, "random_seeds.tsv")

    logger.info(
        "Dispatching ColabFold: %d hybrid dirs "
        "(%d models x %d seeds, recycle=%d)",
        len(pending), num_models, num_seeds, num_recycle,
    )
    submit_and_wait(
        pred_dirs=pending,
        num_models=num_models,
        num_seeds=num_seeds,
        num_recycle=num_recycle,
        seed_log_path=seed_log_path,
    )
    logger.info("All hybrid predictions completed")


def analyze_hybrid_structures(
    output_dir: str,
    cv_provider: CVProvider,
) -> pd.DataFrame:
    """Compute CV metrics for all hybrid predicted structures.

    Rows follow the sorted PDB paths. An existing all_hybrid_metrics.csv is
    reused (with a warning if it lacks one of the provider's CVs).

    Returns DataFrame of all hybrid structure metrics.
    """
    combined_csv = os.path.join(output_dir, "all_hybrid_metrics.csv")
    if os.path.exists(combined_csv):
        logger.info("Resume: loading existing hybrid metrics")
        df = pd.read_csv(combined_csv)
        missing = [cv for cv in cv_provider.cv_names if cv not in df.columns]
        if missing:
            logger.warning(
                "Cached %s has no column for CV(s) %s; delete it to recompute the metrics",
                combined_csv, missing,
            )
        return df

    # ColabFold PDB files in the ratio directories, sorted so the row order is reproducible
    all_pdb_files = sorted(
        os.path.join(root, f)
        for root, _dirs, files in os.walk(output_dir)
        for f in files
        if fnmatch.fnmatch(f, UNRELAXED_PDB_PATTERN)
    )

    if not all_pdb_files:
        logger.warning("No PDB files found in %s", output_dir)
        return pd.DataFrame()

    logger.info("Analyzing %d hybrid PDB files", len(all_pdb_files))
    df = cv_provider.compute_batch(all_pdb_files)

    if not df.empty:
        df.to_csv(combined_csv, index=False)
        logger.info(
            "Saved %d hybrid structure metrics to %s",
            len(df), combined_csv,
        )
        return df

    return pd.DataFrame()
