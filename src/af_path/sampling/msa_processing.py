"""MSA processing utilities for the Sampling Enrichment pipeline.

Functions for filtering, subsampling, splitting, batching, and collecting
MSA sequences used during iterative structure-guided enrichment rounds.
"""

import math
import os
import random
from glob import glob
from typing import Dict, List, Optional, Tuple

from ..utils.logging_utils import get_logger
from ..utils.sequence_processing import (
    get_query_sequence_from_a3m,
    read_a3m_to_dict,
    write_a3m,
)

logger = get_logger(__name__)


def filter_by_coverage(
    a3m_path: str, coverage_threshold: float
) -> Tuple[str, str, Dict[str, str]]:
    """Filter MSA sequences by coverage relative to the query.

    Reads an A3M file, extracts the query sequence, and retains only those
    non-query sequences whose gap fraction is below ``1 - coverage_threshold``.

    Args:
        a3m_path: Path to the input A3M file.
        coverage_threshold: Minimum coverage required (e.g. 0.7 means at least
            70 % of positions must be non-gap).

    Returns:
        A tuple of (query_header, query_seq, filtered_sequences) where
        ``query_header`` is the raw header string **without** the ``>``
        prefix (as returned by ``get_query_sequence_from_a3m``),
        ``query_seq`` is the query sequence string, and
        ``filtered_sequences`` is a dict ``{header_with_gt: seq}`` of the
        sequences that pass the coverage filter (query excluded).
    """
    query_header, query_seq = get_query_sequence_from_a3m(a3m_path)
    all_sequences = read_a3m_to_dict(a3m_path)
    # Dict keys keep the ">"; the query header returned above does not
    query_key = f">{query_header}"

    max_gap_fraction = 1.0 - coverage_threshold

    filtered: Dict[str, str] = {}
    for header, seq in all_sequences.items():
        if header == query_key:
            continue
        if len(seq) == 0:
            continue
        gap_fraction = seq.count("-") / len(seq)
        if gap_fraction < max_gap_fraction:
            filtered[header] = seq

    logger.info(
        "Coverage filter (threshold=%.2f): kept %d / %d non-query sequences",
        coverage_threshold,
        len(filtered),
        len(all_sequences) - 1,
    )

    return query_header, query_seq, filtered


def random_subsample(
    sequences: Dict[str, str], n: int, rng: Optional[random.Random] = None
) -> Dict[str, str]:
    """Randomly subsample *n* sequences without replacement.

    Args:
        sequences: Source dictionary ``{header: seq}``.
        n: Number of sequences to select.
        rng: Random generator to draw from; None uses the module-level ``random``.

    Returns:
        A new dict containing exactly *n* entries drawn at random from
        *sequences*.

    Raises:
        ValueError: If *n* exceeds the number of available sequences.
    """
    if n > len(sequences):
        raise ValueError(
            f"Requested {n} sequences but only {len(sequences)} available"
        )

    selected_keys = (rng or random).sample(list(sequences.keys()), n)
    return {k: sequences[k] for k in selected_keys}


def split_into_groups(
    sequences: Dict[str, str],
    query_header: str,
    query_seq: str,
    group_size_m: int,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, str]]:
    """Split sequences into non-overlapping groups, each prefixed with the query.

    Args:
        sequences: Non-query sequences ``{header_with_gt: seq}``.
        query_header: Query header **without** the ``>`` prefix.
        query_seq: Query sequence string.
        group_size_m: Maximum number of non-query sequences per group.
        rng: Random generator for the shuffle; None uses the module-level ``random``.

    Returns:
        A list of dicts.  Each dict has the query as its first entry
        (key ``">query_header"``) followed by up to *group_size_m*
        non-query sequences.
    """
    seq_items = list(sequences.items())
    (rng or random).shuffle(seq_items)
    num_groups = math.ceil(len(seq_items) / group_size_m) if seq_items else 0

    query_key = f">{query_header}"
    groups: List[Dict[str, str]] = []

    for i in range(num_groups):
        start = i * group_size_m
        end = start + group_size_m
        chunk = seq_items[start:end]

        group: Dict[str, str] = {query_key: query_seq}
        for header, seq in chunk:
            group[header] = seq
        groups.append(group)

    logger.info(
        "Split %d sequences into %d groups (group_size=%d)",
        len(sequences),
        len(groups),
        group_size_m,
    )

    return groups


def organize_batches(
    groups: List[Dict[str, str]],
    num_batches: int,
    round_dir: str,
) -> List[str]:
    """Distribute group A3M files evenly across batch directories.

    Creates ``batch_1/``, ``batch_2/``, ... under *round_dir* and writes
    group A3M files into the appropriate batch directory. The number of
    batches should equal the number of GPUs so that each batch runs on
    one GPU in parallel.

    Args:
        groups: List of group dicts as returned by :func:`split_into_groups`.
        num_batches: Number of batch directories to create (typically = num GPUs).
        round_dir: Path to the round directory under which batch dirs are
            created.

    Returns:
        A sorted list of batch directory paths that were created.
    """
    if not groups:
        return []

    # Cap num_batches to the number of groups (no empty batches)
    actual_batches = min(num_batches, len(groups))
    batch_dirs: List[str] = []

    # Distribute groups evenly across batches
    groups_per_batch = math.ceil(len(groups) / actual_batches)
    global_group_idx = 0

    for batch_idx in range(actual_batches):
        batch_dir = os.path.join(round_dir, f"batch_{batch_idx + 1}")
        os.makedirs(batch_dir, exist_ok=True)
        batch_dirs.append(batch_dir)

        start = batch_idx * groups_per_batch
        end = min(start + groups_per_batch, len(groups))
        batch_groups = groups[start:end]

        for group in batch_groups:
            global_group_idx += 1
            a3m_path = os.path.join(batch_dir, f"group_{global_group_idx}.a3m")
            write_a3m(group, a3m_path)

    logger.info(
        "Organized %d groups into %d batches (requested %d) under %s",
        len(groups),
        len(batch_dirs),
        num_batches,
        round_dir,
    )

    return sorted(batch_dirs)


def check_a3m_completeness(shuffle_dir: str) -> bool:
    """Check whether all group A3M files in a shuffle directory are complete.

    Completeness means: batch directories exist, and group A3M files within
    them have contiguous indices from 1 to N with no gaps.

    Args:
        shuffle_dir: Path to the shuffle (or single-shuffle round) directory.

    Returns:
        True if A3M files form a complete, gap-free set; False otherwise.
    """
    batch_dirs = sorted(glob(os.path.join(shuffle_dir, "batch_*")))
    if not batch_dirs:
        return False

    # Collect all group indices across all batches
    group_indices = []
    for batch_dir in batch_dirs:
        a3m_files = glob(os.path.join(batch_dir, "group_*.a3m"))
        for f in a3m_files:
            basename = os.path.basename(f)  # e.g. "group_12.a3m"
            try:
                idx = int(basename.replace("group_", "").replace(".a3m", ""))
                group_indices.append(idx)
            except ValueError:
                logger.warning("Unexpected A3M filename: %s", f)
                return False

    if not group_indices:
        return False

    # Check contiguous 1..N
    group_indices.sort()
    expected = list(range(1, max(group_indices) + 1))
    if group_indices != expected:
        logger.info(
            "A3M files incomplete in %s: found indices %s, expected %s",
            shuffle_dir,
            group_indices,
            expected,
        )
        return False

    logger.info(
        "A3M files complete in %s: %d groups across %d batches",
        shuffle_dir,
        len(group_indices),
        len(batch_dirs),
    )
    return True


def check_pdb_completeness(shuffle_dir: str) -> List[str]:
    """Find batch directories that have A3M files without corresponding PDBs.

    For each ``group_K.a3m`` in a batch directory, checks whether at least one
    ``group_K_*.pdb`` file exists. Returns the list of batch directories where
    one or more PDB files are missing.

    This should only be called when :func:`check_a3m_completeness` returns True.

    Args:
        shuffle_dir: Path to the shuffle (or single-shuffle round) directory.

    Returns:
        List of batch directory paths that need (re-)prediction.
        Empty list means all predictions are complete.
    """
    batch_dirs = sorted(glob(os.path.join(shuffle_dir, "batch_*")))
    incomplete_batches = []

    for batch_dir in batch_dirs:
        for a3m_path in glob(os.path.join(batch_dir, "group_*.a3m")):
            group_prefix = os.path.basename(a3m_path).replace(".a3m", "")
            if not glob(os.path.join(batch_dir, f"{group_prefix}_*.pdb")):
                incomplete_batches.append(batch_dir)
                break

    if incomplete_batches:
        logger.info(
            "%d / %d batch dirs need prediction in %s",
            len(incomplete_batches),
            len(batch_dirs),
            shuffle_dir,
        )
    else:
        logger.info("All PDB predictions complete in %s", shuffle_dir)

    return incomplete_batches


def collect_sequences_from_groups(
    group_a3m_paths: List[str],
) -> Dict[str, str]:
    """Collect non-query sequences from multiple group A3M files.

    Reads each group A3M, skips the first entry (the query sequence), and
    collects the remaining sequences.  Duplicates (by header) are
    automatically deduplicated.

    Args:
        group_a3m_paths: List of paths to group A3M files.

    Returns:
        A deduplicated dict ``{header_with_gt: seq}`` of all non-query
        sequences across the provided groups.
    """
    collected: Dict[str, str] = {}

    for path in group_a3m_paths:
        seqs = read_a3m_to_dict(path)
        items = list(seqs.items())
        # Skip the first entry (query)
        for header, seq in items[1:]:
            if header not in collected:
                collected[header] = seq

    logger.info(
        "Collected %d unique non-query sequences from %d group files",
        len(collected),
        len(group_a3m_paths),
    )

    return collected
