"""Per-node MSA purification: RMSD precompute + sequence frequency selection."""

import collections
import hashlib
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..utils.logging_utils import get_logger
from ..utils.sequence_processing import group_a3m_path
from ..utils.structure_analysis import StructureAnalyzer, load_filter_modes

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# PDB collection from sampling enrichment output
# ---------------------------------------------------------------------------

def collect_sampled_pdbs(sampling_dir: str) -> List[str]:
    """Collect the sampled PDB files from the sampling enrichment output.

    Walks sampling_dir and keeps .pdb files whose parent directory is named
    batch_* (layouts round_*/batch_*/, round_*/shuffle_*/batch_*/,
    target_name/round_*/batch_*/, ...). Returns a sorted list.
    """
    pdb_files = []
    for root, _dirs, files in os.walk(sampling_dir):
        # Only collect from batch_* directories
        if os.path.basename(root).startswith("batch_"):
            for fname in files:
                if fname.endswith(".pdb"):
                    pdb_files.append(os.path.join(root, fname))
    logger.info(
        "Collected %d PDB files from %s", len(pdb_files), sampling_dir
    )
    return sorted(pdb_files)


# ---------------------------------------------------------------------------
# RMSD computation via StructureAnalyzer
# ---------------------------------------------------------------------------

def _build_rmsd_filter_criteria(
    node_pdb: str,
    rmsd_metric_name: str,
    rmsd_structure_metrics_config: Optional[str] = None,
    residue_start: int = 1,
    residue_end: int = 0,  # 0 = unset; callers pass the value derived from the CV config
) -> Tuple[List[dict], dict]:
    """Build StructureAnalyzer filter_criteria and basics for the RMSD against node_pdb.

    If rmsd_structure_metrics_config is provided, its basics are used, and the
    superposition residues, RMSD residues and RMSD kind (Cα ``rmsd`` or
    ``all_atom_rmsd``) come from its first RMSD criterion; residues that criterion
    does not give are basics.full_index. Otherwise both residue sets are
    residue_start..residue_end and the RMSD is Cα. Every sampled PDB gets a value;
    the RMSD threshold is applied later, in process_node_occurrence_shuffled.

    Returns (filter_criteria, basics).
    """
    rmsd_type = "rmsd"
    if rmsd_structure_metrics_config:
        metrics_config = load_filter_modes(rmsd_structure_metrics_config)
        basics = metrics_config["basics"]

        full_index = basics.get("full_index", {})
        sup_indices = {
            "start": full_index.get("start", residue_start),
            "end": full_index.get("end", residue_end),
        }
        rmsd_indices = sup_indices.copy()

        # Reuse the first RMSD criterion of the config: its residues and its RMSD kind
        for criterion in metrics_config.get("filter_criteria", []):
            if criterion.get("type") in ("rmsd", "all_atom_rmsd"):
                if "superposition_indices" in criterion:
                    sup_indices = criterion["superposition_indices"]
                if "rmsd_indices" in criterion:
                    rmsd_indices = criterion["rmsd_indices"]
                rmsd_type = criterion["type"]
                break
    else:
        basics = {"full_index": {"start": residue_start, "end": residue_end}}
        sup_indices = {"start": residue_start, "end": residue_end}
        rmsd_indices = sup_indices.copy()

    filter_criteria = [
        {
            "name": rmsd_metric_name,
            "type": rmsd_type,
            "superposition_indices": sup_indices,
            "rmsd_indices": rmsd_indices,
            "ref_pdb": node_pdb,
        }
    ]
    return filter_criteria, basics


def _rmsd_cache_fingerprint(node_pdb: str, sampled_pdbs: List[str]) -> dict:
    """What an RMSD cache depends on: the node PDB content and the sampled pool size."""
    with open(node_pdb, "rb") as f:
        node_md5 = hashlib.md5(f.read()).hexdigest()
    return {
        "node_pdb": os.path.abspath(node_pdb),
        "node_pdb_md5": node_md5,
        "n_sampled_pdbs": len(sampled_pdbs),
    }


def precompute_rmsd(
    node_pdb: str,
    node_name: str,
    sampled_pdbs: List[str],
    output_dir: str,
    residue_start: int,
    residue_end: int,
    rmsd_structure_metrics_config: str = "",
) -> str:
    """Precompute the RMSD of every sampled PDB against one node.

    Uses af_path.utils.structure_analysis.StructureAnalyzer. If
    rmsd_structure_metrics_config is provided, the superposition and RMSD
    residues and the RMSD kind (Cα or all-atom) come from its first RMSD
    criterion; otherwise the Cα RMSD over residue_start/residue_end is used.

    Returns path to the output CSV. Skips if CSV already exists. A
    ``{node_name}.fingerprint.json`` next to the CSV records the node PDB
    md5 and sampled pool size; reusing a cache whose fingerprint differs
    raises ValueError. A cache without a fingerprint file is reused as is.
    """
    rmsd_dir = os.path.join(output_dir, "precomputed_rmsd")
    os.makedirs(rmsd_dir, exist_ok=True)
    csv_path = os.path.join(rmsd_dir, f"{node_name}.csv")
    fingerprint_path = os.path.join(rmsd_dir, f"{node_name}.fingerprint.json")
    fingerprint = _rmsd_cache_fingerprint(node_pdb, sampled_pdbs)

    if os.path.exists(csv_path):
        checked = os.path.exists(fingerprint_path)
        if checked:
            with open(fingerprint_path) as f:
                recorded = json.load(f)
            if (recorded.get("node_pdb_md5") != fingerprint["node_pdb_md5"]
                    or recorded.get("n_sampled_pdbs") != fingerprint["n_sampled_pdbs"]):
                raise ValueError(
                    f"{csv_path} was computed for a different node PDB or sampled pool "
                    f"(recorded {recorded}, now {fingerprint}). "
                    "Move that output_dir aside so the RMSDs are recomputed."
                )
        df = pd.read_csv(csv_path)
        logger.info(
            "Loaded precomputed RMSD for %s: %d structures%s",
            node_name, len(df), "" if checked else " (no fingerprint file, not checked)",
        )
        return csv_path

    metric_name = f"{node_name}_rmsd"
    logger.info(
        "Computing RMSD for %d structures against %s...",
        len(sampled_pdbs), node_name,
    )

    # Build StructureAnalyzer config with this node as reference
    filter_criteria, basics = _build_rmsd_filter_criteria(
        node_pdb=node_pdb,
        rmsd_metric_name=metric_name,
        rmsd_structure_metrics_config=rmsd_structure_metrics_config or None,
        residue_start=residue_start,
        residue_end=residue_end,
    )

    analyzer = StructureAnalyzer()
    results = analyzer.process_pdbs_parallel(
        sampled_pdbs,
        filter_criteria,
        basics,
        plddt_threshold=0,
    )

    rows = []
    for pdb_path, metrics in results.items():
        rmsd_val = metrics.get(metric_name)
        plddt_val = metrics.get("plddt")
        if rmsd_val is not None and not np.isnan(rmsd_val):
            rows.append({
                "PDB": pdb_path,
                "plddt": plddt_val if plddt_val is not None else float("nan"),
                metric_name: rmsd_val,
            })

    if not rows:
        raise ValueError(
            f"No RMSD could be computed for any of the {len(sampled_pdbs)} sampled PDBs "
            f"against {node_name} ({node_pdb}). Check rmsd_structure_metrics_config / "
            "the residue range. Nothing was cached."
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    with open(fingerprint_path, "w") as f:
        json.dump(fingerprint, f, indent=1)
    logger.info("Saved %d RMSD values to %s", len(df), csv_path)

    return csv_path


# ---------------------------------------------------------------------------
# Sequence extraction helpers
# ---------------------------------------------------------------------------

def read_a3m_headers(a3m_path: str) -> List[str]:
    """Read sequence headers from an a3m file, skipping the query."""
    headers = []
    with open(a3m_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                headers.append(line.split()[0][1:])
    return headers[1:]


def read_source_sequences(source_a3m: str) -> Dict[str, str]:
    """Read all sequences from the source MSA file."""
    sequences = {}
    current_header = None
    current_seq: list = []
    with open(source_a3m) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if current_header is not None:
                    sequences[current_header] = "".join(current_seq)
                current_header = line.split()[0][1:]
                current_seq = []
            elif current_header is not None:
                current_seq.append(
                    "".join(c for c in line if not c.islower())
                )
    if current_header is not None:
        sequences[current_header] = "".join(current_seq)
    return sequences


def write_msa(
    output_path: str,
    query_header: str,
    query_seq: str,
    headers: Sequence[str],
    sequences: Dict[str, str],
) -> None:
    """Write an a3m with the query first, then each header in order.

    Headers equal to the query or missing from ``sequences`` are skipped.
    """
    with open(output_path, "w") as f:
        f.write(f">{query_header}\n{query_seq}\n")
        for h in headers:
            if h != query_header and h in sequences:
                f.write(f">{h}\n{sequences[h]}\n")


def _group_a3m_headers(pdb_path: str, cache: Optional[dict]) -> Optional[List[str]]:
    """Headers of a sampled PDB's group a3m (None if it has none); read once per cache."""
    if cache is not None and pdb_path in cache:
        return cache[pdb_path]
    # Only sampled group predictions vote; purified (pure_sequences/shuffle) predictions have none.
    a3m = group_a3m_path(pdb_path) if os.path.basename(pdb_path).startswith("group_") else None
    headers = read_a3m_headers(a3m) if a3m is not None and os.path.exists(a3m) else None
    if cache is not None:
        cache[pdb_path] = headers
    return headers


# ---------------------------------------------------------------------------
# Per-node MSA purification (voting)
# ---------------------------------------------------------------------------

def process_node_occurrence_shuffled(
    node_name: str,
    rmsd_csv: str,
    rmsd_threshold: float,
    max_structures: int,
    sequence_pool_size: int,
    sequences_per_shuffle: int,
    num_shuffles: int,
    source_sequences: Dict[str, str],
    output_dir: str,
    random_seed: int = 0,
    a3m_header_cache: Optional[Dict[str, Optional[List[str]]]] = None,
) -> dict:
    """Per-node MSA purification with shuffled MSA sampling.

    Writes `num_shuffles` files named pure_sequences_shuffle_{NN}.a3m.
    The (at most `max_structures`) lowest-RMSD structures below `rmsd_threshold`
    vote with the headers of their group a3m. The `sequence_pool_size` most
    frequent headers, minus any absent from `source_sequences`, form the pool.
    Each file contains the query sequence plus `sequences_per_shuffle` sequences
    (reduced to the pool size if the pool is smaller) drawn at random without
    replacement from that pool.

    Also writes `random_seeds.tsv` with the per-shuffle random seed.
    Raises ValueError if none of the voted headers is in source_sequences.
    `a3m_header_cache`, if given, is a dict shared across nodes that maps a sampled
    PDB path to its group a3m headers, so each a3m is read once per run.
    """
    seq_dir = os.path.join(output_dir, "node_sequences", node_name)
    os.makedirs(seq_dir, exist_ok=True)

    df = pd.read_csv(rmsd_csv)
    rmsd_col = [c for c in df.columns if "rmsd" in c.lower()][0]
    df = df.sort_values(rmsd_col).reset_index(drop=True)
    df_filtered = df[df[rmsd_col] < rmsd_threshold].head(max_structures)
    n_below = int((df[rmsd_col] < rmsd_threshold).sum())
    n_selected = len(df_filtered)

    if n_selected == 0:
        logger.warning("%s: 0 structures below %.1fÅ threshold", node_name, rmsd_threshold)
        return {"node": node_name, "n_below_threshold": n_below, "n_selected": 0,
                "n_unique_sequences": 0, "n_output_sequences": 0}

    seq_counter: collections.Counter = collections.Counter()
    n_missing_a3m = 0
    for pdb_path in df_filtered["PDB"]:
        headers = _group_a3m_headers(pdb_path, a3m_header_cache)
        if headers is None:
            n_missing_a3m += 1
            continue
        seq_counter.update(headers)
    if n_missing_a3m:
        logger.warning(
            "%s: %d of %d selected structures have no group .a3m; they did not vote",
            node_name, n_missing_a3m, n_selected,
        )

    pool_headers = [h for h, _ in seq_counter.most_common(sequence_pool_size)]
    n_unique = len(seq_counter)
    if not pool_headers:
        logger.warning("%s: no sequences found after voting", node_name)
        return {"node": node_name, "n_below_threshold": n_below, "n_selected": n_selected,
                "n_unique_sequences": 0, "n_output_sequences": 0}

    available = [h for h in pool_headers if h in source_sequences]
    if not available:
        raise ValueError(
            f"{node_name}: none of the {len(pool_headers)} voted sequence headers is in "
            "the source MSA; check that source_a3m is the MSA used for sampling enrichment."
        )
    if len(available) < sequences_per_shuffle:
        logger.warning(
            "%s: only %d of %d pool headers have source sequences; "
            "reducing shuffle size to %d",
            node_name, len(available), len(pool_headers), len(available),
        )
        sequences_per_shuffle = len(available)

    query_header = next(iter(source_sequences))

    rng = random.Random(random_seed)
    seeds_table = []
    for shuffle_idx in range(1, num_shuffles + 1):
        shuffle_seed = rng.randint(1, 2**31 - 1)
        shuffle_rng = random.Random(shuffle_seed)
        sampled = shuffle_rng.sample(available, sequences_per_shuffle)
        a3m_path = os.path.join(seq_dir, f"pure_sequences_shuffle_{shuffle_idx:02d}.a3m")
        write_msa(a3m_path, query_header, source_sequences[query_header], sampled, source_sequences)
        seeds_table.append({"shuffle": shuffle_idx, "seed": shuffle_seed,
                            "a3m": os.path.basename(a3m_path)})

    seeds_tsv = os.path.join(seq_dir, "random_seeds.tsv")
    pd.DataFrame(seeds_table).to_csv(seeds_tsv, sep="\t", index=False)

    logger.info(
        "%s: wrote %d shuffled a3m files (pool=%d, per_shuffle=%d)",
        node_name, num_shuffles, len(available), sequences_per_shuffle,
    )

    return {
        "node": node_name,
        "n_below_threshold": n_below,
        "n_selected": n_selected,
        "n_unique_sequences": n_unique,
        "n_shuffles": num_shuffles,
        "n_output_sequences": sequences_per_shuffle,
    }
