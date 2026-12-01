"""Shared CV (collective variable) utilities used across pipeline steps.

Provides functions to extract CV names from the structure_metrics_config JSON
and to compute CV values for a PDB file using StructureAnalyzer.
"""

import json
import os
import tempfile
from typing import List, Tuple

from .logging_utils import get_logger
from .structure_analysis import StructureAnalyzer, load_filter_modes

logger = get_logger(__name__)


def load_cv_names(structure_metrics_config: str) -> List[str]:
    """Extract CV names from a structure_metrics_config JSON file.

    Reads ``filter_criteria[i]["name"]`` entries (and optional
    ``composite_metrics[i]["name"]``).

    Args:
        structure_metrics_config: Path to the JSON file.

    Returns:
        List of CV name strings, e.g. ``["cv1", "cv2"]``.
    """
    with open(structure_metrics_config, "r") as f:
        config = json.load(f)

    names = [c["name"] for c in config.get("filter_criteria", [])]

    for c in config.get("composite_metrics", []):
        names.append(c["name"])

    return names


def load_residue_range(structure_metrics_config: str) -> Tuple[int, int]:
    """Return ``basics.full_index`` (start, end) from a structure_metrics_config JSON file."""
    with open(structure_metrics_config, "r") as f:
        config = json.load(f)

    full_index = config.get("basics", {}).get("full_index") or {}
    if "start" not in full_index or "end" not in full_index:
        raise ValueError(
            f"structure_metrics_config '{structure_metrics_config}' is missing "
            f"basics.full_index.start and/or basics.full_index.end"
        )
    return full_index["start"], full_index["end"]


def _extract_first_chain(pdb_path: str) -> str:
    """Extract the first chain from a multi-chain PDB into a temp file.

    Returns path to the single-chain temp PDB. Caller is responsible
    for cleanup. Returns the original path if already single-chain.
    """
    import Bio.PDB

    parser = Bio.PDB.PDBParser(QUIET=True)
    struct = parser.get_structure("check", pdb_path)
    chains = list(struct.get_chains())

    if len(chains) <= 1:
        return pdb_path

    first_chain_id = chains[0].id
    logger.info(
        "Multi-chain PDB detected (%d chains), extracting chain %s from %s",
        len(chains), first_chain_id, pdb_path,
    )

    class _ChainSelect(Bio.PDB.Select):
        def accept_chain(self, chain):
            return chain.id == first_chain_id

    fd, tmp_path = tempfile.mkstemp(suffix=".pdb")
    os.close(fd)
    io = Bio.PDB.PDBIO()
    io.set_structure(struct)
    io.save(tmp_path, _ChainSelect())
    return tmp_path


def compute_cv_values(
    pdb_path: str, structure_metrics_config: str
) -> dict[str, float]:
    """Compute CV values for a single PDB file.

    Uses ``StructureAnalyzer`` with the given config to extract all metrics
    (distances, angles, dihedrals, RMSDs, pLDDT, ...) from the PDB. Automatically extracts the
    first chain from multi-chain PDB files (e.g. PDB bank structures).

    Args:
        pdb_path: Path to the PDB file.
        structure_metrics_config: Path to the structure_metrics_config JSON.

    Returns:
        Dict mapping metric names to values,
        e.g. ``{"cv1": 73.77, "cv2": 146.22, "plddt": 95.3}``.

    Raises:
        ValueError: If StructureAnalyzer returns no results for the PDB, or a CV
            could not be computed.
    """
    metrics_config = load_filter_modes(structure_metrics_config)
    filter_criteria = metrics_config["filter_criteria"]
    basics = metrics_config["basics"]
    composite_metrics = metrics_config.get("composite_metrics", None)

    # Handle multi-chain PDBs (e.g. raw PDB bank files)
    analysis_path = _extract_first_chain(pdb_path)
    tmp_created = analysis_path != pdb_path

    try:
        analyzer = StructureAnalyzer()
        results = analyzer.process_pdbs_parallel(
            [analysis_path],
            filter_criteria,
            basics,
            plddt_threshold=0,
            composite_metrics=composite_metrics,
        )
    finally:
        if tmp_created and os.path.exists(analysis_path):
            os.unlink(analysis_path)

    if not results:
        raise ValueError(
            f"StructureAnalyzer returned no results for {pdb_path}"
        )

    row = next(iter(results.values()))
    cv_names = load_cv_names(structure_metrics_config)

    cv_values = {}
    for name in cv_names:
        if name in row:
            if row[name] is None:
                raise ValueError(
                    f"CV {name!r} could not be computed for {pdb_path} "
                    f"(missing residue, atom or chain; see the log above)"
                )
            cv_values[name] = float(row[name])

    if "plddt" in row:
        cv_values["plddt"] = float(row["plddt"])

    logger.info(
        "Computed CVs for %s: %s",
        pdb_path,
        ", ".join(f"{k}={v:.2f}" for k, v in cv_values.items()),
    )
    return cv_values
