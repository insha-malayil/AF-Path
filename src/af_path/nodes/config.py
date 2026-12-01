"""Configuration for the Node Preparation pipeline (Step 2)."""

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml

from ..utils.logging_utils import get_logger
from ..utils.metrics import load_residue_range

logger = get_logger(__name__)

CV_SCALING_MODES = ("endpoint_span",)
# Phases 3-4 CV distances: "range" divides each CV difference by that CV's range over the
# sampling pool; "none" leaves every CV in its native units (all ranges = 1.0).
CV_NORMALISATION_MODES = ("range", "none")
DEFAULT_RING_WIDTH = (0.85, 1.15)

# Top-level sections that belong to other stages (SMwST, umbrella sampling, linear
# morph, MD temperature); the node-selection loader accepts them without reading them.
SHARED_STAGE_KEYS = frozenset(
    {"description", "cv", "prep", "smwst", "umbrella_sampling", "ligand", "slurm", "linear_morph", "md"}
)

# Top-level keys read by load_phased_vg_config
NODE_CONFIG_KEYS = frozenset({
    "path_name", "output_dir", "sampling_dir", "metrics_csv", "source_a3m", "system",
    "cv_source", "structure_metrics_config", "cv_columns", "pca", "endpoint_A", "endpoint_B",
    "node_selection", "node_voting", "post_voting", "gap_analysis", "hybrid_msa",
    "node_replacement", "n_jobs",
})


def node_dir_name(node_idx, node_label) -> str:
    """Name used for a node's directories and files: ``node_<idx:02d>_<label>``."""
    return f"node_{int(node_idx):02d}_{node_label}"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class EndpointConfig:
    """A known endpoint PDB structure."""
    pdb_path: str
    cv_values: Dict[str, float] = field(default_factory=dict)


@dataclass
class NodeVotingConfig:
    """Parameters for per-node MSA purification (node voting)."""
    rmsd_threshold: float = 1.0
    max_structures: int = 2000
    top_k: int = 16
    rmsd_structure_metrics_config: str = ""
    # Sequence pool / shuffle parameters
    sequence_pool_size: int = 30
    sequences_per_shuffle: int = 16
    num_shuffles: int = 6


@dataclass
class PostVotingConfig:
    """Parameters for post-voting ColabFold prediction."""
    num_models: int = 5
    num_seeds: int = 1
    num_recycle: int = 3


@dataclass
class HybridMSAConfig:
    """Parameters for hybrid MSA generation."""
    enabled: bool = True
    num_shuffles: int = 3
    ratios: Tuple[float, ...] = (0.333, 0.667)
    seed_base: int = 42  # shuffle seeds of a pair's MSAs come from random.Random(seed_base + first node index)
    num_models: int = 5
    num_seeds: int = 1
    num_recycle: int = 3


@dataclass
class PCAConfig:
    """Parameters for PCA-based CV computation."""
    reference_pdb: str = ""
    n_components: int = 2
    n_ca: int = 0  # 0 = auto-detect from reference PDB


# ---------------------------------------------------------------------------
# Endpoint lookup from Step 1 CSV
# ---------------------------------------------------------------------------

def _lookup_endpoint_from_csv(
    csv_path: str, target_name: str,
) -> EndpointConfig:
    """Look up endpoint PDB path and CV values from Step 1 reference rows.

    Reference rows have round_num == -1. Matches the 'target' column
    against target_name.
    """
    df = pd.read_csv(csv_path)
    ref_rows = df[df["round_num"] == -1]

    if ref_rows.empty:
        raise ValueError(
            f"No reference rows (round_num=-1) found in {csv_path}"
        )

    match = ref_rows[ref_rows["target"] == target_name]
    if match.empty:
        available = ref_rows["target"].unique().tolist()
        raise ValueError(
            f"Endpoint '{target_name}' not found in reference rows. "
            f"Available targets: {available}"
        )

    row = match.iloc[0]
    pdb_path = row["PDB"]

    # CV values: every numeric column except bookkeeping ones (plddt included)
    skip_cols = {"PDB", "seq_count", "target", "round_num"}
    cv_values = {}
    for col in row.index:
        if col not in skip_cols and pd.notna(row[col]):
            try:
                cv_values[col] = float(row[col])
            except (ValueError, TypeError):
                pass

    logger.info(
        "Endpoint '%s': PDB=%s, CVs=%s",
        target_name, pdb_path,
        ", ".join(f"{k}={v:.2f}" for k, v in cv_values.items()),
    )
    return EndpointConfig(pdb_path=pdb_path, cv_values=cv_values)


def _endpoint_target(ep_raw, label: str) -> str:
    """Target name from an endpoint entry: a plain name or a mapping with 'target'."""
    if isinstance(ep_raw, dict):
        if "target" not in ep_raw:
            raise ValueError(
                f"{label} must be a target name or a mapping with a 'target' key; "
                f"got {ep_raw!r}"
            )
        return ep_raw["target"]
    return ep_raw


# ---------------------------------------------------------------------------
# Node selection pipeline config (four phases)
# ---------------------------------------------------------------------------

@dataclass
class GapAnalysisConfig:
    """Parameters for detecting CV-space gaps between purified nodes."""
    threshold_k: float = 1.0
    min_purified_plddt: float = 70.0
    # Drift detection parameters
    drift_threshold_k: float = 1.0
    cluster_representative: str = "mean"


@dataclass
class NodeReplacementConfig:
    """Parameters for Phase 4 final node replacement."""
    plddt_threshold: float = 90.0
    uniqueness: bool = True
    same_cluster_tiebreak: float = 0.005


NODE_SELECTION_KEYS = frozenset(
    {"num_intermediate_nodes", "plddt_threshold", "density_top_k", "ring_width", "cv_scaling",
     "cv_normalisation"}
)


@dataclass
class PhasedVGConfig:
    """Configuration for the node selection pipeline.

    Phases:
      1. Directed node selection: node positions from the sampling pool
         (num_intermediate_nodes intermediates)
      2. Per-node MSA purification (voting + ColabFold)
      3. Sequence-space interpolation (CV gaps filled with hybrid MSAs)
      4. Final node replacement: each position swapped for the closest
         prediction in CV space (pLDDT tiebreak, uniqueness enforced), drawn
         from the pLDDT-filtered purified + hybrid pool. Endpoints are kept as
         the endpoint_A / endpoint_B reference PDBs.

    cv_normalisation sets the CV distance used in phases 3 and 4: "range"
    (default) divides each CV difference by that CV's range over the sampling
    pool; "none" uses native CV units.

    residue_start / residue_end give the residue range for the voting RMSD;
    residue_end = 0 means unset. The loader fills them from
    structure_metrics_config full_index, or the pipeline from the PCA provider.
    """
    # Identity
    path_name: str
    output_dir: str

    # Inputs
    metrics_csv: str
    source_a3m: str
    sampling_dir: str

    # System
    ref_open_pdb: str
    n_ca: int

    # CV definition
    cv_source: str = "structure_metrics"
    structure_metrics_config: str = ""
    cv_columns: List[str] = field(default_factory=list)
    pca: PCAConfig = field(default_factory=PCAConfig)

    # Endpoints
    endpoint_A: EndpointConfig = field(default_factory=lambda: EndpointConfig(pdb_path=""))
    endpoint_B: EndpointConfig = field(default_factory=lambda: EndpointConfig(pdb_path=""))

    # Phase 1: node selection
    num_intermediate_nodes: int = 23
    vg_plddt_threshold: float = 85.0
    density_top_k: int = 5
    ring_width: Tuple[float, float] = DEFAULT_RING_WIDTH
    cv_scaling: Optional[str] = None
    # Phases 3-4: CV distance scaling, one of CV_NORMALISATION_MODES
    cv_normalisation: str = "range"

    # Phase 2: purification
    node_voting: NodeVotingConfig = field(default_factory=NodeVotingConfig)
    post_voting: PostVotingConfig = field(default_factory=PostVotingConfig)
    residue_start: int = 1
    residue_end: int = 0

    # Phase 3: sequence-space interpolation
    gap_analysis: GapAnalysisConfig = field(default_factory=GapAnalysisConfig)
    hybrid_msa: HybridMSAConfig = field(default_factory=HybridMSAConfig)

    # Final node replacement (Phase 4)
    node_replacement: NodeReplacementConfig = field(default_factory=NodeReplacementConfig)

    # Runtime
    n_jobs: int = -1


# Scalar defaults of PhasedVGConfig, so the loader never repeats a literal
_DEFAULTS = {
    f.name: f.default for f in dataclasses.fields(PhasedVGConfig)
    if f.default is not dataclasses.MISSING
}


def _build_section(cls, raw: Optional[dict], section: str):
    """Build a config-section dataclass. A null or missing section gives the defaults;
    an unknown key raises ValueError."""
    raw = raw or {}
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(
            f"Unknown {section} key(s) {unknown}; valid keys: {sorted(known)}"
        )
    return cls(**raw)


def load_phased_vg_config(yaml_path: str) -> PhasedVGConfig:
    """Load the node-selection config from YAML.

    Unknown top-level keys and unknown keys inside a section raise ValueError.
    Sections that belong to other stages (SHARED_STAGE_KEYS) are accepted and not read.
    """
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)

    unknown_top = sorted(set(raw) - NODE_CONFIG_KEYS - SHARED_STAGE_KEYS)
    if unknown_top:
        raise ValueError(f"Unknown top-level config key(s) {unknown_top} in {yaml_path}")

    # Resolve metrics CSV
    sampling_dir = raw.pop("sampling_dir")
    metrics_csv = raw.pop("metrics_csv", None)
    if metrics_csv is None:
        metrics_csv = os.path.join(sampling_dir, "final", "all_metrics_with_ref.csv")
    if not os.path.isfile(metrics_csv):
        raise FileNotFoundError(
            f"Metrics CSV not found: {metrics_csv}. Run Step 1 first."
        )

    # System refs
    system = raw.pop("system", {})
    ref_open = system.get("ref_open", "")
    # 0 = auto-detect the Ca count from ref_open at load time (see
    # selection_algorithm.load_ca_coords). Node selection only: SMwST and umbrella
    # sampling read system.n_residues separately.
    n_ca = system.get("n_residues", 0)
    if n_ca is None:
        # null = not set yet; raise here, before Phase 1 runs.
        raise ValueError(
            f"system.n_residues is null in {yaml_path}: set it to the number of protein "
            f"residues (or 0 to auto-detect the CA count for node selection only)"
        )

    # CV definition
    cv_source = raw.pop("cv_source", _DEFAULTS["cv_source"])
    structure_metrics_config = raw.pop("structure_metrics_config", "")
    cv_columns = raw.pop("cv_columns", [])

    # Sections (validated before any endpoint CVs are computed)
    pca_config = _build_section(PCAConfig, raw.pop("pca", None), "pca")
    node_voting = _build_section(NodeVotingConfig, raw.pop("node_voting", None), "node_voting")
    post_voting = _build_section(PostVotingConfig, raw.pop("post_voting", None), "post_voting")
    gap_analysis = _build_section(GapAnalysisConfig, raw.pop("gap_analysis", None), "gap_analysis")
    hybrid_msa = _build_section(HybridMSAConfig, raw.pop("hybrid_msa", None), "hybrid_msa")
    node_replacement = _build_section(
        NodeReplacementConfig, raw.pop("node_replacement", None), "node_replacement",
    )

    ns_raw = raw.pop("node_selection", None) or {}
    unknown_ns = sorted(set(ns_raw) - NODE_SELECTION_KEYS)
    if unknown_ns:
        raise ValueError(
            f"Unknown node_selection key(s) {unknown_ns}; valid keys: {sorted(NODE_SELECTION_KEYS)}"
        )

    # Ring width: list in YAML, tuple internally
    ring_width_raw = ns_raw.get("ring_width", _DEFAULTS["ring_width"])
    ring_width = (float(ring_width_raw[0]), float(ring_width_raw[1]))

    cv_scaling = ns_raw.get("cv_scaling")
    if cv_scaling is not None and cv_scaling not in CV_SCALING_MODES:
        raise ValueError(
            f"node_selection.cv_scaling must be one of {CV_SCALING_MODES} or omitted; "
            f"got {cv_scaling!r}"
        )

    cv_normalisation = ns_raw.get("cv_normalisation", _DEFAULTS["cv_normalisation"])
    if cv_normalisation not in CV_NORMALISATION_MODES:
        raise ValueError(
            f"node_selection.cv_normalisation must be one of {CV_NORMALISATION_MODES}; "
            f"got {cv_normalisation!r}"
        )

    # Endpoints
    ep_a_raw = raw.pop("endpoint_A")
    ep_b_raw = raw.pop("endpoint_B")
    endpoint_A = _lookup_endpoint_from_csv(
        metrics_csv, _endpoint_target(ep_a_raw, "endpoint_A"),
    )
    endpoint_B = _lookup_endpoint_from_csv(
        metrics_csv, _endpoint_target(ep_b_raw, "endpoint_B"),
    )

    # Endpoint CVs missing from the reference rows are computed by the pipeline
    # (PhasedVGPipeline._fill_endpoint_cvs), once its CV provider exists.
    if cv_source == "structure_metrics" and structure_metrics_config:
        residue_start, residue_end = load_residue_range(structure_metrics_config)
    else:
        residue_start, residue_end = 1, 0

    config = PhasedVGConfig(
        path_name=raw.pop("path_name", ""),
        output_dir=raw.pop("output_dir"),
        metrics_csv=metrics_csv,
        source_a3m=raw.pop("source_a3m"),
        sampling_dir=sampling_dir,
        ref_open_pdb=ref_open,
        n_ca=n_ca,
        cv_source=cv_source,
        structure_metrics_config=structure_metrics_config,
        cv_columns=cv_columns,
        pca=pca_config,
        endpoint_A=endpoint_A,
        endpoint_B=endpoint_B,
        num_intermediate_nodes=ns_raw.get("num_intermediate_nodes", _DEFAULTS["num_intermediate_nodes"]),
        vg_plddt_threshold=ns_raw.get("plddt_threshold", _DEFAULTS["vg_plddt_threshold"]),
        density_top_k=ns_raw.get("density_top_k", _DEFAULTS["density_top_k"]),
        ring_width=ring_width,
        cv_scaling=cv_scaling,
        cv_normalisation=cv_normalisation,
        node_voting=node_voting,
        post_voting=post_voting,
        residue_start=residue_start,
        residue_end=residue_end,
        gap_analysis=gap_analysis,
        hybrid_msa=hybrid_msa,
        node_replacement=node_replacement,
        n_jobs=raw.pop("n_jobs", _DEFAULTS["n_jobs"]),
    )
    return config
