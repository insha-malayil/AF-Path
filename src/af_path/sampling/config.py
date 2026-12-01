"""Configuration module for the Sampling Enrichment pipeline.

Selection is based on CA-atom RMSD to target PDB structures. Convergence is
reached when the minimum RMSD to a target falls below the configured threshold
or the mean RMSD plateaus (see ConvergenceConfig).
"""

import yaml
from dataclasses import dataclass, field
from typing import List, Optional

from ..utils.logging_utils import get_logger
from ..utils.metrics import load_residue_range

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GeneralConfig:
    """General configuration options."""
    msa_input: str
    output_dir: str
    structure_metrics_config: str
    coverage_threshold: float = 0.7
    n_jobs: Optional[int] = None  # CPU workers for structure analysis and RMSD scoring; None = $SLURM_CPUS_PER_TASK, else 4


@dataclass
class SamplingConfig:
    """MSA subsampling parameters."""
    num_sequences_N: int = 1000
    group_size_m: int = 50
    num_shuffles: int = 1
    seed: Optional[int] = None  # seeds the MSA subsampling/shuffles; None = unseeded


@dataclass
class PredictionConfig:
    """Structure prediction parameters."""
    cuda_devices: str = "0"
    num_models: int = 1
    num_seeds: int = 1
    num_recycle: int = 3
    random_seed: Optional[int] = 42


@dataclass
class TargetState:
    """A known experimental target state defined by a reference PDB."""
    name: str
    pdb_path: str


@dataclass
class ConvergenceConfig:
    """Convergence criteria for enrichment stopping.

    Stops when EITHER condition is met (but never before ``min_rounds``):
      1. min RMSD falls below rmsd_threshold, OR
      2. mean RMSD changes by less than mean_rmsd_delta (in absolute value)
         between consecutive rounds, for stable_rounds consecutive rounds
         (plateau detection).

    ``min_rounds`` enforces a hard floor on completed rounds per target: no
    convergence break fires until at least this many rounds have run. Default
    0 = no floor (may converge as early as round 1).
    """
    rmsd_threshold: float = 1.5
    mean_rmsd_delta: float = 0.1
    stable_rounds: int = 2
    min_rounds: int = 0


@dataclass
class EnrichmentConfig:
    """Parameters for RMSD-based targeted enrichment."""
    max_rounds: int = 10
    selection_percentile: int = 20
    targets: List[TargetState] = field(default_factory=list)
    convergence: ConvergenceConfig = field(default_factory=ConvergenceConfig)


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    general: GeneralConfig
    sampling: SamplingConfig
    prediction: PredictionConfig
    enrichment: EnrichmentConfig
    residue_start: int = 1
    residue_end: int = 0  # 0 = unset; both filled by load_config from structure_metrics_config


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(yaml_path: str) -> PipelineConfig:
    """Load pipeline config from YAML.

    Auto-derives residue range from structure_metrics_config JSON.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        A fully-constructed PipelineConfig.
    """
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)

    general = GeneralConfig(**raw.get("general", {}))
    sampling = SamplingConfig(**raw.get("sampling", {}))
    prediction = PredictionConfig(**raw.get("prediction", {}))

    enrich_raw = raw.pop("enrichment", {})
    targets_raw = enrich_raw.pop("targets", [])
    targets = [
        TargetState(name=t["name"], pdb_path=t["pdb_path"])
        for t in targets_raw
    ]

    conv_raw = enrich_raw.pop("convergence", {})
    convergence = ConvergenceConfig(**conv_raw)

    enrichment = EnrichmentConfig(
        **enrich_raw,
        targets=targets,
        convergence=convergence,
    )

    residue_start, residue_end = load_residue_range(general.structure_metrics_config)

    config = PipelineConfig(
        general=general,
        sampling=sampling,
        prediction=prediction,
        enrichment=enrichment,
        residue_start=residue_start,
        residue_end=residue_end,
    )

    for target in config.enrichment.targets:
        logger.info("Target '%s': PDB=%s", target.name, target.pdb_path)

    logger.info("Residue range: %d-%d", config.residue_start, config.residue_end)
    conv = config.enrichment.convergence
    logger.info(
        "Convergence: rmsd_threshold=%.2f A, mean_rmsd_delta=%.4f A, "
        "stable_rounds=%d, min_rounds=%d",
        conv.rmsd_threshold, conv.mean_rmsd_delta, conv.stable_rounds, conv.min_rounds,
    )

    return config
