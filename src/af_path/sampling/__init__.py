"""MSA Subsampling & Targeted Enrichment pipeline."""

from .config import load_config
from .pipeline import TargetedEnrichmentPipeline

__all__ = [
    "load_config",
    "TargetedEnrichmentPipeline",
]
