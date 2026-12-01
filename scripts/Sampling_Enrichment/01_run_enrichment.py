#!/usr/bin/env python3
"""Run the Targeted Sampling Enrichment pipeline (Step 1).

Reads the source MSA, target PDBs and CV definition named in the sampling
config. Runs rounds of MSA subsampling + ColabFold prediction, enriching toward
each target by CA-RMSD, and writes per-round folders plus
final/all_metrics.csv and final/all_metrics_with_ref.csv under the config's
general.output_dir. Node selection reads the latter.

Usage:
    python scripts/Sampling_Enrichment/01_run_enrichment.py configs/<protein>/<variant>/sampling_config.yaml
"""
import argparse

from af_path.sampling import TargetedEnrichmentPipeline, load_config


def main():
    parser = argparse.ArgumentParser(
        description="Targeted Sampling Enrichment Pipeline"
    )
    parser.add_argument("config", help="Path to YAML configuration file")
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = TargetedEnrichmentPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
