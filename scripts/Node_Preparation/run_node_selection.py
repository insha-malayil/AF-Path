#!/usr/bin/env python3
"""Run the Node Selection pipeline.

Four phases:
  1. Directed node selection: pick node positions from the sampling pool
  2. Per-node MSA purification (with ColabFold per node)
  3. Sequence-space interpolation (hybrid MSAs between nodes)
  4. Final node replacement: replace each intermediate node with the closest
     purified/hybrid prediction

Reads the Sampling Enrichment metrics CSV and source MSA named in the path
config. Writes initial_nodes/, msa_purification/, hybrid_msa_enrichment/ and
selected_nodes/ (nodes.csv plus the node PDBs in structures/) under the config's
output_dir. Phases 2 and 3 submit ColabFold jobs through
slurm/per_node_colabfold.sh, so run this on a SLURM login or batch node
(see slurm/run_node_selection.sh).

Usage:
  python scripts/Node_Preparation/run_node_selection.py configs/<protein>/<variant>/<path>.yaml
"""
import argparse

from af_path.nodes import PhasedVGPipeline, load_phased_vg_config


def main():
    parser = argparse.ArgumentParser(
        description="Node Selection Pipeline (directed node selection)"
    )
    parser.add_argument("config", help="Path to YAML configuration file")
    args = parser.parse_args()

    config = load_phased_vg_config(args.config)
    pipeline = PhasedVGPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
