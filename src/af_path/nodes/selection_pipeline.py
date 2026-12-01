"""Node selection pipeline: directed node selection -> per-node MSA purification ->
sequence-space interpolation -> final node replacement.

Four-phase approach to node selection:
  Phase 1: Directed node selection picks the intermediate positions
  Phase 2: Per-node MSA purification of each position (RMSD precompute, voting, ColabFold)
  Phase 3: Sequence-space interpolation: detect CV-space gaps, fill with hybrid MSAs
  Phase 4: Final node replacement: replace each intermediate with closest prediction in
           CV space (pLDDT tiebreak, uniqueness enforced), drawn from the
           pLDDT-filtered purified + hybrid pool.

The CV distance of phases 3 and 4 divides each CV difference by that CV's
range over the sampling pool (config cv_normalisation "range", the default)
or uses native CV units ("none"); see _compute_cv_ranges.
"""

import dataclasses
import os
import shutil
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from ..utils.cv_provider import CVProvider, create_cv_provider
from ..utils.logging_utils import get_logger, setup_logger
from ..utils.structure_analysis import StructureAnalyzer

from .config import EndpointConfig, PhasedVGConfig, node_dir_name
from .gap_analysis import compute_cluster_representative_cvs, detect_cv_gaps
from .node_replacement import parse_purified_cluster_idx, replace_nodes_by_closest_cv
from .hybrid_msa import (
    analyze_hybrid_structures,
    generate_hybrid_msas,
    run_hybrid_predictions,
)
from .node_voting import (
    collect_sampled_pdbs,
    precompute_rmsd,
    process_node_occurrence_shuffled,
    read_source_sequences,
)
from .plotting import (
    plot_landscape_with_path,
    plot_prediction_scatter,
)
from .post_voting import (
    analyze_predictions_shuffled,
    collect_node_shuffled_a3ms,
    generate_comparison_summary,
    run_predictions,
    setup_prediction_dirs_shuffled,
)
from .selection_algorithm import run_vector_greedy_node_selection

logger = get_logger(__name__)

# Voting shuffle seed for node i is VOTING_SEED_BASE + i (deterministic per node)
VOTING_SEED_BASE = 42
# Path-quality report flags consecutive replaced nodes further apart than this (Å)
CA_RMSD_WARN_ANGSTROM = 3.0


class PhasedVGPipeline:
    """Orchestrates the 4-phase node selection pipeline."""

    def __init__(self, config: PhasedVGConfig) -> None:
        self.config = config

        os.makedirs(config.output_dir, exist_ok=True)
        log_path = os.path.join(config.output_dir, "pipeline.log")
        setup_logger("af_path", log_file=log_path)

        # Create CV provider
        pca_dict = None
        if config.cv_source == "pca":
            pca_dict = dataclasses.asdict(config.pca)

        self.cv_provider: CVProvider = create_cv_provider(
            cv_source=config.cv_source,
            structure_metrics_config=config.structure_metrics_config or None,
            pca_config=pca_dict,
            cache_dir=config.output_dir,
        )
        self.cv_names = (
            config.cv_columns
            if config.cv_columns
            else self.cv_provider.cv_names
        )

        # PCA: fit on sampled structures before any CV is computed
        if config.cv_source == "pca":
            self._fit_pca_provider()
            if config.residue_end == 0:
                config.residue_start, config.residue_end = (
                    self.cv_provider.residue_range
                )
        self._fill_endpoint_cvs()

        # Axis labels for plots
        self.axis_labels = {
            cv: self.cv_provider.axis_label(cv) for cv in self.cv_names
        }

        # Save config snapshot
        config_snapshot = os.path.join(config.output_dir, "config_snapshot.yaml")
        with open(config_snapshot, "w") as f:
            yaml.dump(dataclasses.asdict(config), f, default_flow_style=False)

        self._log_config_summary()
        logger.info("CV names: %s", self.cv_names)
        logger.info("Output dir: %s", config.output_dir)

    def _fit_pca_provider(self) -> None:
        """Fit PCA model on sampled structures."""
        cfg = self.config
        pdb_files = collect_sampled_pdbs(cfg.sampling_dir)
        if not pdb_files:
            raise FileNotFoundError(
                f"No PDB files found in {cfg.sampling_dir} for PCA fitting"
            )
        logger.info("Fitting PCA on %d structures", len(pdb_files))
        self.cv_provider.fit(pdb_files)

    def _endpoints(self) -> Tuple[Tuple[str, EndpointConfig], ...]:
        """(label, endpoint) for endpoints A and B."""
        return (("A", self.config.endpoint_A), ("B", self.config.endpoint_B))

    def _fill_endpoint_cvs(self) -> None:
        """Compute endpoint CVs that the Step 1 reference rows lack.

        Every CV of the provider missing from an endpoint is computed from its PDB
        (for PCA, after the model is fitted); pLDDT is taken from the same
        computation when the endpoint has none.
        """
        for _, ep in self._endpoints():
            missing = [cv for cv in self.cv_provider.cv_names if cv not in ep.cv_values]
            if not missing:
                continue
            computed = self.cv_provider.compute_single(ep.pdb_path)
            for cv in missing:
                if cv in computed:
                    ep.cv_values[cv] = computed[cv]
            if "plddt" not in ep.cv_values and "plddt" in computed:
                ep.cv_values["plddt"] = computed["plddt"]

    def _log_config_summary(self) -> None:
        """Log the path, endpoints and node-selection settings to pipeline.log."""
        cfg = self.config
        logger.info("Node selection pipeline initialized: %s", cfg.path_name)
        for label, ep in self._endpoints():
            logger.info(
                "Endpoint %s: %s (%s)", label, ep.pdb_path,
                ", ".join(f"{k}={v:.2f}" for k, v in ep.cv_values.items()),
            )
        logger.info(
            "Node selection: %d intermediates, ring_width=%s, cv_scaling=%s, "
            "cv_normalisation=%s, replacement pLDDT>=%.1f",
            cfg.num_intermediate_nodes, cfg.ring_width, cfg.cv_scaling,
            cfg.cv_normalisation, cfg.node_replacement.plddt_threshold,
        )

    def _endpoint_cvs_for_plot(self) -> Dict[str, Dict[str, float]]:
        """Endpoint CV values keyed as the plotting functions expect (pLDDT excluded)."""
        return {
            f"endpoint_{label}": {k: v for k, v in ep.cv_values.items() if k != "plddt"}
            for label, ep in self._endpoints()
        }

    @staticmethod
    def _metrics_csv_has_cvs(path: str, cvs: List[str]) -> bool:
        """True if the CSV header holds every column in cvs."""
        columns = pd.read_csv(path, nrows=0).columns
        return all(cv in columns for cv in cvs)

    def _compute_cv_ranges(self) -> Dict[str, float]:
        """Per-CV divisor of the Phase 3-4 CV distances.

        cv_normalisation "range": the range (max - min) of each CV over the
        sampling pool, so distances are unit-free. The ranges are read from the
        pool CSV that holds the CV columns: metrics_csv, or Phase 1's
        initial_nodes/metrics_augmented.csv when the CVs were computed there.
        A CV that is missing or has zero range is an error.
        cv_normalisation "none": every divisor is 1.0 (native CV units).
        The divisors are recorded in cv_ranges.yaml; if that record already holds
        different values, the folder was produced with other ranges and the run
        stops. Cached on self after the first call.
        """
        if hasattr(self, "_cv_ranges_cache"):
            return self._cv_ranges_cache
        cfg = self.config
        cv_2d = self.cv_names[:2]

        if cfg.cv_normalisation == "none":
            ranges: Dict[str, float] = {cv: 1.0 for cv in cv_2d}
            record = {"cv_ranges": ranges, "cv_normalisation": "none"}
            logger.info("CV distances in native units (cv_normalisation: none): %s", ranges)
        else:
            source = cfg.metrics_csv
            if not self._metrics_csv_has_cvs(source, cv_2d):
                source = os.path.join(cfg.output_dir, "initial_nodes", "metrics_augmented.csv")
                if not os.path.isfile(source):
                    raise ValueError(
                        f"CV columns {cv_2d} are not in {cfg.metrics_csv} and {source} "
                        f"does not exist; Phase 1 writes it."
                    )
            df = pd.read_csv(source)
            ranges = {}
            for cv in cv_2d:
                if cv not in df.columns:
                    raise ValueError(f"CV '{cv}' not found in {source}")
                cv_range = float(df[cv].max() - df[cv].min())
                if not np.isfinite(cv_range) or cv_range <= 0.0:
                    raise ValueError(
                        f"CV '{cv}' has range {cv_range} in {source}; CV distances "
                        f"cannot be range-normalized"
                    )
                ranges[cv] = cv_range
            record = {"cv_ranges": ranges, "metrics_csv_source": source}
            logger.info("CV ranges for normalization (from %s): %s", source, ranges)

        snapshot_path = os.path.join(cfg.output_dir, "cv_ranges.yaml")
        if os.path.exists(snapshot_path):
            with open(snapshot_path) as f:
                recorded = (yaml.safe_load(f) or {}).get("cv_ranges") or {}
            same = set(recorded) == set(ranges) and all(
                np.isclose(float(recorded[cv]), ranges[cv], rtol=1e-12, atol=0.0)
                for cv in ranges
            )
            if not same:
                raise ValueError(
                    f"{snapshot_path} records CV ranges {recorded}, but this run "
                    f"uses {ranges}. This folder was produced with different ranges; "
                    f"move that output_dir aside so the phases re-run consistently."
                )
        else:
            with open(snapshot_path, "w") as f:
                yaml.safe_dump(record, f, default_flow_style=False)
            logger.info("Wrote CV ranges snapshot: %s", snapshot_path)

        self._cv_ranges_cache = ranges
        return ranges

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """Run all 4 phases and return the final nodes DataFrame."""
        vg_nodes_df = self._phase1_vg()
        pred_df = self._phase2_purification(vg_nodes_df)
        hybrid_df = self._phase3_gap_fill(vg_nodes_df, pred_df)
        final_nodes_df = self._phase4_replace_nodes(vg_nodes_df, pred_df, hybrid_df)
        self._validate_final_path()

        logger.info("Pipeline complete: %d final nodes", len(final_nodes_df))
        return final_nodes_df

    # ------------------------------------------------------------------
    # Phase 1: Directed node selection
    # ------------------------------------------------------------------

    def _phase1_vg(self) -> pd.DataFrame:
        """Select intermediate positions via directed node selection."""
        cfg = self.config
        initial_nodes_dir = os.path.join(cfg.output_dir, "initial_nodes")

        logger.info("=" * 60)
        logger.info(
            "PHASE 1: Directed node selection (%d intermediates, ring=%s)",
            cfg.num_intermediate_nodes, cfg.ring_width,
        )
        logger.info("=" * 60)

        # Compute the CV columns if the metrics CSV lacks them
        metrics_csv = cfg.metrics_csv
        if not self._metrics_csv_has_cvs(metrics_csv, self.cv_names[:2]):
            metrics_csv = self._augment_csv_with_cvs(metrics_csv, initial_nodes_dir)

        vg_result = run_vector_greedy_node_selection(
            metrics_csv=metrics_csv,
            endpoint_A_pdb=cfg.endpoint_A.pdb_path,
            endpoint_B_pdb=cfg.endpoint_B.pdb_path,
            endpoint_A_cvs=cfg.endpoint_A.cv_values,
            endpoint_B_cvs=cfg.endpoint_B.cv_values,
            cv_columns=self.cv_names,
            num_intermediate_nodes=cfg.num_intermediate_nodes,
            ref_open_pdb=cfg.ref_open_pdb,
            n_ca=cfg.n_ca,
            output_dir=initial_nodes_dir,
            plddt_threshold=cfg.vg_plddt_threshold,
            density_top_k=cfg.density_top_k,
            ring_width=cfg.ring_width,
            cv_scaling=cfg.cv_scaling,
            axis_labels=self.axis_labels,
            n_jobs=cfg.n_jobs,
        )
        nodes_df = vg_result.nodes_df

        logger.info("Phase 1 complete: %d nodes from directed node selection", len(nodes_df))
        return nodes_df

    # ------------------------------------------------------------------
    # Phase 2: Purification (RMSD + voting + ColabFold)
    # ------------------------------------------------------------------

    def _phase2_purification(self, vg_nodes_df: pd.DataFrame) -> pd.DataFrame:
        """Per-node MSA purification (voting + prediction); returns the analyzed predictions."""
        cfg = self.config
        voting_dir = os.path.join(cfg.output_dir, "msa_purification", "node_voting")
        predictions_dir = os.path.join(voting_dir, "predictions")

        logger.info("=" * 60)
        logger.info("PHASE 2: Purification (%d nodes)", len(vg_nodes_df))
        logger.info("=" * 60)

        # --- Step 2a: RMSD precomputation ---
        sampled_pdbs = collect_sampled_pdbs(cfg.sampling_dir)
        if not sampled_pdbs:
            raise FileNotFoundError(f"No sampled PDBs found in {cfg.sampling_dir}")

        structures_dir = os.path.join(cfg.output_dir, "initial_nodes", "structures")
        for _, row in vg_nodes_df.iterrows():
            node_name = node_dir_name(row["node_idx"], row["node_label"])
            node_pdb = os.path.join(structures_dir, row["pdb_dest"])

            if not os.path.isfile(node_pdb):
                logger.warning("Node PDB not found: %s", node_pdb)
                continue

            precompute_rmsd(
                node_pdb=node_pdb,
                node_name=node_name,
                sampled_pdbs=sampled_pdbs,
                output_dir=voting_dir,
                residue_start=cfg.residue_start,
                residue_end=cfg.residue_end,
                rmsd_structure_metrics_config=cfg.node_voting.rmsd_structure_metrics_config,
            )

        # --- Step 2b: Voting (per-node MSA purification) ---
        source_sequences = read_source_sequences(cfg.source_a3m)
        rmsd_dir = os.path.join(voting_dir, "precomputed_rmsd")
        # Group a3m headers of sampled PDBs, read once for all nodes
        a3m_header_cache: Dict[str, Optional[List[str]]] = {}

        for _, row in vg_nodes_df.iterrows():
            node_name = node_dir_name(row["node_idx"], row["node_label"])
            rmsd_csv = os.path.join(rmsd_dir, f"{node_name}.csv")

            if not os.path.exists(rmsd_csv):
                logger.warning("No RMSD CSV for %s, skipping voting", node_name)
                continue

            process_node_occurrence_shuffled(
                node_name=node_name,
                rmsd_csv=rmsd_csv,
                rmsd_threshold=cfg.node_voting.rmsd_threshold,
                max_structures=cfg.node_voting.max_structures,
                sequence_pool_size=cfg.node_voting.sequence_pool_size,
                sequences_per_shuffle=cfg.node_voting.sequences_per_shuffle,
                num_shuffles=cfg.node_voting.num_shuffles,
                source_sequences=source_sequences,
                output_dir=voting_dir,
                random_seed=VOTING_SEED_BASE + int(row["node_idx"]),
                a3m_header_cache=a3m_header_cache,
            )

        # --- Step 2c: ColabFold predictions ---
        node_shuffled_a3ms = collect_node_shuffled_a3ms(voting_dir)
        if not node_shuffled_a3ms:
            raise RuntimeError(f"No shuffled A3M files found after voting in {voting_dir}")

        pred_dirs = setup_prediction_dirs_shuffled(node_shuffled_a3ms, predictions_dir)

        run_predictions(
            pred_dirs=pred_dirs,
            num_models=cfg.post_voting.num_models,
            num_seeds=cfg.post_voting.num_seeds,
            num_recycle=cfg.post_voting.num_recycle,
            seed_log_path=os.path.join(predictions_dir, "random_seeds.tsv"),
        )

        # --- Step 2d: Analyze predictions ---
        pred_df, node_df = analyze_predictions_shuffled(
            pred_dirs=pred_dirs,
            nodes_df=vg_nodes_df,
            cv_provider=self.cv_provider,
            cv_names=self.cv_names,
            predictions_dir=predictions_dir,
        )

        # Generate comparison summary
        generate_comparison_summary(
            pred_df, node_df, self.cv_names, voting_dir,
        )

        # --- Plots ---
        analysis_dir = os.path.join(voting_dir, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)

        # Plot: purified predictions colored per node
        scatter_path = os.path.join(analysis_dir, "purified_per_node_scatter.png")
        plot_prediction_scatter(
            pred_df, node_df, self.cv_names,
            self._endpoint_cvs_for_plot(), scatter_path,
            axis_labels=self.axis_labels,
        )

        logger.info("Phase 2 complete: %d predictions analyzed", len(pred_df))
        return pred_df

    # ------------------------------------------------------------------
    # Phase 3: Sequence-space interpolation (CV gaps filled with hybrid MSAs)
    # ------------------------------------------------------------------

    def _phase3_gap_fill(
        self,
        vg_nodes_df: pd.DataFrame,
        pred_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Detect gaps and fill with hybrid MSAs."""
        cfg = self.config
        phase3_dir = os.path.join(cfg.output_dir, "hybrid_msa_enrichment")
        voting_dir = os.path.join(cfg.output_dir, "msa_purification", "node_voting")

        logger.info("=" * 60)
        logger.info("PHASE 3: Sequence-space interpolation (hybrid MSAs)")
        logger.info("=" * 60)

        # Detect gaps
        gap_csv = os.path.join(phase3_dir, "gap_analysis.csv")
        cv_ranges = self._compute_cv_ranges()
        gap_pairs = detect_cv_gaps(
            anchors_df=vg_nodes_df,
            pred_df=pred_df,
            cv_columns=self.cv_names,
            cv_ranges=cv_ranges,
            cluster_gap_k=cfg.gap_analysis.threshold_k,
            drift_k=cfg.gap_analysis.drift_threshold_k,
            min_purified_plddt=cfg.gap_analysis.min_purified_plddt,
            representative=cfg.gap_analysis.cluster_representative,
            output_path=gap_csv,
        )

        if not gap_pairs:
            logger.info("No gaps detected; skipping hybrid MSA generation")
            return pd.DataFrame()

        if not cfg.hybrid_msa.enabled:
            logger.info("Hybrid MSA disabled in config; skipping")
            return pd.DataFrame()

        # Generate hybrid MSAs for gap pairs
        hybrid_dir = os.path.join(phase3_dir, "hybrid_msa")
        manifest = generate_hybrid_msas(
            node_voting_dir=voting_dir,
            source_a3m=cfg.source_a3m,
            output_dir=hybrid_dir,
            top_k=cfg.node_voting.top_k,
            num_shuffles_per_ratio=cfg.hybrid_msa.num_shuffles,
            target_pairs=gap_pairs,
            ratio_fractions=cfg.hybrid_msa.ratios,
            seed_base=cfg.hybrid_msa.seed_base,
        )

        if manifest.empty:
            logger.warning("No hybrid MSAs generated")
            return pd.DataFrame()

        # Run ColabFold predictions on hybrid MSAs
        run_hybrid_predictions(
            output_dir=hybrid_dir,
            num_models=cfg.hybrid_msa.num_models,
            num_seeds=cfg.hybrid_msa.num_seeds,
            num_recycle=cfg.hybrid_msa.num_recycle,
        )

        # Analyze hybrid structures
        hybrid_df = analyze_hybrid_structures(
            output_dir=hybrid_dir,
            cv_provider=self.cv_provider,
        )

        logger.info("Phase 3 complete: %d hybrid structures analyzed", len(hybrid_df))
        return hybrid_df

    # ------------------------------------------------------------------
    # Phase 4: Final node replacement (closest in CV space; see _compute_cv_ranges)
    # ------------------------------------------------------------------

    def _phase4_replace_nodes(
        self,
        vg_nodes_df: pd.DataFrame,
        pred_df: pd.DataFrame,
        hybrid_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Replace each intermediate directed-selection node with the closest-CV prediction."""
        cfg = self.config
        selected_dir = os.path.join(cfg.output_dir, "selected_nodes")
        os.makedirs(selected_dir, exist_ok=True)

        out_nodes_csv = os.path.join(selected_dir, "nodes.csv")
        replacement_csv = os.path.join(selected_dir, "node_replacement.csv")

        if os.path.isfile(out_nodes_csv) and os.path.isfile(replacement_csv):
            logger.info("Resume: loading existing replaced nodes from %s", out_nodes_csv)
            nodes_df = pd.read_csv(out_nodes_csv)
            report_txt = os.path.join(selected_dir, "path_quality_report.txt")
            if not os.path.isfile(report_txt):
                self._replacement_result = {
                    "replacement_df": pd.read_csv(replacement_csv),
                    "final_nodes_df": nodes_df,
                }
            return nodes_df

        logger.info("=" * 60)
        logger.info(
            "PHASE 4: CV-space closest replacement (pLDDT >= %.1f, uniqueness=%s)",
            cfg.node_replacement.plddt_threshold,
            cfg.node_replacement.uniqueness,
        )
        logger.info("=" * 60)

        # Build replacement pool: purified + hybrid with provenance tags
        frames = []
        if not pred_df.empty and "PDB" in pred_df.columns:
            purified = pred_df.copy()
            if "node" in purified.columns:
                purified["source_cluster"] = purified["node"].astype(str).apply(
                    lambda s: f"purified[{s}]"
                )
            else:
                purified["source_cluster"] = "purified"
            frames.append(purified)
        if not hybrid_df.empty and "PDB" in hybrid_df.columns:
            hybrid = hybrid_df.copy()
            hybrid["source_cluster"] = "hybrid"
            frames.append(hybrid)
        if not frames:
            raise ValueError(
                "No purified or hybrid predictions available for the replacement pool."
            )
        pool_df = pd.concat(frames, ignore_index=True)
        pool_df = pool_df.dropna(subset=["PDB", "plddt"]).reset_index(drop=True)
        logger.info("Replacement pool (pre-filter): %d predictions", len(pool_df))

        # Keep only intermediates
        sorted_vg = vg_nodes_df.sort_values("node_idx").reset_index(drop=True)
        if len(sorted_vg) < 3:
            raise ValueError(
                f"Need at least 3 directed-selection nodes (2 endpoints + >=1 intermediate); got {len(sorted_vg)}."
            )
        vg_intermediate_df = sorted_vg.iloc[1:-1].reset_index(drop=True)

        # CV-space closest selection with uniqueness
        cv_ranges = self._compute_cv_ranges()
        replacement_df = replace_nodes_by_closest_cv(
            vg_df=vg_intermediate_df,
            pool_df=pool_df,
            cv_columns=self.cv_names,
            cv_ranges=cv_ranges,
            plddt_threshold=cfg.node_replacement.plddt_threshold,
            uniqueness=cfg.node_replacement.uniqueness,
            same_cluster_tiebreak=cfg.node_replacement.same_cluster_tiebreak,
        )
        self._add_ca_rmsd_diagnostic(replacement_df)
        replacement_df.to_csv(replacement_csv, index=False)
        logger.info("Replacement CSV: %s", replacement_csv)

        # Build final nodes_df: endpoint A + replaced intermediates + endpoint B
        out_struct_dir = os.path.join(selected_dir, "structures")
        os.makedirs(out_struct_dir, exist_ok=True)

        def endpoint_row(node_idx: int, label: str, node_label: str, ep: EndpointConfig) -> dict:
            # Endpoints are copied verbatim from the endpoint_A / endpoint_B PDBs
            dest_name = f"endpoint_{label}_{node_label}.pdb"
            shutil.copy2(ep.pdb_path, os.path.join(out_struct_dir, dest_name))
            return {
                "node_idx": node_idx,
                "node_label": node_label,
                "PDB": ep.pdb_path,
                "pdb_dest": dest_name,
                "source_cluster": f"endpoint_{label}",
                "plddt": ep.cv_values.get("plddt", float("nan")),
            }

        final_rows = [endpoint_row(0, "A", "start", cfg.endpoint_A)]
        for i, rep_row in enumerate(replacement_df.itertuples(index=False), start=1):
            src = rep_row.replaced_pdb
            dest_name = f"node_{i:02d}.pdb"
            dest = os.path.join(out_struct_dir, dest_name)
            shutil.copy2(src, dest)
            final_rows.append({
                "node_idx": i,
                "node_label": f"n{i}",
                "PDB": src,
                "pdb_dest": dest_name,
                "source_cluster": rep_row.source_cluster,
                "plddt": rep_row.plddt,
            })
        final_rows.append(endpoint_row(len(final_rows), "B", "end", cfg.endpoint_B))
        nodes_df = pd.DataFrame(final_rows)
        nodes_df.to_csv(out_nodes_csv, index=False)
        logger.info("Final nodes CSV: %s (%d rows)", out_nodes_csv, len(nodes_df))

        self._plot_phase4_landscape(
            pool_df, pred_df, vg_nodes_df, vg_intermediate_df, nodes_df, selected_dir,
        )

        self._replacement_result = {
            "replacement_df": replacement_df,
            "final_nodes_df": nodes_df,
        }
        return nodes_df

    def _plot_phase4_landscape(
        self,
        pool_df: pd.DataFrame,
        pred_df: pd.DataFrame,
        vg_nodes_df: pd.DataFrame,
        vg_intermediate_df: pd.DataFrame,
        nodes_df: pd.DataFrame,
        selected_dir: str,
    ) -> None:
        """Landscape plot with curated pool + cluster-mean overlay (failure only logs)."""
        cfg = self.config
        try:
            cv_2d = self.cv_names[:2]
            # Curated-pool background (pLDDT-filtered purified + hybrid)
            curated_pool = pool_df.copy()
            curated_pool["plddt"] = pd.to_numeric(curated_pool["plddt"], errors="coerce")
            curated_pool = curated_pool[
                curated_pool["plddt"] >= cfg.node_replacement.plddt_threshold
            ].reset_index(drop=True)

            # Cluster means for overlay (from purified predictions only)
            cluster_rep_df = compute_cluster_representative_cvs(
                vg_nodes_df, pred_df, self.cv_names,
                min_plddt=cfg.gap_analysis.min_purified_plddt,
                representative="mean",
            )
            cluster_means_for_plot = cluster_rep_df.rename(
                columns={f"{cv}_purified": f"{cv}_actual" for cv in cv_2d}
            )

            vg_positions_cvs = vg_intermediate_df[
                [f"{cv}_actual" for cv in cv_2d]
            ].values.astype(float)

            # Build plot-oriented nodes_df (endpoints + intermediates)
            endpoint_by_node_label = {
                "start": ("A", cfg.endpoint_A), "end": ("B", cfg.endpoint_B),
            }
            plot_rows = []
            pool_lookup = pool_df.set_index("PDB")
            for row in nodes_df.itertuples(index=False):
                if row.node_label in endpoint_by_node_label:
                    plot_label, ep = endpoint_by_node_label[row.node_label]
                    cv_vals = {cv: float(ep.cv_values[cv]) for cv in cv_2d}
                else:
                    plot_label = row.node_label
                    if row.PDB not in pool_lookup.index:
                        continue
                    pool_row = pool_lookup.loc[row.PDB]
                    if isinstance(pool_row, pd.DataFrame):
                        pool_row = pool_row.iloc[0]
                    cv_vals = {cv: float(pool_row[cv]) for cv in cv_2d}
                rec = {"node_idx": row.node_idx, "node_label": plot_label}
                for cv, val in cv_vals.items():
                    rec[f"{cv}_actual"] = val
                plot_rows.append(rec)
            plot_nodes_df = pd.DataFrame(plot_rows)

            path_coords = plot_nodes_df[
                [f"{cv}_actual" for cv in cv_2d]
            ].values.astype(float)

            plot_path = os.path.join(selected_dir, "landscape_with_nodes.png")
            plot_landscape_with_path(
                df=curated_pool,
                cv_columns=cv_2d,
                path_coords=path_coords,
                nodes_df=plot_nodes_df,
                output_path=plot_path,
                title="Replaced Nodes (Phase 4): Curated Pool Background",
                axis_labels=self.axis_labels,
                endpoint_cvs=self._endpoint_cvs_for_plot(),
                vg_positions_cvs=vg_positions_cvs,
                cluster_means=cluster_means_for_plot,
            )
            logger.info("Landscape plot: %s", plot_path)
        except Exception as e:
            logger.warning("Failed to generate landscape plot: %s", e, exc_info=True)

    def _add_ca_rmsd_diagnostic(self, replacement_df: pd.DataFrame) -> None:
        """Append ``ca_rmsd_to_prev`` column to ``replacement_df`` in place.

        Compares consecutive replaced PDBs over the configured residue range.
        Flags CV-closest candidates that are nonetheless far apart in Cα space,
        which the CV metric alone cannot see.
        """
        cfg = self.config
        rs, re_ = int(cfg.residue_start), int(cfg.residue_end)
        if re_ < rs:
            logger.warning(
                "residue range invalid (start=%d end=%d); skipping Cα-RMSD",
                rs, re_,
            )
            replacement_df["ca_rmsd_to_prev"] = float("nan")
            return
        indices = list(range(rs, re_ + 1))
        analyzer = StructureAnalyzer()
        pdbs = replacement_df["replaced_pdb"].tolist()
        ca_rmsds: List[float] = [float("nan")]
        for i in range(1, len(pdbs)):
            try:
                r = analyzer.calculate_ca_rmsd(pdbs[i - 1], pdbs[i], indices, indices)
            except Exception as exc:
                logger.warning(
                    "Cα-RMSD failed for node pair %d <-> %d: %s", i - 1, i, exc,
                )
                r = float("nan")
            ca_rmsds.append(float(r))
        replacement_df["ca_rmsd_to_prev"] = ca_rmsds
        finite = [v for v in ca_rmsds if not np.isnan(v)]
        if finite:
            logger.info(
                "Cα-RMSD diagnostic: min=%.2f max=%.2f mean=%.2f Å (n=%d)",
                min(finite), max(finite), sum(finite) / len(finite), len(finite),
            )

    # ------------------------------------------------------------------
    # Post-Phase 4 validation
    # ------------------------------------------------------------------

    def _validate_final_path(self) -> None:
        """Path quality validation: diagnostics on the replaced final path.

        Writes selected_nodes/path_quality_report.txt; the per-node values are in
        node_replacement.csv.
        """
        rr = getattr(self, "_replacement_result", None)
        if rr is None:
            logger.info("Path quality report already present; skipping validation")
            return

        report_dir = os.path.join(self.config.output_dir, "selected_nodes")
        replacement_df = rr["replacement_df"]
        final_nodes_df = rr["final_nodes_df"]

        logger.info("=" * 60)
        logger.info("POST-PHASE 4: Path Quality Validation")
        logger.info("=" * 60)

        lines = [
            "Path Quality Validation Report",
            "=" * 60,
            f"Total nodes (including endpoints): {len(final_nodes_df)}",
            f"Intermediate nodes (replaced): {len(replacement_df)}",
            "",
        ]

        # CV-space spacing (primary diagnostic; replacement is CV-driven)
        cv_prev = replacement_df["cv_distance_to_prev"].dropna().to_numpy()
        if len(cv_prev) > 0:
            lines += [
                "Replacement Spacing (range-normalized CV distance between consecutive replaced nodes)",
                "-" * 50,
                f"  min={cv_prev.min():.3f}  max={cv_prev.max():.3f}  "
                f"mean={cv_prev.mean():.3f}  std={cv_prev.std(ddof=0):.3f}",
            ]
            # Fallback rank summary (uniqueness fallbacks)
            if "fallback_rank" in replacement_df.columns:
                fb = replacement_df["fallback_rank"].to_numpy()
                n_fallback = int((fb > 0).sum())
                lines.append(
                    f"  Uniqueness fallbacks: {n_fallback} / {len(fb)} nodes "
                    f"(max rank = {int(fb.max())})"
                )
            lines.append("")

        # Replacement provenance
        cluster_counts = Counter(replacement_df["source_cluster"].astype(str).tolist())
        purified_count = sum(v for k, v in cluster_counts.items() if k.startswith("purified"))
        hybrid_count = sum(v for k, v in cluster_counts.items() if k.startswith("hybrid"))
        lines += [
            "Replacement Provenance",
            "-" * 50,
            f"  Purified predictions: {purified_count}",
            f"  Hybrid predictions:   {hybrid_count}",
        ]

        # Cross-cluster borrowing (only checkable for purified[node_NN_L] sources)
        borrow = 0
        far_borrows: List[Tuple[int, int]] = []
        for _, row in replacement_df.iterrows():
            cluster_idx = parse_purified_cluster_idx(str(row["source_cluster"]))
            if cluster_idx is None:
                continue
            anchor_idx = int(row["node_idx"])
            if cluster_idx != anchor_idx:
                borrow += 1
                if abs(cluster_idx - anchor_idx) > 1:
                    far_borrows.append((anchor_idx, cluster_idx))
        lines.append(f"  Cross-cluster borrows (purified): {borrow}")
        if far_borrows:
            lines.append(
                f"  Non-adjacent borrows (|Δ| > 1): {len(far_borrows)}  "
                f"{far_borrows}"
            )
        lines.append("")

        # Cα-space spacing between consecutive replaced nodes (diagnostic:
        # catches CV-close but Cα-distant neighbors)
        if "ca_rmsd_to_prev" in replacement_df.columns:
            ca = replacement_df["ca_rmsd_to_prev"].dropna().to_numpy()
            if len(ca) > 0:
                lines += [
                    "Cα-RMSD between consecutive replaced nodes (Å)",
                    "-" * 50,
                    f"  min={ca.min():.3f}  max={ca.max():.3f}  "
                    f"mean={ca.mean():.3f}  std={ca.std(ddof=0):.3f}",
                ]
                large = replacement_df[replacement_df["ca_rmsd_to_prev"] > CA_RMSD_WARN_ANGSTROM]
                if len(large) > 0:
                    lines.append(
                        f"  WARNING: {len(large)} nodes with Cα-RMSD > {CA_RMSD_WARN_ANGSTROM} Å "
                        f"(CV-close but Cα-distant); inspect "
                        f"node_idx={large['node_idx'].tolist()}"
                    )
                lines.append("")

        # CV-space distance to the directed-selection anchor (if available)
        if "cv_distance_to_anchor" in replacement_df.columns:
            dist_to_anchor = replacement_df["cv_distance_to_anchor"].dropna().to_numpy()
            if len(dist_to_anchor) > 0:
                lines += [
                    "CV Distance to Directed-Selection Anchor (range-normalized)",
                    "-" * 50,
                    f"  min={dist_to_anchor.min():.3f}  max={dist_to_anchor.max():.3f}  "
                    f"mean={dist_to_anchor.mean():.3f}",
                ]

        txt_path = os.path.join(report_dir, "path_quality_report.txt")
        with open(txt_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        logger.info("Path quality report: %s", txt_path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _augment_csv_with_cvs(
        self, metrics_csv: str, output_dir: str,
    ) -> str:
        """Write metrics_augmented.csv: metrics_csv plus the CV columns from the provider."""
        os.makedirs(output_dir, exist_ok=True)
        augmented_path = os.path.join(output_dir, "metrics_augmented.csv")

        if os.path.isfile(augmented_path):
            logger.info("Resume: loading augmented CSV from %s", augmented_path)
            return augmented_path

        df = pd.read_csv(metrics_csv)
        logger.info(
            "Augmenting CSV with %s columns (%d PDBs)",
            self.cv_names, len(df),
        )
        pdb_files = df["PDB"].dropna().tolist()
        cv_df = self.cv_provider.compute_batch(pdb_files)

        if cv_df.empty:
            raise ValueError("CV provider returned empty batch results")

        overlap = [c for c in self.cv_names if c in df.columns]
        if overlap:
            df = df.drop(columns=overlap)

        df = df.merge(cv_df[["PDB"] + list(self.cv_names)], on="PDB", how="left")
        df.to_csv(augmented_path, index=False)
        logger.info("Augmented CSV saved: %s", augmented_path)
        return augmented_path
