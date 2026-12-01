"""Pipeline orchestrator for RMSD-based Targeted Enrichment.

Selection uses CA-atom RMSD to target PDB structures. Convergence is reached
when the min RMSD falls below a threshold or the mean RMSD plateaus.

After running, produces:
- Per-round metrics with RMSD columns for each target
- final/all_metrics.csv: all predicted structures
- final/all_metrics_with_ref.csv: includes target PDB reference rows
"""

import dataclasses
import json
import os
import random
from glob import glob
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from ..utils.executor_factory import create_executor
from ..utils.logging_utils import get_logger, setup_logger
from ..utils.sequence_processing import (
    get_query_sequence_from_a3m,
    read_a3m_to_dict,
    write_a3m,
)
from ..utils.structure_analysis import StructureAnalyzer, load_filter_modes

from ..utils.metrics import load_cv_names
from .config import PipelineConfig, TargetState
from .enrichment import (
    check_convergence,
    compute_rmsd_to_target,
    map_structures_to_groups,
)
from .msa_processing import (
    check_a3m_completeness,
    check_pdb_completeness,
    collect_sequences_from_groups,
    filter_by_coverage,
    organize_batches,
    random_subsample,
    split_into_groups,
)
from .plotting import plot_cv_distributions, plot_landscape, plot_rmsd_landscape

logger = get_logger(__name__)


class TargetedEnrichmentPipeline:
    """Enrich MSA sequences toward known experimental conformational states.

    Uses CA-atom RMSD for selection and convergence checking.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config

        os.makedirs(config.general.output_dir, exist_ok=True)

        metrics_config = load_filter_modes(config.general.structure_metrics_config)
        self.filter_criteria = metrics_config["filter_criteria"]
        self.basics = metrics_config["basics"]
        self.composite_metrics = metrics_config.get("composite_metrics", None)

        self.cv_names: List[str] = load_cv_names(
            config.general.structure_metrics_config
        )

        executor_kwargs: Dict = {
            "num_models": config.prediction.num_models,
            "num_seeds": config.prediction.num_seeds,
            "num_recycle": config.prediction.num_recycle,
        }
        if config.prediction.random_seed is not None:
            executor_kwargs["random_seed"] = config.prediction.random_seed

        self.executor = create_executor(
            {"local_gpu": {"cuda_visible_devices": config.prediction.cuda_devices}},
            **executor_kwargs,
        )

        self.num_gpus = self.executor.total_gpus

        self.analyzer = StructureAnalyzer()
        self.query_header: Optional[str] = None
        self.query_seq: Optional[str] = None
        self.all_metrics: List[pd.DataFrame] = []

        # Generator for the MSA subsampling/shuffles; None = the unseeded module-level random.
        # It restarts from the seed on every run, so a resumed run draws the sequences for
        # its remaining shuffles from a different point of the stream than a fresh run would.
        seed = config.sampling.seed
        self.rng: Optional[random.Random] = random.Random(seed) if seed is not None else None

        # RMSD column names: rmsd_<target_name> for each target
        self.rmsd_col_names = {
            t.name: f"rmsd_{t.name}" for t in config.enrichment.targets
        }

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Execute the targeted enrichment pipeline with resume support."""
        log_path = os.path.join(self.config.general.output_dir, "pipeline.log")
        setup_logger("af_path", log_file=log_path)

        logger.info("Starting RMSD-based Targeted Enrichment Pipeline")

        final_csv = os.path.join(
            self.config.general.output_dir, "final", "all_metrics.csv"
        )
        if os.path.isfile(final_csv):
            logger.info("Resume: pipeline already complete. Nothing to do.")
            return

        config_save_path = os.path.join(
            self.config.general.output_dir, "pipeline_config.yaml"
        )
        with open(config_save_path, "w") as f:
            yaml.dump(dataclasses.asdict(self.config), f, default_flow_style=False)

        # Initial round (with resume)
        initial_metrics = self._run_initial_round()
        initial_metrics["target"] = "initial"
        initial_metrics["round_num"] = 0
        self.all_metrics.append(initial_metrics)

        # Targeted enrichment for each target state
        failed_targets = []
        for target in self.config.enrichment.targets:
            try:
                self._run_targeted_enrichment(target, initial_metrics)
            except RuntimeError as e:
                logger.error(
                    "Target '%s' failed: %s. Continuing with remaining targets.",
                    target.name, e,
                )
                failed_targets.append(target.name)
        if failed_targets:
            logger.error("Failed targets: %s", failed_targets)

        self._generate_final_output()
        if failed_targets:
            logger.warning(
                "Pipeline completed with %d failed target(s): %s",
                len(failed_targets), failed_targets,
            )
        else:
            logger.info("Pipeline completed successfully")

    # ------------------------------------------------------------------
    # Initial round
    # ------------------------------------------------------------------

    def _run_initial_round(self) -> pd.DataFrame:
        """Run or resume initial round 0."""
        logger.info("=== Initial Round (Round 0) ===")
        cfg = self.config
        round_0_dir = os.path.join(cfg.general.output_dir, "round_0")

        round_metrics_path = os.path.join(round_0_dir, "metrics.csv")
        if os.path.isfile(round_metrics_path):
            logger.info(
                "Resume: loading existing round 0 metrics from %s",
                round_metrics_path,
            )
            metrics_df = pd.read_csv(round_metrics_path)
            self._load_query_from_filtered_or_input()
            # Ensure RMSD columns exist
            metrics_df = self._add_rmsd_columns(metrics_df)
            return metrics_df

        filtered_path = os.path.join(
            cfg.general.output_dir, "filtered_sequences.a3m"
        )
        if os.path.isfile(filtered_path):
            logger.info(
                "Resume: loading existing filtered sequences from %s",
                filtered_path,
            )
            self.query_header, self.query_seq = get_query_sequence_from_a3m(
                filtered_path
            )
            all_filtered = read_a3m_to_dict(filtered_path)
            query_key = f">{self.query_header}"
            filtered = {h: s for h, s in all_filtered.items() if h != query_key}
        else:
            self.query_header, self.query_seq, filtered = filter_by_coverage(
                cfg.general.msa_input, cfg.general.coverage_threshold
            )
            filtered_with_query = {f">{self.query_header}": self.query_seq}
            filtered_with_query.update(filtered)
            write_a3m(filtered_with_query, filtered_path)

        n = min(cfg.sampling.num_sequences_N, len(filtered))
        if n < cfg.sampling.num_sequences_N:
            logger.warning(
                "Filtered MSA has only %d sequences (< requested %d); using all",
                n, cfg.sampling.num_sequences_N,
            )
        sampled = random_subsample(filtered, n, self.rng)
        os.makedirs(round_0_dir, exist_ok=True)
        metrics_df = self._run_shuffled_prediction(sampled, round_0_dir)

        # Add RMSD columns for all targets
        metrics_df = self._add_rmsd_columns(metrics_df)

        plot_cv_distributions(
            metrics_df,
            self.cv_names,
            os.path.join(round_0_dir, "cv_distributions.png"),
            title_prefix="Round 0 - ",
        )
        return metrics_df

    def _load_query_from_filtered_or_input(self) -> None:
        """Load query header and sequence for enrichment rounds."""
        cfg = self.config
        filtered_path = os.path.join(
            cfg.general.output_dir, "filtered_sequences.a3m"
        )
        source = (
            filtered_path
            if os.path.isfile(filtered_path)
            else cfg.general.msa_input
        )
        self.query_header, self.query_seq = get_query_sequence_from_a3m(source)
        logger.info("Loaded query sequence from %s", source)

    # ------------------------------------------------------------------
    # RMSD column management
    # ------------------------------------------------------------------

    def _add_rmsd_columns(self, metrics_df: pd.DataFrame) -> pd.DataFrame:
        """Compute and add RMSD columns for all targets if not present."""
        cfg = self.config
        for target in cfg.enrichment.targets:
            col_name = self.rmsd_col_names[target.name]
            if col_name not in metrics_df.columns:
                logger.info(
                    "Computing RMSD to '%s' for %d structures...",
                    target.name, len(metrics_df),
                )
                rmsd_arr = compute_rmsd_to_target(
                    metrics_df, target,
                    cfg.residue_start, cfg.residue_end,
                    n_jobs=cfg.general.n_jobs,
                )
                metrics_df[col_name] = rmsd_arr
        return metrics_df

    # ------------------------------------------------------------------
    # Targeted enrichment loop
    # ------------------------------------------------------------------

    def _run_targeted_enrichment(
        self, target: TargetState, initial_metrics: pd.DataFrame
    ) -> None:
        """Run iterative enrichment toward a single target state."""
        cfg = self.config
        te = cfg.enrichment

        logger.info("=== Target: %s ===", target.name)
        target_dir = os.path.join(cfg.general.output_dir, target.name)
        os.makedirs(target_dir, exist_ok=True)

        # Resume check: target already converged?
        convergence_path = os.path.join(target_dir, "convergence.json")
        if os.path.isfile(convergence_path):
            logger.info(
                "Resume: target '%s' already complete.", target.name
            )
            self._load_completed_target(target, target_dir)
            return

        current_metrics = initial_metrics
        history: List[Dict] = []

        for round_num in range(1, te.max_rounds + 1):
            logger.info(
                "--- Target '%s', Round %d ---", target.name, round_num
            )
            round_dir = os.path.join(target_dir, f"round_{round_num}")

            # Resume check: round already complete?
            round_metrics_path = os.path.join(round_dir, "metrics.csv")
            if os.path.isfile(round_metrics_path):
                logger.info(
                    "Resume: loading round %d metrics", round_num
                )
                new_metrics = self._add_rmsd_columns(pd.read_csv(round_metrics_path))
                min_rmsd, _ = self._record_round(new_metrics, target, round_num, history)
                current_metrics = new_metrics
                if self._converged(target, round_num, min_rmsd, history):
                    break
                continue

            selected = self._select_closest(current_metrics, target)
            if selected.empty:
                logger.warning(
                    "No structures selected for target '%s'. Stopping.",
                    target.name,
                )
                break

            selected.to_csv(
                os.path.join(
                    target_dir, f"round_{round_num}_selected.csv"
                ),
                index=False,
            )

            # Map selected PDBs back to their source A3M files
            group_a3m_paths = map_structures_to_groups(selected)
            sequence_pool = collect_sequences_from_groups(group_a3m_paths)

            logger.info(
                "Sequence pool: %d sequences (need >= %d)",
                len(sequence_pool),
                cfg.sampling.group_size_m,
            )

            if len(sequence_pool) < cfg.sampling.group_size_m:
                logger.warning(
                    "Sequence pool too small (%d < %d). Stopping target '%s'.",
                    len(sequence_pool),
                    cfg.sampling.group_size_m,
                    target.name,
                )
                break

            # Run prediction round
            new_metrics = self._run_enrichment_round(round_dir, sequence_pool)

            # Add RMSD columns for all targets
            new_metrics = self._add_rmsd_columns(new_metrics)

            min_rmsd, mean_rmsd = self._record_round(new_metrics, target, round_num, history)
            logger.info(
                "Target '%s' round %d: min_rmsd=%.4f A, mean_rmsd=%.4f A",
                target.name, round_num, min_rmsd, mean_rmsd,
            )

            current_metrics = new_metrics

            if self._converged(target, round_num, min_rmsd, history):
                break

        # Save convergence history
        with open(convergence_path, "w") as f:
            json.dump(
                {"target": target.name, "history": history}, f, indent=2
            )
        logger.info("Convergence history saved to %s", convergence_path)

    def _select_closest(
        self, metrics_df: pd.DataFrame, target: TargetState
    ) -> pd.DataFrame:
        """Select the structures within the lowest ``selection_percentile`` % of RMSD to *target*.

        Uses the precomputed ``rmsd_<target>`` column; structures with NaN RMSD are never selected,
        so a round where no structure has a valid RMSD selects nothing (and enrichment stops).
        """
        percentile = self.config.enrichment.selection_percentile
        rmsd_arr = metrics_df[self.rmsd_col_names[target.name]].values
        valid_mask = ~np.isnan(rmsd_arr)
        if not valid_mask.any():
            logger.warning(
                "Target '%s': no structure has a valid RMSD; nothing to select",
                target.name,
            )
            return metrics_df.iloc[:0]
        threshold = np.percentile(rmsd_arr[valid_mask], percentile)
        selected = metrics_df[valid_mask & (rmsd_arr <= threshold)]
        logger.info(
            "Target '%s': selected %d / %d structures (top %d%%, "
            "RMSD threshold=%.2f A, min=%.2f A, mean=%.2f A)",
            target.name, len(selected), len(metrics_df),
            percentile, threshold,
            np.nanmin(rmsd_arr), np.nanmean(rmsd_arr),
        )
        return selected

    def _record_round(
        self,
        metrics_df: pd.DataFrame,
        target: TargetState,
        round_num: int,
        history: List[Dict],
    ) -> Tuple[float, float]:
        """Tag a finished round's metrics, keep them for the final output and extend *history*.

        Returns (min RMSD, mean RMSD) to *target*, unrounded.
        """
        rmsd = metrics_df[self.rmsd_col_names[target.name]]
        min_rmsd = float(np.nanmin(rmsd))
        mean_rmsd = float(np.nanmean(rmsd))

        metrics_df["target"] = target.name
        metrics_df["round_num"] = round_num
        self.all_metrics.append(metrics_df)

        history.append({
            "round": round_num,
            "min_rmsd": round(min_rmsd, 4),
            "mean_rmsd": round(mean_rmsd, 4),
        })
        return min_rmsd, mean_rmsd

    def _converged(
        self,
        target: TargetState,
        round_num: int,
        min_rmsd: float,
        history: List[Dict],
    ) -> bool:
        """Apply the convergence rules after a round; log when enrichment toward *target* stops."""
        if check_convergence(min_rmsd, self.config.enrichment.convergence, history):
            logger.info(
                "Target '%s' converged at round %d.",
                target.name, round_num,
            )
            return True
        return False

    def _load_completed_target(
        self, target: TargetState, target_dir: str
    ) -> None:
        """Load all round metrics for a completed target."""
        round_num = 1
        while True:
            metrics_path = os.path.join(
                target_dir, f"round_{round_num}", "metrics.csv"
            )
            if not os.path.isfile(metrics_path):
                break
            metrics_df = pd.read_csv(metrics_path)
            metrics_df = self._add_rmsd_columns(metrics_df)
            metrics_df["target"] = target.name
            metrics_df["round_num"] = round_num
            self.all_metrics.append(metrics_df)
            round_num += 1
        logger.info(
            "Loaded %d completed rounds for target '%s'",
            round_num - 1,
            target.name,
        )

    # ------------------------------------------------------------------
    # Single round execution
    # ------------------------------------------------------------------

    def _run_enrichment_round(
        self, round_dir: str, sequence_pool: Dict[str, str]
    ) -> pd.DataFrame:
        """Execute a single enrichment round."""
        cfg = self.config
        os.makedirs(round_dir, exist_ok=True)

        n = min(cfg.sampling.num_sequences_N, len(sequence_pool))
        sampled = random_subsample(sequence_pool, n, self.rng)

        metrics_df = self._run_shuffled_prediction(sampled, round_dir)

        plot_cv_distributions(
            metrics_df,
            self.cv_names,
            os.path.join(round_dir, "cv_distributions.png"),
            title_prefix=f"{os.path.basename(round_dir)} - ",
        )
        return metrics_df

    # ------------------------------------------------------------------
    # Shuffled prediction
    # ------------------------------------------------------------------

    def _run_shuffled_prediction(
        self, sampled: Dict[str, str], round_dir: str
    ) -> pd.DataFrame:
        """Run split -> batch -> predict -> analyze across all shuffles.

        All shuffles are prepared first, then all batch directories are
        dispatched to GPUs in a single wave, so every GPU stays busy for
        the whole prediction step.
        """
        cfg = self.config
        num_shuffles = cfg.sampling.num_shuffles
        shuffle_metrics: List[pd.DataFrame] = []

        # Step 1: prepare shuffle directories, collect batches to predict
        shuffle_dirs: List[str] = []
        all_batch_dirs: List[str] = []
        already_done: Dict[int, pd.DataFrame] = {}

        for shuf_idx in range(1, num_shuffles + 1):
            if num_shuffles > 1:
                shuffle_dir = os.path.join(round_dir, f"shuffle_{shuf_idx}")
            else:
                shuffle_dir = round_dir

            os.makedirs(shuffle_dir, exist_ok=True)
            shuffle_dirs.append(shuffle_dir)

            # Resume: already analyzed
            metrics_path = os.path.join(shuffle_dir, "metrics.csv")
            if os.path.isfile(metrics_path):
                logger.info(
                    "Resume: loading existing metrics from %s", metrics_path
                )
                already_done[shuf_idx] = pd.read_csv(metrics_path)
                continue

            # Resume: A3Ms exist but some PDBs missing
            if check_a3m_completeness(shuffle_dir):
                incomplete_batches = check_pdb_completeness(shuffle_dir)
                if incomplete_batches:
                    all_batch_dirs.extend(incomplete_batches)
            else:
                # Fresh shuffle: split and organize batches
                logger.info("  Preparing shuffle %d / %d", shuf_idx, num_shuffles)
                groups = split_into_groups(
                    sampled,
                    self.query_header,
                    self.query_seq,
                    cfg.sampling.group_size_m,
                    rng=self.rng,
                )
                batch_dirs = organize_batches(
                    groups, self.num_gpus, shuffle_dir
                )
                all_batch_dirs.extend(batch_dirs)

        # Step 2: one GPU dispatch for all batches across all shuffles
        if all_batch_dirs:
            logger.info(
                "Dispatching %d batch directories across %d GPUs "
                "(from %d shuffles)",
                len(all_batch_dirs), self.num_gpus,
                num_shuffles - len(already_done),
            )
            self._predict_batches(all_batch_dirs)

        # Step 3: analyze each shuffle and collect metrics
        for shuf_idx in range(1, num_shuffles + 1):
            if shuf_idx in already_done:
                shuffle_metrics.append(already_done[shuf_idx])
                continue

            if num_shuffles > 1:
                logger.info("  Analyzing shuffle %d / %d", shuf_idx, num_shuffles)
            shuf_df = self._analyze_shuffle(shuffle_dirs[shuf_idx - 1])
            shuffle_metrics.append(shuf_df)

        if shuffle_metrics:
            combined = pd.concat(shuffle_metrics, ignore_index=True)
        else:
            combined = pd.DataFrame()

        if num_shuffles > 1 and not combined.empty:
            combined_path = os.path.join(round_dir, "metrics.csv")
            combined.to_csv(combined_path, index=False)

        return combined

    def _predict_batches(self, batch_dirs: List[str]) -> None:
        """Run structure prediction on batch directories."""
        if not batch_dirs:
            return
        job_ids = [f"batch_{i + 1}" for i in range(len(batch_dirs))]
        logger.info(
            "Running prediction on %d batches with %d GPUs",
            len(batch_dirs),
            self.num_gpus,
        )
        results = self.executor.process_folders_concurrently(
            folders=batch_dirs, job_ids=job_ids, max_workers=self.num_gpus
        )
        if results:
            failed = [r for r in results if r.get("status") == "failed"]
            if failed:
                failed_ids = [r.get("job_id", "?") for r in failed]
                logger.warning(
                    "%d / %d batches failed: %s",
                    len(failed), len(results), failed_ids,
                )
                if len(failed) == len(results):
                    raise RuntimeError(
                        "All ColabFold batches failed. Check logs for details."
                    )

    def _analyze_shuffle(self, shuffle_dir: str) -> pd.DataFrame:
        """Analyze all predicted structures in a shuffle directory."""
        pdb_pattern = os.path.join(shuffle_dir, "batch_*", "*.pdb")
        pdb_files = sorted(glob(pdb_pattern))
        logger.info(
            "Found %d PDB files in %s", len(pdb_files), shuffle_dir
        )

        if not pdb_files:
            return pd.DataFrame()

        results = self.analyzer.process_pdbs_parallel(
            pdb_files,
            self.filter_criteria,
            self.basics,
            plddt_threshold=self.basics.get("plddt_threshold", 0),
            n_jobs=self.config.general.n_jobs,
            composite_metrics=self.composite_metrics,
        )

        metrics_df = pd.DataFrame(list(results.values()))
        metrics_path = os.path.join(shuffle_dir, "metrics.csv")
        metrics_df.to_csv(metrics_path, index=False)
        logger.info(
            "Metrics saved to %s (%d structures)",
            metrics_path,
            len(metrics_df),
        )
        return metrics_df

    # ------------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------------

    def _generate_final_output(self) -> None:
        """Combine all metrics and generate final landscape + ref CSV."""
        if not self.all_metrics:
            return

        final_dir = os.path.join(self.config.general.output_dir, "final")
        os.makedirs(final_dir, exist_ok=True)

        all_df = pd.concat(self.all_metrics, ignore_index=True)
        all_csv_path = os.path.join(final_dir, "all_metrics.csv")
        all_df.to_csv(all_csv_path, index=False)
        logger.info(
            "All metrics (%d structures) saved to %s",
            len(all_df),
            all_csv_path,
        )

        # Build all_metrics_with_ref: append target PDB reference rows
        cfg = self.config
        ref_rows = []
        for target in cfg.enrichment.targets:
            row = {
                "PDB": os.path.abspath(target.pdb_path),
                "plddt": 100.0,
                "target": target.name,
                "round_num": -1,
            }
            # Reference RMSD to itself is 0, compute RMSD to other targets
            for other_target in cfg.enrichment.targets:
                col_name = self.rmsd_col_names[other_target.name]
                if other_target.name == target.name:
                    row[col_name] = 0.0
                else:
                    rmsd_arr = compute_rmsd_to_target(
                        pd.DataFrame([{"PDB": target.pdb_path}]),
                        other_target,
                        cfg.residue_start, cfg.residue_end,
                        n_jobs=cfg.general.n_jobs,
                    )
                    row[col_name] = float(rmsd_arr[0])
            ref_rows.append(row)

        if ref_rows:
            ref_df = pd.DataFrame(ref_rows)
            all_with_ref = pd.concat([all_df, ref_df], ignore_index=True)
        else:
            all_with_ref = all_df

        ref_csv_path = os.path.join(final_dir, "all_metrics_with_ref.csv")
        all_with_ref.to_csv(ref_csv_path, index=False)
        logger.info(
            "All metrics with references (%d structures) saved to %s",
            len(all_with_ref),
            ref_csv_path,
        )

        # RMSD landscape for the first two targets
        targets = cfg.enrichment.targets
        if len(targets) >= 2:
            plot_rmsd_landscape(
                all_df,
                [self.rmsd_col_names[targets[0].name], self.rmsd_col_names[targets[1].name]],
                [t.name for t in targets],
                os.path.join(final_dir, "rmsd_landscape.png"),
            )

        # CV landscape from the first two CVs (if every CV column exists)
        if all(cv in all_df.columns for cv in self.cv_names):
            plot_landscape(
                all_df,
                self.cv_names,
                os.path.join(final_dir, "cv_landscape.png"),
                color_col="target",
            )
