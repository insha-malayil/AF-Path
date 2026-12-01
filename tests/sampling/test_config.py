"""Tests for the Sampling Enrichment config loader."""
import json

import pytest

from af_path.sampling.config import load_config

YAML = """
general:
  msa_input: in.a3m
  output_dir: out
  structure_metrics_config: {cv}
sampling:
  num_sequences_N: 200
  group_size_m: 20
prediction:
  cuda_devices: "0,1"
  random_seed: null
enrichment:
  max_rounds: 4
  targets:
    - name: open
      pdb_path: open.pdb
    - name: closed
      pdb_path: closed.pdb
  convergence:
    rmsd_threshold: 1.0
    min_rounds: 2
"""


def _cv_json(tmp_path, basics):
    path = tmp_path / "cv.json"
    path.write_text(json.dumps({"basics": basics, "filter_criteria": []}))
    return str(path)


def _config(tmp_path, basics):
    path = tmp_path / "sampling.yaml"
    path.write_text(YAML.format(cv=_cv_json(tmp_path, basics)))
    return str(path)


def test_load_config_reads_sections_targets_and_residue_range(tmp_path):
    cfg = load_config(_config(tmp_path, {"full_index": {"start": 3, "end": 120}}))
    assert (cfg.residue_start, cfg.residue_end) == (3, 120)
    assert cfg.general.coverage_threshold == 0.7  # default
    assert (cfg.sampling.num_sequences_N, cfg.sampling.group_size_m, cfg.sampling.num_shuffles) == (200, 20, 1)
    assert cfg.prediction.cuda_devices == "0,1" and cfg.prediction.random_seed is None
    assert [(t.name, t.pdb_path) for t in cfg.enrichment.targets] == [("open", "open.pdb"), ("closed", "closed.pdb")]
    assert cfg.enrichment.max_rounds == 4 and cfg.enrichment.selection_percentile == 20
    conv = cfg.enrichment.convergence
    assert (conv.rmsd_threshold, conv.mean_rmsd_delta, conv.stable_rounds, conv.min_rounds) == (1.0, 0.1, 2, 2)


def test_residue_range_defaults_are_unset_until_loaded():
    from af_path.sampling.config import (EnrichmentConfig, GeneralConfig, PipelineConfig,
                                         PredictionConfig, SamplingConfig)
    cfg = PipelineConfig(general=GeneralConfig("in.a3m", "out", "cv.json"), sampling=SamplingConfig(),
                         prediction=PredictionConfig(), enrichment=EnrichmentConfig())
    assert (cfg.residue_start, cfg.residue_end) == (1, 0)


def test_missing_full_index_raises(tmp_path):
    with pytest.raises(ValueError, match="full_index"):
        load_config(_config(tmp_path, {"plddt_threshold": 0}))


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(YAML.format(cv=_cv_json(tmp_path, {"full_index": {"start": 1, "end": 5}}))
                    .replace("group_size_m: 20", "group_size_m: 20\n  group_size: 20"))
    with pytest.raises(TypeError, match="group_size"):
        load_config(str(path))


def test_general_n_jobs_defaults_to_none_and_loads_when_set(tmp_path):
    cfg = load_config(_config(tmp_path, {"full_index": {"start": 1, "end": 5}}))
    assert cfg.general.n_jobs is None
    path = tmp_path / "jobs.yaml"
    path.write_text(YAML.format(cv=_cv_json(tmp_path, {"full_index": {"start": 1, "end": 5}}))
                    .replace("  output_dir: out", "  output_dir: out\n  n_jobs: 3"))
    assert load_config(str(path)).general.n_jobs == 3
