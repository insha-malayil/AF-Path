"""Tests for TargetedEnrichmentPipeline: selection, round bookkeeping, MSA seeding and final outputs."""
import json
import logging
import os
import random

import numpy as np
import pandas as pd
import pytest

from af_path.sampling import msa_processing as mp
from af_path.sampling import pipeline as pl
from af_path.sampling.config import (
    EnrichmentConfig,
    GeneralConfig,
    PipelineConfig,
    PredictionConfig,
    SamplingConfig,
    TargetState,
)

REF = np.random.default_rng(1).normal(0, 8, size=(20, 3))
POOL = {f">s{i}": "ACDE" for i in range(50)}


class _NoGPU:
    total_gpus = 1


def _write_pdb(path, coords):
    lines = [
        f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C"
        for i, (x, y, z) in enumerate(coords, start=1)
    ]
    path.write_text("\n".join(lines + ["END"]) + "\n")
    return str(path)


@pytest.fixture
def make_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "create_executor", lambda *a, **kw: _NoGPU())
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    cv_json = tmp_path / "cv.json"
    cv_json.write_text(json.dumps({
        "basics": {"plddt_threshold": 0, "full_index": {"start": 1, "end": 20}},
        "filter_criteria": [
            {"name": "cv1", "type": "distance", "indices": {"set1": [1], "set2": [20]}},
            {"name": "cv2", "type": "distance", "indices": {"set1": [2], "set2": [19]}},
        ],
    }))

    def make(targets=(), percentile=20, seed=None):
        cfg = PipelineConfig(
            general=GeneralConfig("in.a3m", str(tmp_path / "out"), str(cv_json)),
            sampling=SamplingConfig(seed=seed),
            prediction=PredictionConfig(),
            enrichment=EnrichmentConfig(selection_percentile=percentile, targets=list(targets)),
            residue_start=1,
            residue_end=20,
        )
        return pl.TargetedEnrichmentPipeline(cfg)

    return make


OPEN = TargetState("open", "open.pdb")


def test_select_closest_keeps_the_lowest_percentile_and_skips_nan(make_pipeline):
    p = make_pipeline([OPEN], percentile=40)
    df = pd.DataFrame({"PDB": list("abcdef"), "rmsd_open": [5.0, 1.0, np.nan, 3.0, 2.0, 4.0]})
    assert list(p._select_closest(df, OPEN)["PDB"]) == ["b", "e"]  # 40th percentile of 1..5 = 2.6


def test_select_closest_with_no_valid_rmsd_selects_nothing(make_pipeline, monkeypatch):
    p = make_pipeline([OPEN])
    warnings = []
    monkeypatch.setattr(pl.logger, "warning", lambda msg, *args: warnings.append(msg % args))
    df = pd.DataFrame({"PDB": ["a", "b"], "rmsd_open": [np.nan, np.nan]})
    assert p._select_closest(df, OPEN).empty
    assert warnings == ["Target 'open': no structure has a valid RMSD; nothing to select"]


def test_record_round_tags_rows_and_rounds_history(make_pipeline):
    p = make_pipeline([OPEN])
    df = pd.DataFrame({"PDB": ["a", "b", "c"], "rmsd_open": [2.0, np.nan, 1.23456]})
    history = [{"round": 2, "min_rmsd": 3.0, "mean_rmsd": 3.5}]

    min_rmsd, mean_rmsd = p._record_round(df, OPEN, 3, history)
    assert (min_rmsd, mean_rmsd) == (1.23456, pytest.approx(1.61728))
    assert history[-1] == {"round": 3, "min_rmsd": 1.2346, "mean_rmsd": 1.6173}
    assert p.all_metrics[-1] is df
    assert df["target"].tolist() == ["open"] * 3 and df["round_num"].tolist() == [3] * 3


def test_sampling_seed_makes_msa_draws_repeatable(make_pipeline):
    first, second = make_pipeline(seed=7), make_pipeline(seed=7)
    assert list(mp.random_subsample(POOL, 10, first.rng)) == list(mp.random_subsample(POOL, 10, second.rng))
    groups = [mp.split_into_groups(POOL, "q", "ACDE", 10, rng=p.rng) for p in (first, second)]
    assert [list(g) for g in groups[0]] == [list(g) for g in groups[1]]
    assert make_pipeline().rng is None


def test_unseeded_draws_use_the_module_level_random():
    random.seed(3)
    drawn = list(mp.random_subsample(POOL, 10))
    random.seed(3)
    assert drawn == random.sample(list(POOL), 10)


def test_final_output_writes_tables_reference_rows_and_plots(make_pipeline, tmp_path):
    closed_coords = REF.copy()
    closed_coords[10:] += 3.0
    targets = [
        TargetState("open", _write_pdb(tmp_path / "open.pdb", REF)),
        TargetState("closed", _write_pdb(tmp_path / "closed.pdb", closed_coords)),
    ]
    p = make_pipeline(targets)
    p.all_metrics = [pd.DataFrame({
        "PDB": ["m1.pdb", "m2.pdb"], "plddt": [90.0, 80.0], "cv1": [1.0, 2.0], "cv2": [3.0, 4.0],
        "rmsd_open": [1.0, 2.0], "rmsd_closed": [2.0, 1.0], "target": ["initial", "open"], "round_num": [0, 1],
    })]

    p._generate_final_output()
    final = tmp_path / "out" / "final"
    assert sorted(os.listdir(final)) == [
        "all_metrics.csv", "all_metrics_with_ref.csv", "cv_landscape.png", "rmsd_landscape.png",
    ]
    ref = pd.read_csv(final / "all_metrics_with_ref.csv").iloc[-2:]
    assert ref["round_num"].tolist() == [-1, -1] and ref["target"].tolist() == ["open", "closed"]
    assert ref["PDB"].tolist() == [os.path.abspath(t.pdb_path) for t in targets]
    assert ref["rmsd_open"].iloc[0] == 0.0 and ref["rmsd_closed"].iloc[1] == 0.0
    assert ref["rmsd_closed"].iloc[0] == pytest.approx(ref["rmsd_open"].iloc[1]) and ref["rmsd_closed"].iloc[0] > 1.0


def _run_with_targets(p, tmp_path, monkeypatch, enrichment):
    os.makedirs(tmp_path / "out", exist_ok=True)
    monkeypatch.setattr(p, "_run_initial_round",
                        lambda: pd.DataFrame({"PDB": ["a.pdb"], "plddt": [90.0], "rmsd_open": [1.0]}))
    monkeypatch.setattr(p, "_run_targeted_enrichment", enrichment)
    monkeypatch.setattr(p, "_generate_final_output", lambda: None)
    p.run()


def test_run_reports_failed_targets_in_its_final_message(make_pipeline, tmp_path, monkeypatch, caplog):
    def fail(target, initial_metrics):
        raise RuntimeError("no predictions")
    p = make_pipeline([OPEN])
    with caplog.at_level(logging.INFO, logger="af_path"):
        _run_with_targets(p, tmp_path, monkeypatch, fail)
    messages = [r.getMessage() for r in caplog.records]
    assert "Pipeline completed with 1 failed target(s): ['open']" in messages
    assert "Pipeline completed successfully" not in messages
    assert any(m.startswith("Target 'open' failed: no predictions") for m in messages)


def test_run_reports_success_when_every_target_ran(make_pipeline, tmp_path, monkeypatch, caplog):
    p = make_pipeline([OPEN])
    with caplog.at_level(logging.INFO, logger="af_path"):
        _run_with_targets(p, tmp_path, monkeypatch, lambda target, initial_metrics: None)
    messages = [r.getMessage() for r in caplog.records]
    assert "Pipeline completed successfully" in messages
    assert not any(m.startswith("Pipeline completed with") for m in messages)
