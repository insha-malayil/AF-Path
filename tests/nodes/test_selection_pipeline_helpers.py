"""Tests for PhasedVGPipeline helper methods."""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

from af_path.nodes import selection_pipeline as sp
from af_path.nodes.config import EndpointConfig
from af_path.nodes.selection_pipeline import PhasedVGPipeline


def _ranges_pipeline(
    tmp_path: Path, pool: dict, cv_names=("q1_angle", "q2_angle"), cv_normalisation="range",
):
    metrics_csv = tmp_path / "metrics.csv"
    pd.DataFrame(pool).to_csv(metrics_csv, index=False)
    pipeline = PhasedVGPipeline.__new__(PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.metrics_csv = str(metrics_csv)
    pipeline.config.output_dir = str(tmp_path)
    pipeline.config.cv_normalisation = cv_normalisation
    pipeline.cv_names = list(cv_names)
    return pipeline


def test_compute_cv_ranges_reads_metrics_csv_and_caches(tmp_path: Path):
    """_compute_cv_ranges reads per-CV max-min from metrics_csv, once."""
    pipeline = _ranges_pipeline(tmp_path, {
        "PDB": ["a", "b", "c"],
        "q1_angle": [40.0, 60.0, 80.0],  # range = 40
        "q2_angle": [100.0, 120.0, 140.0],  # range = 40
        "plddt": [90, 91, 92],
    })
    ranges = pipeline._compute_cv_ranges()
    assert ranges == {"q1_angle": 40.0, "q2_angle": 40.0}
    assert pipeline._compute_cv_ranges() is ranges


def test_compute_cv_ranges_reads_augmented_csv_when_pool_lacks_cvs(tmp_path: Path):
    """CVs computed by Phase 1 live in initial_nodes/metrics_augmented.csv; ranges come from there."""
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "plddt": [90, 91]}, cv_names=("PC1", "PC2"),
    )
    (tmp_path / "initial_nodes").mkdir()
    augmented = tmp_path / "initial_nodes" / "metrics_augmented.csv"
    pd.DataFrame({"PDB": ["a", "b"], "PC1": [-10.0, 30.0], "PC2": [1.0, 6.0]}).to_csv(augmented, index=False)

    assert pipeline._compute_cv_ranges() == {"PC1": 40.0, "PC2": 5.0}
    saved = yaml.safe_load((tmp_path / "cv_ranges.yaml").read_text())
    assert saved["metrics_csv_source"] == str(augmented)


def test_compute_cv_ranges_missing_cv_raises(tmp_path: Path):
    """A CV found neither in metrics_csv nor in the augmented CSV is an error, not range 1.0."""
    pipeline = _ranges_pipeline(tmp_path, {"PDB": ["a", "b"], "q1_angle": [40.0, 80.0], "plddt": [90, 91]})
    with pytest.raises(ValueError, match="q1_angle|q2_angle"):
        pipeline._compute_cv_ranges()


def test_compute_cv_ranges_zero_range_raises(tmp_path: Path):
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "q1_angle": [40.0, 80.0], "q2_angle": [7.0, 7.0], "plddt": [90, 91]},
    )
    with pytest.raises(ValueError, match="q2_angle"):
        pipeline._compute_cv_ranges()


def test_compute_cv_ranges_rejects_folder_recorded_with_other_ranges(tmp_path: Path):
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "q1_angle": [40.0, 80.0], "q2_angle": [0.0, 20.0], "plddt": [90, 91]},
    )
    (tmp_path / "cv_ranges.yaml").write_text(yaml.safe_dump({"cv_ranges": {"q1_angle": 1.0, "q2_angle": 1.0}}))
    with pytest.raises(ValueError, match="different ranges"):
        pipeline._compute_cv_ranges()


def test_compute_cv_ranges_accepts_folder_recorded_with_same_ranges(tmp_path: Path):
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "q1_angle": [40.0, 80.0], "q2_angle": [0.0, 20.0], "plddt": [90, 91]},
    )
    record = tmp_path / "cv_ranges.yaml"
    record.write_text(yaml.safe_dump({"cv_ranges": {"q1_angle": 40.0, "q2_angle": 20.0}, "metrics_csv_source": "x"}))
    before = record.read_text()
    assert pipeline._compute_cv_ranges() == {"q1_angle": 40.0, "q2_angle": 20.0}
    assert record.read_text() == before


def test_compute_cv_ranges_writes_snapshot(tmp_path: Path):
    """cv_ranges are written to <output_dir>/cv_ranges.yaml for reproducibility."""
    pipeline = _ranges_pipeline(tmp_path, {
        "PDB": ["a", "b"], "q1_angle": [10.0, 50.0], "q2_angle": [5.0, 25.0], "plddt": [90, 91],
    })
    pipeline._compute_cv_ranges()
    loaded = yaml.safe_load((tmp_path / "cv_ranges.yaml").read_text())
    assert loaded["cv_ranges"] == {"q1_angle": 40.0, "q2_angle": 20.0}


def test_cv_normalisation_none_gives_unit_ranges_without_reading_the_pool(tmp_path: Path):
    """cv_normalisation "none": every range is 1.0 (native CV units), even when the pool
    CSV lacks the CV columns; the record names the mode."""
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "plddt": [90, 91]}, cv_names=("PC1", "PC2"),
        cv_normalisation="none",
    )
    ranges = pipeline._compute_cv_ranges()
    assert ranges == {"PC1": 1.0, "PC2": 1.0}
    assert pipeline._compute_cv_ranges() is ranges
    loaded = yaml.safe_load((tmp_path / "cv_ranges.yaml").read_text())
    assert loaded == {"cv_ranges": {"PC1": 1.0, "PC2": 1.0}, "cv_normalisation": "none"}


def test_cv_normalisation_none_accepts_folder_recorded_with_unit_ranges(tmp_path: Path):
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "q1_angle": [40.0, 80.0], "q2_angle": [0.0, 20.0], "plddt": [90, 91]},
        cv_normalisation="none",
    )
    record = tmp_path / "cv_ranges.yaml"
    record.write_text(yaml.safe_dump({"cv_ranges": {"q1_angle": 1.0, "q2_angle": 1.0}, "metrics_csv_source": "x"}))
    before = record.read_text()
    assert pipeline._compute_cv_ranges() == {"q1_angle": 1.0, "q2_angle": 1.0}
    assert record.read_text() == before


def test_cv_normalisation_none_rejects_folder_recorded_with_pool_ranges(tmp_path: Path):
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "q1_angle": [40.0, 80.0], "q2_angle": [0.0, 20.0], "plddt": [90, 91]},
        cv_normalisation="none",
    )
    (tmp_path / "cv_ranges.yaml").write_text(yaml.safe_dump({"cv_ranges": {"q1_angle": 40.0, "q2_angle": 20.0}}))
    with pytest.raises(ValueError, match="different ranges"):
        pipeline._compute_cv_ranges()


def test_cv_normalisation_range_still_rejects_folder_recorded_with_unit_ranges(tmp_path: Path):
    pipeline = _ranges_pipeline(
        tmp_path, {"PDB": ["a", "b"], "q1_angle": [40.0, 80.0], "q2_angle": [0.0, 20.0], "plddt": [90, 91]},
        cv_normalisation="range",
    )
    (tmp_path / "cv_ranges.yaml").write_text(yaml.safe_dump({"cv_ranges": {"q1_angle": 1.0, "q2_angle": 1.0}}))
    with pytest.raises(ValueError, match="different ranges"):
        pipeline._compute_cv_ranges()


def _write_phase4_outputs(selected_dir: Path):
    pd.DataFrame({
        "node_idx": [0, 1, 2],
        "node_label": ["start", "n1", "end"],
        "PDB": ["e_a.pdb", "n1.pdb", "e_b.pdb"],
        "pdb_dest": ["endpoint_A_start.pdb", "node_01.pdb", "endpoint_B_end.pdb"],
        "source_cluster": ["endpoint_A", "purified[node_01_1]", "endpoint_B"],
        "plddt": [100.0, 95.0, 100.0],
    }).to_csv(selected_dir / "nodes.csv", index=False)
    pd.DataFrame({
        "node_idx": [1], "node_label": ["1"],
        "vg_anchor_pdb": ["vg1.pdb"],
        "replaced_pdb": ["n1.pdb"],
        "source_cluster": ["purified[node_01_1]"],
        "plddt": [95.0], "cv_distance_to_anchor": [0.01],
        "fallback_rank": [0], "cv_distance_to_prev": [float("nan")],
    }).to_csv(selected_dir / "node_replacement.csv", index=False)


def test_phase4_resume_returns_existing_nodes_and_writes_only_the_txt_report(tmp_path: Path):
    """When nodes.csv AND node_replacement.csv both exist, Phase 4 resumes without recomputing."""
    selected_dir = tmp_path / "selected_nodes"
    selected_dir.mkdir()
    _write_phase4_outputs(selected_dir)

    pipeline = PhasedVGPipeline.__new__(PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.output_dir = str(tmp_path)
    vg_df = pd.DataFrame({"node_idx": [0, 1, 2], "node_label": ["A", "1", "B"]})
    result = pipeline._phase4_replace_nodes(
        vg_nodes_df=vg_df, pred_df=pd.DataFrame(), hybrid_df=pd.DataFrame(),
    )
    assert list(result["node_label"]) == ["start", "n1", "end"]

    # No path_quality_report.txt existed, so the resumed run writes it (and no CSV copy).
    pipeline._validate_final_path()
    report = (selected_dir / "path_quality_report.txt").read_text()
    assert "Intermediate nodes (replaced): 1" in report
    assert "\n\n\nReplacement" not in report
    assert not (selected_dir / "path_quality_report.csv").exists()


def test_phase4_resume_keeps_existing_quality_report(tmp_path: Path):
    selected_dir = tmp_path / "selected_nodes"
    selected_dir.mkdir()
    pd.DataFrame({"node_idx": [0, 1, 2], "node_label": ["start", "n1", "end"]}).to_csv(selected_dir / "nodes.csv", index=False)
    pd.DataFrame({"node_idx": [1], "replaced_pdb": ["n1.pdb"]}).to_csv(selected_dir / "node_replacement.csv", index=False)
    (selected_dir / "path_quality_report.txt").write_text("existing report\n")

    pipeline = PhasedVGPipeline.__new__(PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.output_dir = str(tmp_path)
    pipeline._phase4_replace_nodes(vg_nodes_df=pd.DataFrame(), pred_df=pd.DataFrame(), hybrid_df=pd.DataFrame())
    pipeline._validate_final_path()
    assert (selected_dir / "path_quality_report.txt").read_text() == "existing report\n"


def _phase2_pipeline(tmp_path: Path):
    pipeline = PhasedVGPipeline.__new__(PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.output_dir = str(tmp_path)
    pipeline.config.sampling_dir = str(tmp_path / "sampling")
    pipeline.cv_names = ["d", "a"]
    return pipeline


def test_phase2_without_sampled_pdbs_raises(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sp, "collect_sampled_pdbs", lambda d: [])
    with pytest.raises(FileNotFoundError, match="sampling"):
        _phase2_pipeline(tmp_path)._phase2_purification(pd.DataFrame())


def test_phase2_without_voted_msas_raises(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sp, "collect_sampled_pdbs", lambda d: ["x.pdb"])
    monkeypatch.setattr(sp, "read_source_sequences", lambda path: {})
    monkeypatch.setattr(sp, "collect_node_shuffled_a3ms", lambda voting_dir: {})
    vg = pd.DataFrame({"node_idx": [1], "node_label": ["1"], "pdb_dest": ["node_01_1.pdb"]})
    with pytest.raises(RuntimeError, match="shuffled A3M"):
        _phase2_pipeline(tmp_path)._phase2_purification(vg)


class _Provider:
    cv_names = ["d", "a", "extra"]

    def __init__(self):
        self.calls = []

    def compute_single(self, pdb_path):
        self.calls.append(pdb_path)
        return {"d": 1.5, "a": 30.0, "extra": 7.0, "plddt": 88.0}


def test_fill_endpoint_cvs_adds_missing_provider_cvs_only(tmp_path: Path):
    pipeline = PhasedVGPipeline.__new__(PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.endpoint_A = EndpointConfig("a.pdb", {"d": 9.0, "plddt": 100.0})
    pipeline.config.endpoint_B = EndpointConfig("b.pdb", {"d": 2.0, "a": 10.0, "extra": 3.0, "plddt": 100.0})
    pipeline.cv_provider = _Provider()

    pipeline._fill_endpoint_cvs()
    assert pipeline.config.endpoint_A.cv_values == {"d": 9.0, "plddt": 100.0, "a": 30.0, "extra": 7.0}
    assert pipeline.config.endpoint_B.cv_values == {"d": 2.0, "a": 10.0, "extra": 3.0, "plddt": 100.0}
    assert pipeline.cv_provider.calls == ["a.pdb"]


def test_fill_endpoint_cvs_takes_plddt_when_the_endpoint_has_none(tmp_path: Path):
    pipeline = PhasedVGPipeline.__new__(PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.endpoint_A = EndpointConfig("a.pdb", {})
    pipeline.config.endpoint_B = EndpointConfig("b.pdb", {"d": 2.0, "a": 10.0, "extra": 3.0, "plddt": 99.0})
    pipeline.cv_provider = _Provider()
    pipeline._fill_endpoint_cvs()
    assert pipeline.config.endpoint_A.cv_values["plddt"] == 88.0


def test_config_summary_is_logged(tmp_path: Path, monkeypatch):
    messages = []
    monkeypatch.setattr(sp.logger, "info", lambda msg, *args: messages.append(msg % args))
    pipeline = PhasedVGPipeline.__new__(PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.path_name = "Path_T"
    pipeline.config.endpoint_A = EndpointConfig("a.pdb", {"d": 1.0})
    pipeline.config.endpoint_B = EndpointConfig("b.pdb", {"d": 2.0})
    pipeline.config.num_intermediate_nodes = 5
    pipeline.config.ring_width = (0.85, 1.15)
    pipeline.config.cv_scaling = None
    pipeline.config.node_replacement.plddt_threshold = 90.0
    pipeline._log_config_summary()
    text = "\n".join(messages)
    assert "Endpoint A: a.pdb" in text and "Endpoint B: b.pdb" in text
    assert "5 intermediates" in text
