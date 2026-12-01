"""Tests for post-voting prediction dispatch and analysis."""
from pathlib import Path

import pandas as pd

import af_path.nodes.post_voting as pv


def test_collect_and_setup_keep_an_existing_prediction_a3m(tmp_path):
    seq_dir = tmp_path / "node_voting" / "node_sequences"
    (seq_dir / "node_00_A").mkdir(parents=True)  # no shuffle files: not collected
    node_dir = seq_dir / "node_01_1"
    node_dir.mkdir()
    shuffle = node_dir / "pure_sequences_shuffle_01.a3m"
    shuffle.write_text(">query\nMKV\n>s1\nMKA\n")

    a3ms = pv.collect_node_shuffled_a3ms(str(tmp_path / "node_voting"))
    assert a3ms == {"node_01_1": [str(shuffle)]}
    dirs = pv.setup_prediction_dirs_shuffled(a3ms, str(tmp_path / "predictions"))
    dest = Path(dirs["node_01_1__shuffle_01"]) / "pure_sequences.a3m"
    assert dest.read_text() == shuffle.read_text()

    # ColabFold rewrites the copy in place; setting up again must not overwrite it
    dest.write_text(">query\nMKV\n#rewritten\n")
    pv.setup_prediction_dirs_shuffled(a3ms, str(tmp_path / "predictions"))
    assert dest.read_text() == ">query\nMKV\n#rewritten\n"


def test_run_predictions_writes_seed_log_where_caller_says(tmp_path, monkeypatch):
    predictions = tmp_path / "predictions"
    dirs = {}
    for node in ("node_01_1", "node_02_2"):
        d = predictions / node / "shuffle_01"
        d.mkdir(parents=True)
        dirs[f"{node}__shuffle_01"] = str(d)

    calls = []
    monkeypatch.setattr(pv, "submit_and_wait", lambda **kw: calls.append(kw))
    seed_log = str(predictions / "random_seeds.tsv")
    pv.run_predictions(pred_dirs=dirs, num_models=1, num_seeds=1, num_recycle=1,
                       seed_log_path=seed_log)

    assert len(calls) == 1
    assert calls[0]["seed_log_path"] == seed_log
    assert len(calls[0]["pred_dirs"]) == 2


def test_run_predictions_skips_complete_dirs(tmp_path, monkeypatch):
    d = tmp_path / "predictions" / "node_01_1" / "shuffle_01"
    d.mkdir(parents=True)
    (d / "pure_sequences_unrelaxed_rank_001_model_1.pdb").write_text("")

    calls = []
    monkeypatch.setattr(pv, "submit_and_wait", lambda **kw: calls.append(kw))
    pv.run_predictions(pred_dirs={"node_01_1__shuffle_01": str(d)}, num_models=1,
                       num_seeds=1, num_recycle=1,
                       seed_log_path=str(tmp_path / "predictions" / "random_seeds.tsv"))
    assert calls == []


class _Provider:
    def __init__(self):
        self.seen = None

    def compute_batch(self, pdb_files):
        self.seen = [Path(p).name for p in pdb_files]
        return pd.DataFrame({"PDB": pdb_files, "cv1": [1.0] * len(pdb_files)})


def _nodes():
    return pd.DataFrame({"node_idx": [1], "node_label": ["1"], "cv1_actual": [1.0]})


def test_analyze_uses_only_unrelaxed_pdbs(tmp_path):
    d = tmp_path / "node_01_1" / "shuffle_01"
    d.mkdir(parents=True)
    (d / "x_unrelaxed_rank_001_model_1.pdb").write_text("")
    (d / "x_relaxed_rank_001_model_1.pdb").write_text("")

    provider = _Provider()
    pred_df, _ = pv.analyze_predictions_shuffled(
        {"node_01_1__shuffle_01": str(d)}, _nodes(), provider, ["cv1"])
    assert provider.seen == ["x_unrelaxed_rank_001_model_1.pdb"]
    assert pred_df["node"].tolist() == ["node_01_1"]
    assert pred_df["shuffle"].tolist() == ["01"]


def test_analyze_ignores_dir_without_unrelaxed_pdbs(tmp_path):
    d = tmp_path / "node_01_1" / "shuffle_01"
    d.mkdir(parents=True)
    (d / "x_relaxed_rank_001_model_1.pdb").write_text("")

    provider = _Provider()
    pred_df, node_df = pv.analyze_predictions_shuffled(
        {"node_01_1__shuffle_01": str(d)}, _nodes(), provider, ["cv1"])
    assert provider.seen is None
    assert pred_df.empty
    assert node_df["node"].tolist() == ["node_01_1"]
