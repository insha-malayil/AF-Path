"""Tests for node voting: RMSD criterion and cache, failure guards, voting output."""
import json
import random

import pandas as pd
import pytest

import af_path.nodes.node_voting as nv


class _FakeAnalyzer:
    """Stands in for StructureAnalyzer; returns one RMSD per sampled PDB."""
    calls = 0
    rmsd = 0.5
    criteria = None

    def process_pdbs_parallel(self, pdbs, filter_criteria, basics, plddt_threshold):
        type(self).calls += 1
        type(self).criteria = filter_criteria
        name = filter_criteria[0]["name"]
        if self.rmsd is None:
            return {p: {"plddt": 90.0} for p in pdbs}
        return {p: {"plddt": 90.0, name: self.rmsd} for p in pdbs}


@pytest.fixture
def fake_analyzer(monkeypatch):
    _FakeAnalyzer.calls = 0
    _FakeAnalyzer.rmsd = 0.5
    _FakeAnalyzer.criteria = None
    monkeypatch.setattr(nv, "StructureAnalyzer", _FakeAnalyzer)
    return _FakeAnalyzer


def _node_pdb(tmp_path, text="ATOM node\n"):
    p = tmp_path / "node_01_1.pdb"
    p.write_text(text)
    return str(p)


def _precompute(tmp_path, node_pdb, sampled):
    return nv.precompute_rmsd(
        node_pdb=node_pdb, node_name="node_01_1", sampled_pdbs=sampled,
        output_dir=str(tmp_path / "voting"), residue_start=1, residue_end=10,
    )


def _rmsd_config(tmp_path, criterion):
    path = tmp_path / "voting_rmsd.json"
    path.write_text(json.dumps({
        "basics": {"plddt_threshold": 0, "composite_metrics": [], "full_index": {"start": 1, "end": 50}},
        "filter_criteria": [{"name": "d", "type": "distance"}, criterion],
    }))
    return str(path)


def test_rmsd_criterion_takes_residues_from_the_config(tmp_path):
    sup = [{"start": 1, "end": 10}, {"start": 30, "end": 50}]
    rmsd = [{"start": 11, "end": 29}]
    config = _rmsd_config(tmp_path, {"name": "r", "type": "rmsd",
                                     "superposition_indices": sup, "rmsd_indices": rmsd})
    criteria, basics = nv._build_rmsd_filter_criteria("node.pdb", "node_rmsd", config)
    assert criteria == [{"name": "node_rmsd", "type": "rmsd", "superposition_indices": sup,
                         "rmsd_indices": rmsd, "ref_pdb": "node.pdb"}]
    assert basics["full_index"] == {"start": 1, "end": 50}


def test_all_atom_rmsd_criterion_stays_all_atom(tmp_path):
    criteria, _ = nv._build_rmsd_filter_criteria(
        "node.pdb", "node_rmsd", _rmsd_config(tmp_path, {"name": "r", "type": "all_atom_rmsd"}))
    assert criteria[0]["type"] == "all_atom_rmsd"
    # The criterion gives no residues, so both sets are basics.full_index
    assert criteria[0]["superposition_indices"] == criteria[0]["rmsd_indices"] == {"start": 1, "end": 50}


def test_rmsd_criterion_without_config_uses_the_residue_range():
    criteria, basics = nv._build_rmsd_filter_criteria("node.pdb", "node_rmsd", None, 3, 40)
    assert criteria[0]["type"] == "rmsd"
    assert criteria[0]["superposition_indices"] == criteria[0]["rmsd_indices"] == {"start": 3, "end": 40}
    assert basics == {"full_index": {"start": 3, "end": 40}}


def test_rmsd_cache_writes_fingerprint_and_is_reused(tmp_path, fake_analyzer):
    node = _node_pdb(tmp_path)
    csv_path = _precompute(tmp_path, node, ["a.pdb", "b.pdb"])
    assert fake_analyzer.criteria[0]["ref_pdb"] == node
    fp = json.loads((tmp_path / "voting" / "precomputed_rmsd" / "node_01_1.fingerprint.json").read_text())
    assert fp["n_sampled_pdbs"] == 2 and len(fp["node_pdb_md5"]) == 32
    assert len(pd.read_csv(csv_path)) == 2

    assert _precompute(tmp_path, node, ["a.pdb", "b.pdb"]) == csv_path
    assert fake_analyzer.calls == 1


def test_rmsd_cache_rejects_changed_node_pdb(tmp_path, fake_analyzer):
    node = _node_pdb(tmp_path)
    _precompute(tmp_path, node, ["a.pdb", "b.pdb"])
    _node_pdb(tmp_path, text="ATOM a different structure\n")
    with pytest.raises(ValueError, match="Move that output_dir aside"):
        _precompute(tmp_path, node, ["a.pdb", "b.pdb"])


def test_rmsd_cache_rejects_changed_sampled_pool(tmp_path, fake_analyzer):
    node = _node_pdb(tmp_path)
    _precompute(tmp_path, node, ["a.pdb", "b.pdb"])
    with pytest.raises(ValueError, match="Move that output_dir aside"):
        _precompute(tmp_path, node, ["a.pdb", "b.pdb", "c.pdb"])


def test_rmsd_cache_without_fingerprint_is_reused(tmp_path, fake_analyzer):
    node = _node_pdb(tmp_path)
    rmsd_dir = tmp_path / "voting" / "precomputed_rmsd"
    rmsd_dir.mkdir(parents=True)
    pd.DataFrame({"PDB": ["a.pdb"], "plddt": [90.0], "node_01_1_rmsd": [0.4]}).to_csv(
        rmsd_dir / "node_01_1.csv", index=False)

    _precompute(tmp_path, node, ["a.pdb", "b.pdb"])
    assert fake_analyzer.calls == 0
    assert not (rmsd_dir / "node_01_1.fingerprint.json").exists()


def test_all_rmsd_failed_raises_and_caches_nothing(tmp_path, fake_analyzer):
    fake_analyzer.rmsd = None
    node = _node_pdb(tmp_path)
    with pytest.raises(ValueError, match="No RMSD could be computed"):
        _precompute(tmp_path, node, ["a.pdb", "b.pdb"])
    assert not (tmp_path / "voting" / "precomputed_rmsd" / "node_01_1.csv").exists()


SOURCE = {"query": "MKV", "s1": "MKA", "s2": "MKC", "s3": "MKD"}


def _voting_inputs(tmp_path, sampled_headers):
    """One sampled structure with its group a3m, plus its RMSD CSV."""
    batch = tmp_path / "sampling" / "batch_1"
    batch.mkdir(parents=True)
    pdb = batch / "group_1_unrelaxed_rank_001_model_1.pdb"
    pdb.write_text("")
    with open(batch / "group_1.a3m", "w") as f:
        f.write(">query\nMKV\n")
        for h in sampled_headers:
            f.write(f">{h}\nMKV\n")
    rmsd_csv = tmp_path / "node_01_1.csv"
    pd.DataFrame({"PDB": [str(pdb)], "plddt": [90.0], "node_01_1_rmsd": [0.2]}).to_csv(rmsd_csv, index=False)
    return str(rmsd_csv)


def _vote(tmp_path, rmsd_csv, source_sequences, out="voting", **kwargs):
    return nv.process_node_occurrence_shuffled(
        node_name="node_01_1", rmsd_csv=rmsd_csv, rmsd_threshold=1.0,
        max_structures=10, sequence_pool_size=5, sequences_per_shuffle=2,
        num_shuffles=2, source_sequences=source_sequences,
        output_dir=str(tmp_path / out), random_seed=43, **kwargs,
    )


def test_voting_writes_shuffles_and_seeds(tmp_path):
    rmsd_csv = _voting_inputs(tmp_path, ["s1", "s2", "s3"])
    out = _vote(tmp_path, rmsd_csv, SOURCE)
    assert out["n_output_sequences"] == 2
    seq_dir = tmp_path / "voting" / "node_sequences" / "node_01_1"
    assert sorted(p.name for p in seq_dir.iterdir()) == [
        "pure_sequences_shuffle_01.a3m", "pure_sequences_shuffle_02.a3m", "random_seeds.tsv"]
    assert len(nv.read_a3m_headers(str(seq_dir / "pure_sequences_shuffle_01.a3m"))) == 2


def test_recorded_seed_rebuilds_each_shuffle(tmp_path):
    rmsd_csv = _voting_inputs(tmp_path, ["s1", "s2", "s3"])
    _vote(tmp_path, rmsd_csv, SOURCE)
    seq_dir = tmp_path / "voting" / "node_sequences" / "node_01_1"
    seeds = pd.read_csv(seq_dir / "random_seeds.tsv", sep="\t")
    assert len(seeds) == 2
    for row in seeds.itertuples():
        # equal vote counts keep first-seen order, so the pool is s1, s2, s3
        expected = random.Random(int(row.seed)).sample(["s1", "s2", "s3"], 2)
        text = (seq_dir / row.a3m).read_text()
        assert text == ">query\nMKV\n" + "".join(f">{h}\n{SOURCE[h]}\n" for h in expected)


def test_group_a3m_headers_are_read_once_with_a_shared_cache(tmp_path):
    rmsd_csv = _voting_inputs(tmp_path, ["s1", "s2", "s3"])
    cache = {}
    _vote(tmp_path, rmsd_csv, SOURCE, a3m_header_cache=cache)
    pdb = pd.read_csv(rmsd_csv)["PDB"].iloc[0]
    assert cache == {pdb: ["s1", "s2", "s3"]}

    (tmp_path / "sampling" / "batch_1" / "group_1.a3m").unlink()
    _vote(tmp_path, rmsd_csv, SOURCE, out="voting_again", a3m_header_cache=cache)
    first = tmp_path / "voting" / "node_sequences" / "node_01_1"
    again = tmp_path / "voting_again" / "node_sequences" / "node_01_1"
    for name in ("pure_sequences_shuffle_01.a3m", "pure_sequences_shuffle_02.a3m"):
        assert (again / name).read_text() == (first / name).read_text()


def test_voting_raises_when_no_voted_header_is_in_source_msa(tmp_path):
    rmsd_csv = _voting_inputs(tmp_path, ["s1", "s2"])
    source = {"query": "MKV", "other1": "MKA", "other2": "MKC"}
    with pytest.raises(ValueError, match="none of the 2 voted sequence headers"):
        _vote(tmp_path, rmsd_csv, source)
