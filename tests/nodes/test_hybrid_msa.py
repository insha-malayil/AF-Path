"""Tests for hybrid MSA generation: ratios, recorded seeds, resume guard, PDB selection."""
from pathlib import Path

import pandas as pd
import pytest

import af_path.nodes.hybrid_msa as hm
from af_path.nodes.hybrid_msa import (
    analyze_hybrid_structures,
    compute_hybrid_ratios,
    generate_hybrid_msas,
    read_node_pool_headers,
    run_hybrid_predictions,
    write_shuffled_hybrid_a3m,
)
from af_path.nodes.node_voting import read_source_sequences
from af_path.nodes.post_voting import collect_node_shuffled_a3ms


def _write_a3m(path, headers, sequences):
    with open(path, "w") as f:
        for h in headers:
            f.write(f">{h}\n{sequences[h]}\n")


def _fixture(tmp_path):
    """Source MSA + node_voting dir with 3 intermediate nodes and an empty endpoint dir."""
    sequences = {"query": "MKVLAAGG"}
    for i in range(30):
        sequences[f"s{i:02d}"] = "MKVLAAG" + "ACDEFGHIKL"[i % 10]
    source = tmp_path / "source.a3m"
    _write_a3m(source, list(sequences), sequences)

    voting_dir = tmp_path / "node_voting"
    seq_dir = voting_dir / "node_sequences"
    (seq_dir / "node_00_A").mkdir(parents=True)  # endpoint: no purified sequences
    for k, node in enumerate(["node_01_1", "node_02_2", "node_03_3"]):
        node_dir = seq_dir / node
        node_dir.mkdir()
        pool = [f"s{i:02d}" for i in range(10 * k, 10 * k + 10)]
        # two overlapping shuffle files drawn from the same pool
        _write_a3m(node_dir / "pure_sequences_shuffle_01.a3m", ["query"] + pool[:7], sequences)
        _write_a3m(node_dir / "pure_sequences_shuffle_02.a3m", ["query"] + pool[3:], sequences)
    return voting_dir, source


def _generate(voting_dir, source, out, **kwargs):
    args = dict(top_k=6, num_shuffles_per_ratio=2, target_pairs=[(1, 2)],
                ratio_fractions=[0.5])
    args.update(kwargs)
    return generate_hybrid_msas(str(voting_dir), str(source), str(out), **args)


@pytest.mark.parametrize("top_k, ratios, expected", [
    (16, [0.25, 0.5, 0.75], [(4, 12), (8, 8), (12, 4)]),
    (16, (0.333, 0.667), [(5, 11), (11, 5)]),
    (6, [0.5, 1.0], [(3, 3)]),  # a ratio leaving nothing for B is dropped
])
def test_compute_hybrid_ratios(top_k, ratios, expected):
    assert compute_hybrid_ratios(top_k, ratios=ratios) == expected


def test_node_pool_is_union_of_shuffle_files(tmp_path):
    voting_dir, _ = _fixture(tmp_path)
    a3ms = collect_node_shuffled_a3ms(str(voting_dir))
    assert "node_00_A" not in a3ms
    assert read_node_pool_headers(a3ms["node_01_1"]) == [f"s{i:02d}" for i in range(10)]


def test_recorded_seed_rebuilds_each_a3m(tmp_path):
    voting_dir, source = _fixture(tmp_path)
    manifest = _generate(voting_dir, source, tmp_path / "hybrid")
    assert len(manifest) == 2

    on_disk = pd.read_csv(tmp_path / "hybrid" / "manifest.csv")
    assert list(on_disk.columns) == hm.MANIFEST_COLUMNS
    assert on_disk["shuffle_seed"].notna().all()

    sequences = read_source_sequences(str(source))
    a3ms = collect_node_shuffled_a3ms(str(voting_dir))
    for row in on_disk.itertuples():
        rebuilt = tmp_path / f"rebuilt_{row.shuffle}.a3m"
        write_shuffled_hybrid_a3m(
            str(rebuilt), int(row.shuffle_seed), "query", sequences["query"],
            read_node_pool_headers(a3ms[row.node_a]),
            read_node_pool_headers(a3ms[row.node_b]),
            int(row.n_from_a), int(row.n_from_b), sequences,
        )
        assert rebuilt.read_bytes() == Path(row.a3m_path).read_bytes()


def test_hybrid_a3m_takes_n_a_from_a_then_new_headers_from_b(tmp_path):
    sequences = {"query": "Q", "a1": "A", "a2": "B", "b1": "C", "b2": "D"}
    out = tmp_path / "h.a3m"
    hm.write_hybrid_a3m(str(out), "query", "Q", ["a1", "a2"], ["a1", "b1", "b2"], 2, 2, sequences)
    assert out.read_text() == ">query\nQ\n>a1\nA\n>a2\nB\n>b1\nC\n"


def test_missing_node_sequences_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="node_sequences"):
        generate_hybrid_msas(str(tmp_path / "node_voting"), "unused.a3m", str(tmp_path / "hybrid"),
                             top_k=6, num_shuffles_per_ratio=1, ratio_fractions=[0.5])


def test_seed_base_gives_the_pair_its_seeds(tmp_path):
    """shuffle_seed values come from random.Random(seed_base + first node index) in MSA order."""
    import random
    voting_dir, source = _fixture(tmp_path)
    manifest = _generate(voting_dir, source, tmp_path / "hybrid", seed_base=7)
    rng = random.Random(7 + hm.node_index("node_01_1"))
    assert manifest["shuffle_seed"].tolist() == [rng.randint(1, 2**31 - 1) for _ in range(2)]
    assert hm.node_index("node_05_5") == 5 and hm.node_index("node_00_A") == 0


def test_same_seed_base_rewrites_identical_msas(tmp_path):
    voting_dir, source = _fixture(tmp_path)
    first = _generate(voting_dir, source, tmp_path / "h1")
    again = _generate(voting_dir, source, tmp_path / "h2")
    other = _generate(voting_dir, source, tmp_path / "h3", seed_base=1)
    assert first["shuffle_seed"].tolist() == again["shuffle_seed"].tolist()
    assert first["shuffle_seed"].tolist() != other["shuffle_seed"].tolist()
    for a, b in zip(first["a3m_path"], again["a3m_path"]):
        assert Path(a).read_bytes() == Path(b).read_bytes()


def test_existing_a3m_without_manifest_is_rewritten_from_its_seed(tmp_path):
    voting_dir, source = _fixture(tmp_path)
    out = tmp_path / "hybrid"
    stale = out / "pair_node_01_1__node_02_2" / "ratio_03_03" / "shuffle_01.a3m"
    stale.parent.mkdir(parents=True)
    stale.write_text(">query\nMKVLAAGG\n")

    manifest = _generate(voting_dir, source, out)
    assert stale.read_text() != ">query\nMKVLAAGG\n"
    assert manifest["shuffle_seed"].notna().all()
    assert stale.read_bytes() == Path(_generate(voting_dir, source, tmp_path / "fresh")["a3m_path"][0]).read_bytes()


def test_resume_returns_manifest_for_same_request(tmp_path):
    voting_dir, source = _fixture(tmp_path)
    first = _generate(voting_dir, source, tmp_path / "hybrid")
    again = _generate(voting_dir, source, tmp_path / "hybrid")
    assert again["a3m_path"].tolist() == first["a3m_path"].tolist()
    assert again["shuffle_seed"].tolist() == first["shuffle_seed"].tolist()


@pytest.mark.parametrize("change", [
    {"target_pairs": [(2, 3)]},
    {"target_pairs": [(1, 2), (2, 3)]},
    {"num_shuffles_per_ratio": 3},
    {"ratio_fractions": [0.5, 0.667]},
])
def test_resume_rejects_manifest_for_different_request(tmp_path, change):
    voting_dir, source = _fixture(tmp_path)
    _generate(voting_dir, source, tmp_path / "hybrid")
    with pytest.raises(ValueError, match="Move that output_dir aside"):
        _generate(voting_dir, source, tmp_path / "hybrid", **change)


def test_skipped_endpoint_pair_does_not_trip_resume(tmp_path):
    voting_dir, source = _fixture(tmp_path)
    request = {"target_pairs": [(0, 1), (1, 2)]}
    first = _generate(voting_dir, source, tmp_path / "hybrid", **request)
    assert set(first["pair"]) == {"pair_node_01_1__node_02_2"}
    again = _generate(voting_dir, source, tmp_path / "hybrid", **request)
    assert len(again) == len(first)


def test_empty_manifest_can_be_resumed(tmp_path):
    voting_dir, source = _fixture(tmp_path)
    request = {"target_pairs": [(0, 1)]}  # endpoint only: nothing to generate
    first = _generate(voting_dir, source, tmp_path / "hybrid", **request)
    assert first.empty
    again = _generate(voting_dir, source, tmp_path / "hybrid", **request)
    assert again.empty


def test_only_unrelaxed_pdbs_are_counted(tmp_path, monkeypatch):
    ratio_dir = tmp_path / "hybrid" / "pair_x__y" / "ratio_03_03"
    ratio_dir.mkdir(parents=True)
    (ratio_dir / "shuffle_01.a3m").write_text(">query\nMKV\n")
    (ratio_dir / "shuffle_01_relaxed_rank_001_model_1.pdb").write_text("")

    submitted = []
    monkeypatch.setattr(hm, "submit_and_wait", lambda pred_dirs, **_: submitted.append(pred_dirs))
    run_hybrid_predictions(str(tmp_path / "hybrid"), num_models=1, num_seeds=1, num_recycle=1)
    assert submitted == [[str(ratio_dir)]]

    (ratio_dir / "shuffle_01_unrelaxed_rank_001_model_1.pdb").write_text("")
    submitted.clear()
    run_hybrid_predictions(str(tmp_path / "hybrid"), num_models=1, num_seeds=1, num_recycle=1)
    assert submitted == []


def test_ratio_dir_is_pending_until_every_a3m_has_its_models(tmp_path, monkeypatch):
    ratio_dir = tmp_path / "hybrid" / "pair_x__y" / "ratio_03_03"
    ratio_dir.mkdir(parents=True)
    for s in ("01", "02"):
        (ratio_dir / f"shuffle_{s}.a3m").write_text(">query\nMKV\n")
    (ratio_dir / "shuffle_01_unrelaxed_rank_001_model_1.pdb").write_text("")

    submitted = []
    monkeypatch.setattr(hm, "submit_and_wait", lambda pred_dirs, **_: submitted.append(pred_dirs))
    run_hybrid_predictions(str(tmp_path / "hybrid"), num_models=1, num_seeds=1, num_recycle=1)
    assert submitted == [[str(ratio_dir)]]

    (ratio_dir / "shuffle_02_unrelaxed_rank_001_model_1.pdb").write_text("")
    submitted.clear()
    run_hybrid_predictions(str(tmp_path / "hybrid"), num_models=1, num_seeds=1, num_recycle=1)
    assert submitted == []


class _Provider:
    cv_names = ["cv1", "cv2"]

    def compute_batch(self, pdb_files):
        self.seen = list(pdb_files)
        return pd.DataFrame({"PDB": pdb_files})


def test_only_unrelaxed_pdbs_are_analyzed(tmp_path):
    ratio_dir = tmp_path / "hybrid" / "pair_x__y" / "ratio_03_03"
    ratio_dir.mkdir(parents=True)
    (ratio_dir / "shuffle_01_unrelaxed_rank_001_model_1.pdb").write_text("")
    (ratio_dir / "shuffle_01_relaxed_rank_001_model_1.pdb").write_text("")

    provider = _Provider()
    analyze_hybrid_structures(str(tmp_path / "hybrid"), provider)
    assert [Path(p).name for p in provider.seen] == ["shuffle_01_unrelaxed_rank_001_model_1.pdb"]


def test_hybrid_metrics_rows_follow_sorted_paths(tmp_path):
    root = tmp_path / "hybrid"
    for pair in ("pair_node_18_18__node_19_19", "pair_node_08_8__node_09_9"):  # created out of order
        ratio_dir = root / pair / "ratio_03_03"
        ratio_dir.mkdir(parents=True)
        for s in ("02", "01"):
            (ratio_dir / f"shuffle_{s}_unrelaxed_rank_001_model_1.pdb").write_text("")

    provider = _Provider()
    df = analyze_hybrid_structures(str(root), provider)
    assert len(provider.seen) == 4 and provider.seen == sorted(provider.seen)
    assert df["PDB"].tolist() == provider.seen


def test_cached_hybrid_metrics_missing_a_cv_warns(tmp_path, monkeypatch):
    root = tmp_path / "hybrid"
    root.mkdir()
    pd.DataFrame({"PDB": ["x.pdb"], "cv1": [1.0]}).to_csv(root / "all_hybrid_metrics.csv", index=False)
    warnings = []
    monkeypatch.setattr(hm.logger, "warning", lambda msg, *args: warnings.append(msg % args))

    df = analyze_hybrid_structures(str(root), _Provider())
    assert len(df) == 1
    assert len(warnings) == 1 and "['cv2']" in warnings[0]
