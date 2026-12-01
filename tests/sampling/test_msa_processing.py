"""Tests for MSA coverage filtering, subsampling, grouping, batching and the resume checks."""
import random

import pytest

from af_path.sampling import msa_processing as mp
from af_path.utils.sequence_processing import read_a3m_to_dict

QUERY = "ACDEFGHIKL"


def _write_a3m(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{h}\n{s}\n" for h, s in records))
    return str(path)


def _seqs(n):
    return {f">s{i}": QUERY for i in range(n)}


def test_filter_by_coverage_drops_the_query_and_gappy_sequences(tmp_path):
    a3m = _write_a3m(tmp_path / "in.a3m", [
        (">q", QUERY), (">full", QUERY), (">cov80", "ACDEFGHI--"), (">cov50", "ACDEF-----"),
    ])
    header, seq, kept = mp.filter_by_coverage(a3m, 0.7)
    assert (header, seq) == ("q", QUERY)
    assert list(kept) == [">full", ">cov80"]


def test_random_subsample_draws_without_replacement():
    random.seed(0)
    picked = mp.random_subsample(_seqs(20), 7)
    assert len(picked) == 7 and set(picked) <= set(_seqs(20))
    with pytest.raises(ValueError, match="Requested 21 sequences but only 20 available"):
        mp.random_subsample(_seqs(20), 21)


def test_split_into_groups_prefixes_every_group_with_the_query():
    random.seed(0)
    groups = mp.split_into_groups(_seqs(25), "q", QUERY, 10)
    assert [len(g) for g in groups] == [11, 11, 6]
    assert all(next(iter(g.items())) == (">q", QUERY) for g in groups)
    members = [h for g in groups for h in list(g)[1:]]
    assert sorted(members) == sorted(_seqs(25))
    assert mp.split_into_groups({}, "q", QUERY, 10) == []


def test_organize_batches_numbers_groups_across_batches(tmp_path):
    groups = [{">q": QUERY, f">s{i}": QUERY} for i in range(5)]
    dirs = mp.organize_batches(groups, 2, str(tmp_path))
    assert [d[len(str(tmp_path)) + 1:] for d in dirs] == ["batch_1", "batch_2"]
    assert sorted(p.name for p in (tmp_path / "batch_1").iterdir()) == ["group_1.a3m", "group_2.a3m", "group_3.a3m"]
    assert sorted(p.name for p in (tmp_path / "batch_2").iterdir()) == ["group_4.a3m", "group_5.a3m"]
    assert read_a3m_to_dict(str(tmp_path / "batch_2" / "group_5.a3m")) == groups[4]


def test_organize_batches_never_creates_empty_batches(tmp_path):
    groups = [{">q": QUERY} for _ in range(3)]
    assert len(mp.organize_batches(groups, 8, str(tmp_path))) == 3
    assert mp.organize_batches([], 8, str(tmp_path / "none")) == []


def test_a3m_completeness_needs_contiguous_group_numbers(tmp_path):
    assert mp.check_a3m_completeness(str(tmp_path)) is False
    _write_a3m(tmp_path / "batch_1" / "group_1.a3m", [(">q", QUERY)])
    _write_a3m(tmp_path / "batch_2" / "group_2.a3m", [(">q", QUERY)])
    assert mp.check_a3m_completeness(str(tmp_path)) is True
    _write_a3m(tmp_path / "batch_2" / "group_4.a3m", [(">q", QUERY)])
    assert mp.check_a3m_completeness(str(tmp_path)) is False


def test_a3m_completeness_rejects_unexpected_names(tmp_path):
    _write_a3m(tmp_path / "batch_1" / "group_x.a3m", [(">q", QUERY)])
    assert mp.check_a3m_completeness(str(tmp_path)) is False


def test_pdb_completeness_lists_batches_with_a_missing_prediction(tmp_path):
    for batch, group in (("batch_1", 1), ("batch_1", 2), ("batch_2", 3)):
        _write_a3m(tmp_path / batch / f"group_{group}.a3m", [(">q", QUERY)])
    (tmp_path / "batch_1" / "group_1_unrelaxed_rank_001.pdb").write_text("END\n")
    (tmp_path / "batch_1" / "group_2_unrelaxed_rank_001.pdb").write_text("END\n")
    assert mp.check_pdb_completeness(str(tmp_path)) == [str(tmp_path / "batch_2")]
    (tmp_path / "batch_2" / "group_3_unrelaxed_rank_001.pdb").write_text("END\n")
    assert mp.check_pdb_completeness(str(tmp_path)) == []


def test_collect_sequences_skips_each_query_and_keeps_the_first_copy(tmp_path):
    a = _write_a3m(tmp_path / "a.a3m", [(">q", QUERY), (">s1", "AAAAAAAAAA"), (">s2", "CCCCCCCCCC")])
    b = _write_a3m(tmp_path / "b.a3m", [(">q", QUERY), (">s2", "GGGGGGGGGG"), (">s3", "DDDDDDDDDD")])
    assert mp.collect_sequences_from_groups([a, b]) == {
        ">s1": "AAAAAAAAAA", ">s2": "CCCCCCCCCC", ">s3": "DDDDDDDDDD",
    }
