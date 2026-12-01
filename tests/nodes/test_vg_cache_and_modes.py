"""Phase 1 helpers: Ca coordinate cache, n_ca auto-detect, kNN density, endpoint lookup."""
import numpy as np
import pandas as pd
import pytest

from af_path.nodes import selection_algorithm as sa

REF = "/x/ref.pdb"


@pytest.fixture
def aligned_calls(monkeypatch):
    """Stand-ins for PDB reading; records which PDBs were (re)aligned."""
    calls = []
    monkeypatch.setattr(sa, "get_ca_coords", lambda pdb, n_ca: np.zeros((n_ca, 3)))

    def _align(pdb, ref_coords, n_ca):
        calls.append(pdb)
        return np.full(n_ca * 3, float(len(calls)))

    monkeypatch.setattr(sa, "align_one_pdb", _align)
    return calls


def test_cache_reused_for_same_pdb_list_and_reference(tmp_path, aligned_calls):
    cache = str(tmp_path / "ca.npz")
    pdbs = ["/x/a.pdb", "/x/b.pdb"]
    first, valid_first = sa.load_ca_coords(pdbs, REF, 2, cache, n_jobs=1)
    n_aligned = len(aligned_calls)
    second, valid_second = sa.load_ca_coords(pdbs, REF, 2, cache, n_jobs=1)
    assert len(aligned_calls) == n_aligned
    np.testing.assert_array_equal(first, second)
    assert valid_first == valid_second


def test_cache_rebuilt_when_pdb_list_changes(tmp_path, aligned_calls):
    cache = str(tmp_path / "ca.npz")
    sa.load_ca_coords(["/x/a.pdb", "/x/b.pdb"], REF, 2, cache, n_jobs=1)
    sa.load_ca_coords(["/x/b.pdb", "/x/c.pdb"], REF, 2, cache, n_jobs=1)
    assert aligned_calls[-2:] == ["/x/b.pdb", "/x/c.pdb"]


def test_cache_rebuilt_when_reference_changes(tmp_path, aligned_calls):
    cache = str(tmp_path / "ca.npz")
    pdbs = ["/x/a.pdb", "/x/b.pdb"]
    sa.load_ca_coords(pdbs, REF, 2, cache, n_jobs=1)
    sa.load_ca_coords(pdbs, "/x/other_ref.pdb", 2, cache, n_jobs=1)
    assert aligned_calls == pdbs + pdbs


def test_cache_without_pdb_list_is_rebuilt(tmp_path, aligned_calls):
    cache = str(tmp_path / "ca.npz")
    np.savez_compressed(cache, coords=np.zeros((2, 6)), valid_indices=np.array([0, 1]))
    pdbs = ["/x/a.pdb", "/x/b.pdb"]
    sa.load_ca_coords(pdbs, REF, 2, cache, n_jobs=1)
    assert aligned_calls == pdbs


def test_n_ca_zero_uses_every_reference_ca(monkeypatch):
    asked = []

    def fake_get(pdb, n_ca):
        asked.append(n_ca)
        return np.zeros((4, 3))

    monkeypatch.setattr(sa, "get_ca_coords", fake_get)
    monkeypatch.setattr(sa, "align_one_pdb", lambda pdb, ref_coords, n_ca: np.zeros(n_ca * 3))
    coords, valid = sa.load_ca_coords(["/x/a.pdb"], REF, 0, None, n_jobs=1)
    assert asked == [None]
    assert coords.shape == (1, 12) and valid == [0]


def test_unreadable_reference_raises(monkeypatch):
    monkeypatch.setattr(sa, "get_ca_coords", lambda pdb, n_ca: None)
    with pytest.raises(ValueError, match="ref.pdb"):
        sa.load_ca_coords(["/x/a.pdb"], REF, 0, None, n_jobs=1)


def test_knn_density_is_normalised_inverse_mean_neighbour_distance():
    # nearest-neighbor distances 1, 1, 1, 8 -> densities 1, 1, 1, 1/8 -> normalized
    coords = np.array([[0.0], [1.0], [2.0], [10.0]])
    np.testing.assert_allclose(sa.compute_knn_density(coords, k=1, n_jobs=1), [1.0, 1.0, 1.0, 0.0])


def _pool():
    return pd.DataFrame({"PDB": [
        "b1/group_1_unrelaxed.pdb", "b2/group_1_unrelaxed.pdb", "refs/open.pdb",
    ]})


def test_find_pdb_iloc_matches_same_path_then_unique_file_name():
    df = _pool()
    assert sa._find_pdb_iloc(df, "b2/group_1_unrelaxed.pdb", "PDB") == 1
    assert sa._find_pdb_iloc(df, "/elsewhere/open.pdb", "PDB") == 2
    assert sa._find_pdb_iloc(df, "missing.pdb", "PDB") is None


def test_find_pdb_iloc_rejects_an_ambiguous_file_name():
    with pytest.raises(ValueError, match="2 rows"):
        sa._find_pdb_iloc(_pool(), "/elsewhere/group_1_unrelaxed.pdb", "PDB")

