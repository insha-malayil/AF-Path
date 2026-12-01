"""Tests for PCACVProvider (reference, cache, projection), chain selection and the provider factory."""
import numpy as np
import pytest

from af_path.utils import cv_provider as cvp


def _write_pdb(path, coords, chain="A", bfactor=90.0):
    lines = [
        f"ATOM  {i:5d}  CA  ALA {chain}{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}           C"
        for i, (x, y, z) in enumerate(coords, start=1)
    ]
    path.write_text("\n".join(lines + ["END"]) + "\n")
    return str(path)


REF = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [5.0, 3.5, 0.0], [8.0, 4.0, 2.0], [10.0, 7.0, 1.0]])


def _corpus(tmp_path, n=6):
    rng = np.random.default_rng(0)
    return [_write_pdb(tmp_path / f"s{i}.pdb", REF + rng.normal(0, 0.8, REF.shape)) for i in range(n)]


def _fitted(tmp_path):
    p = cvp.PCACVProvider(_write_pdb(tmp_path / "ref.pdb", REF), n_components=2)
    p.fit(_corpus(tmp_path))
    return p


def test_n_ca_is_auto_detected(tmp_path):
    p = cvp.PCACVProvider(_write_pdb(tmp_path / "ref.pdb", REF))
    assert p.residue_range == (1, 5)
    assert p._ref_coords.shape == (5, 3)


def test_matching_n_ca_is_accepted(tmp_path):
    p = cvp.PCACVProvider(_write_pdb(tmp_path / "ref.pdb", REF), n_ca=5)
    assert p.residue_range == (1, 5)


def test_n_ca_mismatch_raises_at_construction(tmp_path):
    with pytest.raises(ValueError, match="n_ca=4, but reference_pdb .* has 5 CA atoms"):
        cvp.PCACVProvider(_write_pdb(tmp_path / "ref.pdb", REF), n_ca=4)


def test_unreadable_reference_raises(tmp_path):
    bad = tmp_path / "empty.pdb"
    bad.write_text("END\n")
    with pytest.raises(ValueError, match="Could not read CA coordinates"):
        cvp.PCACVProvider(str(bad))


def test_cache_with_same_reference_is_reused(tmp_path):
    ref = _write_pdb(tmp_path / "ref.pdb", REF)
    cache = str(tmp_path / "cache")
    first = cvp.PCACVProvider(ref, n_components=2, cache_dir=cache)
    first.fit(_corpus(tmp_path))
    again = cvp.PCACVProvider(ref, n_components=2, cache_dir=cache)
    assert again._fitted
    np.testing.assert_array_equal(again._pca.components_, first._pca.components_)


def test_cache_fitted_on_other_reference_raises(tmp_path):
    cache = str(tmp_path / "cache")
    first = cvp.PCACVProvider(_write_pdb(tmp_path / "ref.pdb", REF), n_components=2, cache_dir=cache)
    first.fit(_corpus(tmp_path))
    other = _write_pdb(tmp_path / "other.pdb", REF + 1.5)
    with pytest.raises(ValueError, match="different reference structure"):
        cvp.PCACVProvider(other, n_components=2, cache_dir=cache)


def test_select_chain_prefers_a_then_first(tmp_path):
    from Bio.PDB import PDBParser
    two = tmp_path / "two.pdb"
    b_pdb = tmp_path / "b.pdb"
    _write_pdb(b_pdb, REF[:2], chain="B")
    _write_pdb(tmp_path / "a.pdb", REF[:3], chain="A")
    two.write_text(b_pdb.read_text().replace("END\n", "") + (tmp_path / "a.pdb").read_text())
    model = PDBParser(QUIET=True).get_structure("s", str(two))[0]
    assert cvp.select_chain(model).id == "A"
    only_b = PDBParser(QUIET=True).get_structure("s", str(b_pdb))[0]
    assert cvp.select_chain(only_b).id == "B"


def test_align_with_plddt_reads_coordinates_and_bfactors_once(tmp_path):
    pdb = _write_pdb(tmp_path / "x.pdb", REF + 0.2, bfactor=81.0)
    vec, plddt = cvp._align_with_plddt(pdb, REF, 5)
    np.testing.assert_array_equal(vec, cvp.align_one_pdb(pdb, REF, 5))
    assert plddt == 81.0
    assert cvp._align_with_plddt(pdb, REF, 4) is None


def test_projection_rows_carry_pcs_and_plddt(tmp_path):
    p = _fitted(tmp_path)
    good = _write_pdb(tmp_path / "good.pdb", REF + 0.3, bfactor=72.5)
    short = _write_pdb(tmp_path / "short.pdb", REF[:4])

    df = p.compute_batch([good, short])
    assert list(df.columns) == ["PDB", "PC1", "PC2", "plddt"]
    assert df["PDB"].tolist() == [good]  # the structure with the wrong CA count is dropped
    assert df["plddt"].tolist() == [72.5]
    assert p.compute_single(good) == pytest.approx({k: df.iloc[0][k] for k in ("PC1", "PC2", "plddt")})
    with pytest.raises(ValueError, match="Could not extract 5 CA coords"):
        p.compute_single(short)


def test_pca_axis_labels(tmp_path):
    p = _fitted(tmp_path)
    ratio = p._pca.explained_variance_ratio_
    assert p.axis_label("PC1") == f"PC1 ({ratio[0] * 100:.1f}% variance)"
    assert p.axis_label("PC3") == "PC3"
    assert p.axis_label("plddt") == "plddt"
    assert cvp.PCACVProvider(_write_pdb(tmp_path / "unfitted.pdb", REF)).axis_label("PC1") == "PC1"


def test_factory_builds_pca_provider_with_cache_subdir(tmp_path):
    ref = _write_pdb(tmp_path / "ref.pdb", REF)
    p = cvp.create_cv_provider(
        "pca", pca_config={"reference_pdb": ref, "n_components": 2, "n_ca": 0},
        cache_dir=str(tmp_path / "out"),
    )
    assert isinstance(p, cvp.PCACVProvider)
    assert p._cache_dir == str(tmp_path / "out" / "pca_cache")
    assert p.residue_range == (1, 5)  # n_ca 0 = detect from the reference


@pytest.mark.parametrize("kwargs, match", [
    ({"cv_source": "pca"}, "pca config section required"),
    ({"cv_source": "structure_metrics"}, "structure_metrics_config required"),
    ({"cv_source": "tica"}, "Unknown cv_source"),
])
def test_factory_rejects_incomplete_or_unknown_sources(kwargs, match):
    with pytest.raises(ValueError, match=match):
        cvp.create_cv_provider(**kwargs)
