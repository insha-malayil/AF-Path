"""system.n_residues is required wherever a colvars writer selects Cα atoms by residue range.

There is no protein-specific default: a config without it must fail with an error naming
system.n_residues. A geometric config without an endpoint anchor never needs it.
"""
import numpy as np
import pytest

from af_path.smwst.colvars import anchor_lines, geometric, pca, require_n_residues, rmsd


def _geometric_config(with_n_residues=True):
    cfg = {
        "cv": {
            "names": ["angle1"],
            "definitions": {
                "angle1": {"type": "angle", "domain1": [1, 2], "hinge": [3, 4], "domain2": [5, 6]},
            },
        },
    }
    if with_n_residues:
        cfg["system"] = {"n_residues": 6}
    return cfg


def test_require_n_residues_returns_value_and_raises_when_missing():
    assert require_n_residues({"system": {"n_residues": 214}}) == 214
    with pytest.raises(ValueError, match="system.n_residues"):
        require_n_residues({"system": {}})
    with pytest.raises(ValueError, match="system.n_residues"):
        require_n_residues({})


def test_anchor_lines_text():
    assert anchor_lines(214, "/refs/ref_open_ca.pdb", 5.0) == [
        "# --- Endpoint anchor: CA RMSD to crystal reference ---",
        "colvar {",
        "  name anchor_rmsd",
        "  rmsd {",
        "    atoms {",
        "      psfSegID PROT",
        "      atomNameResidueRange CA 1-214",
        "    }",
        "    refPositionsFile /refs/ref_open_ca.pdb",
        "  }",
        "}",
        "",
        "harmonic {",
        "  name restraint_anchor_rmsd",
        "  colvars anchor_rmsd",
        "  centers 0.0",
        "  forceConstant 5.0",
        "}",
        "",
    ]


def test_geometric_without_anchor_does_not_need_n_residues(tmp_path):
    out = tmp_path / "node.conf"
    geometric.write_colvars_config(0, [90.0], out, _geometric_config(with_n_residues=False))
    assert "anchor_rmsd" not in out.read_text()


def test_geometric_anchor_requires_n_residues(tmp_path):
    out = tmp_path / "node.conf"
    with pytest.raises(ValueError, match="system.n_residues"):
        geometric.write_colvars_config(0, [90.0], out, _geometric_config(with_n_residues=False),
                                       anchor_ref_pdb="/refs/ref_open_ca.pdb")
    geometric.write_colvars_config(0, [90.0], out, _geometric_config(),
                                   anchor_ref_pdb="/refs/ref_open_ca.pdb")
    assert "atomNameResidueRange CA 1-6" in out.read_text()


def test_rmsd_requires_n_residues(tmp_path):
    cfg = {"cv": {"names": ["rmsd_open"]}}
    with pytest.raises(ValueError, match="system.n_residues"):
        rmsd.write_colvars_config(0, [1.0], tmp_path / "node.conf", cfg, refs_dir=str(tmp_path))


def test_pca_requires_n_residues(tmp_path):
    mean_pdb = tmp_path / "mean_ca.pdb"
    mean_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00      PROT\n"
        "ATOM      2  CA  ALA A   2       1.000   0.000   0.000  1.00  0.00      PROT\n"
        "END\n"
    )
    cache = {"components": np.ones((1, 6))}
    with pytest.raises(ValueError, match="system.n_residues"):
        pca.write_colvars_config(0, [0.0], tmp_path / "node.conf", {"cv": {}},
                                 pca_model_cache=cache, cv_names=["PC1"], mean_ca_pdb=str(mean_pdb))
