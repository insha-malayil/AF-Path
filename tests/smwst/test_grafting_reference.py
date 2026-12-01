"""Unit tests for af_path.smwst.grafting.graft_ligand_from_reference.

Small synthetic structures: an apo node (Cα + CB), and a reference holo PDB that is
the same protein moved by a known rigid motion plus a two-atom ligand. The graft must
keep the node as written and place the ligand in the node's frame.
"""
import numpy as np
import pytest

mda = pytest.importorskip("MDAnalysis")
from af_path.smwst.grafting import graft_ligand_from_reference, reference_ligand_pdb

CA = np.array([[0, 0, 0], [3.8, 0, 0], [6, 3, 0],
               [9, 3, 2], [7, 6, 3], [4, 7, 5]], float)
CB = CA + np.array([0.5, 1.2, 0.3])
LIG = np.array([[4.0, 3.0, 6.0], [5.2, 3.4, 6.8]])     # ligand atoms in the node frame


def _line(rec: str, serial: int, name: str, resname: str, resid: int, xyz) -> str:
    return (f"{rec:<6s}{serial:5d}  {name:<3s} {resname:>3s} A{resid:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.00:6.2f}{0.00:6.2f}      PROT\n")


def _protein_lines(ca, cb):
    lines = []
    for ri in range(len(ca)):
        lines.append(_line("ATOM", 2 * ri + 1, "CA", "ALA", ri + 1, ca[ri]))
        lines.append(_line("ATOM", 2 * ri + 2, "CB", "ALA", ri + 1, cb[ri]))
    return lines


def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def system(tmp_path):
    node = tmp_path / "node.pdb"
    node.write_text("".join(_protein_lines(CA, CB)) + "END\n")
    R, t = _rot_z(np.deg2rad(41.0)), np.array([10.0, -3.0, 7.0])
    move = lambda x: (x @ R.T) + t                      # noqa: E731
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    ref = ref_dir / "holo.pdb"
    lines = _protein_lines(move(CA), move(CB))
    lines.append(_line("HETATM", 13, "PA", "LIG", 215, move(LIG)[0]))
    lines.append(_line("HETATM", 14, "PG", "LIG", 215, move(LIG)[1]))
    lines.append(_line("HETATM", 15, "O1", "HOH", 300, move(np.array([1.0, 1.0, 1.0]))))
    ref.write_text("".join(lines) + "END\n")
    config = {"ligand": {"enabled": True, "source_pdb": "reference/holo.pdb",
                         "resname": "LIG", "resid": 215,
                         "grafting": {"superimpose_selection": "protein and name CA"}}}
    return tmp_path, node, config


def test_ligand_lands_in_node_frame_and_node_is_unchanged(system):
    root, node, config = system
    out = root / "out.pdb"
    qc = graft_ligand_from_reference(node, out, config, project_root=root)
    assert qc["n_ligand_atoms"] == 2
    assert qc["core_align_rmsd"] < 1e-3
    u_out, u_node = mda.Universe(str(out)), mda.Universe(str(node))
    assert len(u_out.atoms) == len(u_node.atoms) + 2
    np.testing.assert_allclose(u_out.atoms[:-2].positions, u_node.atoms.positions, atol=1e-3)
    lig = u_out.select_atoms("resname LIG and resid 215")
    assert list(lig.names) == ["PA", "PG"]
    np.testing.assert_allclose(lig.positions, LIG, atol=1e-2)


def test_resid_restricts_the_ligand_selection(system):
    root, node, config = system
    config["ligand"]["resid"] = 999
    with pytest.raises(ValueError, match="No ligand atoms"):
        graft_ligand_from_reference(node, root / "out.pdb", config, project_root=root)
    assert not (root / "out.pdb").exists()


def test_reference_path_resolution(system):
    root, _, config = system
    assert reference_ligand_pdb(config, root) == (root / "reference/holo.pdb").resolve()
    config["ligand"]["source_pdb"] = str(root / "reference/holo.pdb")      # absolute
    assert reference_ligand_pdb(config, root / "elsewhere") == (root / "reference/holo.pdb")
    config["ligand"]["source_pdb"] = "reference/missing.pdb"
    with pytest.raises(FileNotFoundError, match="Reference holo PDB not found"):
        reference_ligand_pdb(config, root)
    config["ligand"]["source_pdb"] = None
    with pytest.raises(ValueError, match="ligand.source_pdb"):
        reference_ligand_pdb(config, root)
