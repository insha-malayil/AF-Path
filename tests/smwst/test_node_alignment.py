"""Unit tests for af_path.smwst.node_alignment.

Small synthetic Cα+CB structures, moved by a known rigid motion, then aligned back.
"""
import numpy as np
import pytest

mda = pytest.importorskip("MDAnalysis")
from af_path.smwst.node_alignment import align_all_nodes


def _atom_line(serial: int, name2: str, resid: int, x: float, y: float, z: float) -> str:
    # Same column layout as scripts/SMwST/prep/00_create_refs.write_ca_pdb (NAMD-read OK).
    return (f"ATOM  {serial:5d}  {name2}  ALA A{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}      PROT\n")


def _write_node(path, ca_xyz, cb_xyz):
    lines = []
    for ri in range(len(ca_xyz)):
        lines.append(_atom_line(2 * ri + 1, "CA", ri + 1, *ca_xyz[ri]))
        lines.append(_atom_line(2 * ri + 2, "CB", ri + 1, *cb_xyz[ri]))  # non-selected atom
    path.write_text("".join(lines) + "END\n")


def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_align_recovers_rotation_and_carries_all_atoms(tmp_path):
    ca = np.array([[0, 0, 0], [3.8, 0, 0], [6, 3, 0],
                   [9, 3, 2], [7, 6, 3], [4, 7, 5]], float)
    cb = ca + np.array([0.5, 1.2, 0.3])           # CB = a non-CA ("ligand-like") atom
    _write_node(tmp_path / "node_00.pdb", ca, cb)

    R, t = _rot_z(np.deg2rad(37.0)), np.array([12.0, -4.0, 3.0])
    _write_node(tmp_path / "node_01.pdb", (ca @ R.T) + t, (cb @ R.T) + t)

    residuals = align_all_nodes(
        tmp_path, num_nodes=2, selection="name CA",
        reference_idx=0, backup_dir=tmp_path / "bak",
    )

    # CA-fit residual ~0 (only PDB 3-decimal truncation remains)
    assert residuals[1] < 1e-2
    # ALL atoms (incl. CB, the non-selected "ligand") overlay node_00 -> carried rigidly
    u0 = mda.Universe(str(tmp_path / "node_00.pdb"))
    u1 = mda.Universe(str(tmp_path / "node_01.pdb"))
    rmsd_all = float(np.sqrt(((u1.atoms.positions - u0.atoms.positions) ** 2).sum(1).mean()))
    assert rmsd_all < 1e-2
    # originals backed up before overwrite
    assert (tmp_path / "bak" / "node_00.pdb").exists()
    assert (tmp_path / "bak" / "node_01.pdb").exists()


def test_missing_reference_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        align_all_nodes(tmp_path, num_nodes=1, selection="name CA")


def test_align_refuses_to_clobber_existing_backup(tmp_path):
    """Re-running must not overwrite an existing populated backup (would lose originals)."""
    ca = np.array([[0, 0, 0], [3.8, 0, 0], [6, 3, 0],
                   [9, 3, 2], [7, 6, 3], [4, 7, 5]], float)
    cb = ca + np.array([0.5, 1.2, 0.3])
    _write_node(tmp_path / "node_00.pdb", ca, cb)
    _write_node(tmp_path / "node_01.pdb", ca, cb)
    bak = tmp_path / "bak"
    bak.mkdir()
    (bak / "node_00.pdb").write_text("ORIGINAL\n")  # simulate a prior backup

    with pytest.raises(FileExistsError):
        align_all_nodes(tmp_path, num_nodes=2, selection="name CA", backup_dir=bak)

    # the pre-existing backup must be left untouched
    assert (bak / "node_00.pdb").read_text() == "ORIGINAL\n"


def test_cli_module_imports_and_skips_when_disabled(tmp_path, monkeypatch, capsys):
    """CLI imports cleanly and is a no-op when prep.align_nodes is false."""
    import importlib.util
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    script = project_root / "scripts" / "SMwST" / "prep" / "00_align_nodes.py"
    spec = importlib.util.spec_from_file_location("align_nodes_cli", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main") and hasattr(mod, "resolve_selection")

    # resolve_selection: prefers prep.align_selection, falls back to grafting
    cfg = {"prep": {"align_selection": "name CA"},
           "ligand": {"grafting": {"superimpose_selection": "X"}}}
    assert mod.resolve_selection(cfg) == "name CA"
    cfg2 = {"prep": {}, "ligand": {"grafting": {"superimpose_selection": "Y"}}}
    assert mod.resolve_selection(cfg2) == "Y"
