"""Unit tests for af_path.smwst.refs (uses stable reference crystals)."""
from pathlib import Path

from af_path.smwst.refs import extract_ca_pdb, create_crystal_anchor_refs

PROJECT = Path(__file__).resolve().parents[2]
OPEN_HOLO = PROJECT / "examples/adk/inputs/holo/open_holo.pdb"
CLOSED_HOLO = PROJECT / "examples/adk/inputs/holo/closed_holo.pdb"


def test_extract_ca_pdb_counts_214_and_forces_segid(tmp_path):
    out = tmp_path / "ref_open_ca.pdb"
    n = extract_ca_pdb(OPEN_HOLO, out)
    assert n == 214
    lines = out.read_text().splitlines()
    assert lines[-1] == "END"
    atom_lines = [l for l in lines if l.startswith("ATOM")]
    assert len(atom_lines) == 214
    assert all(l[12:16].strip() == "CA" for l in atom_lines)   # Cα only
    assert all(l[72:].strip() == "PROT" for l in atom_lines)   # NAMD segID


def test_create_crystal_anchor_refs_writes_both(tmp_path):
    refs_dir = tmp_path / "refs"
    open_out, closed_out = create_crystal_anchor_refs(OPEN_HOLO, CLOSED_HOLO, refs_dir)
    assert open_out == refs_dir / "ref_open_ca.pdb"
    assert closed_out == refs_dir / "ref_closed_ca.pdb"
    # 214 Cα + END line each
    assert len(open_out.read_text().splitlines()) == 215
    assert len(closed_out.read_text().splitlines()) == 215
