"""The per-image restraint PDB must give B=1 only to the ligand heavy atoms.

A water in another segment can share the ligand's resid. The ligand must be
picked by residue name and resid, so that water keeps B=0.
"""

import MDAnalysis as mda
import numpy as np
import pytest

from af_path.umbrella.image_prep import build_starting_state, fast_write_pdb_ca_edits
from af_path.umbrella.ligand import get_ligand_resname

LIG_RESNAME = "AP5"
LIG_RESID = 215

# (record, name, resname, chain, resid, segid)
ATOMS = [
    ("ATOM", "N", "GLY", "P", 1, "PROT"),
    ("ATOM", "CA", "GLY", "P", 1, "PROT"),
    ("ATOM", "CA", "ALA", "P", 2, "PROT"),
    ("ATOM", "CA", "SER", "P", 3, "PROT"),
    ("ATOM", "PA", "AP5", "L", 215, "LIG"),
    ("ATOM", "O1A", "AP5", "L", 215, "LIG"),
    ("ATOM", "C1F", "AP5", "L", 215, "LIG"),
    ("ATOM", "H1F", "AP5", "L", 215, "LIG"),
    ("ATOM", "OH2", "TIP3", "W", 215, "WT1"),
    ("ATOM", "H1", "TIP3", "W", 215, "WT1"),
    ("ATOM", "H2", "TIP3", "W", 215, "WT1"),
]
LIG_HEAVY = {("AP5", "PA"), ("AP5", "O1A"), ("AP5", "C1F")}


def _pdb_lines():
    lines = []
    for i, (rec, name, resname, chain, resid, segid) in enumerate(ATOMS, start=1):
        name_field = f" {name:<3}" if len(name) < 4 else name
        lines.append(
            f"{rec:<6}{i:5d} {name_field}{' '}{resname:<4}{chain}{resid:4d}    "
            f"{float(i):8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}      "
            f"{segid:<4}{name[0]:>2}\n"
        )
    lines.append("END\n")
    return lines


def _b_by_atom(path):
    out = {}
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            key = (line[17:21].strip(), line[12:16].strip(), line[72:76].strip())
            out[key] = float(line[60:66])
    return out


def test_template_parses_as_expected(tmp_path):
    pdb = tmp_path / "t.pdb"
    pdb.write_text("".join(_pdb_lines()))
    u = mda.Universe(str(pdb))
    assert len(u.select_atoms(f"resid {LIG_RESID}")) == 7
    assert len(u.select_atoms(f"resname {LIG_RESNAME} and resid {LIG_RESID} "
                              f"and not name H*")) == 3


def test_restraint_pdb_skips_water_sharing_ligand_resid(tmp_path):
    out = tmp_path / "restraint.pdb"
    fast_write_pdb_ca_edits(
        template_pdb_path=_pdb_lines(),
        output_pdb_path=str(out),
        new_ca_positions=np.zeros((3, 3)),
        ca_b_factor=100.0,
        non_ca_b_factor=0.0,
        ca_resid_range=(1, 3),
        ligand_resid=LIG_RESID,
        ligand_resname=LIG_RESNAME,
        ligand_b_factor=1.0,
        new_ligand_positions=np.ones((3, 3)),
    )
    b = _b_by_atom(out)
    for (resname, name, segid), val in b.items():
        if name == "CA":
            assert val == 100.0
        elif (resname, name) in LIG_HEAVY:
            assert val == 1.0
        else:
            assert val == 0.0, (resname, name, segid)
    assert b[("TIP3", "OH2", "WT1")] == 0.0
    assert b[("AP5", "H1F", "LIG")] == 0.0
    assert sum(1 for v in b.values() if v == 1.0) == 3


def test_ligand_positions_go_to_ligand_atoms_only(tmp_path):
    out = tmp_path / "start.pdb"
    fast_write_pdb_ca_edits(
        template_pdb_path=_pdb_lines(),
        output_pdb_path=str(out),
        ca_resid_range=(1, 3),
        ligand_resid=LIG_RESID,
        ligand_resname=LIG_RESNAME,
        ligand_b_factor=0.0,
        new_ligand_positions=np.full((3, 3), 9.0),
    )
    for line in open(out):
        if not line.startswith("ATOM"):
            continue
        y = float(line[38:46])
        if (line[17:21].strip(), line[12:16].strip()) in LIG_HEAVY:
            assert y == 9.0
        else:
            assert y == 0.0


def test_too_many_ligand_positions_raise(tmp_path):
    # Four new positions for three ligand heavy atoms raise ValueError.
    with pytest.raises(ValueError):
        fast_write_pdb_ca_edits(
            template_pdb_path=_pdb_lines(),
            output_pdb_path=str(tmp_path / "x.pdb"),
            ca_resid_range=(1, 3),
            ligand_resid=LIG_RESID,
            ligand_resname=LIG_RESNAME,
            new_ligand_positions=np.zeros((4, 3)),
        )


def test_resid_without_resname_raises(tmp_path):
    with pytest.raises(ValueError):
        fast_write_pdb_ca_edits(
            template_pdb_path=_pdb_lines(),
            output_pdb_path=str(tmp_path / "x.pdb"),
            ca_resid_range=(1, 3),
            ligand_resid=LIG_RESID,
        )


def test_build_starting_state_restraint_pdb(tmp_path):
    lines = _pdb_lines()
    node_pdb = tmp_path / "node.pdb"
    node_pdb.write_text("".join(lines))
    u = mda.Universe(str(node_pdb))
    image_pdb = tmp_path / "image.pdb"
    u.select_atoms("name CA and resid 1-3").write(str(image_pdb))
    for name in ("node.vel", "node.xsc"):
        (tmp_path / name).write_text("")
    cache = {"universe": u, "positions": u.atoms.positions.copy(),
             "box": [50.0, 50.0, 50.0, 90.0, 90.0, 90.0], "pdb_lines": lines}

    paths = build_starting_state(
        node_psf="unused", node_pdb=str(node_pdb), node_coor="unused",
        node_vel=str(tmp_path / "node.vel"), node_xsc=str(tmp_path / "node.xsc"),
        spline_image_pdb=str(image_pdb), out_dir=str(tmp_path / "out"), image_idx=23,
        ca_restraint_k=100.0, ca_selection="name CA and resid 1-3",
        ca_resid_range=(1, 3), cached_node_data=cache,
        ligand_resid=LIG_RESID, ligand_resname=LIG_RESNAME,
    )
    b = _b_by_atom(paths["restraint_pdb"])
    assert b[("TIP3", "OH2", "WT1")] == 0.0
    assert {k[:2] for k, v in b.items() if v == 1.0} == LIG_HEAVY


def test_get_ligand_resname():
    assert get_ligand_resname({"ligand": {"enabled": False}}) is None
    assert get_ligand_resname({}) is None
    assert get_ligand_resname({"ligand": {"enabled": True, "resname": "AP5",
                                          "resid": 215}}) == "AP5"
    with pytest.raises(KeyError):
        get_ligand_resname({"ligand": {"enabled": True, "resid": 215}})
