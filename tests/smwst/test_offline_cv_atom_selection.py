"""Offline CV metrics must be able to match the atom selection the colvar actually restrains.

What is guarded: by default node selection computes CV values as all-atom mass-weighted
residue centers of mass, while ``smwst/colvars/geometric.py`` emits atom groups selecting a
single named atom per residue (default CA), and ``scripts/SMwST/prep/02_generate_colvars.py``
feeds the former in as the ``centers`` of the latter. Without a matching atom selection the
restraint would target a value the colvar cannot produce.

The gap grows when a CV is defined on single residues with large sidechains, where the
sidechain is most of the residue's mass.

``atom_name`` on the offline metrics defaults to None = all-atom COM (the enrichment
landscape metrics and filter_criteria use this default), and "CA" reproduces exactly
what the writer emits.
"""
import numpy as np
import pytest

from af_path.utils.structure_analysis import StructureAnalyzer


def _atom(serial, name, resname, resseq, x, y, z, element="C"):
    return (
        f"ATOM  {serial:>5} {name:<4} {resname:>3} A{resseq:>4}    "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          {element:>2}\n"
    )


@pytest.fixture
def two_residue_pdb(tmp_path):
    """Res 60 = single CA at origin. Res 140 = CA at x=10 plus CB at x=6.

    Ca-Ca distance      = 10.0
    all-atom COM distance = 8.0   (res140 COM sits at x=8)
    """
    text = (
        _atom(1, "CA", "GLY", 60, 0.0, 0.0, 0.0)
        + _atom(2, "CA", "LEU", 140, 10.0, 0.0, 0.0)
        + _atom(3, "CB", "LEU", 140, 6.0, 0.0, 0.0)
        + "END\n"
    )
    p = tmp_path / "two_res.pdb"
    p.write_text(text)
    return str(p)


@pytest.fixture
def three_residue_pdb(tmp_path):
    """Hinge res 115 at origin; res 55 up +y; res 160 out +x with a CB pulling -y.

    Ca angle       = 90 deg
    all-atom angle = ~106.7 deg  (res160 COM at (10, -3, 0))
    """
    text = (
        _atom(1, "CA", "ALA", 55, 0.0, 10.0, 0.0)
        + _atom(2, "CA", "GLY", 115, 0.0, 0.0, 0.0)
        + _atom(3, "CA", "VAL", 160, 10.0, 0.0, 0.0)
        + _atom(4, "CB", "VAL", 160, 10.0, -6.0, 0.0)
        + "END\n"
    )
    p = tmp_path / "three_res.pdb"
    p.write_text(text)
    return str(p)


# ------------------------------------------------------------------------- distance
def test_residue_distance_defaults_to_all_atom_com(two_residue_pdb):
    """Default atom_name=None gives the all-atom center-of-mass distance."""
    got = StructureAnalyzer().calculate_residue_distance(two_residue_pdb, "A", [60], [140])

    assert got == pytest.approx(8.0, abs=1e-6)


def test_residue_distance_with_atom_name_matches_the_restrained_ca_group(two_residue_pdb):
    """atom_name='CA' must reproduce what the colvars writer actually restrains."""
    got = StructureAnalyzer().calculate_residue_distance(
        two_residue_pdb, "A", [60], [140], atom_name="CA"
    )

    assert got == pytest.approx(10.0, abs=1e-6)


def test_residue_distance_ca_and_com_actually_differ(two_residue_pdb):
    """Guard the premise: if these ever coincide the test proves nothing."""
    sa = StructureAnalyzer()
    com = sa.calculate_residue_distance(two_residue_pdb, "A", [60], [140])
    ca = sa.calculate_residue_distance(two_residue_pdb, "A", [60], [140], atom_name="CA")

    assert abs(com - ca) > 1.0


def test_residue_distance_raises_when_named_atom_absent(two_residue_pdb):
    """A typo'd atom name must raise an error, not fall back to all-atom COM."""
    with pytest.raises(ValueError, match="CB"):
        StructureAnalyzer().calculate_residue_distance(
            two_residue_pdb, "A", [60], [140], atom_name="CB"
        )


# ---------------------------------------------------------------------------- angle
def test_angle_defaults_to_all_atom_com(three_residue_pdb):
    got = StructureAnalyzer().calculate_angle(three_residue_pdb, [55], [160], [115])

    assert got == pytest.approx(106.699, abs=1e-2)


def test_angle_with_atom_name_matches_restrained_ca_group(three_residue_pdb):
    """For a Ca angle the offline value must equal the restrained one."""
    got = StructureAnalyzer().calculate_angle(
        three_residue_pdb, [55], [160], [115], atom_name="CA"
    )

    assert got == pytest.approx(90.0, abs=1e-6)


# ------------------------------------------------- wiring: filter_criteria -> metrics
@pytest.fixture
def scored_pdb(tmp_path):
    """Same geometry as two_residue_pdb but with pLDDT-like B-factors so it passes the gate."""
    text = (
        _atom(1, "CA", "GLY", 60, 0.0, 0.0, 0.0).replace("  1.00  0.00", "  1.00 90.00")
        + _atom(2, "CA", "LEU", 140, 10.0, 0.0, 0.0).replace("  1.00  0.00", "  1.00 90.00")
        + _atom(3, "CB", "LEU", 140, 6.0, 0.0, 0.0).replace("  1.00  0.00", "  1.00 90.00")
        + "END\n"
    )
    p = tmp_path / "scored.pdb"
    p.write_text(text)
    return str(p)


def test_filter_criterion_per_group_atom_keys(scored_pdb):
    """Per-group atoms, using the SAME key names the colvars writer reads.

    A distance may use a different atom at each end (here CB on one residue, CA on the
    other), which a single shared atom_name cannot express. Offline and writer must read
    identical keys, or the two definitions can drift apart.
    """
    basics = {"full_index": {"start": 60, "end": 140}}
    criteria = [{
        "name": "d_mixed",
        "type": "distance",
        "set1": [140], "set1_atom": "CB",  # res140 CB is at x=6
        "set2": [60], "set2_atom": "CA",   # res60 CA is at x=0
        "indices": {"set1": [140], "set2": [60]},
    }]

    got = StructureAnalyzer().process_single_pdb(scored_pdb, criteria, basics)

    assert got["d_mixed"] == pytest.approx(6.0, abs=1e-6)


def test_filter_criterion_atom_name_reaches_the_metric(scored_pdb):
    """A CV definition carrying atom_name must produce the Ca value, not the COM value.

    Without this wiring the atom selection is unreachable from a config, and the offline
    centers and the restrained colvar would disagree.
    """
    basics = {"full_index": {"start": 60, "end": 140}}
    criteria = [{
        "name": "d_ca_ca",
        "type": "distance",
        "atom_name": "CA",
        "indices": {"set1": [140], "set2": [60]},
    }]

    got = StructureAnalyzer().process_single_pdb(scored_pdb, criteria, basics)

    assert got["d_ca_ca"] == pytest.approx(10.0, abs=1e-6)
