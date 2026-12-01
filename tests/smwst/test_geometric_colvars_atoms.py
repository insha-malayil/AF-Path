"""Per-group atom selection and discontiguous residue lists in the geometric colvars writer.

Two behaviors this pins:

1. Each group may name its own atom (``set1_atom``, ``domain2_atom``, ...), so a CV defined
   on a SIDECHAIN atom at one end and a CA at the other is emitted with exactly those
   atoms. Offline node selection and the restraint then measure the same quantity.

2. A residue LIST is emitted as one range per contiguous span, so a discontiguous set
   such as [1..20, 170..190] gives ``CA 1-20`` and ``CA 170-190`` (41 residues) and never
   collapses to a single ``CA 1-190`` range that would also select every residue in the gap.

Without atom keys every group uses CA: a definition with no atom keys emits ``CA <min>-<max>``
for contiguous input.
"""
import numpy as np
import pytest

from af_path.smwst.colvars.geometric import write_colvars_config


def _config(definitions, names):
    return {
        "cv": {"names": names, "definitions": definitions},
        "system": {"n_residues": 214},
    }


def _write(tmp_path, definitions, names, centers):
    out = tmp_path / "node_00_colvars.conf"
    write_colvars_config(0, centers, out, _config(definitions, names))
    return out.read_text()


# ------------------------------------------------------------------ defaults
def test_distance_defaults_to_ca_unchanged(tmp_path):
    """No atom keys -> CA."""
    defs = {"d_test": {"type": "distance", "set1": [140], "set2": [60]}}

    text = _write(tmp_path, defs, ["d_test"], [10.0])

    assert "atomNameResidueRange CA 140-140" in text
    assert "atomNameResidueRange CA 60-60" in text


def test_angle_defaults_to_ca_unchanged(tmp_path):
    defs = {
        "theta": {
            "type": "angle",
            "domain1": [55],
            "hinge": [115],
            "domain2": [160],
        }
    }

    text = _write(tmp_path, defs, ["theta"], [52.0])

    assert "atomNameResidueRange CA 55-55" in text
    assert "atomNameResidueRange CA 115-115" in text
    assert "atomNameResidueRange CA 160-160" in text


# ------------------------------------------------------------------ sidechain selection
def test_distance_emits_named_sidechain_atom_per_group(tmp_path):
    """A distance from a sidechain atom on one residue to a CA on another must be emittable."""
    defs = {
        "d_end_atoms": {
            "type": "distance",
            "set1": [140], "set1_atom": "NZ",
            "set2": [60], "set2_atom": "CA",
        }
    }

    text = _write(tmp_path, defs, ["d_end_atoms"], [9.5])

    assert "atomNameResidueRange NZ 140-140" in text
    assert "atomNameResidueRange CA 60-60" in text


def test_angle_emits_named_atom_per_group(tmp_path):
    defs = {
        "phi": {
            "type": "angle",
            "domain1": [55], "domain1_atom": "CA",
            "hinge": [115], "hinge_atom": "CA",
            "domain2": [160], "domain2_atom": "CB",
        }
    }

    text = _write(tmp_path, defs, ["phi"], [52.0])

    assert "atomNameResidueRange CB 160-160" in text


# ------------------------------------------------------- discontiguous residue sets
def test_discontiguous_residue_set_emits_separate_ranges(tmp_path):
    """A residue set 1-20 + 170-190 must NOT collapse to 1-190."""
    defs = {
        "d_split_core": {
            "type": "distance",
            "set1": [120, 121, 122],
            "set2": list(range(1, 21)) + list(range(170, 191)),
        }
    }

    text = _write(tmp_path, defs, ["d_split_core"], [6.0])

    assert "atomNameResidueRange CA 1-20" in text
    assert "atomNameResidueRange CA 170-190" in text
    assert "atomNameResidueRange CA 1-190" not in text


def test_single_residue_gaps_emit_one_range_each(tmp_path):
    defs = {"d_test": {"type": "distance", "set1": [10, 12], "set2": [50]}}

    text = _write(tmp_path, defs, ["d_test"], [8.0])

    assert "atomNameResidueRange CA 10-10" in text
    assert "atomNameResidueRange CA 12-12" in text
    assert "atomNameResidueRange CA 10-12" not in text


# ------------------------------------------------------------------------ validation
def test_rejects_empty_residue_set(tmp_path):
    defs = {"d_test": {"type": "distance", "set1": [], "set2": [50]}}

    # must name the offending CV and group, not just bubble up min()'s builtin message
    with pytest.raises(ValueError, match=r"d_test.*empty residue set"):
        _write(tmp_path, defs, ["d_test"], [8.0])
