"""Dihedral support in the geometric colvars writer and the offline metric.

A ``dihedral`` CV is a pseudo-dihedral over the Ca centroids of four residue groups
(here (110-114)/(115-117)/(120-123)/(124-128)). It describes the internal twist of a
segment, which a distance or an angle between single residues does not capture. This is a
separate type from ``phi_angle`` (a single-residue backbone phi) and must be supported both
by ``write_colvars_config`` and by the offline metric in ``structure_analysis``.

Both paths are pinned here because they must agree bit-for-bit: node selection, the
emitted restraint and offline CV evaluation all have to refer to the same number, or the
restraint center would target a value the colvar does not measure.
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


LOOP_DIHEDRAL = {
    "type": "dihedral",
    "group1": [110, 111, 112, 113, 114],
    "group2": [115, 116, 117],
    "group3": [120, 121, 122, 123],
    "group4": [124, 125, 126, 127, 128],
}


# ------------------------------------------------------------------ writer
def test_dihedral_emits_a_dihedral_block(tmp_path):
    text = _write(tmp_path, {"dih_loop": dict(LOOP_DIHEDRAL)}, ["dih_loop"], [-21.5])
    assert "  dihedral {" in text
    assert "name dih_loop" in text


def test_dihedral_emits_four_groups_in_order(tmp_path):
    text = _write(tmp_path, {"dih_loop": dict(LOOP_DIHEDRAL)}, ["dih_loop"], [-21.5])
    body = text.split("  dihedral {", 1)[1]
    positions = [body.index(f"group{i} {{") for i in (1, 2, 3, 4)]
    assert positions == sorted(positions), "groups must be emitted in order 1,2,3,4"
    assert "atomNameResidueRange CA 110-114" in body
    assert "atomNameResidueRange CA 115-117" in body
    assert "atomNameResidueRange CA 120-123" in body
    assert "atomNameResidueRange CA 124-128" in body


def test_dihedral_honours_per_group_atom_selection(tmp_path):
    defn = dict(LOOP_DIHEDRAL)
    defn["group2_atom"] = "CB"
    text = _write(tmp_path, {"d": defn}, ["d"], [0.0])
    assert "atomNameResidueRange CB 115-117" in text
    assert "atomNameResidueRange CA 110-114" in text


def test_dihedral_center_is_written_to_the_bias(tmp_path):
    text = _write(tmp_path, {"dih_loop": dict(LOOP_DIHEDRAL)}, ["dih_loop"], [-21.5])
    assert "centers -21.5000000000" in text


def test_dihedral_swarm_bias_is_zero_force_like_every_cv(tmp_path):
    """Swarms are unbiased; only the endpoint anchor carries force."""
    text = _write(tmp_path, {"dih_loop": dict(LOOP_DIHEDRAL)}, ["dih_loop"], [-21.5])
    assert "forceConstant 0.0000" in text


def test_discontiguous_group_emits_multiple_ranges(tmp_path):
    defn = dict(LOOP_DIHEDRAL)
    defn["group1"] = [110, 111, 114]
    text = _write(tmp_path, {"d": defn}, ["d"], [0.0])
    body = text.split("  dihedral {", 1)[1]
    assert "atomNameResidueRange CA 110-111" in body
    assert "atomNameResidueRange CA 114-114" in body


def test_unsupported_type_still_raises(tmp_path):
    with pytest.raises(ValueError, match="Unsupported geometric CV type"):
        _write(tmp_path, {"x": {"type": "torsion", "set1": [1], "set2": [2]}}, ["x"], [0.0])


def test_distance_and_angle_emit_no_dihedral_block(tmp_path):
    """A distance + angle definition set emits no dihedral block."""
    defs = {
        "d_test": {"type": "distance", "set1": [140], "set2": [60]},
        "a_test": {"type": "angle", "domain1": [55], "hinge": [115], "domain2": [160]},
    }
    text = _write(tmp_path, defs, ["d_test", "a_test"], [10.0, 52.0])
    assert "  distance {" in text and "  angle {" in text
    assert "dihedral" not in text


# ------------------------------------------------------------------ offline metric
def _write_pdb(path, coords_by_res):
    """Minimal CA-only PDB."""
    lines = []
    for i, (res, xyz) in enumerate(sorted(coords_by_res.items()), start=1):
        lines.append(
            f"ATOM  {i:5d}  CA  ALA A{res:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00           C"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _reference_dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    m = np.cross(n1, b1 / np.linalg.norm(b1))
    return float(np.degrees(np.arctan2(np.dot(m, n2), np.dot(n1, n2))))


def test_structure_analysis_computes_the_group_pseudo_dihedral(tmp_path):
    """The offline metric must reproduce the standard 4-point dihedral of the centroids."""
    from af_path.utils.structure_analysis import StructureAnalyzer

    # four groups of two residues each, centroids at a known 90-degree geometry
    coords = {
        1: (0.0, 1.0, 0.0), 2: (0.0, 1.0, 0.0),      # centroid (0,1,0)
        3: (0.0, 0.0, 0.0), 4: (0.0, 0.0, 0.0),      # centroid (0,0,0)
        5: (1.0, 0.0, 0.0), 6: (1.0, 0.0, 0.0),      # centroid (1,0,0)
        7: (1.0, 0.0, 1.0), 8: (1.0, 0.0, 1.0),      # centroid (1,0,1)
    }
    pdb = _write_pdb(tmp_path / "t.pdb", coords)
    criteria = [{
        "name": "dih",
        "type": "dihedral",
        "atom_name": "CA",
        "indices": {"group1": [1, 2], "group2": [3, 4],
                    "group3": [5, 6], "group4": [7, 8]},
    }]
    basics = {"plddt_threshold": 0, "composite_metrics": [],
              "full_index": {"start": 1, "end": 8}}
    got = StructureAnalyzer().process_single_pdb(pdb, criteria, basics, plddt_threshold=0)

    expect = _reference_dihedral(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]),
                                 np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]))
    assert got["dih"] == pytest.approx(expect, abs=1e-6)
    assert abs(got["dih"]) == pytest.approx(90.0, abs=1e-6)


def test_offline_metric_matches_the_emitted_center_definition(tmp_path):
    """Same residue groups offline and in the writer -> the number the colvar targets."""
    from af_path.utils.structure_analysis import StructureAnalyzer

    rng = np.random.default_rng(0)
    coords = {r: tuple(rng.normal(size=3) * 5) for r in range(110, 129)}
    pdb = _write_pdb(tmp_path / "k.pdb", coords)
    groups = {"group1": [110, 111, 112, 113, 114], "group2": [115, 116, 117],
              "group3": [120, 121, 122, 123], "group4": [124, 125, 126, 127, 128]}
    criteria = [{"name": "dih_loop", "type": "dihedral", "atom_name": "CA",
                 "indices": groups}]
    basics = {"plddt_threshold": 0, "composite_metrics": [],
              "full_index": {"start": 110, "end": 128}}
    got = StructureAnalyzer().process_single_pdb(pdb, criteria, basics, plddt_threshold=0)

    # expectation must use the coordinates AS WRITTEN -- a PDB carries 3 decimals, so
    # comparing against the unrounded values would fail on file precision, not on the
    # dihedral definition
    cent = [np.mean([np.round(np.array(coords[r]), 3) for r in groups[g]], axis=0)
            for g in ("group1", "group2", "group3", "group4")]
    assert got["dih_loop"] == pytest.approx(_reference_dihedral(*cent), abs=1e-6)
