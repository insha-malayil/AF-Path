"""Chain lookup in StructureAnalyzer: chain "A" when present, else the only chain, whatever its id.

MD-derived inputs are single-chain but not labeled A (e.g. chain P or X).
Distance, dihedral, phi and RMSD metrics must find them too, not look only in chain A and return None.
"""
import json

import numpy as np
import pytest

from af_path.utils.metrics import compute_cv_values
from af_path.utils.structure_analysis import StructureAnalyzer

BASICS = {"full_index": {"start": 1, "end": 8}}
CRITERIA = [
    {"name": "d", "type": "distance", "indices": {"set1": [1, 2], "set2": [6, 7]}},
    {"name": "phi4", "type": "phi_angle", "indices": [4]},
    {"name": "dih", "type": "dihedral", "atom_name": "CA",
     "indices": {"group1": [1], "group2": [3], "group3": [5], "group4": [7]}},
]


def _chain_lines(chain, wobble=0.0, shift=0.0):
    """8 residues with N, CA, C on a helix-like curve; wobble bends it non-rigidly."""
    lines = []
    for i in range(1, 9):
        t = 0.9 * i
        ca = np.array([2.3 * np.cos(t) + wobble * np.sin(3 * i), 2.3 * np.sin(t), 1.5 * i + shift])
        for name, off in (("N", (-1.0, 0.3, -0.4)), ("CA", (0.0, 0.0, 0.0)), ("C", (1.1, -0.2, 0.5))):
            x, y, z = ca + np.array(off)
            lines.append(
                f"ATOM  {len(lines) + 1:>5} {name:<4} ALA {chain}{i:>4}    "
                f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00 90.00          {name[0]:>2}\n"
            )
    return lines + ["TER\n"]


def _write(tmp_path, name, *chains):
    """chains: (chain_id, wobble, shift) tuples, written in the given order."""
    p = tmp_path / f"{name}.pdb"
    p.write_text("".join(l for c in chains for l in _chain_lines(*c)) + "END\n")
    return str(p)


def _criteria(ref_pdb):
    return CRITERIA + [
        {"name": "rmsd", "type": "rmsd", "ref_pdb": ref_pdb},
        {"name": "aa_rmsd", "type": "all_atom_rmsd", "ref_pdb": ref_pdb},
    ]


def _values(pdb, ref_pdb):
    got = StructureAnalyzer().process_single_pdb(pdb, _criteria(ref_pdb), BASICS)
    return {k: v for k, v in got.items() if k != "PDB"}


def test_single_chain_with_another_id_gives_the_chain_A_values(tmp_path):
    ref_a = _write(tmp_path, "ref_a", ("A", 0.0, 0.0))
    ref_p = _write(tmp_path, "ref_p", ("P", 0.0, 0.0))
    target_a = _write(tmp_path, "target_a", ("A", 0.4, 0.0))
    target_p = _write(tmp_path, "target_p", ("X", 0.4, 0.0))

    expected = _values(target_a, ref_a)
    assert all(v is not None for v in expected.values())
    assert expected["rmsd"] > 0

    assert _values(target_p, ref_a) == expected   # target chain X, reference chain A
    assert _values(target_p, ref_p) == expected   # both not A


def test_chain_A_is_used_when_the_structure_has_several_chains(tmp_path):
    ref_a = _write(tmp_path, "ref_a", ("A", 0.0, 0.0))
    target_a = _write(tmp_path, "target_a", ("A", 0.4, 0.0))
    b_then_a = _write(tmp_path, "b_then_a", ("B", 1.5, 20.0), ("A", 0.4, 0.0))

    assert _values(b_then_a, ref_a) == _values(target_a, ref_a)


def test_several_chains_without_A_still_give_no_value(tmp_path):
    p_and_q = _write(tmp_path, "p_and_q", ("P", 0.0, 0.0), ("Q", 0.4, 20.0))

    assert StructureAnalyzer().calculate_residue_distance(p_and_q, None, [1, 2], [6, 7]) is None


def test_explicit_chain_is_not_replaced(tmp_path):
    chain_p = _write(tmp_path, "chain_p", ("P", 0.0, 0.0))

    assert StructureAnalyzer().calculate_residue_distance(chain_p, "A", [1, 2], [6, 7]) is None
    assert StructureAnalyzer().calculate_residue_distance(chain_p, None, [1, 2], [6, 7]) is not None


def test_compute_cv_values_names_a_cv_that_could_not_be_computed(tmp_path):
    pdb = _write(tmp_path, "chain_a", ("A", 0.0, 0.0))
    cfg = tmp_path / "metrics.json"
    cfg.write_text(json.dumps({
        "basics": BASICS,
        "filter_criteria": [{"name": "d_missing", "type": "distance", "indices": {"set1": [1], "set2": [99]}}],
    }))

    with pytest.raises(ValueError, match=r"CV 'd_missing' could not be computed for .*chain_a\.pdb"):
        compute_cv_values(pdb, str(cfg))


def test_missing_named_atom_message(tmp_path):
    pdb = _write(tmp_path, "chain_a", ("A", 0.0, 0.0))

    with pytest.raises(ValueError, match="'CB' not present in residue 1") as err:
        StructureAnalyzer().calculate_residue_distance(pdb, None, [1], [6], atom_name="CB")
    assert "the CV is defined on this atom only" in str(err.value)
