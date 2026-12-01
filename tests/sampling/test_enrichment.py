"""Tests for CA-RMSD scoring, convergence rules and PDB -> group A3M mapping."""
import numpy as np
import pandas as pd
import pytest

from af_path.sampling import enrichment as en
from af_path.sampling.config import ConvergenceConfig, TargetState
from af_path.utils.kabsch import kabsch_rmsd

RNG = np.random.default_rng(0)
REF = RNG.normal(0, 8, size=(20, 3))


def _write_pdb(path, coords, resids=None, chain="A"):
    resids = resids if resids is not None else range(1, len(coords) + 1)
    lines = [
        f"ATOM  {i:5d}  CA  ALA {chain}{r:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C"
        for i, (r, (x, y, z)) in enumerate(zip(resids, coords), start=1)
    ]
    path.write_text("\n".join(lines + ["END"]) + "\n")
    return str(path)


def _rotation(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


@pytest.fixture(autouse=True)
def _one_job(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")


def test_kabsch_rmsd_ignores_rotation_and_translation():
    moved = REF @ _rotation(40).T + [3.0, -2.0, 7.0]
    assert kabsch_rmsd(moved, REF) == pytest.approx(0.0, abs=1e-6)
    shifted = REF.copy()
    shifted[0] += [2.0, 0.0, 0.0]
    assert 0.0 < kabsch_rmsd(shifted, REF) < 2.0 / np.sqrt(len(REF)) + 1e-9


def test_rmsd_to_target_uses_residues_common_to_both(tmp_path):
    target = TargetState("ref", _write_pdb(tmp_path / "ref.pdb", REF))
    same = _write_pdb(tmp_path / "same.pdb", REF @ _rotation(25).T)
    partial = _write_pdb(tmp_path / "partial.pdb", REF[2:15], resids=range(3, 16))
    too_short = _write_pdb(tmp_path / "short.pdb", REF[:9])
    df = pd.DataFrame({"PDB": [same, partial, too_short, str(tmp_path / "missing.pdb")]})

    rmsd = en.compute_rmsd_to_target(df, target, 1, 20)
    assert rmsd[:2] == pytest.approx([0.0, 0.0], abs=2e-3)  # PDB coordinates are rounded to 0.001 Å
    assert np.isnan(rmsd[2]) and np.isnan(rmsd[3])


def test_rmsd_to_target_respects_the_residue_range(tmp_path):
    distorted = REF.copy()
    distorted[15:] += 5.0
    target = TargetState("ref", _write_pdb(tmp_path / "ref.pdb", REF))
    df = pd.DataFrame({"PDB": [_write_pdb(tmp_path / "d.pdb", distorted)]})
    assert en.compute_rmsd_to_target(df, target, 1, 15)[0] == pytest.approx(0.0, abs=1e-6)
    assert en.compute_rmsd_to_target(df, target, 1, 20)[0] > 1.0


def test_unreadable_target_raises(tmp_path):
    target = TargetState("ref", _write_pdb(tmp_path / "ref.pdb", REF[:5]))
    with pytest.raises(ValueError, match="Could not extract CA coords from target PDB"):
        en.compute_rmsd_to_target(pd.DataFrame({"PDB": []}), target, 1, 20)


def test_chain_a_is_preferred_over_the_first_chain(tmp_path):
    b_first = tmp_path / "ab.pdb"
    b_part = _write_pdb(tmp_path / "b.pdb", REF + 50.0, chain="B")
    a_part = _write_pdb(tmp_path / "a.pdb", REF, chain="A")
    b_first.write_text(open(b_part).read().replace("END\n", "") + open(a_part).read())
    coords = en._get_ca_coords_dict(str(b_first), 1, 20)
    np.testing.assert_allclose(coords[1], REF[0], atol=1e-3)
    only_b = en._get_ca_coords_dict(b_part, 1, 20)
    np.testing.assert_allclose(only_b[1], REF[0] + 50.0, atol=1e-3)


def _history(means, start=1):
    return [{"round": start + i, "min_rmsd": 2.0, "mean_rmsd": m} for i, m in enumerate(means)]


def test_convergence_on_the_rmsd_threshold():
    conv = ConvergenceConfig(rmsd_threshold=1.5)
    assert en.check_convergence(1.4, conv, _history([3.0])) is True
    assert en.check_convergence(1.5, conv, _history([3.0])) is False


def test_convergence_on_a_mean_rmsd_plateau():
    conv = ConvergenceConfig(rmsd_threshold=0.5, mean_rmsd_delta=0.1, stable_rounds=2)
    assert en.check_convergence(2.0, conv, _history([3.0, 2.95, 2.9])) is True
    assert en.check_convergence(2.0, conv, _history([3.0, 2.95])) is False  # needs stable_rounds + 1 rounds
    assert en.check_convergence(2.0, conv, _history([3.0, 2.5, 2.45])) is False


def test_min_rounds_blocks_both_stopping_rules():
    conv = ConvergenceConfig(rmsd_threshold=1.5, mean_rmsd_delta=0.1, stable_rounds=2, min_rounds=4)
    assert en.check_convergence(0.1, conv, _history([3.0, 3.0, 3.0])) is False
    assert en.check_convergence(0.1, conv, _history([3.0, 3.0, 3.0, 3.0])) is True


def test_map_structures_to_groups(tmp_path):
    (tmp_path / "group_1.a3m").write_text(">q\nA\n")
    (tmp_path / "group_2.a3m").write_text(">q\nA\n")
    df = pd.DataFrame({"PDB": [
        str(tmp_path / "group_2_unrelaxed_rank_001_model_1.pdb"),
        str(tmp_path / "group_1_unrelaxed_rank_001_model_1.pdb"),
        str(tmp_path / "group_2_unrelaxed_rank_002_model_1.pdb"),
        str(tmp_path / "group_3_unrelaxed_rank_001_model_1.pdb"),  # no A3M
        str(tmp_path / "renamed.pdb"),  # not a ColabFold name
    ]})
    assert en.map_structures_to_groups(df) == [str(tmp_path / "group_1.a3m"), str(tmp_path / "group_2.a3m")]


def test_rmsd_to_target_n_jobs_goes_to_joblib(tmp_path, monkeypatch):
    seen = {}

    class _Parallel:
        def __init__(self, n_jobs, verbose=0):
            seen["n_jobs"] = n_jobs

        def __call__(self, tasks):
            return list(tasks)
    monkeypatch.setattr(en, "Parallel", _Parallel)
    monkeypatch.setattr(en, "delayed", lambda f: lambda p, *a: (p, 0.5))
    target = TargetState("ref", _write_pdb(tmp_path / "ref.pdb", REF))
    df = pd.DataFrame({"PDB": [str(tmp_path / "x.pdb")]})
    assert en.compute_rmsd_to_target(df, target, 1, 20, n_jobs=2)[0] == 0.5
    assert seen["n_jobs"] == 2
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    en.compute_rmsd_to_target(df, target, 1, 20)
    assert seen["n_jobs"] == 6
