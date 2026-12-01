"""Burn-in and frame-cap selection of the MBAR scripts (run_mbar.py, pmf_convergence.py).

`frame_window` turns the MANIFEST equil_ns and the optional --burnin-ns / --max-ns into
frame counts; `compute_rmsd_matrix_for_window` keeps only the frames between them.
"""
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

from af_path.smwst import convergence as cv
from af_path.umbrella.mbar_analysis import compute_rmsd_matrix_for_window, frame_window
from af_path.umbrella.us_merge import DCDFREQ_DEFAULT, FRAMES_PER_NS_DEFAULT, TIMESTEP_FS_DEFAULT


def test_frame_rate_constants_come_from_the_namd_settings():
    assert (DCDFREQ_DEFAULT, TIMESTEP_FS_DEFAULT) == (5000, 2.0)
    assert FRAMES_PER_NS_DEFAULT == 100
    assert cv.N_EFF_SWARM_DEFAULT == 40.0
    assert cv.swarm_floor_prediction(np.array([0.2, 0.2])) == cv.swarm_floor_prediction(
        np.array([0.2, 0.2]), n_eff_swarm=40.0)


def test_frame_window_defaults_to_manifest_burn_in_and_all_frames():
    assert frame_window(2.0, 100) == (200, None)
    assert frame_window(2.0, 100, burnin_ns=3.5) == (350, None)
    assert frame_window(2.0, 100, max_ns=10) == (200, 1000)
    assert frame_window(2.0, 100, burnin_ns=0, max_ns=0.5) == (0, 50)
    with pytest.raises(ValueError, match="no frames"):
        frame_window(2.0, 100, max_ns=2.0)


PDB = "\n".join(
    f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    {float(i):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00      PROT C"
    for i in range(3)) + "\nEND\n"


def _window(tmp_path: Path, n_frames: int):
    pdb = tmp_path / "node.pdb"
    pdb.write_text(PDB)
    u = mda.Universe(str(pdb))
    dcd = tmp_path / "image_000_us.dcd"
    with mda.Writer(str(dcd), n_atoms=3, format="DCD") as w:
        for i in range(n_frames):
            u.atoms.positions = np.array([[0.0, 0.0, 0.0], [1.0 + 0.1 * i, 0.0, 0.0], [2.0, 0.0, 0.0]],
                                         dtype=np.float32)
            w.write(u.atoms)
    return str(dcd), str(pdb)


def test_window_frames_are_sliced_by_burn_in_and_cap(tmp_path):
    dcd, pdb = _window(tmp_path, 12)
    spline = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    full = compute_rmsd_matrix_for_window(dcd, pdb, spline, burn_in_frames=2)
    capped = compute_rmsd_matrix_for_window(dcd, pdb, spline, burn_in_frames=2, max_frames=7)
    assert full.shape == (10, 1) and capped.shape == (5, 1)
    np.testing.assert_allclose(capped, full[:5])
    beyond = compute_rmsd_matrix_for_window(dcd, pdb, spline, burn_in_frames=2, max_frames=50)
    np.testing.assert_array_equal(beyond, full)
    with pytest.raises(ValueError, match="burn_in_frames"):
        compute_rmsd_matrix_for_window(dcd, pdb, spline, burn_in_frames=5, max_frames=5)
