"""The block-convergence rmsd cache must not be reused after a window's DCD grows.

pmf_convergence.py puts `dcd_frame_counts` into the cache metadata; these tests
check the helper and the hit/miss behavior of `load_rmsd_cache` with that key.
"""

from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

from af_path.umbrella.convergence import load_rmsd_cache, save_rmsd_cache
from af_path.umbrella.mbar_analysis import dcd_frame_counts


def _write_dcd(path: Path, n_frames: int, n_atoms: int = 3) -> None:
    u = mda.Universe.empty(n_atoms, trajectory=True)
    with mda.Writer(str(path), n_atoms=n_atoms, format="DCD") as w:
        for i in range(n_frames):
            u.atoms.positions = np.full((n_atoms, 3), float(i), dtype=np.float32)
            w.write(u.atoms)


def _meta(counts, max_frames=None):
    return {"burn_in_frames": 0, "n_windows": 2, "n_images": 2, "subsample": False,
            "dcd_frames_per_window": counts, "max_frames": max_frames}


def test_dcd_frame_counts_follow_window_order(tmp_path):
    _write_dcd(tmp_path / "image_000_us.dcd", 3)
    _write_dcd(tmp_path / "image_001_us.dcd", 5)
    assert dcd_frame_counts(tmp_path, [0, 1]) == [3, 5]
    assert dcd_frame_counts(tmp_path, [1, 0]) == [5, 3]


def test_missing_dcd_raises(tmp_path):
    _write_dcd(tmp_path / "image_000_us.dcd", 3)
    with pytest.raises(FileNotFoundError):
        dcd_frame_counts(tmp_path, [0, 1])


def test_cache_hit_only_while_frame_counts_match(tmp_path):
    cache = tmp_path / "rmsd_cache.npz"
    save_rmsd_cache(cache, rmsd_all=np.zeros((8, 2)), N_k=np.array([3, 5]), states_used=[0, 1],
                    metadata=_meta([3, 5]))
    assert load_rmsd_cache(cache, expected_metadata=_meta([3, 5])) is not None
    # window 1 extended from 5 to 7 frames -> the cache must not be reused
    assert load_rmsd_cache(cache, expected_metadata=_meta([3, 7])) is None


def test_cache_without_frame_key_is_not_reused(tmp_path):
    cache = tmp_path / "rmsd_cache.npz"
    old_meta = {k: v for k, v in _meta([3, 5]).items() if k != "dcd_frames_per_window"}
    save_rmsd_cache(cache, rmsd_all=np.zeros((8, 2)), N_k=np.array([3, 5]), states_used=[0, 1],
                    metadata=old_meta)
    assert load_rmsd_cache(cache, expected_metadata=_meta([3, 5])) is None


def test_frame_cap_is_part_of_the_cache_key(tmp_path):
    cache = tmp_path / "rmsd_cache.npz"
    # a cache written with --max-ns is not reused by a run over every frame, and vice versa
    save_rmsd_cache(cache, rmsd_all=np.zeros((6, 2)), N_k=np.array([3, 3]), states_used=[0, 1],
                    metadata=_meta([3, 5], max_frames=3))
    assert load_rmsd_cache(cache, expected_metadata=_meta([3, 5])) is None
    assert load_rmsd_cache(cache, expected_metadata=_meta([3, 5], max_frames=3)) is not None
    save_rmsd_cache(cache, rmsd_all=np.zeros((8, 2)), N_k=np.array([3, 5]), states_used=[0, 1],
                    metadata=_meta([3, 5]))
    assert load_rmsd_cache(cache, expected_metadata=_meta([3, 5], max_frames=3)) is None
    # a sidecar written before the key existed is still valid for a run over every frame
    no_cap_key = {k: v for k, v in _meta([3, 5]).items() if k != "max_frames"}
    save_rmsd_cache(cache, rmsd_all=np.zeros((8, 2)), N_k=np.array([3, 5]), states_used=[0, 1],
                    metadata=no_cap_key)
    assert load_rmsd_cache(cache, expected_metadata=_meta([3, 5])) is not None
