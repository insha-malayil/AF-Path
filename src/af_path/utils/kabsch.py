"""Kabsch rigid-body superposition: SVD with reflection correction."""

from __future__ import annotations

import numpy as np

__all__ = ["kabsch_rotation", "kabsch_align", "kabsch_rmsd"]


def kabsch_rotation(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation matrix R such that ``mobile @ R.T`` is best-fit aligned to ``target``.

    Both inputs must be centered (mean-subtracted) and of equal shape (N, 3).
    """
    H = mobile.T @ target
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    return Vt.T @ D @ U.T


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotate + translate ``mobile`` onto ``target`` (same shape N×3).

    Returns the aligned copy of mobile, in the frame of target.
    """
    mc = mobile - mobile.mean(axis=0)
    tc = target - target.mean(axis=0)
    R = kabsch_rotation(mc, tc)
    return mc @ R.T + target.mean(axis=0)


def kabsch_rmsd(coords: np.ndarray, ref_coords: np.ndarray) -> float:
    """RMSD of ``coords`` to ``ref_coords`` (both (N, 3)) after optimal superposition."""
    ref_c = ref_coords - ref_coords.mean(axis=0)
    tgt_c = coords - coords.mean(axis=0)
    R = kabsch_rotation(tgt_c, ref_c)
    diff = tgt_c @ R.T - ref_c
    return float(np.sqrt((diff ** 2).sum() / len(coords)))
