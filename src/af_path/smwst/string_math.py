"""String math operations for SMwST (CV-agnostic).

All functions operate on (N, D) arrays and have no knowledge of
which collective variables are being used.
"""

from __future__ import annotations

import numpy as np


def smooth_string(string: np.ndarray, kappa: float = 0.15) -> np.ndarray:
    """Laplacian smoothing of the string.

    z_i = (1 - kappa) * z_i + (kappa / 2) * (z_{i-1} + z_{i+1})

    Endpoints (i=0 and i=N-1) are NEVER modified.

    Parameters
    ----------
    string : (N, D) array
    kappa  : smoothing strength in [0, 1]

    Returns
    -------
    (N, D) smoothed array (new copy).
    """
    s = string.copy()
    if kappa == 0.0:
        return s
    N = s.shape[0]
    for i in range(1, N - 1):
        s[i] = (1.0 - kappa) * string[i] + (kappa / 2.0) * (string[i - 1] + string[i + 1])
    return s


def reparametrize_string(string: np.ndarray) -> np.ndarray:
    """Equal arc-length redistribution via linear interpolation.

    CVs are normalized to [0, 1] (MinMax scaling) before computing
    arc-lengths so that each CV contributes equally regardless of
    its physical units.

    Endpoints are preserved exactly.

    Parameters
    ----------
    string : (N, D) array

    Returns
    -------
    (N, D) reparametrized array (new copy).
    """
    N = string.shape[0]
    if N < 2:
        return string.copy()

    # --- MinMax-scale each CV to [0, 1] ---
    cv_min = string.min(axis=0)
    cv_range = string.max(axis=0) - cv_min
    cv_range[cv_range == 0.0] = 1.0
    scaled = (string - cv_min) / cv_range

    # Compute cumulative arc-length in scaled space
    seg_lengths = np.array([
        np.linalg.norm(scaled[i + 1] - scaled[i]) for i in range(N - 1)
    ])
    cum_len = np.zeros(N)
    cum_len[1:] = np.cumsum(seg_lengths)
    total_len = cum_len[-1]

    if total_len == 0.0:
        return string.copy()

    # Target arc-lengths (equally spaced)
    target = np.linspace(0.0, total_len, N)

    # Linear interpolation in scaled space for each interior node
    new_scaled = np.empty_like(scaled)
    new_scaled[0] = scaled[0]
    new_scaled[-1] = scaled[-1]

    for i in range(1, N - 1):
        t = target[i]
        j = int(np.searchsorted(cum_len, t, side="right") - 1)
        j = min(j, N - 2)
        seg = cum_len[j + 1] - cum_len[j]
        if seg == 0.0:
            alpha = 0.0
        else:
            alpha = (t - cum_len[j]) / seg
        new_scaled[i] = (1.0 - alpha) * scaled[j] + alpha * scaled[j + 1]

    # --- Inverse-transform back to original units ---
    new_string = new_scaled * cv_range + cv_min

    # Ensure endpoints are preserved exactly
    new_string[0] = string[0]
    new_string[-1] = string[-1]

    return new_string


def resolve_cv_scale(scale, n_cv: int) -> np.ndarray:
    """Validate a per-CV scale vector for the unit-free norm sites.

    ``reparametrize_string`` already MinMax-normalizes internally, but the norm-taking
    helpers (compute_string_rmsd, convergence.median_node_spacing)
    default to RAW CV units, so a CV with a larger numeric range dominates
    them. Passing a scale divides each CV by its own characteristic size first, making
    the result unit-free -- required for a mixed-unit CV set (e.g. Angstrom + degree),
    and useful even for two distances of unequal range.

    Parameters
    ----------
    scale : (D,) array-like of strictly positive floats
    n_cv  : expected number of CVs

    Returns
    -------
    (D,) float array
    """
    arr = np.asarray(scale, dtype=float)
    if arr.shape != (n_cv,):
        raise ValueError(
            f"scale must have shape ({n_cv},) to match the CV dimension, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(
            "scale entries must be finite and strictly positive; "
            f"got {arr!r}."
        )
    return arr


def compute_string_rmsd(
    old_string: np.ndarray, new_string: np.ndarray, scale=None
) -> float:
    """RMSD between two strings.

    RMSD = sqrt( mean( ||old_i - new_i||^2 ) )

    Parameters
    ----------
    old_string, new_string : (N, D) arrays
    scale : (D,) array-like, optional
        Per-CV divisor applied before the norm, making the RMSD unit-free. Defaults to
        None (raw CV units).

    Returns
    -------
    float
    """
    diff = np.asarray(old_string, dtype=float) - np.asarray(new_string, dtype=float)
    if scale is not None:
        diff = diff / resolve_cv_scale(scale, diff.shape[1])
    dists_sq = np.sum(diff ** 2, axis=1)
    return float(np.sqrt(np.mean(dists_sq)))


def compute_drift_decomposition(
    drift_vector: np.ndarray, tangent_vector: np.ndarray
) -> tuple:
    """Decompose drift into tangent and perpendicular components.

    Parameters
    ----------
    drift_vector  : (D,) array -- mean drift at a node
    tangent_vector : (D,) unit tangent at the same node

    Returns
    -------
    (tangent_magnitude, perpendicular_magnitude)
    """
    tang_mag = float(np.dot(drift_vector, tangent_vector))
    perp_vec = drift_vector - tang_mag * tangent_vector
    perp_mag = float(np.linalg.norm(perp_vec))
    return tang_mag, perp_mag
