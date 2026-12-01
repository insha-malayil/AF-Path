"""Per-CV scaling of the norms in compute_string_rmsd and median_node_spacing.

``reparametrize_string`` already MinMax-normalizes every CV before taking an arc length,
so the reparametrized path shape is unit-free. But ``compute_string_rmsd``,
``compute_tangent_vectors`` and ``median_node_spacing`` take Euclidean norms over raw CV
values, so a CV with a larger numeric range dominates them. That is already true for two
distances of unequal range and becomes acute for a mixed Angstrom/degree set such as
(a distance, an angle).

These tests pin both behaviors:
  * scale=None  -> raw Euclidean norms (default).
  * scale=<per-CV array> -> each CV divided by its scale before the norm, so the
    convergence metric is unit-free and no CV dominates by accident.
"""
import numpy as np
import pytest

from af_path.smwst.string_math import compute_string_rmsd
from af_path.smwst import convergence as cv


# --------------------------------------------------------------- compute_string_rmsd
def test_string_rmsd_without_scale_is_raw_euclidean():
    """Without a scale the norm is the raw Euclidean norm."""
    old = np.zeros((2, 2))
    new = np.array([[1.0, 100.0], [1.0, 100.0]])

    # sqrt(mean(1^2 + 100^2)) over both nodes
    assert compute_string_rmsd(old, new) == pytest.approx(np.sqrt(1.0 + 10000.0))


def test_string_rmsd_with_scale_equalizes_cv_contributions():
    """A CV moving 100 units on a 100-unit scale counts the same as 1 unit on a 1-unit scale."""
    old = np.zeros((2, 2))
    new = np.array([[1.0, 100.0], [1.0, 100.0]])

    got = compute_string_rmsd(old, new, scale=np.array([1.0, 100.0]))

    # each CV contributes exactly 1.0 after scaling -> sqrt(1 + 1)
    assert got == pytest.approx(np.sqrt(2.0))


def test_string_rmsd_with_scale_is_invariant_to_unit_choice():
    """The same physical string in degrees vs radians must give the same scaled RMSD."""
    deg_old = np.array([[10.0, 30.0], [11.0, 40.0]])
    deg_new = np.array([[10.5, 34.0], [11.5, 46.0]])
    scale_deg = np.array([1.0, 20.0])

    rad = np.pi / 180.0
    rad_old = deg_old * np.array([1.0, rad])
    rad_new = deg_new * np.array([1.0, rad])
    scale_rad = scale_deg * np.array([1.0, rad])

    assert compute_string_rmsd(deg_old, deg_new, scale=scale_deg) == pytest.approx(
        compute_string_rmsd(rad_old, rad_new, scale=scale_rad)
    )


def test_string_rmsd_rejects_zero_scale():
    """A zero scale would divide by zero and produce inf/nan."""
    old = np.zeros((2, 2))
    new = np.ones((2, 2))

    with pytest.raises(ValueError):
        compute_string_rmsd(old, new, scale=np.array([1.0, 0.0]))


# ------------------------------------------------------------- median_node_spacing
def test_median_node_spacing_without_scale_is_raw():
    string = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])

    assert cv.median_node_spacing(string) == pytest.approx(5.0)


def test_median_node_spacing_with_scale_is_unit_free():
    """Spacing in a mixed-unit string should not be dominated by the larger-range CV."""
    string = np.array([[0.0, 0.0], [1.0, 100.0], [2.0, 200.0]])

    got = cv.median_node_spacing(string, scale=np.array([1.0, 100.0]))

    assert got == pytest.approx(np.sqrt(2.0))
