import numpy as np
import pytest
from af_path.smwst import convergence as cv


# ======================================================================= primitives
def test_running_mean_string_shapes_and_values():
    s = np.arange(4 * 3 * 2, dtype=float).reshape(4, 3, 2)
    m = cv.running_mean_string(s, window=2)
    assert m.shape == s.shape
    np.testing.assert_allclose(m[1], (s[0] + s[1]) / 2)
    np.testing.assert_allclose(m[0], s[0])


def test_spline_tangents_unit_and_direction():
    nodes = np.linspace(0, 1, 25)
    string = np.stack([nodes, nodes], axis=1)
    tan = cv.spline_tangents_2d(string)
    assert tan.shape == (25, 2)
    np.testing.assert_allclose(np.linalg.norm(tan, axis=1), 1.0, atol=1e-6)
    expected = np.array([1.0, 1.0]) / np.sqrt(2)
    np.testing.assert_allclose(np.abs(tan), np.broadcast_to(np.abs(expected), tan.shape), atol=1e-3)


def test_median_node_spacing():
    base = np.linspace(0, 12, 25)
    string = np.stack([base, np.zeros_like(base)], axis=1)   # uniform spacing 0.5
    assert cv.median_node_spacing(string) == pytest.approx(0.5, rel=1e-6)


def test_kappa_filter_variance_gain():
    assert cv.kappa_filter_variance_gain(0.2) == pytest.approx(0.8**2 + 0.2**2 / 2)


def test_swarm_floor_prediction_scales_with_spread():
    small = cv.swarm_floor_prediction(np.array([0.2, 0.2]), n_eff_swarm=40)
    big = cv.swarm_floor_prediction(np.array([2.0, 2.0]), n_eff_swarm=40)
    assert big > small > 0


# ============================================ (1) string-displacement decay + INVARIANCE
def _directed_then_stationary(n_iter=100, n_node=25, seed=0):
    """Diagonal string that drifts perpendicular for ~40 iters then holds (stationary)."""
    rng = np.random.default_rng(seed)
    nodes = np.linspace(0, 10, n_node)
    base = np.stack([nodes, nodes], axis=1)
    perp = np.array([1.0, -1.0]) / np.sqrt(2)
    strings = np.empty((n_iter, n_node, 2))
    for t in range(n_iter):
        bias = (3.0 * t / 40.0) if t < 40 else 3.0          # ramp then hold
        strings[t] = base + bias * perp + 0.02 * rng.standard_normal((n_node, 2))
    return strings


def test_string_displacement_decays_to_plateau():
    s = _directed_then_stationary()
    d = cv.string_displacement_series(s, window=10, lag=5)
    assert np.all(np.isnan(d[:5]))                          # no look-back for first `lag`
    early = np.nanmean(d[10:30])                            # while drifting
    late = np.nanmean(d[80:])                               # after it holds
    assert late < 0.3 * early                               # decayed into a plateau


def test_string_displacement_is_run_length_invariant():
    """The value at iter n must not depend on where the run was stopped (local lag)."""
    s = _directed_then_stationary(n_iter=120)
    d_full = cv.string_displacement_series(s, window=10, lag=5)
    d_trunc = cv.string_displacement_series(s[:90], window=10, lag=5)
    # every iter present in both must match exactly (trailing window + local lag)
    np.testing.assert_allclose(d_full[:90], d_trunc, equal_nan=True, atol=1e-12)


def test_string_displacement_space_agnostic_highD():
    s = np.cumsum(np.random.default_rng(1).standard_normal((30, 25, 9)) * 0.01, axis=0)
    d = cv.string_displacement_series(s, window=5, lag=3)
    assert d.shape == (30,) and np.all(np.isnan(d[:3])) and np.all(np.isfinite(d[3:]))


# ============================================================= (2) orthogonal swarm drift
def test_orthogonal_drift_zero_for_tangential_offset():
    nodes = np.linspace(0, 10, 25)
    base = np.stack([nodes, nodes], axis=1)
    strings = np.stack([base, base], axis=0)               # (2, 25, 2)
    tang = np.array([1.0, 1.0]) / np.sqrt(2)
    swarm = strings + 0.5 * tang                           # swarm pulled ALONG the path
    drift = cv.orthogonal_drift_series(strings, swarm, window=1)
    assert drift[-1] < 1e-6                                 # tangential pull -> ~0 perp drift


def test_orthogonal_drift_detects_perpendicular_pull():
    nodes = np.linspace(0, 10, 25)
    base = np.stack([nodes, nodes], axis=1)
    strings = np.stack([base, base], axis=0)
    perp = np.array([1.0, -1.0]) / np.sqrt(2)
    swarm = strings + 0.5 * perp                            # swarm pulled OFF the path
    drift = cv.orthogonal_drift_series(strings, swarm, window=1)
    assert drift[-1] > 0.1


def test_orthogonal_drift_ignores_nan_swarm_nodes():
    nodes = np.linspace(0, 10, 25)
    base = np.stack([nodes, nodes], axis=1)
    strings = np.stack([base, base], axis=0)
    swarm = strings + 0.5 * (np.array([1.0, -1.0]) / np.sqrt(2))
    swarm[:, 0] = np.nan; swarm[:, -1] = np.nan            # endpoints have no swarm file
    drift = cv.orthogonal_drift_series(strings, swarm, window=1)
    assert np.isfinite(drift[-1]) and drift[-1] > 0.1


# ================================================== (3) objective onset + its invariance
def test_interior_state_drops_endpoints():
    s = np.zeros((5, 25, 2))
    X = cv.interior_state(s)
    assert X.shape == (5, (25 - 2) * 2)


def test_onset_detects_end_of_directed_search():
    s = _directed_then_stationary(n_iter=100)
    X = cv.interior_state(s, window=10)
    sf = cv.onset_signflip(X, W=20, n_perm=400)
    dr = cv.onset_directedness(X, W=20)
    assert sf is not None and dr is not None
    assert 25 <= sf <= 75 and 20 <= dr <= 75               # ends after the ~40-iter ramp


def test_onset_is_run_length_invariant():
    s = _directed_then_stationary(n_iter=120)
    X_full = cv.interior_state(s, window=10)
    X_trunc = cv.interior_state(s[:95], window=10)
    sf_full = cv.onset_signflip(X_full, W=20, n_perm=400)
    sf_trunc = cv.onset_signflip(X_trunc, W=20, n_perm=400)
    assert sf_full is not None and sf_trunc is not None
    assert abs(sf_full - sf_trunc) <= 3                     # stable under truncation


def test_onset_none_on_pure_directed_drift():
    rng = np.random.default_rng(2)
    nodes = np.linspace(0, 10, 25)
    base = np.stack([nodes, nodes], axis=1)
    perp = np.array([1.0, -1.0]) / np.sqrt(2)
    strings = np.stack([base + (0.1 * t) * perp + 0.01 * rng.standard_normal((25, 2))
                        for t in range(60)], axis=0)        # never stops drifting
    X = cv.interior_state(strings, window=10)
    assert cv.onset_directedness(X, W=20) is None


# ============================================================ (4) residual band (quality)
def test_residual_band_reports_quality_fields():
    s = _directed_then_stationary(n_iter=100)
    band = cv.residual_band(s, onset=50, window=10)
    for key in ("tol", "spacing", "full_overall", "perp_overall",
                "full_worst_node", "perp_worst_node", "full_within", "perp_within"):
        assert key in band
    assert band["perp_overall"] <= band["full_overall"] + 1e-9   # perp is a sub-component


# ================================== final-anchored companion curve (perp_drift_series)
def test_perp_drift_zero_when_only_tangential_motion():
    base = np.linspace(0, 1, 25)
    anchor = np.stack([base, base], axis=1)
    slid = anchor.copy()
    slid[1:-1] += 0.01 * np.array([1.0, 1.0]) / np.sqrt(2)
    strings = np.stack([slid, anchor], axis=0)
    perp = cv.perp_drift_series(strings, window=1)
    assert perp.shape == (2,) and perp[0] < 1e-3


# ======================================================================= script + figs
def test_string_convergence_cli_has_main():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    p = root / "scripts/SMwST/string_convergence.py"
    spec = importlib.util.spec_from_file_location("string_convergence", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main")
    assert hasattr(mod, "analyze_root")


def test_node_cv_onsets_per_node_per_cv():
    s = _directed_then_stationary(n_iter=100)
    nc = cv.node_cv_onsets(s, window=10, onset_W=20)
    assert nc.shape == (25, 2)
    assert np.all(nc[0] == -1) and np.all(nc[-1] == -1)        # endpoints anchored -> -1
    interior = nc[1:-1]
    settled = interior[interior >= 0]
    assert settled.size > 0                                    # most interior node-CVs settle
    assert settled.max() <= 100


def test_node_cv_status_classifies_three_ways():
    s = _directed_then_stationary(n_iter=100)
    onsets, status = cv.node_cv_status(s, window=10, onset_W=20)
    assert onsets.shape == (25, 2) and status.shape == (25, 2)
    assert status[0, 0] == "endpoint" and status[-1, 0] == "endpoint"
    interior = status[1:-1].ravel()
    assert set(np.unique(interior)) <= {"converged", "in_floor", "drifting"}
    # converged rows carry an onset; non-converged carry -1
    assert np.all(onsets[1:-1][status[1:-1] == "converged"] >= 0)
    assert np.all(onsets[1:-1][status[1:-1] != "converged"] == -1)


def test_make_all_writes_pngs(tmp_path):
    from af_path.smwst import convergence_figs
    fake = [{
        "label": "apo_Path_A", "cv_names": ["theta_NMP", "theta_LID"],
        "onset_of_record": 25, "onset_source": "cv-directedness",
        "onset_signflip": None, "onset_directedness": 25,
        "total_iters_run": 80,
        "sigma0_floor": 0.22,
        "disp_series": list(np.linspace(1, 0.7, 80)),
        "drift_series": list(np.linspace(1.5, 0.9, 80)),
        "companion_dist_to_final": list(np.linspace(2.5, 0.4, 80)), "companion_length": 80,
        "invariance_table": {"60": {"directedness": 25},
                             "70": {"directedness": 26},
                             "80": {"directedness": 25}},
        "us_averaging_window": [35, 79],
    }]
    convergence_figs.make_all(fake, tmp_path)
    assert (tmp_path / "convergence_apo_Path_A.png").exists()
    assert (tmp_path / "cross_path_summary.png").exists()
