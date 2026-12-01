"""Run-length-invariant SMwST string-convergence metrics (math layer).

  1. string_displacement_series: trailing-lag string motion (the "string stopped
     moving" curve), in the units of the input space.
  2. orthogonal_drift_series: perpendicular swarm drift ‖v⊥‖ (the term that updates
     the string), per iteration.
  3. onset_directedness / onset_signflip: objective onset t* of the stationary plateau.
  4. residual_band: stationary wander after t* (a quality measure, not a pass/fail
     test).
  5. node_cv_status / node_cv_onsets: per-(interior node, CV) onset and status.

These metrics are run-length invariant: each is computed locally (from a trailing window or
from the swarm at iteration n), never against the final or converged string, so
truncating a run leaves every value already computed unchanged.

string_displacement_series, interior_state, the onset detectors and residual_band are
space-agnostic: they run unchanged on native-CV strings and on core-aligned Cartesian Cα
strings. Native CV space is the primary detector; when the CVs are degenerate (they do not
separate the nodes), the onset from the Cartesian strings is used instead.

One exception, kept for display only: ``perp_drift_series`` measures perpendicular drift
against the final-iteration string, so it changes when a run is extended (run-length
dependent). It is never used to determine the onset.
"""
from __future__ import annotations
import warnings
import numpy as np

from scipy.interpolate import splprep, splev
from af_path.smwst.string_math import compute_drift_decomposition, resolve_cv_scale

KAPPA_DEFAULT = 0.2          # smoothing strength κ assumed for the σ₀ prediction; pass the run's smwst.kappa
N_EFF_SWARM_DEFAULT = 40.0   # swarm trajectories per node assumed for σ₀; pass the run's smwst.num_swarms
DEFAULT_WINDOW = 10          # trailing running-mean window W_rm (suppresses swarm noise)
DEFAULT_LAG = 5             # lag Δ for the string-displacement series
DEFAULT_ONSET_WINDOW = 20    # local window W for the onset detectors
SUSTAINED = 10               # consecutive window-starts required to declare the onset


# --------------------------------------------------------------- shared primitives
def running_mean_string(strings: np.ndarray, window: int = DEFAULT_WINDOW) -> np.ndarray:
    """Trailing-window mean of a string series.

    strings: (n_iter, n_node, D). Returns same shape; M[t] = mean over
    iters [max(0, t-window+1) .. t].
    """
    n_iter = strings.shape[0]
    out = np.empty_like(strings, dtype=float)
    for t in range(n_iter):
        lo = max(0, t - window + 1)
        out[t] = strings[lo: t + 1].mean(axis=0)
    return out


def spline_tangents_2d(string: np.ndarray, smoothing: float | None = None) -> np.ndarray:
    """Unit tangent at each node of a 2D string via a smoothing spline.

    string: (n_node, 2). Returns (n_node, 2) unit tangents (central-difference
    fallback for degenerate inputs).
    """
    n = string.shape[0]
    x, y = string[:, 0], string[:, 1]
    if smoothing is None:
        smoothing = float(n)
    try:
        tck, u = splprep([x, y], s=smoothing, k=min(3, n - 1))
        dx, dy = splev(u, tck, der=1)
        tan = np.stack([dx, dy], axis=1)
    except Exception as exc:
        warnings.warn(f"spline_tangents_2d: splprep failed ({exc}); using np.gradient fallback",
                      stacklevel=2)
        tan = np.gradient(string, axis=0)
    norms = np.linalg.norm(tan, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return tan / norms


def _node_tangents(string: np.ndarray) -> np.ndarray:
    """Unit tangents per node: spline for 2D CV strings, central-diff for high-D Cartesian."""
    if string.shape[1] == 2:
        return spline_tangents_2d(string)
    g = np.gradient(string, axis=0)
    norms = np.linalg.norm(g, axis=1, keepdims=True); norms[norms == 0] = 1.0
    return g / norms


def median_node_spacing(string: np.ndarray, scale=None) -> float:
    """Median Euclidean segment length between adjacent nodes of one string (n_node, D).

    ``scale`` is an optional (D,) per-CV divisor making the spacing unit-free; see
    ``string_math.resolve_cv_scale``. Defaults to None (raw CV units).
    """
    arr = np.asarray(string, float)
    if scale is not None:
        arr = arr / resolve_cv_scale(scale, arr.shape[1])
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    return float(np.median(seg)) if seg.size else 0.0


def kappa_filter_variance_gain(kappa: float = KAPPA_DEFAULT) -> float:
    """Variance multiplier of one Laplacian smoothing pass on independent neighbors."""
    return (1.0 - kappa) ** 2 + kappa ** 2 / 2.0


def swarm_floor_prediction(swarm_std_per_cv: np.ndarray, n_eff_swarm: float = N_EFF_SWARM_DEFAULT,
                           kappa: float = KAPPA_DEFAULT) -> float:
    """Predicted CV-space swarm-noise floor σ₀ (drawn as a reference band, NOT a gate).

    swarm_std_per_cv: (D,) std of swarm endpoints per CV (typical interior node).
    Returns a scalar magnitude. σ₀ marks the irreducible per-iteration scatter the plateau
    hovers above; it is a reference level, not a pass/fail level.
    """
    se = swarm_std_per_cv / np.sqrt(max(n_eff_swarm, 1.0))
    gain = kappa_filter_variance_gain(kappa)
    se_smoothed = se * np.sqrt(gain)
    return float(np.linalg.norm(se_smoothed))


# --------------------------------------------- (1) string-displacement decay (invariant)
def string_displacement_series(strings: np.ndarray, window: int = DEFAULT_WINDOW,
                               lag: int = DEFAULT_LAG) -> np.ndarray:
    """RMS-over-interior-nodes displacement of the trailing-mean string between iter n
    and iter n-lag: the "how much the whole string moved" curve.

    strings: (n_iter, n_node, D); D = number of CVs or 3*n_ca (Cartesian); space-agnostic.
    Uses a trailing running mean and a local lag, so the value at iter n depends only on
    iters [n-lag-window+1 .. n]: truncating the run never changes it (run-length invariant).
    Returns (n_iter,); the first `lag` entries are nan (no look-back). Full displacement
    (includes any tangential slide); the perpendicular-only view is orthogonal_drift_series.
    """
    M = running_mean_string(strings, window)
    n_iter, n_node, _ = M.shape
    out = np.full(n_iter, np.nan)
    for t in range(lag, n_iter):
        d = M[t, 1:-1] - M[t - lag, 1:-1]                 # (n_interior, D)
        out[t] = np.sqrt(np.mean(np.sum(d * d, axis=1)))
    return out


# ------------------------------------------- (2) orthogonal swarm drift decay (invariant)
def orthogonal_drift_series(strings: np.ndarray, swarm_means: np.ndarray,
                            window: int = DEFAULT_WINDOW) -> np.ndarray:
    """RMS-over-interior-nodes perpendicular swarm drift ‖v⊥(n)‖ per iteration.

    strings:     (n_iter, n_node, D) string node positions (the swarm launch points).
    swarm_means: (n_iter, n_node, D) mean swarm CV endpoint per node per iter (nan for
                 endpoints and missing swarm files; ignored via nan-aware aggregation).
    v⊥(n,i) = projection of (swarm_means[n,i] - strings[n,i]) orthogonal to the local
    string tangent (taken from the trailing-mean string for stability). This is the actual
    SMwST drift that updates the string; it is a per-iteration quantity, so it is run-length
    invariant. When converged, ‖v⊥‖ stops trending down and fluctuates about a constant noise
    floor (a finite multiple of σ₀, never 0: finite swarm + under-relaxation) with no image persistently
    pulled. Returns (n_iter,).
    """
    strings = np.asarray(strings, float)
    swarm_means = np.asarray(swarm_means, float)
    drift = swarm_means - strings                          # (n_iter, n_node, D)
    M = running_mean_string(strings, window)
    n_iter, n_node, _ = strings.shape
    out = np.full(n_iter, np.nan)
    for t in range(n_iter):
        tang = _node_tangents(M[t])
        perp_sq = np.full(n_node - 2, np.nan)
        for k, i in enumerate(range(1, n_node - 1)):
            if np.any(~np.isfinite(drift[t, i])):
                continue
            _, perp_mag = compute_drift_decomposition(drift[t, i], tang[i])
            perp_sq[k] = perp_mag ** 2
        if np.any(np.isfinite(perp_sq)):
            out[t] = np.sqrt(np.nanmean(perp_sq))
    return out


# ------------------------------------------------------ (3) objective flatness onset t*
def interior_state(strings: np.ndarray, window: int = DEFAULT_WINDOW,
                   use_running_mean: bool = True) -> np.ndarray:
    """(n_iter, D*(n_node-2)) flattened interior-node state vector per iteration.

    Endpoints (0, n_node-1) are anchored and excluded. The trailing running mean
    (window) suppresses swarm noise so what remains in X is the path's own evolution,
    the object the local-window onset detectors operate on.
    """
    X = running_mean_string(strings, window) if use_running_mean else np.asarray(strings, float)
    return X[:, 1:-1, :].reshape(X.shape[0], -1)


def _first_sustained_below(ts, vals, thresh: float, sustained: int = SUSTAINED):
    """First t in ts after which vals < thresh holds for `sustained` consecutive entries.

    Uses a constant sustained window (no adaptive shrink) and returns None if there are
    fewer than `sustained` entries, so the onset is run-length invariant.
    Returns the start index of the sustained run.
    """
    vals = np.asarray(vals, float)
    if vals.size < sustained:
        return None
    below = vals < thresh
    run = 0
    for i, b in enumerate(below):
        run = run + 1 if b else 0
        if run >= sustained:
            return int(ts[i - sustained + 1])
    return None


def directedness_ratio_series(X: np.ndarray, W: int = DEFAULT_ONSET_WINDOW):
    """ratio(t) = ‖X[t+W]-X[t]‖ / Σ‖X[s+1]-X[s]‖ over [t,t+W]; returns (t_index, ratio).

    Net displacement / wandered path length. Pure directed motion gives ~1; pure diffusion gives
    1/√W; bounded / mean-reverting (converged) gives < 1/√W. Because the window is local,
    truncating the run
    leaves every still-fitting window's value unchanged (invariant by construction).
    """
    X = np.asarray(X, float)
    n = X.shape[0]
    step = np.linalg.norm(np.diff(X, axis=0), axis=1)
    ts, rs = [], []
    for t in range(0, n - W):
        net = np.linalg.norm(X[t + W] - X[t])
        path = step[t:t + W].sum()
        rs.append(net / path if path > 0 else 0.0)
        ts.append(t)
    return np.asarray(ts), np.asarray(rs)


def onset_directedness(X: np.ndarray, W: int = DEFAULT_ONSET_WINDOW, k: float = 2.0,
                       sustained: int = SUSTAINED):
    """Onset from the directedness ratio: first t with ratio < k/√W sustained for `sustained`.

    Threshold k/√W places the cut k× above the pure-diffusion null 1/√W, so genuine drift
    (ratio≈1) is well separated while diffusion and bounded wander (both = "no directed
    drift" = stationary) pass. Returns the onset iteration index or None.
    """
    ts, rs = directedness_ratio_series(X, W)
    if ts.size == 0:
        return None
    return _first_sustained_below(ts, rs, k / np.sqrt(W), sustained)


def signflip_pvalue_series(X: np.ndarray, W: int = DEFAULT_ONSET_WINDOW,
                           n_perm: int = 2000, seed: int = 0):
    """Within-window sign-flip permutation test of directed drift (parameter-free, W-robust).

    Increments d_s = X[s+1]-X[s] over [t,t+W]; observed net = ‖Σ d_s‖. Null = no directed
    drift (flip each increment's sign at random); p(t) = P(null net ≥ observed). Small p means
    a net translation larger than coherence-destroyed noise, i.e. directed drift. No ratio threshold,
    no diffusion-null assumption; the null is rebuilt at the same W. Returns (t_index, p).
    """
    X = np.asarray(X, float)
    n = X.shape[0]
    d = np.diff(X, axis=0)
    rng = np.random.default_rng(seed)
    ts, ps = [], []
    for t in range(0, n - W):
        seg = d[t:t + W]
        obs = np.linalg.norm(seg.sum(0))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, W))
        null = np.linalg.norm(signs @ seg, axis=1)
        ps.append((np.sum(null >= obs) + 1) / (n_perm + 1))
        ts.append(t)
    return np.asarray(ts), np.asarray(ps)


def onset_signflip(X: np.ndarray, W: int = DEFAULT_ONSET_WINDOW, alpha: float = 0.05,
                   n_perm: int = 2000, sustained: int = SUSTAINED):
    """Sign-flip onset (cross-check for onset_directedness): first t with a sustained run of p(t) ≥ alpha (drift not significant)."""
    ts, ps = signflip_pvalue_series(X, W, n_perm=n_perm)
    if ts.size == 0:
        return None
    # flag stationary when p >= alpha  <=>  (1-p) < (1-alpha)
    return _first_sustained_below(ts, 1.0 - ps, 1.0 - alpha, sustained)


# --------------------------------------------------- (4) residual band at t* (quality only)
def residual_band(strings: np.ndarray, onset: int, window: int = DEFAULT_WINDOW,
                  anchor_block: int = 6, tol_frac: float = 0.5) -> dict:
    """RMS amplitude of the stationary fluctuation of each interior node over [onset, end].

    Reports the full displacement and the perpendicular-only part (shape wander, ignoring
    harmless tangential slide), each vs tol = tol_frac × median node spacing of the converged
    shape, where the shape is the mean string of the last `anchor_block` iterations.
    A quality statement ("the converged string still breathes by X"), never a pass/fail gate.
    """
    M = running_mean_string(strings, window)
    n_iter, n_node, _ = M.shape
    onset = int(max(0, min(onset, n_iter - 1)))
    tail = M[onset:]
    mu = tail.mean(0)                                       # per-node stationary mean
    anchor = M[max(0, n_iter - anchor_block):].mean(0)
    spacing = median_node_spacing(anchor)
    tol = tol_frac * spacing
    tang = _node_tangents(mu)
    full, perp = [], []
    for i in range(1, n_node - 1):
        d = tail[:, i] - mu[i]                              # (T, D)
        full.append(np.sqrt(np.mean(np.sum(d * d, axis=1))))
        par = (d * tang[i]).sum(1, keepdims=True) * tang[i]
        dp = d - par
        perp.append(np.sqrt(np.mean(np.sum(dp * dp, axis=1))))
    full, perp = np.asarray(full), np.asarray(perp)
    return dict(
        tol=float(tol), spacing=float(spacing), tol_frac=float(tol_frac),
        full_overall=float(np.sqrt(np.mean(full ** 2))),
        perp_overall=float(np.sqrt(np.mean(perp ** 2))),
        full_worst_node=int(1 + np.argmax(full)), full_worst=float(full.max()),
        perp_worst_node=int(1 + np.argmax(perp)), perp_worst=float(perp.max()),
        full_within=bool(np.all(full <= tol)) if tol > 0 else False,
        perp_within=bool(np.all(perp <= tol)) if tol > 0 else False,
    )


# ---------------------------- per-(node, CV) block convergence (the granular detail) -----
def node_cv_status(strings: np.ndarray, window: int = DEFAULT_WINDOW,
                   onset_W: int = DEFAULT_ONSET_WINDOW, k: float = 2.0,
                   floor_k: float = 3.0):
    """Per-(interior node, CV) convergence status + onset.

    For each interior node i and CV j, smooth the scalar series and apply the directedness
    test. Classifies each interior entry into one of three states and sets endpoint rows to
    a fourth:

      - "converged": a sustained onset was found (ratio < k/√W stays); the iteration is in `onsets`.
      - "in_floor":  no sustained onset, but the tail-median directedness ratio is below
                     floor_k/√W (within ~floor_k× the pure-diffusion null); it only flickers
                     across the converged line; effectively settled at the noise floor.
      - "drifting":  tail-median ratio ≥ floor_k/√W; still directed.
      - "endpoint":  anchored endpoints (rows 0, n_node-1); onset -1.

    Returns (onsets, status), each (n_node, D); onsets is -1 wherever status != "converged".
    """
    strings = np.asarray(strings, float)
    n_iter, n_node, D = strings.shape
    M = running_mean_string(strings, window)
    onsets = np.full((n_node, D), -1, dtype=int)
    status = np.full((n_node, D), "endpoint", dtype=object)
    floor_cut = floor_k / np.sqrt(onset_W)
    for i in range(1, n_node - 1):
        for j in range(D):
            series = M[:, i, j][:, None]
            onset = onset_directedness(series, W=onset_W, k=k)
            if onset is not None:
                onsets[i, j] = int(onset); status[i, j] = "converged"
            else:
                _, rs = directedness_ratio_series(series, onset_W)
                med = float(np.median(rs[rs.size // 2:])) if rs.size else 1.0
                status[i, j] = "in_floor" if med < floor_cut else "drifting"
    return onsets, status


def node_cv_onsets(strings: np.ndarray, window: int = DEFAULT_WINDOW,
                   onset_W: int = DEFAULT_ONSET_WINDOW) -> np.ndarray:
    """Per-(interior node, CV) directed-search onset (the `onsets` array of node_cv_status)."""
    onsets, _ = node_cv_status(strings, window=window, onset_W=onset_W)
    return onsets


# ------------------ final-anchored companion curve (run-length dependent, display only)
def perp_drift_series(strings: np.ndarray, window: int = DEFAULT_WINDOW,
                      use_spline_tangent: bool = True) -> np.ndarray:
    """RMS (over interior nodes) perpendicular drift vs the fixed final-iter anchor.

    Run-length dependent (anchor = final-iter running mean). Display only; never used for the onset.
    """
    M = running_mean_string(strings, window)
    anchor = M[-1]
    n_node, D = anchor.shape
    if use_spline_tangent and D == 2:
        tangents = spline_tangents_2d(anchor)
    else:
        g = np.gradient(anchor, axis=0)
        norms = np.linalg.norm(g, axis=1, keepdims=True); norms[norms == 0] = 1.0
        tangents = g / norms
    out = np.empty(strings.shape[0])
    for t in range(strings.shape[0]):
        perp_sq = []
        for i in range(1, n_node - 1):
            disp = M[t, i] - anchor[i]
            _, perp_mag = compute_drift_decomposition(disp, tangents[i])
            perp_sq.append(perp_mag ** 2)
        out[t] = np.sqrt(np.mean(perp_sq))
    return out
