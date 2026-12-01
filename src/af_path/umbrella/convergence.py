"""Block-MBAR convergence diagnostics for per-image US along the converged string.

Re-runs MBAR on cumulative forward and reverse blocks of each window's frames,
caches the rmsd matrix between runs, and writes the convergence table plus
diagnostic plots: ΔG vs. data fraction, PMF residuals per block, the MBAR
overlap matrix, per-window rmsd histograms and late-block PMF shape stability.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from af_path.umbrella.mbar_analysis import (
    R_GAS_KCAL_PER_MOL_K,
    build_reduced_potentials,
    run_mbar,
)

__all__ = [
    "block_frame_slices",
    "BlockResult",
    "run_block_mbar",
    "save_rmsd_cache",
    "load_rmsd_cache",
    "write_convergence_csv",
    "plot_convergence",
    "compute_pmf_residuals",
    "plot_pmf_residuals",
    "compute_overlap_matrix",
    "plot_overlap_matrix",
    "extract_per_window_self_rmsd",
    "plot_window_cv_histograms",
    "compute_pmf_shape_range",
    "plot_pmf_shape_stability",
]


def _meta_sidecar_for(cache_path: Path) -> Path:
    return cache_path.with_suffix(".meta.json")


def save_rmsd_cache(
    cache_path: Path,
    *,
    rmsd_all: np.ndarray,
    N_k: np.ndarray,
    states_used: list[int],
    metadata: dict,
) -> None:
    """Save rmsd matrix to .npz (numerical arrays only) plus metadata to a JSON
    sidecar. The pair is read back by ``load_rmsd_cache``.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        rmsd_all=np.asarray(rmsd_all, dtype=np.float64),
        N_k=np.asarray(N_k, dtype=np.int64),
        states_used=np.asarray(states_used, dtype=np.int64),
    )
    _meta_sidecar_for(cache_path).write_text(json.dumps(metadata, indent=2))


def load_rmsd_cache(
    cache_path: Path,
    *,
    expected_metadata: dict,
) -> dict | None:
    """Load a cached rmsd matrix if metadata matches.

    Returns
    -------
    dict | None
        ``{"rmsd_all", "N_k", "states_used", "metadata"}`` on hit;
        ``None`` if the .npz or sidecar is missing, or any key in
        ``expected_metadata`` disagrees with stored metadata.
    """
    cache_path = Path(cache_path)
    sidecar = _meta_sidecar_for(cache_path)
    if not cache_path.exists() or not sidecar.exists():
        return None
    try:
        metadata = json.loads(sidecar.read_text())
    except json.JSONDecodeError:
        return None
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            return None
    # plain numerical arrays only; the allow_pickle=False default is right
    data = np.load(cache_path)
    return {
        "rmsd_all": data["rmsd_all"],
        "N_k": data["N_k"],
        "states_used": data["states_used"].tolist(),
        "metadata": metadata,
    }


@dataclass
class BlockResult:
    """Per-block MBAR output. f_k/df_k may be None if MBAR failed for this block."""
    fraction: float
    direction: str  # "forward" | "reverse"
    f_k: np.ndarray | None
    df_k: np.ndarray | None
    states_used: list[int]
    n_samples_total: int


def run_block_mbar(
    rmsd_all: np.ndarray,
    N_k: np.ndarray,
    states_used: list[int],
    k_prod: float,
    slices: list[slice],
    temperature: float = 300.0,
    solver_protocol: str = "robust",
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Run MBAR on per-window-sliced rmsd matrix.

    Parameters
    ----------
    rmsd_all : (n_total, n_images) full per-frame rmsd-to-each-image matrix.
    N_k : (n_windows,) frame count per window in rmsd_all (block ordering).
    states_used : window-index labels matching N_k order. Returned as-is.
    k_prod : production force constant (kcal/mol/Å²).
    slices : per-window slice objects defining which frames to keep for this block.

    Returns
    -------
    f_k : (n_windows,) reduced free energies relative to state 0.
    df_k : (n_windows,) analytical uncertainties.
    states_used : passthrough of the input states_used.
    """
    if len(slices) != len(N_k):
        raise ValueError(
            f"slices length {len(slices)} != N_k length {len(N_k)}"
        )

    chunks: list[np.ndarray] = []
    new_N_k: list[int] = []
    offset = 0
    for k, nk in enumerate(N_k):
        nk_int = int(nk)
        block = rmsd_all[offset:offset + nk_int][slices[k]]
        chunks.append(block)
        new_N_k.append(block.shape[0])
        offset += nk_int

    rmsd_block = np.vstack(chunks)
    N_k_block = np.asarray(new_N_k, dtype=int)
    u_kn = build_reduced_potentials(
        rmsd_all=rmsd_block, N_k=N_k_block,
        k_prod=k_prod, temperature=temperature,
    )
    f_k, df_k = run_mbar(u_kn, N_k_block, solver_protocol=solver_protocol)
    return f_k, df_k, list(states_used)


def block_frame_slices(
    N_k: np.ndarray,
    n_blocks: int = 5,
    direction: Literal["forward", "reverse"] = "forward",
) -> list[list[slice]]:
    """Per-window slice objects for each cumulative block.

    Returns a list of length ``n_blocks``; element ``b-1`` is a list of length
    ``len(N_k)`` containing the slice for each window in block ``b`` (1-indexed).

    Forward block b: ``slice(0, n_keep[k])``.
    Reverse block b: ``slice(N_k[k] - n_keep[k], N_k[k])``.

    where ``n_keep[k] = round(b / n_blocks * N_k[k])``.

    Raises
    ------
    ValueError
        If any window produces 0 frames for any block (a window too short
        to split into ``n_blocks`` blocks), or if ``direction``
        is not "forward" or "reverse".
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(
            f"direction must be 'forward' or 'reverse', got {direction!r}"
        )

    blocks: list[list[slice]] = []
    for b in range(1, n_blocks + 1):
        per_window: list[slice] = []
        for k, nk in enumerate(N_k):
            n_keep = int(round(b / n_blocks * int(nk)))
            if n_keep < 1:
                raise ValueError(
                    f"window {k}: {direction} block {b}/{n_blocks} produces "
                    f"0 frames (N_k[{k}]={int(nk)})"
                )
            if direction == "forward":
                per_window.append(slice(0, n_keep))
            else:
                per_window.append(slice(int(nk) - n_keep, int(nk)))
        blocks.append(per_window)
    return blocks


def write_convergence_csv(
    out_dir: Path,
    *,
    arc_lengths: np.ndarray,
    forward_results: list[BlockResult],
    reverse_results: list[BlockResult],
    temperature: float = 300.0,
) -> dict:
    """Write convergence.csv (long format) and convergence_summary.yaml.

    Returns the summary dict that was also written to YAML.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kT = R_GAS_KCAL_PER_MOL_K * temperature

    csv_path = out_dir / "convergence.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "block", "direction", "fraction", "image",
            "arc_length_A", "pmf_kcal_per_mol", "dpmf_kcal_per_mol",
        ])
        for results in (forward_results, reverse_results):
            for b, br in enumerate(results, start=1):
                for i, alpha in enumerate(arc_lengths):
                    if br.f_k is None or br.df_k is None:
                        pmf, dpmf = "", ""
                    else:
                        pmf = f"{float(br.f_k[i]) * kT:.6f}"
                        dpmf = f"{float(br.df_k[i]) * kT:.6f}"
                    w.writerow([b, br.direction, f"{br.fraction:.4f}",
                                i, f"{float(alpha):.6f}", pmf, dpmf])

    def _direction_summary(results: list[BlockResult]) -> list[dict]:
        out = []
        for br in results:
            if br.f_k is None or br.df_k is None:
                dG_kcal = None
                dG_err = None
            else:
                dG_kcal = float(br.f_k[-1] - br.f_k[0]) * kT
                dG_err = float(br.df_k[-1]) * kT
            out.append({
                "fraction": float(br.fraction),
                "dG_kcal_per_mol": dG_kcal,
                "dG_uncertainty_kcal_per_mol": dG_err,
                "n_samples_total": int(br.n_samples_total),
            })
        return out

    fwd_summary = _direction_summary(forward_results)
    rev_summary = _direction_summary(reverse_results)

    def _full(summary: list[dict]) -> float | None:
        return summary[-1]["dG_kcal_per_mol"] if summary else None

    fwd_full = _full(fwd_summary)
    fwd_first = fwd_summary[0]["dG_kcal_per_mol"] if fwd_summary else None
    rev_full = _full(rev_summary)

    drift = (fwd_full - fwd_first) if (fwd_full is not None and fwd_first is not None) else None
    cross = (fwd_full - rev_full) if (fwd_full is not None and rev_full is not None) else None

    summary = {
        "temperature_K": float(temperature),
        "kT_kcal_per_mol": float(kT),
        "forward": fwd_summary,
        "reverse": rev_summary,
        "drift_kcal_per_mol": drift,
        "cross_direction_kcal_per_mol": cross,
    }
    with open(out_dir / "convergence_summary.yaml", "w") as fh:
        yaml.safe_dump(summary, fh, sort_keys=False)
    return summary


def plot_convergence(
    out_dir: Path,
    *,
    arc_lengths: np.ndarray,
    forward_results: list[BlockResult],
    reverse_results: list[BlockResult],
    temperature: float = 300.0,
    title: str = "",
) -> Path | None:
    """Two-panel convergence figure.

    Top panel: ΔG vs. fraction-of-data: forward and reverse blocks with error
    bars. A forward block of fraction f is plotted at x = f (the end of its data
    window) and a reverse block at x = 1 - f (the start of its data window), so
    the full-data points sit at x = 1 (forward) and x = 0 (reverse) and have the
    same ΔG.

    Bottom panel: PMF(α) overlay: forward curves shaded light to dark by fraction,
    reverse curves dashed.

    Wraps matplotlib in a try/except (mirrors write_pmf in mbar_analysis.py).
    Returns the PNG path on success or None on plotting failure.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kT = R_GAS_KCAL_PER_MOL_K * temperature

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # x-axis: progress coordinate ∈ [0, 1] (arc_length / arc_length[-1]).
        progress = np.asarray(arc_lengths, dtype=float)
        progress = progress / max(progress[-1], 1e-12)

        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 9))

        def _scatter(ax, results, *, color, label, x_xform):
            xs, ys, errs = [], [], []
            for br in results:
                if br.f_k is None or br.df_k is None:
                    continue
                xs.append(x_xform(br.fraction))
                ys.append(float(br.f_k[-1] - br.f_k[0]) * kT)
                errs.append(float(br.df_k[-1]) * kT)
            if xs:
                ax.errorbar(xs, ys, yerr=errs, fmt="o-", capsize=3,
                            color=color, label=label)

        _scatter(ax_top, forward_results, color="tab:blue",
                 label="forward (cumulative from t=0)", x_xform=lambda f: f)
        _scatter(ax_top, reverse_results, color="tab:red",
                 label="reverse (cumulative from t=T)", x_xform=lambda f: 1.0 - f)
        ax_top.set_xlabel("fraction of data used")
        ax_top.set_ylabel("ΔG (kcal/mol)")
        suffix = (": " + title) if title else ""
        ax_top.set_title(f"Block convergence: ΔG vs. data fraction{suffix}")
        ax_top.legend(loc="best", fontsize=9)

        for i, br in enumerate(forward_results):
            if br.f_k is None:
                continue
            shade = 0.2 + 0.8 * (i + 1) / max(1, len(forward_results))
            ax_bot.plot(progress, br.f_k * kT,
                        color=plt.cm.Blues(shade), linewidth=1.2,
                        label=f"fwd f={br.fraction:.2f}")
        for i, br in enumerate(reverse_results):
            if br.f_k is None:
                continue
            shade = 0.2 + 0.8 * (i + 1) / max(1, len(reverse_results))
            ax_bot.plot(progress, br.f_k * kT,
                        color=plt.cm.Reds(shade), linewidth=1.0, linestyle="--",
                        label=f"rev f={br.fraction:.2f}")
        ax_bot.set_xlabel(r"progress coordinate $\alpha$  (0 = endpoint A, 1 = endpoint B)")
        ax_bot.set_ylabel("PMF (kcal/mol)")
        ax_bot.set_title("Block convergence: PMF(α) overlay")
        ax_bot.legend(loc="best", fontsize=7, ncol=2)

        fig.tight_layout()
        out_png = out_dir / "convergence.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        return out_png
    except Exception as e:
        print(f"  plot_convergence: matplotlib failed: {e}")
        return None


# ----------------------------------------------------------------------------
# PMF residuals: PMF_block(α) − PMF_full(α) per block, all on one panel.
# ----------------------------------------------------------------------------

def compute_pmf_residuals(
    forward_results: list[BlockResult],
    reverse_results: list[BlockResult],
    *,
    temperature: float = 300.0,
) -> dict:
    """Compute (PMF_block − PMF_full) for every block, in kcal/mol.

    Reference is the forward full-data PMF (last forward block). Reverse blocks
    use the reverse-direction PMF for their fraction; the f=1.0 reference is
    identical in both directions (pmf_convergence.py checks this).

    Returns a dict with keys "forward" and "reverse"; each is a list of
    (fraction, residual_array_kcal_per_mol). Blocks where MBAR failed are skipped.
    """
    kT = R_GAS_KCAL_PER_MOL_K * temperature
    if not forward_results or forward_results[-1].f_k is None:
        return {"forward": [], "reverse": []}
    pmf_full = forward_results[-1].f_k * kT

    def _compute(results):
        out = []
        for br in results:
            if br.f_k is None:
                continue
            pmf_b = br.f_k * kT
            out.append((float(br.fraction), pmf_b - pmf_full))
        return out

    return {
        "forward": _compute(forward_results),
        "reverse": _compute(reverse_results),
    }


def plot_pmf_residuals(
    out_dir: Path,
    *,
    arc_lengths: np.ndarray,
    forward_results: list[BlockResult],
    reverse_results: list[BlockResult],
    temperature: float = 300.0,
    title: str = "",
) -> Path | None:
    """Single-axes plot of (PMF_block − PMF_full) along arc length.

    Highlights *where in the path* drift is concentrated, which the integrated
    ΔG-vs-fraction plot does not show. A converged run should have all curves wiggling
    near zero; localized excursions point at problem windows.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    residuals = compute_pmf_residuals(
        forward_results, reverse_results, temperature=temperature,
    )
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        progress = np.asarray(arc_lengths, dtype=float)
        progress = progress / max(progress[-1], 1e-12)

        fig, ax = plt.subplots(figsize=(8, 5))
        for i, (frac, resid) in enumerate(residuals["forward"]):
            shade = 0.2 + 0.8 * (i + 1) / max(1, len(residuals["forward"]))
            ax.plot(progress, resid,
                    color=plt.cm.Blues(shade), linewidth=1.2,
                    label=f"fwd f={frac:.2f}")
        for i, (frac, resid) in enumerate(residuals["reverse"]):
            shade = 0.2 + 0.8 * (i + 1) / max(1, len(residuals["reverse"]))
            ax.plot(progress, resid,
                    color=plt.cm.Reds(shade), linewidth=1.0, linestyle="--",
                    label=f"rev f={frac:.2f}")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel(r"progress coordinate $\alpha$  (0 = endpoint A, 1 = endpoint B)")
        ax.set_ylabel("PMF residual: $PMF_{block}(\\alpha) - PMF_{full}(\\alpha)$ (kcal/mol)")
        suffix = (": " + title) if title else ""
        ax.set_title(f"PMF residuals by block{suffix}")
        ax.legend(loc="best", fontsize=7, ncol=2)
        fig.tight_layout()
        out_png = out_dir / "pmf_residuals.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        return out_png
    except Exception as e:
        print(f"  plot_pmf_residuals: matplotlib failed: {e}")
        return None


# ----------------------------------------------------------------------------
# MBAR overlap matrix: pymbar's compute_overlap()['matrix'] visualized as a
# heatmap. Rows/cols are window indices; large first off-diagonal entries =
# good local overlap; sparse off-diagonals = neighboring windows do not
# sample each other's regions.
# ----------------------------------------------------------------------------

def compute_overlap_matrix(
    rmsd_all: np.ndarray,
    N_k: np.ndarray,
    k_prod: float,
    *,
    temperature: float = 300.0,
    solver_protocol: str = "robust",
) -> np.ndarray:
    """Return the (K, K) MBAR overlap matrix from pymbar.

    Matches the reduced-potential convention used by ``run_block_mbar``: the
    ``rmsd_all`` matrix and ``N_k`` are the same shape passed to
    ``build_reduced_potentials``.
    """
    from pymbar import MBAR
    u_kn = build_reduced_potentials(
        rmsd_all=rmsd_all, N_k=N_k,
        k_prod=k_prod, temperature=temperature,
    )
    mbar = MBAR(u_kn, N_k, solver_protocol=solver_protocol)
    overlap = mbar.compute_overlap()
    return np.asarray(overlap["matrix"], dtype=float)


def plot_overlap_matrix(
    out_dir: Path,
    *,
    overlap: np.ndarray,
    arc_lengths: np.ndarray | None = None,
    title: str = "",
) -> Path | None:
    """Heatmap of the MBAR overlap matrix (log-scale colormap).

    Diagonal is always ~max; the plot shows off-diagonal structure. A clean
    diagonal band 2-3 wide = good local overlap. Sparse / patchy off-diagonal
    = potential MBAR-overlap problem windows.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        eps = 1e-12
        data = np.clip(overlap, eps, 1.0)

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(
            data, cmap="viridis", norm=LogNorm(vmin=eps, vmax=1.0),
            origin="lower", aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("overlap (log scale)")
        ax.set_xlabel("window index")
        ax.set_ylabel("window index")
        suffix = (": " + title) if title else ""
        ax.set_title(f"MBAR overlap matrix{suffix}")
        fig.tight_layout()
        out_png = out_dir / "mbar_overlap_matrix.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        return out_png
    except Exception as e:
        print(f"  plot_overlap_matrix: matplotlib failed: {e}")
        return None


# ----------------------------------------------------------------------------
# Per-window CV histograms: classic umbrella sampling sanity plot.
# For each window k, this plots the distribution of rmsd_spline_k(t) (the RMSD of
# each frame to its own image's Cα). Adjacent windows must overlap in this
# CV space; gaps = unsampled regions.
# ----------------------------------------------------------------------------

def extract_per_window_self_rmsd(
    rmsd_all: np.ndarray, N_k: np.ndarray,
) -> list[np.ndarray]:
    """Return a list of K arrays; element k is the time series of rmsd-to-own-image
    for window k (i.e. the diagonal element rmsd_all[t, k] for t∈window-k frames).
    """
    out: list[np.ndarray] = []
    offset = 0
    for k, nk in enumerate(N_k):
        nk_int = int(nk)
        out.append(rmsd_all[offset:offset + nk_int, k].astype(float))
        offset += nk_int
    return out


def plot_window_cv_histograms(
    out_dir: Path,
    *,
    rmsd_all: np.ndarray,
    N_k: np.ndarray,
    arc_lengths: np.ndarray | None = None,
    title: str = "",
    bins: int = 40,
) -> Path | None:
    """Overlapping per-window histograms of rmsd_spline. Colored by image
    index (or arc length if available) so adjacent windows are easy to track.
    Gaps between adjacent histograms = unsampled CV region = unreliable PMF.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    series = extract_per_window_self_rmsd(rmsd_all, N_k)
    K = len(series)
    if arc_lengths is None or len(arc_lengths) != K:
        positions = np.arange(K, dtype=float)
        position_label = "image index"
    else:
        positions = np.asarray(arc_lengths, dtype=float)
        position_label = r"arc length $\alpha$ (Å)"

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.cm import viridis
        from matplotlib.colors import Normalize

        fig, ax = plt.subplots(figsize=(8, 5))
        norm = Normalize(vmin=positions.min(), vmax=positions.max())
        # Common bin edges across windows so visual density is comparable.
        global_max = float(max(s.max() for s in series if s.size > 0))
        edges = np.linspace(0.0, max(global_max, 1.0), bins + 1)

        for k, vals in enumerate(series):
            if vals.size == 0:
                continue
            counts, _ = np.histogram(vals, bins=edges, density=True)
            ax.plot(0.5 * (edges[:-1] + edges[1:]), counts,
                    color=viridis(norm(positions[k])),
                    linewidth=0.9, alpha=0.7)
        sm = plt.cm.ScalarMappable(cmap=viridis, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label(position_label)
        ax.set_xlabel(r"$rmsd_{\,\rm spline}$ to own image (Å)")
        ax.set_ylabel("density")
        suffix = (": " + title) if title else ""
        ax.set_title(f"Per-window CV distributions{suffix}")
        fig.tight_layout()
        out_png = out_dir / "window_cv_histograms.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        return out_png
    except Exception as e:
        print(f"  plot_window_cv_histograms: matplotlib failed: {e}")
        return None


# ----------------------------------------------------------------------------
# PMF shape stability: has the PMF stopped changing?
# Across the late forward blocks (default 60% / 80% / 100%), look at the per-α
# spread. If the PMF shape no longer changes between them, the simulation is
# converged in time; any region along α whose spread exceeds the threshold
# (default 1 kcal/mol) is still drifting.
# ----------------------------------------------------------------------------

def compute_pmf_shape_range(
    forward_results: list[BlockResult],
    *,
    temperature: float = 300.0,
    use_fractions: tuple[float, ...] = (0.6, 0.8, 1.0),
) -> dict:
    """Per-α range of forward PMF over the requested late fractions.

    Returns ``{"fractions": ..., "pmf_curves": ..., "range": ...}``;
    ``pmf_curves`` is shape (n_used, n_alphas) in kcal/mol; ``range`` is the
    per-α (max - min) over those curves.
    """
    kT = R_GAS_KCAL_PER_MOL_K * temperature
    eligible = []
    for br in forward_results:
        if br.f_k is None:
            continue
        if any(abs(br.fraction - target) < 1e-6 for target in use_fractions):
            eligible.append((br.fraction, br.f_k * kT))
    if not eligible:
        return {"fractions": [], "pmf_curves": np.zeros((0, 0)), "range": np.zeros(0)}
    fractions = [f for f, _ in eligible]
    pmf_curves = np.array([curve for _, curve in eligible])
    rng = pmf_curves.max(axis=0) - pmf_curves.min(axis=0)
    return {
        "fractions": fractions,
        "pmf_curves": pmf_curves,
        "range": rng,
    }


def plot_pmf_shape_stability(
    out_dir: Path,
    *,
    arc_lengths: np.ndarray,
    forward_results: list[BlockResult],
    temperature: float = 300.0,
    use_fractions: tuple[float, ...] = (0.6, 0.8, 1.0),
    converged_threshold_kcal_per_mol: float = 1.0,
    title: str = "",
) -> tuple[Path | None, dict]:
    """Two-panel "has the PMF shape stopped changing?" diagnostic.

    Top: forward PMF curves at the requested late fractions (default 60/80/100%)
    overlaid. If the shape has stabilized in the late part of the trajectory,
    the curves sit on top of each other.
    Bottom: per-α range = max - min over those curves. The ``converged_threshold``
    line marks the "still drifting" boundary; α-regions that exceed it have
    not yet sampled enough.

    Returns the PNG path and a small dict with the worst-α and max-range value.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = compute_pmf_shape_range(
        forward_results, temperature=temperature, use_fractions=use_fractions,
    )
    summary = {
        "fractions_used": list(sr["fractions"]),
        "max_range_kcal_per_mol": float(sr["range"].max()) if sr["range"].size else None,
        "max_range_alpha_index": int(sr["range"].argmax()) if sr["range"].size else None,
        "max_range_alpha_A": (float(arc_lengths[int(sr["range"].argmax())])
                              if sr["range"].size else None),
        "n_alpha_above_threshold": int((sr["range"] > converged_threshold_kcal_per_mol).sum()),
        "verdict": (
            "shape converged"
            if sr["range"].size and float(sr["range"].max()) < converged_threshold_kcal_per_mol
            else "shape still drifting"
            if sr["range"].size
            else "no eligible blocks"
        ),
    }

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if sr["pmf_curves"].size == 0:
            return None, summary

        progress = np.asarray(arc_lengths, dtype=float)
        progress = progress / max(progress[-1], 1e-12)

        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
        for f, curve in zip(sr["fractions"], sr["pmf_curves"]):
            ax_top.plot(progress, curve, linewidth=1.5,
                        label=f"forward f={f:.2f}")
        ax_top.set_ylabel("PMF (kcal/mol)")
        suffix = (": " + title) if title else ""
        ax_top.set_title(f"PMF shape stability{suffix}")
        ax_top.legend(loc="best", fontsize=9)

        ax_bot.plot(progress, sr["range"], color="tab:orange", linewidth=1.5)
        ax_bot.fill_between(progress, 0, sr["range"], color="tab:orange", alpha=0.2)
        ax_bot.axhline(converged_threshold_kcal_per_mol, color="black",
                       linestyle="--", linewidth=1.0,
                       label=f"converged threshold = {converged_threshold_kcal_per_mol} kcal/mol")
        ax_bot.set_xlabel(r"progress coordinate $\alpha$  (0 = endpoint A, 1 = endpoint B)")
        ax_bot.set_ylabel(f"per-α range over fractions {tuple(round(f,2) for f in sr['fractions'])} (kcal/mol)")
        ax_bot.legend(loc="best", fontsize=9)

        fig.tight_layout()
        out_png = out_dir / "pmf_shape_stability.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        return out_png, summary
    except Exception as e:
        print(f"  plot_pmf_shape_stability: matplotlib failed: {e}")
        return None, summary
