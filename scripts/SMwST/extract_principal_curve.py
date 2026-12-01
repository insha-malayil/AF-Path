#!/usr/bin/env python3
"""Fit the smoothed converged string of an SMwST string run.

Reads the per-iteration strings (<path-root>/SMwST/results/smwst/iter_*/string_*.csv),
averages the strings of iterations --conv-iter to --last-iter (both inclusive), fits a
cubic spline in MinMax-normalized CV space and samples it by arc length. Works for any
number and type of CVs. Every iteration in the window that has a string CSV is averaged,
the same window refresh_nodes_from_converged.py averages for the same --conv-iter and
--last-iter. --last-iter defaults to the highest iteration on disk; an error is raised
when --last-iter is below --conv-iter or above the highest iteration on disk.

Outputs (in <path-root>/Free_Energy/Principal_Curve/results/, or --out-dir):
    converged_avg_string.csv   -- averaged post-convergence string
    principal_curve_200pts.csv -- 200-point spline curve (read by the umbrella-sampling
                                  image preparation, Umbrella_Sampling/prep/equil_images.py)
    spline_params.json         -- spline parameters (tck, normalization)

Plots:
    01_principal_curve_2d.png  -- 2D CV-space pair projections (up to 15 panels)
    02_principal_curve_3d.png  -- 3D projection in first 3 CVs (if N >= 3)
    03_cv_profiles.png         -- CV profiles along arc length s
    04_fractional_progress.png -- fractional progress for each CV along arc length
    05_path_evolution.png      -- initial vs converged string in CV projections

Usage (from the project root):
    python scripts/SMwST/extract_principal_curve.py --path-root <run_dir> \\
        --config configs/<protein>/<variant>/<path>.yaml --conv-iter <C> --last-iter <L>

    Pass --last-iter explicitly: the default is the highest iteration on disk, which
    changes when SMwST is extended.
"""

import argparse
import json
import sys
import warnings
from itertools import combinations
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm
import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev

from af_path.utils.config import load_config, resolve_project_root

# ---------------------------------------------------------------------------
# Module-level state (set in main)
# ---------------------------------------------------------------------------
CV_NAMES: list = []
NUM_CVS: int = 0

RESULTS: Path = Path(".")
OUT_DIR: Path = Path(".")

# Max CVs to show in pair-wise 2D plots
MAX_CVS_FOR_PAIRS = 6


# ---------------------------------------------------------------------------
# CV name resolution
# ---------------------------------------------------------------------------

def resolve_cv_names(config):
    """CV names from config cv.names (the string CSV columns; for PCA paths e.g. PC1, PC2)."""
    cv_names = config["cv"]["names"]
    return cv_names, len(cv_names)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Extract the smoothed converged string from an SMwST string run",
    )
    parser.add_argument(
        "--path-root", type=str, required=True,
        help="Run root, repo-relative or absolute (e.g. results/adk/apo/Path_A)",
    )
    parser.add_argument(
        "--conv-iter", type=int, required=True,
        help="First converged SMwST iteration (inclusive)",
    )
    parser.add_argument(
        "--last-iter", type=int, default=None,
        help="Last SMwST iteration to average (inclusive; default: highest iteration on disk)",
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Config file path (e.g., configs/<protein>/<variant>/<path>.yaml)",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help="Output directory (default: <path-root>/Free_Energy/Principal_Curve/results)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_iteration_strings():
    """Load iteration string CSVs from results/smwst/iter_*/string_*.csv."""
    strings = {}
    for iter_dir in sorted(RESULTS.glob("iter_*")):
        try:
            idx = int(iter_dir.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        csv_path = iter_dir / f"string_{idx:03d}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            strings[idx] = df[CV_NAMES].values
    return strings


def select_window_iters(available, conv_iter, last_iter=None):
    """Iterations of `available` in [conv_iter, last_iter], both inclusive, sorted.

    last_iter None means the highest iteration in `available`. Raises ValueError when
    `available` is empty, last_iter < conv_iter, last_iter is above the highest
    available iteration, or no iteration falls in the window."""
    its = sorted(available)
    if not its:
        raise ValueError("no iteration strings found")
    if last_iter is None:
        last_iter = its[-1]
    if last_iter < conv_iter:
        raise ValueError(f"--last-iter {last_iter} is below --conv-iter {conv_iter}")
    if last_iter > its[-1]:
        raise ValueError(
            f"--last-iter {last_iter} is above the highest iteration on disk ({its[-1]})"
        )
    window = [it for it in its if conv_iter <= it <= last_iter]
    if not window:
        raise ValueError(f"no iteration strings in [{conv_iter}, {last_iter}]")
    return window


# ---------------------------------------------------------------------------
# Smoothed converged string fitting
# ---------------------------------------------------------------------------

def compute_arc_length_param(points):
    """Compute cumulative arc-length parameterization for a polyline."""
    diffs = np.diff(points, axis=0)
    seg_len = np.sqrt(np.sum(diffs ** 2, axis=1))
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = cum[-1]
    if total == 0.0:
        return np.linspace(0.0, 1.0, len(points))
    return cum / total


def fit_principal_curve(avg_string, n_oversample=200):
    """Fit cubic spline through averaged nodes in MinMax-normalized CV space."""
    D = avg_string.shape[1]
    N = avg_string.shape[0]

    cv_min = avg_string.min(axis=0)
    cv_max = avg_string.max(axis=0)
    cv_range = cv_max - cv_min
    cv_range[cv_range == 0.0] = 1.0
    scaled = (avg_string - cv_min) / cv_range

    avg_arc_s = compute_arc_length_param(scaled)

    # s scales with number of nodes; near-interpolation since input is
    # already noise-reduced by post-convergence averaging.
    smoothing = N * 1e-4
    tck, _ = splprep(
        [scaled[:, i] for i in range(D)],
        u=avg_arc_s, s=smoothing, k=3,
    )

    spline_s = np.linspace(0.0, 1.0, n_oversample)
    spline_scaled = np.array(splev(spline_s, tck)).T

    # Clamp to [0, 1] in normalized space to prevent spline overshoot.
    # Cubic splines can extrapolate past the data range at endpoints,
    # producing unphysical values (e.g. negative RMSD).
    spline_scaled = np.clip(spline_scaled, 0.0, 1.0)

    spline_points = spline_scaled * cv_range + cv_min

    # Anchor endpoints exactly to the original string endpoints
    spline_points[0] = avg_string[0]
    spline_points[-1] = avg_string[-1]

    return avg_arc_s, spline_points, spline_s, tck, cv_min, cv_range


# ---------------------------------------------------------------------------
# Plot 01: Smoothed converged string in 2D CV space
# ---------------------------------------------------------------------------

def plot_principal_curve_2d(
    avg_string, avg_arc_s, spline_points, spline_s,
    post_conv_strings, out_dir,
):
    D = avg_string.shape[1]
    n_show = min(D, MAX_CVS_FOR_PAIRS)
    cv_pairs = list(combinations(range(n_show), 2))
    n_pairs = len(cv_pairs)

    if n_pairs == 0:
        print("  Skipping 01_principal_curve_2d.png (need >= 2 CVs)")
        return

    n_cols = min(3, n_pairs)
    n_rows = ceil(n_pairs / n_cols)
    fig, axes_flat = plt.subplots(
        n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows), squeeze=False,
    )
    axes_flat = axes_flat.ravel()

    cmap = cm.viridis
    norm = Normalize(vmin=0.0, vmax=1.0)

    for panel_idx, (xi, yi) in enumerate(cv_pairs):
        ax = axes_flat[panel_idx]

        for s_arr in post_conv_strings:
            ax.plot(
                s_arr[:, xi], s_arr[:, yi],
                "-", color="lightgray", linewidth=0.5, alpha=0.08, zorder=1,
            )

        ax.scatter(
            spline_points[:, xi], spline_points[:, yi],
            c=spline_s, cmap="viridis", s=4, zorder=3, edgecolors="none",
        )

        ax.scatter(
            avg_string[:, xi], avg_string[:, yi],
            c=avg_arc_s, cmap="viridis", s=60, zorder=5,
            edgecolors="black", linewidths=0.8,
        )

        for s_tick in np.arange(0.0, 1.01, 0.1):
            idx = np.argmin(np.abs(spline_s - s_tick))
            ax.plot(
                spline_points[idx, xi], spline_points[idx, yi],
                marker="|", color="red", markersize=10, markeredgewidth=1.5,
                zorder=6,
            )
            ax.annotate(
                f"{s_tick:.1f}",
                (spline_points[idx, xi], spline_points[idx, yi]),
                fontsize=5.5, color="red", ha="left", va="bottom",
                textcoords="offset points", xytext=(3, 3), zorder=7,
            )

        for n in range(avg_string.shape[0]):
            ax.annotate(
                str(n),
                (avg_string[n, xi], avg_string[n, yi]),
                fontsize=6, ha="center", va="bottom",
                textcoords="offset points", xytext=(0, 5),
                color="#333333", zorder=8,
            )

        ax.annotate(
            "Start\ns=0", (avg_string[0, xi], avg_string[0, yi]),
            fontsize=8, fontweight="bold", color="#2c3e50",
            textcoords="offset points", xytext=(-15, -20),
            ha="center", zorder=9,
            arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.2),
        )
        ax.annotate(
            "End\ns=1", (avg_string[-1, xi], avg_string[-1, yi]),
            fontsize=8, fontweight="bold", color="#2c3e50",
            textcoords="offset points", xytext=(15, -20),
            ha="center", zorder=9,
            arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.2),
        )

        cv_name_x = CV_NAMES[xi] if xi < len(CV_NAMES) else f"CV{xi+1}"
        cv_name_y = CV_NAMES[yi] if yi < len(CV_NAMES) else f"CV{yi+1}"
        ax.set_xlabel(cv_name_x, fontsize=11)
        ax.set_ylabel(cv_name_y, fontsize=11)

    for idx in range(n_pairs, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes_flat[n_pairs - 1], shrink=0.8, pad=0.02)
    cbar.set_label("Arc length s", fontsize=10)

    fig.suptitle(
        f"Smoothed converged string in 2D CV space "
        f"({n_pairs} pair{'s' if n_pairs > 1 else ''}, "
        f"first {n_show} CVs)",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "01_principal_curve_2d.png", dpi=200)
    plt.close(fig)
    print("  Saved 01_principal_curve_2d.png")


# ---------------------------------------------------------------------------
# Plot 02: Smoothed converged string in 3D (first 3 CVs)
# ---------------------------------------------------------------------------

def plot_principal_curve_3d(avg_string, avg_arc_s, spline_points, spline_s, out_dir):
    D = avg_string.shape[1]
    if D < 3:
        print("  Skipping 02_principal_curve_3d.png (need >= 3 CVs)")
        return

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    cmap = cm.viridis
    norm = Normalize(vmin=0.0, vmax=1.0)

    for i in range(len(spline_s) - 1):
        ax.plot(
            spline_points[i:i + 2, 0],
            spline_points[i:i + 2, 1],
            spline_points[i:i + 2, 2],
            color=cmap(norm(spline_s[i])), linewidth=2.0,
        )

    ax.scatter(
        avg_string[:, 0], avg_string[:, 1], avg_string[:, 2],
        c=avg_arc_s, cmap="viridis", s=80, edgecolors="black",
        linewidths=0.8, zorder=5, depthshade=False,
    )

    ax.text(
        avg_string[0, 0], avg_string[0, 1], avg_string[0, 2],
        "  Start (s=0)", fontsize=9, fontweight="bold", color="#2c3e50",
    )
    ax.text(
        avg_string[-1, 0], avg_string[-1, 1], avg_string[-1, 2],
        "  End (s=1)", fontsize=9, fontweight="bold", color="#2c3e50",
    )

    cv0 = CV_NAMES[0] if len(CV_NAMES) > 0 else "CV1"
    cv1 = CV_NAMES[1] if len(CV_NAMES) > 1 else "CV2"
    cv2 = CV_NAMES[2] if len(CV_NAMES) > 2 else "CV3"
    ax.set_xlabel(cv0, fontsize=10, labelpad=8)
    ax.set_ylabel(cv1, fontsize=10, labelpad=8)
    ax.set_zlabel(cv2, fontsize=10, labelpad=8)
    ax.set_title("Smoothed Converged String in 3D (first 3 CVs)", fontsize=14)

    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
    ax.grid(True, alpha=0.3)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.1)
    cbar.set_label("Arc length s", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_dir / "02_principal_curve_3d.png", dpi=200)
    plt.close(fig)
    print("  Saved 02_principal_curve_3d.png")


# ---------------------------------------------------------------------------
# Plot 03: CV Profiles Along Arc Length
# ---------------------------------------------------------------------------

def plot_cv_profiles(avg_string, avg_arc_s, spline_points, spline_s, out_dir):
    D = avg_string.shape[1]
    n_cols = min(2, D)
    n_rows = ceil(D / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(8 * n_cols, 3.5 * n_rows),
        sharex=True, squeeze=False,
    )
    axes_flat = axes.ravel()

    cmap_cv = plt.cm.tab10

    for cv_idx in range(D):
        ax = axes_flat[cv_idx]
        cv_name = CV_NAMES[cv_idx] if cv_idx < len(CV_NAMES) else f"CV{cv_idx+1}"
        color = cmap_cv(cv_idx % 10)

        ax.plot(
            spline_s, spline_points[:, cv_idx],
            "-", color=color, linewidth=2.0, label="Spline",
        )
        ax.scatter(
            avg_arc_s, avg_string[:, cv_idx],
            c=[color], s=50, edgecolors="black", linewidths=0.6,
            zorder=5, label="Avg nodes",
        )
        ax.set_ylabel(cv_name, fontsize=11)
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)

    for idx in range(D, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    for idx in range(max(0, (n_rows - 1) * n_cols), min(n_rows * n_cols, D)):
        axes_flat[idx].set_xlabel("Arc length s", fontsize=11)

    axes_flat[0].set_title("CV Profiles Along the Smoothed Converged String", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "03_cv_profiles.png", dpi=200)
    plt.close(fig)
    print("  Saved 03_cv_profiles.png")


# ---------------------------------------------------------------------------
# Plot 04: Fractional Progress
# ---------------------------------------------------------------------------

def _find_s50(s_vals, f_vals):
    """Find s where f(s) first crosses 0.5 via linear interpolation."""
    for i in range(len(f_vals) - 1):
        f0, f1 = f_vals[i], f_vals[i + 1]
        if (f0 <= 0.5 <= f1) or (f1 <= 0.5 <= f0):
            if abs(f1 - f0) < 1e-15:
                return float(s_vals[i])
            alpha = (0.5 - f0) / (f1 - f0)
            return float(s_vals[i] + alpha * (s_vals[i + 1] - s_vals[i]))
    return None


def plot_fractional_progress(avg_string, avg_arc_s, spline_points, spline_s, out_dir):
    D = avg_string.shape[1]
    cv_open = spline_points[0]
    cv_end = spline_points[-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap_cv = plt.cm.tab10

    s_50_values = {}

    for cv_idx in range(D):
        cv_name = CV_NAMES[cv_idx] if cv_idx < len(CV_NAMES) else f"CV{cv_idx+1}"
        denom = cv_end[cv_idx] - cv_open[cv_idx]
        if abs(denom) < 1e-12:
            warnings.warn(f"CV {cv_name} has zero range between endpoints; skipping.")
            continue

        f_s = (spline_points[:, cv_idx] - cv_open[cv_idx]) / denom
        color = cmap_cv(cv_idx % 10)

        ax.plot(spline_s, f_s, "-", color=color, linewidth=1.8, label=cv_name)

        s_50 = _find_s50(spline_s, f_s)
        s_50_values[cv_name] = s_50

        if s_50 is not None:
            ax.axvline(s_50, color=color, linestyle="--", linewidth=1.0, alpha=0.5)

    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.set_xlabel("Arc length s", fontsize=12)
    ax.set_ylabel("Fractional progress f(s)", fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 1.1)
    ax.grid(True, alpha=0.3)

    valid_s50 = {k: v for k, v in s_50_values.items() if v is not None}
    if len(valid_s50) >= 2:
        sorted_by_s50 = sorted(valid_s50.items(), key=lambda x: x[1])
        display = sorted_by_s50[:6]
        order_str = " -> ".join(
            f"{name} ({val:.3f})" for name, val in display
        )
        if len(sorted_by_s50) > 6:
            order_str += f" -> ... ({len(sorted_by_s50) - 6} more)"
        ax.set_title(
            f"Fractional Progress Along Path\n{order_str}",
            fontsize=12, fontweight="bold",
        )
    else:
        ax.set_title("Fractional Progress Along Path", fontsize=12)

    if D <= 8:
        ax.legend(fontsize=8, loc="best")
    else:
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  ncol=max(1, D // 15))

    fig.tight_layout()
    fig.savefig(out_dir / "04_fractional_progress.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  Saved 04_fractional_progress.png")

    return s_50_values


# ---------------------------------------------------------------------------
# Plot 05: Path Evolution (initial vs converged string)
# ---------------------------------------------------------------------------

def plot_path_evolution(
    avg_string, avg_arc_s, spline_points, spline_s,
    initial_string, out_dir,
):
    D = avg_string.shape[1]
    if D < 2:
        print("  Skipping 05_path_evolution.png (need >= 2 CVs)")
        return

    n_show = min(D, 3)
    cv_pairs = list(combinations(range(n_show), 2))
    n_pairs = len(cv_pairs)

    fig, axes = plt.subplots(1, n_pairs, figsize=(7 * n_pairs, 6), squeeze=False)
    axes = axes.ravel()

    cmap = cm.viridis
    norm_c = Normalize(vmin=0.0, vmax=1.0)

    for ax, (xi, yi) in zip(axes, cv_pairs):
        if initial_string is not None:
            ax.plot(
                initial_string[:, xi], initial_string[:, yi],
                "o--", color="#bdc3c7", linewidth=1.5, markersize=5,
                label="Initial string", zorder=2, alpha=0.8,
            )
            for n in range(initial_string.shape[0]):
                ax.annotate(
                    str(n), (initial_string[n, xi], initial_string[n, yi]),
                    fontsize=5, ha="center", va="bottom",
                    textcoords="offset points", xytext=(0, 4),
                    color="#bdc3c7", zorder=3,
                )

        for i in range(len(spline_s) - 1):
            ax.plot(
                spline_points[i:i + 2, xi], spline_points[i:i + 2, yi],
                color=cmap(norm_c(spline_s[i])), linewidth=2.5, zorder=4,
            )

        arrow_step = max(1, len(spline_s) // 10)
        for i in range(arrow_step, len(spline_s) - arrow_step, arrow_step):
            ax.annotate(
                "",
                xy=(spline_points[i, xi], spline_points[i, yi]),
                xytext=(
                    spline_points[i - arrow_step, xi],
                    spline_points[i - arrow_step, yi],
                ),
                arrowprops=dict(
                    arrowstyle="->", color=cmap(norm_c(spline_s[i])),
                    lw=1.8, mutation_scale=12,
                ),
                zorder=5,
            )

        ax.scatter(
            avg_string[:, xi], avg_string[:, yi],
            c=avg_arc_s, cmap="viridis", s=60, edgecolors="black",
            linewidths=0.8, zorder=6, label="Converged nodes",
        )
        for n in range(avg_string.shape[0]):
            ax.annotate(
                str(n), (avg_string[n, xi], avg_string[n, yi]),
                fontsize=5.5, ha="center", va="bottom",
                textcoords="offset points", xytext=(0, 4),
                color="#555555", zorder=7,
            )

        cv_name_x = CV_NAMES[xi] if xi < len(CV_NAMES) else f"CV{xi+1}"
        cv_name_y = CV_NAMES[yi] if yi < len(CV_NAMES) else f"CV{yi+1}"
        ax.set_xlabel(cv_name_x, fontsize=11)
        ax.set_ylabel(cv_name_y, fontsize=11)
        ax.grid(True, alpha=0.3)

    axes[0].legend(fontsize=8, loc="best", framealpha=0.9)

    fig.suptitle(
        "Path Evolution: Initial vs Converged String",
        fontsize=14, fontweight="bold",
    )

    sm = cm.ScalarMappable(cmap=cmap, norm=norm_c)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[-1], shrink=0.8, pad=0.02)
    cbar.set_label("Arc length s (Start=0 -> End=1)", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_dir / "05_path_evolution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  Saved 05_path_evolution.png")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_string_csv(string, filepath):
    N, D = string.shape
    rows = []
    for i in range(N):
        row = {"node": i}
        for j in range(D):
            col_name = CV_NAMES[j] if j < len(CV_NAMES) else f"CV{j+1}"
            row[col_name] = string[i, j]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False, float_format="%.10f")


def save_curve_csv(points, s_vals, filepath):
    D = points.shape[1]
    data = {"s": s_vals}
    for j in range(D):
        col_name = CV_NAMES[j] if j < len(CV_NAMES) else f"CV{j+1}"
        data[col_name] = points[:, j]
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False, float_format="%.10f")


def save_spline_params(tck, cv_min, cv_range, filepath):
    t, c, k = tck
    if isinstance(t, np.ndarray):
        knots = t.tolist()
    else:
        knots = [float(x) for x in t]

    params = {
        "tck": {
            "knots": knots,
            "coeffs": [np.asarray(ci).tolist() for ci in c],
            "degree": int(k),
        },
        "cv_min": cv_min.tolist(),
        "cv_range": cv_range.tolist(),
        "cv_names": list(CV_NAMES),
        "n_dimensions": len(cv_min),
        "note": "Spline fitted in MinMax-normalized CV space. "
                "To evaluate: scale CVs via (CV - cv_min) / cv_range, "
                "then use scipy splev with reconstructed tck.",
    }

    with open(filepath, "w") as fh:
        json.dump(params, fh, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_cli_args()

    global CV_NAMES, NUM_CVS, RESULTS, OUT_DIR

    PROJECT = resolve_project_root()
    PATH_ROOT = PROJECT / args.path_root
    if not PATH_ROOT.exists():
        PATH_ROOT = Path(args.path_root).resolve()
    if not PATH_ROOT.exists():
        print(f"ERROR: Path root not found: {PATH_ROOT}")
        sys.exit(1)

    CONFIG = load_config(args.config)
    path_name = CONFIG.get("path_name", PATH_ROOT.name)

    RESULTS = PATH_ROOT / "SMwST" / "results" / "smwst"
    if args.out_dir:
        OUT_DIR = Path(args.out_dir).resolve()
    else:
        OUT_DIR = PATH_ROOT / "Free_Energy" / "Principal_Curve" / "results"

    # Resolve CV names
    CV_NAMES, NUM_CVS = resolve_cv_names(CONFIG)

    print("=" * 60)
    print(f"  Smoothed converged string from SMwST ({path_name})")
    print(f"  {NUM_CVS} CVs: {', '.join(CV_NAMES)}")
    print("=" * 60)

    # --- Load iteration strings ---
    print("\nLoading iteration strings...")
    iter_strings = load_iteration_strings()
    if not iter_strings:
        print("  ERROR: No iteration strings found in", RESULTS)
        sys.exit(1)
    sorted_iters = sorted(iter_strings.keys())
    print(f"  Found {len(iter_strings)} iterations ({sorted_iters[0]}-{sorted_iters[-1]})")

    D = iter_strings[sorted_iters[0]].shape[1]
    N_nodes = iter_strings[sorted_iters[0]].shape[0]
    print(f"  Dimensions: {D}, Nodes: {N_nodes}")

    # --- Averaging window [conv_iter, last_iter] ---
    try:
        post_conv_iters = select_window_iters(sorted_iters, args.conv_iter, args.last_iter)
    except ValueError as exc:
        print(f"  ERROR: {exc}")
        sys.exit(1)
    conv_iter = post_conv_iters[0]
    last_iter = args.last_iter if args.last_iter is not None else sorted_iters[-1]
    print(f"\n  Window: [{args.conv_iter}, {last_iter}] (inclusive)")
    if conv_iter != args.conv_iter:
        print(f"  First available iteration in the window: {conv_iter}")

    # --- Average post-convergence iterations ---
    post_conv_strings = [iter_strings[it] for it in post_conv_iters]
    n_post = len(post_conv_strings)
    print(
        f"\nAveraging {n_post} post-convergence iterations "
        f"({post_conv_iters[0]}-{post_conv_iters[-1]})"
    )

    avg_string = np.mean(post_conv_strings, axis=0)
    print(f"  Averaged string shape: {avg_string.shape}")

    # --- Fit the smoothed converged string ---
    print(
        f"\nFitting cubic spline (s={N_nodes * 1e-4:g}, k=3) in MinMax-normalized "
        f"{D}-D CV space..."
    )
    avg_arc_s, spline_points, spline_s, tck, cv_min, cv_range = fit_principal_curve(
        avg_string, n_oversample=200
    )
    print(f"  Arc length range: [{avg_arc_s[0]:.4f}, {avg_arc_s[-1]:.4f}]")
    print(f"  Oversampled to {len(spline_s)} points")

    # --- Create output directory ---
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {OUT_DIR}")

    # --- Save data files ---
    print("\nSaving data files...")

    avg_csv = OUT_DIR / "converged_avg_string.csv"
    save_string_csv(avg_string, avg_csv)
    print(f"  Saved {avg_csv.name}")

    curve_csv = OUT_DIR / "principal_curve_200pts.csv"
    save_curve_csv(spline_points, spline_s, curve_csv)
    print(f"  Saved {curve_csv.name}")

    spline_json = OUT_DIR / "spline_params.json"
    save_spline_params(tck, cv_min, cv_range, spline_json)
    print(f"  Saved {spline_json.name}")

    # --- Generate plots ---
    print("\nGenerating plots...")

    plot_principal_curve_2d(
        avg_string, avg_arc_s, spline_points, spline_s,
        post_conv_strings, OUT_DIR,
    )

    plot_principal_curve_3d(
        avg_string, avg_arc_s, spline_points, spline_s, OUT_DIR,
    )

    plot_cv_profiles(
        avg_string, avg_arc_s, spline_points, spline_s, OUT_DIR,
    )

    s_50_values = plot_fractional_progress(
        avg_string, avg_arc_s, spline_points, spline_s, OUT_DIR,
    )

    initial_string = iter_strings.get(sorted_iters[0])

    plot_path_evolution(
        avg_string, avg_arc_s, spline_points, spline_s,
        initial_string, OUT_DIR,
    )

    # Arc length of the curve in CV units
    total_length = float(np.sum(np.linalg.norm(np.diff(spline_points, axis=0), axis=1)))

    # --- Summary ---
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  CV dimensions:           {D}")
    print(f"  Convergence iteration:   {conv_iter}")
    print(f"  Post-convergence iters:  {n_post} ({post_conv_iters[0]}-{post_conv_iters[-1]})")
    print(f"  Averaged string nodes:   {avg_string.shape[0]}")
    print(f"  Spline points:           {len(spline_s)}")
    print(f"  Physical arc length:     {total_length:.2f}")

    if s_50_values:
        print("\n  Fractional progress s_50 values:")
        for cv_name in CV_NAMES:
            s50 = s_50_values.get(cv_name)
            if s50 is not None:
                print(f"    {cv_name}: s_50 = {s50:.4f}")
            else:
                print(f"    {cv_name}: s_50 = not determined")

        valid_s50 = {k: v for k, v in s_50_values.items() if v is not None}
        if len(valid_s50) >= 2:
            sorted_by_s50 = sorted(valid_s50.items(), key=lambda x: x[1])
            order_str = " -> ".join(name for name, _ in sorted_by_s50)
            print(f"\n  CV progression order: {order_str}")

    print(f"\n  All outputs saved to: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
