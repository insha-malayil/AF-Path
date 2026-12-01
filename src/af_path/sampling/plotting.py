"""Plotting utilities for the sampling-enrichment pipeline.

Provides functions to visualize per-round CV distributions, the CV landscape
and the RMSD-to-targets landscape of all enrichment rounds.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

# Scatter colors for enrichment targets, in config order ("initial" = round 0)
_TARGET_PALETTE = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]
_INITIAL_COLOR = "#888888"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_cv_distributions(
    metrics_df: pd.DataFrame,
    cv_names: List[str],
    output_path: str,
    title_prefix: str = "",
) -> None:
    """Create a 1xN subplot grid of histograms, one per collective variable.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        DataFrame containing at least the columns listed in *cv_names*.
    cv_names : list[str]
        Column names to plot.
    output_path : str
        Destination file path (e.g. ``"results/cv_hist.png"``).
    title_prefix : str, optional
        String prepended to each subplot title.
    """
    n_cvs = len(cv_names)
    if n_cvs == 0:
        logger.warning("No CV names provided; skipping distribution plot.")
        return

    fig, axes = plt.subplots(1, n_cvs, figsize=(5 * n_cvs, 4))
    if n_cvs == 1:
        axes = [axes]

    for ax, cv in zip(axes, cv_names):
        data = metrics_df[cv].dropna()
        ax.hist(data, bins=30, edgecolor="black", alpha=0.7)
        ax.set_xlabel(cv)
        ax.set_ylabel("Count")
        ax.set_title(f"{title_prefix}{cv} (n={len(data)})")

    fig.tight_layout()
    _save_figure(fig, output_path)
    logger.info("CV distribution plot saved to %s", output_path)


def plot_landscape(
    all_metrics_df: pd.DataFrame,
    cv_names: List[str],
    output_path: str,
    color_col: Optional[str] = None,
) -> None:
    """Create a 2-D scatter plot using the first two CVs as axes.

    Parameters
    ----------
    all_metrics_df : pd.DataFrame
        DataFrame containing at least the first two entries of *cv_names*.
    cv_names : list[str]
        At least two CV column names; the first two are used for x/y.
    output_path : str
        Destination file path.
    color_col : str or None, optional
        Column name used to color points.  When provided **and** present
        in *all_metrics_df*, each unique value receives a distinct color
        and a legend is added.
    """
    if len(cv_names) < 2:
        logger.warning("Need at least 2 CVs for a landscape plot; skipping.")
        return

    cv_x, cv_y = cv_names[0], cv_names[1]
    fig, ax = plt.subplots(figsize=(8, 7))

    if color_col is not None and color_col in all_metrics_df.columns:
        groups = all_metrics_df[color_col].unique()
        for group in groups:
            subset = all_metrics_df[all_metrics_df[color_col] == group]
            ax.scatter(
                subset[cv_x], subset[cv_y],
                alpha=0.5, s=15, label=str(group),
            )
        ax.legend(title=color_col)
    else:
        ax.scatter(
            all_metrics_df[cv_x], all_metrics_df[cv_y],
            alpha=0.5, s=15,
        )

    ax.set_xlabel(cv_x)
    ax.set_ylabel(cv_y)
    ax.set_title("Structural Landscape")

    fig.tight_layout()
    _save_figure(fig, output_path)
    logger.info("Landscape plot saved to %s", output_path)


def plot_rmsd_landscape(
    df: pd.DataFrame,
    rmsd_cols: Sequence[str],
    target_names: Sequence[str],
    output_path: str,
) -> None:
    """Scatter RMSD to the first target (x) against RMSD to the second (y).

    Points are colored by the ``target`` column: "initial" (round 0) first,
    then each enrichment target in *target_names* order.
    """
    if not all(c in df.columns for c in rmsd_cols):
        logger.warning("Missing RMSD columns for landscape plot, skipping")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    target_colors = {"initial": _INITIAL_COLOR}
    for i, name in enumerate(target_names):
        target_colors[name] = _TARGET_PALETTE[i % len(_TARGET_PALETTE)]
    for target_name in ["initial", *target_names]:
        mask = df["target"] == target_name
        if mask.sum() == 0:
            continue
        ax.scatter(
            df.loc[mask, rmsd_cols[0]],
            df.loc[mask, rmsd_cols[1]],
            c=target_colors[target_name], s=8, alpha=0.4,
            label=target_name, edgecolors="none",
        )

    ax.set_xlabel(f"RMSD to {target_names[0]} (A)", fontsize=13)
    ax.set_ylabel(f"RMSD to {target_names[1]} (A)", fontsize=13)
    ax.set_title("RMSD Landscape: Sampling Enrichment", fontsize=14)
    ax.legend(fontsize=10, markerscale=2)

    fig.tight_layout()
    _save_figure(fig, output_path, dpi=200)
    logger.info("RMSD landscape plot saved: %s", output_path)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _save_figure(fig: plt.Figure, output_path: str, dpi: int = 150) -> None:
    """Save *fig* to *output_path*, creating parent directories as needed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
