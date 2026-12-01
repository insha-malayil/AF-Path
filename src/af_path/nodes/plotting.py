"""Plots for the Node Preparation pipeline (landscape with nodes, per-node prediction scatter)."""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

# Marker colors and legend labels for the two path endpoints (keys match _endpoint_cvs_for_plot)
_ENDPOINT_COLORS = {"endpoint_A": "#2196F3", "endpoint_B": "#4CAF50"}
_ENDPOINT_LABELS = {"endpoint_A": "endpoint A (ref)", "endpoint_B": "endpoint B (ref)"}


def _save_figure(fig: plt.Figure, output_path: str) -> None:
    """Save figure, creating parent directories as needed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Landscape with path and nodes
# ---------------------------------------------------------------------------

def plot_landscape_with_path(
    df: pd.DataFrame,
    cv_columns: List[str],
    path_coords: np.ndarray,
    nodes_df: pd.DataFrame,
    output_path: str,
    title: str = "Node Selection",
    axis_labels: Optional[Dict[str, str]] = None,
    endpoint_cvs: Optional[Dict[str, Dict[str, float]]] = None,
    vg_positions_cvs: Optional[np.ndarray] = None,
    cluster_means: Optional[pd.DataFrame] = None,
) -> None:
    """Plot 2D landscape with path and selected nodes.

    Args:
        df: Background structures; columns for the first two ``cv_columns``.
        cv_columns: CV names; the first two are the x and y axes.
        path_coords: (N, 2) path points in the same CV space, drawn as a line.
        nodes_df: Nodes with ``node_label`` and ``{cv}_actual`` columns;
            labels "A"/"B" are drawn as endpoint diamonds.
        output_path: Output PNG path.
        title: Plot title.
        axis_labels: Optional {cv: axis label}; defaults to the CV name.
        endpoint_cvs: Optional dict mapping endpoint name -> {cv: value}.
            E.g. {"endpoint_A": {"<cv_x>": 1.2, "<cv_y>": 40.0}, "endpoint_B": {...}}
            Plotted as colored diamonds.
        vg_positions_cvs: Optional (N, 2) array of pre-replacement directed-selection positions
            in the same CV-space as ``cv_columns``. Rendered as faded gray
            x-markers beneath the main node scatter so the user can see how
            much each node drifted during replacement.
        cluster_means: Optional DataFrame with ``{cv}_actual`` columns giving
            the per-node purified cluster mean CV coordinates. Rendered as
            small orange squares; shows how far each node's cluster drifted
            relative to the anchor (complementary to ``vg_positions_cvs``).
    """
    cv_x, cv_y = cv_columns[0], cv_columns[1]
    path_coords = np.asarray(path_coords)

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        df[cv_x], df[cv_y],
        c="#7f8c8d", s=8, alpha=0.4, edgecolors="none",
    )

    # Faded pre-replacement directed-selection positions (zorder 4): above the pool scatter and
    # cluster means (3), below the path line (5), nodes (6) and endpoints (10).
    if vg_positions_cvs is not None:
        vg_positions_cvs = np.asarray(vg_positions_cvs)
        ax.scatter(
            vg_positions_cvs[:, 0], vg_positions_cvs[:, 1],
            c="gray", alpha=0.4, s=80, marker="x",
            linewidths=2,
            label="directed selection (pre-replacement)",
            zorder=4,
        )

    # Cluster-mean overlay (orange squares). Drawn before the path line so
    # path + node markers sit on top.
    if cluster_means is not None and not cluster_means.empty:
        cx_col = f"{cv_x}_actual"
        cy_col = f"{cv_y}_actual"
        if cx_col in cluster_means.columns and cy_col in cluster_means.columns:
            ax.scatter(
                cluster_means[cx_col], cluster_means[cy_col],
                c="orange", s=50, marker="s",
                alpha=0.8, label="cluster mean",
                zorder=3, edgecolors="black", linewidths=0.4,
            )

    # Path line
    ax.plot(
        path_coords[:, 0], path_coords[:, 1],
        "r-", linewidth=2, label="path", zorder=5,
    )

    # Node markers
    cv_x_col = f"{cv_x}_actual"
    cv_y_col = f"{cv_y}_actual"
    for _, row in nodes_df.iterrows():
        label = row["node_label"]
        # Endpoints in their endpoint colors, intermediates red
        color = {
            "A": _ENDPOINT_COLORS["endpoint_A"], "B": _ENDPOINT_COLORS["endpoint_B"],
        }.get(label, "red")
        marker = "D" if label in ("A", "B") else "o"
        size = 180 if label in ("A", "B") else 120

        ax.scatter(
            row[cv_x_col], row[cv_y_col],
            c=color, s=size, marker=marker, zorder=6,
            edgecolors="black", linewidths=0.8,
        )
        ax.annotate(
            label,
            (row[cv_x_col], row[cv_y_col]),
            textcoords="offset points", xytext=(6, 6),
            fontsize=10, fontweight="bold",
            color="navy" if label == "A" else ("darkgreen" if label == "B" else "darkred"),
        )

    # Reference endpoint markers (if provided separately)
    if endpoint_cvs:
        for ref_name, ref_vals in endpoint_cvs.items():
            if cv_x in ref_vals and cv_y in ref_vals:
                color = _ENDPOINT_COLORS.get(ref_name, "purple")
                ax.scatter(
                    ref_vals[cv_x], ref_vals[cv_y],
                    s=300, marker="D", c=color,
                    edgecolors="black", linewidths=1.5,
                    zorder=10, label=ref_name,
                )

    ax.set_title(title, fontsize=14)
    x_label = axis_labels.get(cv_x, cv_x) if axis_labels else cv_x
    y_label = axis_labels.get(cv_y, cv_y) if axis_labels else cv_y
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.legend(loc="upper left", fontsize=9, markerscale=2)

    _save_figure(fig, output_path)
    logger.info("Plot saved: %s", output_path)


# ---------------------------------------------------------------------------
# Post-voting prediction scatter
# ---------------------------------------------------------------------------

def plot_prediction_scatter(
    pred_df: pd.DataFrame,
    node_df: pd.DataFrame,
    cv_names: List[str],
    endpoint_cvs: Dict[str, Dict[str, float]],
    output_path: str,
    axis_labels: Optional[Dict[str, str]] = None,
) -> None:
    """Plot predicted vs original node structures in CV space.

    Skipped with a warning (no exception) if either axis CV is missing from
    pred_df, so a plotting problem cannot abort the pipeline.

    Args:
        pred_df: Predicted structure metrics with 'node' column.
        node_df: Original node metrics with 'node' column.
        cv_names: At least 2 CV names for x/y axes.
        endpoint_cvs: Dict mapping endpoint name -> {cv: value} for reference.
        output_path: Output PNG path.
        axis_labels: Optional {cv: axis label}; defaults to the CV name.
    """
    if len(cv_names) < 2 or pred_df.empty:
        return

    cv_x, cv_y = cv_names[0], cv_names[1]
    missing = [cv for cv in (cv_x, cv_y) if cv not in pred_df.columns]
    if missing:
        logger.warning(
            "Prediction scatter skipped: predictions have no column for CV(s) %s", missing,
        )
        return

    fig, ax = plt.subplots(figsize=(12, 10))

    # Color per node
    nodes = sorted(pred_df["node"].unique())
    cmap = plt.cm.tab20
    node_colors = {
        n: cmap(i / max(len(nodes), 1)) for i, n in enumerate(nodes)
    }

    for node_name in nodes:
        mask = pred_df["node"] == node_name
        ax.scatter(
            pred_df.loc[mask, cv_x],
            pred_df.loc[mask, cv_y],
            c=[node_colors[node_name]],
            s=30, alpha=0.6,
            label=f"{node_name} (predicted)",
            edgecolors="none",
        )

    # Original nodes
    if not node_df.empty and cv_x in node_df.columns and cv_y in node_df.columns:
        for _, row in node_df.iterrows():
            node_name = row.get("node", "")
            color = node_colors.get(node_name, "black")
            ax.scatter(
                row[cv_x], row[cv_y],
                c=[color], s=200, marker="*",
                edgecolors="black", linewidths=1, zorder=5,
            )

    # Reference endpoints, colored
    for ref_name, ref_vals in endpoint_cvs.items():
        if cv_x in ref_vals and cv_y in ref_vals:
            color = _ENDPOINT_COLORS.get(ref_name, "purple")
            label = _ENDPOINT_LABELS.get(ref_name, ref_name)
            ax.scatter(
                ref_vals[cv_x], ref_vals[cv_y],
                s=300, marker="D", c=color, edgecolors="black",
                linewidths=1.5, zorder=10, label=label,
            )

    x_label = axis_labels.get(cv_x, cv_x) if axis_labels else cv_x
    y_label = axis_labels.get(cv_y, cv_y) if axis_labels else cv_y
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    ax.set_title(f"Node Predictions: {cv_x} vs {cv_y}", fontsize=16)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    _save_figure(fig, output_path)
    logger.info("Prediction scatter saved: %s", output_path)
