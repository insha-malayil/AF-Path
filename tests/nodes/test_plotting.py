"""Tests for Node Preparation plots: labels and the scatter's missing-CV guard."""
import numpy as np
import pandas as pd
import pytest

import af_path.nodes.plotting as plotting


@pytest.fixture
def captured(monkeypatch):
    """Collect the figures without saving them, so their text can be inspected."""
    figs = []
    monkeypatch.setattr(plotting, "_save_figure", lambda fig, path: figs.append(fig))
    yield figs
    for fig in figs:
        plotting.plt.close(fig)


def _pred():
    return pd.DataFrame({
        "node": ["node_01_1", "node_01_1", "node_02_2"],
        "d1": [1.0, 1.1, 2.0],
        "d2": [5.0, 5.2, 6.0],
    })


def _node_df():
    return pd.DataFrame({"node": ["node_01_1", "node_02_2"], "d1": [1.0, 2.0], "d2": [5.0, 6.0]})


ENDPOINTS = {"endpoint_A": {"d1": 0.5, "d2": 4.0}, "endpoint_B": {"d1": 2.5, "d2": 7.0}}


def test_scatter_legend_names_endpoints_generically(captured):
    plotting.plot_prediction_scatter(_pred(), _node_df(), ["d1", "d2"], ENDPOINTS, "unused.png")
    texts = [t.get_text() for t in captured[0].axes[0].get_legend().get_texts()]
    assert "endpoint A (ref)" in texts and "endpoint B (ref)" in texts


def test_axis_label_fallback_is_the_cv_name(captured):
    plotting.plot_prediction_scatter(_pred(), _node_df(), ["d1", "d2"], ENDPOINTS, "unused.png")
    nodes = pd.DataFrame({"node_label": ["A", "1", "B"], "d1_actual": [0.5, 1.0, 2.5],
                          "d2_actual": [4.0, 5.0, 7.0]})
    plotting.plot_landscape_with_path(
        _pred(), ["d1", "d2"], np.array([[0.5, 4.0], [1.0, 5.0], [2.5, 7.0]]), nodes, "unused.png")
    for fig in captured:
        ax = fig.axes[0]
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("d1", "d2")


def test_axis_labels_are_used_when_given(captured):
    plotting.plot_prediction_scatter(_pred(), _node_df(), ["d1", "d2"], ENDPOINTS, "unused.png",
                                     axis_labels={"d1": "d1 (Å)", "d2": "d2 (Å)"})
    assert captured[0].axes[0].get_xlabel() == "d1 (Å)"


def test_scatter_skips_with_warning_when_cv_missing(captured, monkeypatch):
    warnings = []
    monkeypatch.setattr(plotting.logger, "warning", lambda msg, *args: warnings.append(msg % args))
    pred = _pred().drop(columns=["d2"])
    plotting.plot_prediction_scatter(pred, _node_df(), ["d1", "d2"], ENDPOINTS, "unused.png")
    assert captured == []
    assert len(warnings) == 1 and "Prediction scatter skipped" in warnings[0]


def test_scatter_draws_without_node_markers_when_node_table_lacks_cv(captured):
    node_df = _node_df().drop(columns=["d2"])
    plotting.plot_prediction_scatter(_pred(), node_df, ["d1", "d2"], ENDPOINTS, "unused.png")
    assert len(captured) == 1
