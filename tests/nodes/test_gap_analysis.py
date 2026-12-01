"""Unit tests for gap_analysis (cluster representative, drift and gap detection)."""

import pandas as pd
import pytest

from af_path.nodes.gap_analysis import (
    compute_cluster_representative_cvs,
    compute_drift_flags,
    detect_cv_gaps,
)


def _make_nodes_df(cvs):
    """Build a minimal anchors_df for N nodes at given CV coordinates."""
    return pd.DataFrame([
        {
            "node_idx": i,
            "node_label": f"n{i}",
            "cv1_actual": x,
            "cv2_actual": y,
        }
        for i, (x, y) in enumerate(cvs)
    ])


def _make_pred_df_from_nodes(nodes_df):
    """Build a predictions DataFrame where each node has exactly one
    high-pLDDT prediction at its own CV position."""
    records = []
    for _, row in nodes_df.iterrows():
        node_name = f"node_{row['node_idx']:02d}_{row['node_label']}"
        records.append({
            "PDB": f"/fake/{node_name}.pdb",
            "node": node_name,
            "cv1": row["cv1_actual"],
            "cv2": row["cv2_actual"],
            "plddt": 95.0,
        })
    return pd.DataFrame(records)


def test_mean_plus_2std_flags_only_large_outlier():
    # 6 adjacent pairs: five at distance 1.0, one at distance 5.0 (each CV difference is
    # divided by cv_ranges={"cv1": 1.0, "cv2": 1.0}, so the distances equal the raw ones,
    # as they do for cv_normalisation "none").
    # mean = 10/6 ≈ 1.667, std(ddof=0) ≈ 1.491, mean + 2σ ≈ 4.648, so 5.0 IS flagged.
    cvs = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (10, 0)]
    nodes = _make_nodes_df(cvs)
    preds = _make_pred_df_from_nodes(nodes)

    gaps = detect_cv_gaps(
        anchors_df=nodes,
        pred_df=preds,
        cv_columns=["cv1", "cv2"],
        cv_ranges={"cv1": 1.0, "cv2": 1.0},
        cluster_gap_k=2.0,
        drift_k=1.0,
        min_purified_plddt=70.0,
    )
    # The 5.0 distance between nodes 5 and 6 is the only outlier
    assert gaps == [(5, 6)]


def test_mean_plus_2std_flags_nothing_when_uniform():
    cvs = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    nodes = _make_nodes_df(cvs)
    preds = _make_pred_df_from_nodes(nodes)

    gaps = detect_cv_gaps(
        anchors_df=nodes,
        pred_df=preds,
        cv_columns=["cv1", "cv2"],
        cv_ranges={"cv1": 1.0, "cv2": 1.0},
        cluster_gap_k=2.0,
        drift_k=1.0,
        min_purified_plddt=70.0,
    )
    assert gaps == []


def test_cluster_gap_k1_flags_large_step():
    # Distances [1, 1, 1, 5] with every cv_ranges divisor = 1 give the same values.
    # mean=2, std(ddof=0)=√3≈1.732, threshold=2+1*1.732≈3.732, so 5 IS flagged.
    cvs = [(0, 0), (1, 0), (2, 0), (3, 0), (8, 0)]
    nodes = _make_nodes_df(cvs)
    preds = _make_pred_df_from_nodes(nodes)

    gaps = detect_cv_gaps(
        anchors_df=nodes,
        pred_df=preds,
        cv_columns=["cv1", "cv2"],
        cv_ranges={"cv1": 1.0, "cv2": 1.0},
        cluster_gap_k=1.0,
        drift_k=1.0,
        min_purified_plddt=70.0,
    )
    assert gaps == [(3, 4)]


def test_returns_empty_when_there_are_no_predictions():
    """No purified predictions and no anchor CV values give no gaps and no error."""
    cvs = [(0, 0), (1, 0), (2, 0)]
    nodes = _make_nodes_df(cvs).drop(columns=["cv1_actual", "cv2_actual"])

    gaps = detect_cv_gaps(
        anchors_df=nodes,
        pred_df=pd.DataFrame(),
        cv_columns=["cv1", "cv2"],
        cv_ranges={"cv1": 1.0, "cv2": 1.0},
        cluster_gap_k=2.0,
        drift_k=1.0,
        min_purified_plddt=70.0,
    )
    assert gaps == []


def test_output_path_bare_filename_does_not_crash(tmp_path, monkeypatch):
    """Bare filename in cwd should not raise FileNotFoundError."""
    cvs = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    nodes = _make_nodes_df(cvs)
    preds = _make_pred_df_from_nodes(nodes)

    monkeypatch.chdir(tmp_path)
    detect_cv_gaps(
        anchors_df=nodes,
        pred_df=preds,
        cv_columns=["cv1", "cv2"],
        cv_ranges={"cv1": 1.0, "cv2": 1.0},
        cluster_gap_k=1.5,
        drift_k=1.0,
        min_purified_plddt=70.0,
        output_path="gaps.csv",
    )
    assert (tmp_path / "gaps.csv").is_file()


def _cluster_preds():
    return pd.DataFrame({
        "node":    ["node_01_1"] * 4,
        "q1_angle": [50.0, 52.0, 48.0, 54.0],     # mean = 51.0
        "q2_angle": [120.0, 122.0, 118.0, 124.0],  # mean = 121.0
        "plddt":   [95.0, 92.0, 90.0, 88.0],
    })


def test_compute_cluster_representative_mean():
    nodes_df = pd.DataFrame({"node_idx": [1], "node_label": ["1"]})
    out = compute_cluster_representative_cvs(
        nodes_df, _cluster_preds(), ["q1_angle", "q2_angle"],
        min_plddt=70.0, representative="mean",
    )
    row = out.iloc[0]
    assert abs(row["q1_angle_purified"] - 51.0) < 1e-6
    assert abs(row["q2_angle_purified"] - 121.0) < 1e-6
    assert row["best_plddt"] == 95.0
    assert row["q1_angle_std"] == pytest.approx(pd.Series([50.0, 52.0, 48.0, 54.0]).std(ddof=0))


def test_compute_cluster_representative_best_plddt():
    nodes_df = pd.DataFrame({"node_idx": [1], "node_label": ["1"]})
    out = compute_cluster_representative_cvs(
        nodes_df, _cluster_preds(), ["q1_angle", "q2_angle"],
        min_plddt=70.0, representative="best_plddt",
    )
    row = out.iloc[0]
    assert (row["q1_angle_purified"], row["q2_angle_purified"], row["best_plddt"]) == (50.0, 120.0, 95.0)
    assert row["q2_angle_std"] == pytest.approx(pd.Series([120.0, 122.0, 118.0, 124.0]).std(ddof=0))


def test_compute_cluster_representative_node_without_predictions_is_nan():
    nodes_df = pd.DataFrame({"node_idx": [1, 2], "node_label": ["1", "2"]})
    out = compute_cluster_representative_cvs(nodes_df, _cluster_preds(), ["q1_angle", "q2_angle"])
    assert out.loc[1, ["q1_angle_purified", "q2_angle_purified", "best_plddt"]].isna().all()


def test_unknown_representative_raises():
    nodes_df = pd.DataFrame({"node_idx": [1], "node_label": ["1"]})
    with pytest.raises(ValueError, match="median"):
        compute_cluster_representative_cvs(
            nodes_df, _cluster_preds(), ["q1_angle", "q2_angle"], representative="median",
        )


def test_compute_drift_flags_flags_node_above_threshold():
    anchors_df = pd.DataFrame({
        "node_idx": [1, 2, 3],
        "node_label": ["1", "2", "3"],
        "q1_angle_actual": [60.0, 55.0, 50.0],
        "q2_angle_actual": [125.0, 120.0, 115.0],
    })
    # Node 2's cluster drifts in q1 (anchor=55, cluster_mean=45)
    representative_df = pd.DataFrame({
        "node_idx": [1, 2, 3],
        "node_label": ["1", "2", "3"],
        "q1_angle_purified": [60.0, 45.0, 50.0],
        "q2_angle_purified": [125.0, 120.0, 115.0],
    })
    cv_ranges = {"q1_angle": 40.0, "q2_angle": 70.0}

    result = compute_drift_flags(
        anchors_df, representative_df, ["q1_angle", "q2_angle"],
        cv_ranges, threshold_k=1.0,
    )
    # Must have node-level rows with drift_distance and is_drifted columns
    assert set(result.columns) >= {"node_idx", "drift_distance", "is_drifted", "drift_threshold"}
    assert len(result) == 3
    # Node 2 drifts, 1 & 3 do not
    assert bool(result[result["node_idx"] == 2].iloc[0]["is_drifted"]) is True
    assert bool(result[result["node_idx"] == 1].iloc[0]["is_drifted"]) is False
    assert bool(result[result["node_idx"] == 3].iloc[0]["is_drifted"]) is False
    # drift_distance for node 2 is positive, nonzero
    assert result[result["node_idx"] == 2].iloc[0]["drift_distance"] > 0


def test_compute_drift_flags_empty_inputs():
    empty_anchors = pd.DataFrame(
        columns=["node_idx", "node_label", "q1_angle_actual", "q2_angle_actual"]
    )
    empty_rep = pd.DataFrame(
        columns=["node_idx", "node_label", "q1_angle_purified", "q2_angle_purified"]
    )
    result = compute_drift_flags(
        empty_anchors, empty_rep, ["q1_angle", "q2_angle"],
        {"q1_angle": 40.0, "q2_angle": 70.0}, threshold_k=1.0,
    )
    assert len(result) == 0
    assert set(result.columns) >= {"node_idx", "drift_distance", "is_drifted", "drift_threshold"}


def test_compute_drift_flags_handles_nan_cluster():
    """Node with NaN in cluster mean should not raise, should not flag."""
    anchors_df = pd.DataFrame({
        "node_idx": [1, 2],
        "node_label": ["1", "2"],
        "q1_angle_actual": [60.0, 55.0],
        "q2_angle_actual": [125.0, 120.0],
    })
    rep_df = pd.DataFrame({
        "node_idx": [1, 2],
        "node_label": ["1", "2"],
        "q1_angle_purified": [60.0, float("nan")],
        "q2_angle_purified": [125.0, float("nan")],
    })
    result = compute_drift_flags(
        anchors_df, rep_df, ["q1_angle", "q2_angle"],
        {"q1_angle": 40.0, "q2_angle": 70.0}, threshold_k=1.0,
    )
    # Must not raise; node 2's drift is NaN; it should not be flagged.
    assert len(result) == 2
    row2 = result[result["node_idx"] == 2].iloc[0]
    assert bool(row2["is_drifted"]) is False


def test_detect_cv_gaps_combined_flags_drift_pairs(tmp_path):
    anchors_df = pd.DataFrame({
        "node_idx": [0, 1, 2, 3, 4],
        "node_label": ["A", "1", "2", "3", "B"],
        "q1_angle_actual": [70.0, 60.0, 55.0, 50.0, 45.0],
        "q2_angle_actual": [140.0, 130.0, 125.0, 120.0, 110.0],
    })
    # Node 2's cluster drifts in q1 (anchor=55, cluster_mean=40)
    pred_df = pd.DataFrame([
        {"node": "node_00_A", "q1_angle": 70.0, "q2_angle": 140.0, "plddt": 95.0},
        {"node": "node_01_1", "q1_angle": 60.0, "q2_angle": 130.0, "plddt": 95.0},
        {"node": "node_02_2", "q1_angle": 40.0, "q2_angle": 125.0, "plddt": 95.0},
        {"node": "node_03_3", "q1_angle": 50.0, "q2_angle": 120.0, "plddt": 95.0},
        {"node": "node_04_B", "q1_angle": 45.0, "q2_angle": 110.0, "plddt": 95.0},
    ])
    cv_ranges = {"q1_angle": 30.0, "q2_angle": 30.0}

    out_csv = tmp_path / "gap_analysis.csv"
    pairs = detect_cv_gaps(
        anchors_df=anchors_df, pred_df=pred_df,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges=cv_ranges,
        cluster_gap_k=1.0, drift_k=1.0,
        min_purified_plddt=70.0, representative="mean",
        output_path=str(out_csv),
    )
    # Node 2 drifts; pairs (1,2) and (2,3) must be flagged.
    assert (1, 2) in pairs
    assert (2, 3) in pairs

    # per-pair CSV columns
    df = pd.read_csv(out_csv)
    for col in ["drift_a", "drift_b", "std_max_a", "std_max_b",
                "drift_threshold", "flag_reason", "cluster_gap_threshold"]:
        assert col in df.columns, f"missing column: {col}"

    # At least one flagged row has a non-empty flag_reason
    flagged_reasons = df[df["is_gap"]]["flag_reason"].dropna().tolist()
    assert any("drift" in str(r) for r in flagged_reasons)


def test_detect_cv_gaps_endpoints_excluded_from_drift(tmp_path):
    """Endpoints A/B are excluded from drift; even huge 'drift' there must not flag."""
    anchors_df = pd.DataFrame({
        "node_idx": [0, 1, 2],
        "node_label": ["A", "1", "B"],
        "q1_angle_actual": [70.0, 55.0, 45.0],
        "q2_angle_actual": [140.0, 125.0, 110.0],
    })
    # Endpoint A's "cluster" is nonsense (q1=0), intermediate is fine.
    pred_df = pd.DataFrame([
        {"node": "node_00_A", "q1_angle": 0.0, "q2_angle": 140.0, "plddt": 95.0},
        {"node": "node_01_1", "q1_angle": 55.0, "q2_angle": 125.0, "plddt": 95.0},
        {"node": "node_02_B", "q1_angle": 45.0, "q2_angle": 110.0, "plddt": 95.0},
    ])
    cv_ranges = {"q1_angle": 30.0, "q2_angle": 30.0}

    out_csv = tmp_path / "gap_endpoint_test.csv"
    detect_cv_gaps(
        anchors_df=anchors_df, pred_df=pred_df,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges=cv_ranges,
        cluster_gap_k=1.0, drift_k=1.0,
        min_purified_plddt=70.0, representative="mean",
        output_path=str(out_csv),
    )
    # Invariant: drift on endpoints (A/B) must not fire. There is only one
    # intermediate (node 1) whose anchor exactly matches its cluster rep, so
    # no drift-only flags should appear. The CSV is checked below.
    df = pd.read_csv(out_csv)
    drift_only_rows = df[
        df["flag_reason"].fillna("").str.contains("drift") &
        ~df["flag_reason"].fillna("").str.contains("cluster_gap")
    ]
    # If any drift-only flags exist, they must not be due to endpoint nodes
    for _, row in drift_only_rows.iterrows():
        # node_a_idx=0 is endpoint A; node_b_idx=2 is endpoint B
        assert row["node_a_idx"] not in [0], (
            f"Endpoint A (node 0) should not trigger drift: {row['flag_reason']}"
        )
        assert row["node_b_idx"] not in [2], (
            f"Endpoint B (node 2) should not trigger drift: {row['flag_reason']}"
        )
