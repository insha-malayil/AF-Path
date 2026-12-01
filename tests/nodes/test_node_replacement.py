"""Tests for CV-space closest node replacement."""
import numpy as np
import pandas as pd
import pytest

from af_path.nodes.node_replacement import replace_nodes_by_closest_cv


def _mk_vg(n=2):
    rows = []
    for i in range(1, n + 1):
        rows.append({
            "node_idx": i,
            "node_label": str(i),
            "q1_angle_actual": 60.0 - (i - 1) * 2.0,
            "q2_angle_actual": 120.0 - (i - 1) * 1.0,
            "pdb_source": f"vg_{i:02d}.pdb",
        })
    return pd.DataFrame(rows)


def test_picks_minimum_distance_candidate():
    vg = _mk_vg(1)
    pool = pd.DataFrame([
        {"PDB": "far.pdb", "q1_angle": 80.0, "q2_angle": 150.0, "plddt": 95.0,
         "source_cluster": "purified[node_01_1]"},
        {"PDB": "close.pdb", "q1_angle": 60.2, "q2_angle": 120.1, "plddt": 91.0,
         "source_cluster": "purified[node_01_1]"},
    ])
    result = replace_nodes_by_closest_cv(
        vg, pool,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
        plddt_threshold=90.0, uniqueness=True,
    )
    assert result.iloc[0]["replaced_pdb"] == "close.pdb"
    assert result.iloc[0]["fallback_rank"] == 0


def test_vg_anchor_pdb_is_the_anchor_pdb_source():
    vg = _mk_vg(2)
    pool = pd.DataFrame([
        {"PDB": "p1.pdb", "q1_angle": 60.0, "q2_angle": 120.0, "plddt": 95.0, "source_cluster": "a"},
        {"PDB": "p2.pdb", "q1_angle": 58.0, "q2_angle": 119.0, "plddt": 95.0, "source_cluster": "b"},
    ])
    out = replace_nodes_by_closest_cv(
        vg, pool, cv_columns=["q1_angle", "q2_angle"], cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
    )
    assert out["vg_anchor_pdb"].tolist() == ["vg_01.pdb", "vg_02.pdb"]


def test_anchor_without_cv_values_raises():
    vg = _mk_vg(1).drop(columns=["q2_angle_actual"])
    pool = pd.DataFrame([
        {"PDB": "near.pdb", "q1_angle": 60.0, "q2_angle": 120.0, "plddt": 91.0, "source_cluster": "a"},
        {"PDB": "far_hi.pdb", "q1_angle": 90.0, "q2_angle": 170.0, "plddt": 99.0, "source_cluster": "a"},
    ])
    with pytest.raises(ValueError, match="node_idx=1"):
        replace_nodes_by_closest_cv(
            vg, pool, cv_columns=["q1_angle", "q2_angle"],
            cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
        )


def test_uniqueness_forces_fallback():
    vg = _mk_vg(2)
    # node1 anchor: q1=60.0, q2=120.0
    # node2 anchor: q1=58.0, q2=119.0
    # p_shared.pdb is closest to BOTH nodes (equidistant midpoint region),
    # forcing a uniqueness fallback for whichever node is processed second.
    pool = pd.DataFrame([
        {"PDB": "p_shared.pdb", "q1_angle": 59.0, "q2_angle": 119.5, "plddt": 95.0,
         "source_cluster": "purified[node_01_1]"},
        {"PDB": "p_node1_backup.pdb", "q1_angle": 61.5, "q2_angle": 121.0,
         "plddt": 92.0, "source_cluster": "purified[node_01_1]"},
        {"PDB": "p_node2_backup.pdb", "q1_angle": 56.5, "q2_angle": 117.5,
         "plddt": 91.0, "source_cluster": "purified[node_02_2]"},
    ])
    out = replace_nodes_by_closest_cv(
        vg, pool,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
        plddt_threshold=90.0, uniqueness=True,
    )
    pdbs = out["replaced_pdb"].tolist()
    assert len(set(pdbs)) == 2, f"uniqueness violated: {pdbs}"
    assert "p_shared.pdb" in pdbs
    # The one that used fallback has fallback_rank > 0
    assert (out["fallback_rank"] > 0).sum() == 1


def test_plddt_filter_rejects_low_quality():
    vg = _mk_vg(1)
    pool = pd.DataFrame([
        {"PDB": "high.pdb", "q1_angle": 70.0, "q2_angle": 130.0, "plddt": 95.0,
         "source_cluster": "purified[node_01_1]"},
        {"PDB": "low_but_close.pdb", "q1_angle": 60.0, "q2_angle": 120.0,
         "plddt": 80.0, "source_cluster": "purified[node_01_1]"},
    ])
    out = replace_nodes_by_closest_cv(
        vg, pool,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
        plddt_threshold=90.0, uniqueness=True,
    )
    # low pLDDT filtered, so "high.pdb" is chosen even though it's farther.
    assert out.iloc[0]["replaced_pdb"] == "high.pdb"


def test_empty_pool_raises():
    vg = _mk_vg(1)
    pool = pd.DataFrame(columns=["PDB", "q1_angle", "q2_angle", "plddt", "source_cluster"])
    with pytest.raises(ValueError):
        replace_nodes_by_closest_cv(
            vg, pool,
            cv_columns=["q1_angle", "q2_angle"],
            cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
            plddt_threshold=90.0,
        )


def test_cv_distance_to_prev_computed():
    vg = _mk_vg(2)
    pool = pd.DataFrame([
        {"PDB": "p1.pdb", "q1_angle": 60.0, "q2_angle": 120.0, "plddt": 95.0,
         "source_cluster": "a"},
        {"PDB": "p2.pdb", "q1_angle": 58.0, "q2_angle": 119.0, "plddt": 95.0,
         "source_cluster": "b"},
    ])
    out = replace_nodes_by_closest_cv(
        vg, pool,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
    )
    # First row has NaN, second row has positive distance
    assert np.isnan(out.iloc[0]["cv_distance_to_prev"])
    assert out.iloc[1]["cv_distance_to_prev"] > 0


def test_same_cluster_tiebreak_prefers_own_cluster_on_near_tie():
    """A cross-cluster candidate slightly closer in CV should lose to an
    own-cluster candidate when the gap is within the tiebreak epsilon."""
    vg = _mk_vg(1)  # node 1 at q1=60, q2=120
    # Range-normalized distances (range 30): cross 0.2/30 ~ 0.0067, own 0.5/30 ~ 0.0167, gap 0.01.
    pool = pd.DataFrame([
        # cross-cluster fluke, closer in CV by 0.01
        {"PDB": "cross.pdb", "q1_angle": 60.2, "q2_angle": 120.0, "plddt": 95.0,
         "source_cluster": "purified[node_19_19]"},
        # own-cluster, slightly farther
        {"PDB": "own.pdb",   "q1_angle": 60.5, "q2_angle": 120.0, "plddt": 93.0,
         "source_cluster": "purified[node_01_1]"},
    ])
    # With tiebreak=0.02 (larger than the 0.01 gap), own wins.
    out = replace_nodes_by_closest_cv(
        vg, pool,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
        plddt_threshold=90.0, uniqueness=True,
        same_cluster_tiebreak=0.02,
    )
    assert out.iloc[0]["replaced_pdb"] == "own.pdb"
    assert bool(out.iloc[0]["same_cluster"]) is True

    # With tiebreak=0.0 (disabled), cross still wins.
    out_no = replace_nodes_by_closest_cv(
        vg, pool,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
        plddt_threshold=90.0, uniqueness=True,
        same_cluster_tiebreak=0.0,
    )
    assert out_no.iloc[0]["replaced_pdb"] == "cross.pdb"


def test_same_cluster_tiebreak_does_not_override_large_gap():
    """If cross-cluster candidate is MUCH closer than own-cluster, it must
    still win even with the tiebreak applied."""
    vg = _mk_vg(1)
    pool = pd.DataFrame([
        # cross-cluster, distance 0
        {"PDB": "cross_close.pdb", "q1_angle": 60.0, "q2_angle": 120.0, "plddt": 95.0,
         "source_cluster": "purified[node_05_5]"},
        # own-cluster, distance 6/30 = 0.2
        {"PDB": "own_far.pdb",     "q1_angle": 66.0, "q2_angle": 120.0, "plddt": 95.0,
         "source_cluster": "purified[node_01_1]"},
    ])
    out = replace_nodes_by_closest_cv(
        vg, pool,
        cv_columns=["q1_angle", "q2_angle"],
        cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
        plddt_threshold=90.0, uniqueness=True,
        same_cluster_tiebreak=0.005,  # config default
    )
    assert out.iloc[0]["replaced_pdb"] == "cross_close.pdb"


def test_uniqueness_exhausted_raises():
    """If pool has fewer unique PDBs than nodes under uniqueness, raise."""
    vg = _mk_vg(2)
    # Only ONE candidate passes the pLDDT filter. Uniqueness must fail for the second node.
    pool = pd.DataFrame([
        {"PDB": "only.pdb", "q1_angle": 60.0, "q2_angle": 120.0,
         "plddt": 95.0, "source_cluster": "purified[node_01_1]"},
        {"PDB": "low.pdb", "q1_angle": 58.0, "q2_angle": 119.0,
         "plddt": 50.0, "source_cluster": "purified[node_02_2]"},
    ])
    with pytest.raises(RuntimeError, match="Uniqueness"):
        replace_nodes_by_closest_cv(
            vg, pool,
            cv_columns=["q1_angle", "q2_angle"],
            cv_ranges={"q1_angle": 30.0, "q2_angle": 30.0},
            plddt_threshold=90.0, uniqueness=True,
        )


@pytest.mark.parametrize("bad_range", [0.0, -1.0, float("nan")])
def test_non_positive_or_nan_range_is_rejected(bad_range):
    vg = _mk_vg(1)
    pool = pd.DataFrame([
        {"PDB": "close.pdb", "q1_angle": 60.2, "q2_angle": 120.1, "plddt": 91.0,
         "source_cluster": "purified[node_01_1]"},
    ])
    with pytest.raises(ValueError, match="cv_ranges"):
        replace_nodes_by_closest_cv(
            vg, pool,
            cv_columns=["q1_angle", "q2_angle"],
            cv_ranges={"q1_angle": 30.0, "q2_angle": bad_range},
            plddt_threshold=90.0, uniqueness=True,
        )
