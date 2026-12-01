"""node_selection.cv_scaling: endpoint_span, plus the Phase 1 entry point on a realistic pool.

Directed node selection measures CV distance as an unscaled Euclidean norm, so CVs with different
units (A, deg, counts, PCA scores) weigh unequally. endpoint_span divides each CV by its
own endpoint-to-endpoint difference for the selection metric only.
"""
import os

import numpy as np
import pandas as pd
import pytest
import yaml

from af_path.nodes import selection_algorithm as sa
from af_path.nodes.selection_algorithm import endpoint_span_scale


def test_span_is_absolute_endpoint_difference_per_cv():
    cv = np.array([[16.2, 38.5], [12.0, 20.0], [7.4, 61.0]])
    span = endpoint_span_scale(cv, src_idx=0, tgt_idx=2, cv_names=["d", "dih"])
    np.testing.assert_allclose(span, [8.8, 22.5])


def test_scaled_endpoints_differ_by_one_for_any_descriptor_mix():
    # RMSD (A), contact count, PCA score, angle (deg)
    cv = np.array([[0.4, 12.0, -35.0, 150.0],
                   [2.0, 30.0, 0.0, 120.0],
                   [7.1, 55.0, 41.0, 95.0]])
    span = endpoint_span_scale(cv, 0, 2, ["rmsd", "contacts", "pc1", "angle"])
    scaled = cv / span
    np.testing.assert_allclose(np.abs(scaled[0] - scaled[2]), np.ones(4))


def test_zero_span_names_the_cv():
    cv = np.array([[1.0, 5.0], [1.0, 9.0]])
    with pytest.raises(ValueError, match="flat_cv"):
        endpoint_span_scale(cv, 0, 1, ["flat_cv", "moving_cv"])


def test_nan_span_names_the_cv():
    cv = np.array([[np.nan, 5.0], [1.0, 9.0]])
    with pytest.raises(ValueError, match="nan_cv"):
        endpoint_span_scale(cv, 0, 1, ["nan_cv", "moving_cv"])


def _mixed_unit_pool(tmp_path, n=200, seed=0):
    """Fake structures along one transition: a 6 A distance and a 30 deg angle."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.random(n))
    t[0], t[-1] = 0.0, 1.0
    df = pd.DataFrame({
        "PDB": [str(tmp_path / f"s{i:03d}.pdb") for i in range(n)],
        "plddt": 90.0,
        "dist": 6.0 * t + rng.normal(0.0, 0.3, n),
        "ang": 30.0 * t + rng.normal(0.0, 3.0, n),
    })
    ca = np.column_stack([10.0 * t, rng.normal(0.0, 0.1, n), rng.normal(0.0, 0.1, n)])
    return df, ca


@pytest.fixture
def fake_ca(monkeypatch):
    """Stand-ins for PDB loading and density so the entry point runs on arrays."""
    state = {}

    def _load(pdb_files, ref_pdb, n_ca, cache_path=None, n_jobs=-1):
        return state["ca"][: len(pdb_files)], list(range(len(pdb_files)))

    monkeypatch.setattr(sa, "load_ca_coords", _load)
    monkeypatch.setattr(
        sa, "compute_knn_density", lambda m, k=10, n_jobs=-1: np.linspace(0.0, 1.0, len(m))
    )
    return state


def _spy_walk(monkeypatch):
    seen = {}
    real = sa.run_vector_greedy_path

    def spy(**kwargs):
        seen["cv_coords"] = np.array(kwargs["cv_coords"], copy=True)
        return real(**kwargs)

    monkeypatch.setattr(sa, "run_vector_greedy_path", spy)
    return seen


def _run(tmp_path, df, cv_columns, out_name, cv_scaling=None):
    csv = tmp_path / f"{out_name}.csv"
    df.to_csv(csv, index=False)
    return sa.run_vector_greedy_node_selection(
        metrics_csv=str(csv),
        endpoint_A_pdb=df["PDB"].iloc[0],
        endpoint_B_pdb=df["PDB"].iloc[-1],
        endpoint_A_cvs={},
        endpoint_B_cvs={},
        cv_columns=cv_columns,
        num_intermediate_nodes=6,
        ref_open_pdb="unused.pdb",
        n_ca=1,
        output_dir=str(tmp_path / out_name),
        density_top_k=5,
        ring_width=(0.7, 1.3),
        n_jobs=1,
        cv_scaling=cv_scaling,
    )


def test_off_passes_raw_cv_values_and_writes_no_scaling_file(tmp_path, fake_ca, monkeypatch):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    seen = _spy_walk(monkeypatch)
    _run(tmp_path, df, ["dist", "ang"], "off")
    np.testing.assert_allclose(seen["cv_coords"], df[["dist", "ang"]].to_numpy(), rtol=0, atol=1e-12)
    assert not (tmp_path / "off" / "cv_scaling.yaml").exists()


def test_endpoint_span_divides_each_cv_by_its_endpoint_difference(tmp_path, fake_ca, monkeypatch):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    raw = df[["dist", "ang"]].to_numpy()
    span = np.abs(raw[0] - raw[-1])
    seen = _spy_walk(monkeypatch)
    _run(tmp_path, df, ["dist", "ang"], "on", cv_scaling="endpoint_span")
    np.testing.assert_allclose(seen["cv_coords"], raw / span, rtol=0, atol=1e-12)


def test_endpoint_span_equals_prescaled_columns(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    prescaled = df.copy()
    for cv in ("dist", "ang"):
        prescaled[f"{cv}_n"] = prescaled[cv] / abs(prescaled[cv].iloc[0] - prescaled[cv].iloc[-1])
    via_columns = _run(tmp_path, prescaled, ["dist_n", "ang_n"], "prescaled_route")
    via_config = _run(tmp_path, df, ["dist", "ang"], "config_route", cv_scaling="endpoint_span")
    assert (via_config.nodes_df["pdb_source"].tolist()
            == via_columns.nodes_df["pdb_source"].tolist())

    unscaled = _run(tmp_path, df, ["dist", "ang"], "unscaled")
    assert (via_config.nodes_df["pdb_source"].tolist()
            != unscaled.nodes_df["pdb_source"].tolist())


def test_nodes_csv_keeps_real_units_when_scaling(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    _run(tmp_path, df, ["dist", "ang"], "on", cv_scaling="endpoint_span")
    written = pd.read_csv(tmp_path / "on" / "nodes.csv")
    assert {"dist_actual", "ang_actual"} <= set(written.columns)
    by_pdb = df.set_index("PDB")
    for _, row in written.iterrows():
        assert row["dist_actual"] == pytest.approx(by_pdb.loc[row["pdb_source"], "dist"])
        assert row["ang_actual"] == pytest.approx(by_pdb.loc[row["pdb_source"], "ang"])


def test_endpoint_span_records_the_spans_used(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    _run(tmp_path, df, ["dist", "ang"], "on", cv_scaling="endpoint_span")
    saved = yaml.safe_load((tmp_path / "on" / "cv_scaling.yaml").read_text())
    assert saved["mode"] == "endpoint_span"
    assert saved["spans"]["dist"] == pytest.approx(abs(df["dist"].iloc[0] - df["dist"].iloc[-1]))
    assert saved["spans"]["ang"] == pytest.approx(abs(df["ang"].iloc[0] - df["ang"].iloc[-1]))


def test_unknown_scaling_mode_is_rejected(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    with pytest.raises(ValueError, match="cv_scaling"):
        _run(tmp_path, df, ["dist", "ang"], "bad", cv_scaling="zscore")


def test_resume_rejects_nodes_csv_from_other_cv_columns(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    pd.DataFrame({
        "node_idx": [0],
        "node_label": ["A"],
        "dist_n_actual": [1.0],
        "ang_n_actual": [2.0],
        "plddt": [95.0],
        "pdb_source": ["/x/a.pdb"],
        "pdb_dest": ["node_00_A.pdb"],
    }).to_csv(stale_dir / "nodes.csv", index=False)
    with pytest.raises(ValueError, match="dist_actual"):
        _run(tmp_path, df, ["dist", "ang"], "stale", cv_scaling="endpoint_span")


def test_resume_accepts_nodes_csv_with_matching_columns(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    first = _run(tmp_path, df, ["dist", "ang"], "resume", cv_scaling="endpoint_span")
    second = _run(tmp_path, df, ["dist", "ang"], "resume", cv_scaling="endpoint_span")
    assert second.nodes_df["pdb_source"].tolist() == first.nodes_df["pdb_source"].tolist()


def test_resume_rejects_turning_scaling_on(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    _run(tmp_path, df, ["dist", "ang"], "flip")
    with pytest.raises(ValueError, match="cv_scaling"):
        _run(tmp_path, df, ["dist", "ang"], "flip", cv_scaling="endpoint_span")


def test_resume_rejects_turning_scaling_off(tmp_path, fake_ca):
    df, fake_ca["ca"] = _mixed_unit_pool(tmp_path)
    _run(tmp_path, df, ["dist", "ang"], "flip", cv_scaling="endpoint_span")
    with pytest.raises(ValueError, match="cv_scaling"):
        _run(tmp_path, df, ["dist", "ang"], "flip")


def test_endpoint_rows_with_nan_cvs_and_relative_paths_become_nodes_a_and_b(tmp_path, monkeypatch):
    """Mirror a real pool: the reference rows have NaN CVs (dropped), the endpoints are
    given as relative paths and re-inserted, and low-pLDDT rows are removed by the gate."""
    monkeypatch.chdir(tmp_path)
    n = 120
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0.02, 0.98, n))
    rows = pd.DataFrame({
        "PDB": [f"pool/batch_{i % 7}/group_{i}_unrelaxed_rank_001.pdb" for i in range(n)],
        "plddt": np.where(np.arange(n) % 10 == 0, 50.0, 92.0),
        "dist": 6.0 * t,
        "ang": 30.0 * t,
    })
    refs = pd.DataFrame({
        "PDB": ["refs/open.pdb", "refs/closed.pdb"], "plddt": [100.0, 100.0],
        "dist": [np.nan, np.nan], "ang": [np.nan, np.nan],
    })
    pool = pd.concat([refs, rows], ignore_index=True)
    pool.to_csv("pool.csv", index=False)

    coord = {os.path.abspath(p): np.array([10.0 * ti, 0.0, 0.0]) for p, ti in zip(rows["PDB"], t)}
    coord[os.path.abspath("refs/open.pdb")] = np.array([0.0, 0.0, 0.0])
    coord[os.path.abspath("refs/closed.pdb")] = np.array([10.0, 0.0, 0.0])
    monkeypatch.setattr(
        sa, "load_ca_coords",
        lambda pdb_files, ref_pdb, n_ca, cache_path=None, n_jobs=-1: (
            np.array([coord[p] for p in pdb_files]), list(range(len(pdb_files)))),
    )
    monkeypatch.setattr(sa, "compute_knn_density", lambda m, k=10, n_jobs=-1: np.ones(len(m)))

    result = sa.run_vector_greedy_node_selection(
        metrics_csv="pool.csv",
        endpoint_A_pdb="refs/open.pdb", endpoint_B_pdb="refs/closed.pdb",
        endpoint_A_cvs={"dist": 0.0, "ang": 0.0, "plddt": 100.0},
        endpoint_B_cvs={"dist": 6.0, "ang": 30.0, "plddt": 100.0},
        cv_columns=["dist", "ang"], num_intermediate_nodes=5,
        ref_open_pdb="refs/open.pdb", n_ca=1, output_dir="out",
        ring_width=(0.7, 1.3), n_jobs=1,
    )
    nodes = result.nodes_df
    assert len(nodes) == 7
    a, b = nodes.iloc[0], nodes.iloc[-1]
    assert (a["node_label"], b["node_label"]) == ("A", "B")
    assert a["pdb_source"] == os.path.abspath("refs/open.pdb")
    assert b["pdb_source"] == os.path.abspath("refs/closed.pdb")
    assert (a["dist_actual"], a["ang_actual"]) == (0.0, 0.0)
    assert (b["dist_actual"], b["ang_actual"]) == (6.0, 30.0)
    low_plddt = set(rows.loc[rows["plddt"] < 85.0, "PDB"])
    assert not low_plddt & set(nodes["pdb_source"])
    assert list(nodes["pdb_dest"]) == [f"node_{i:02d}_{lab}.pdb" for i, lab in enumerate(nodes["node_label"])]


def test_phase1_passes_cv_scaling_to_selection(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from af_path.nodes import selection_pipeline as sp

    csv = tmp_path / "pool.csv"
    pd.DataFrame({"PDB": ["a"], "dist": [1.0], "ang": [2.0]}).to_csv(csv, index=False)
    seen = {}

    def fake_select(**kwargs):
        seen.update(kwargs)
        return sa.VGResult(path=[], nodes_df=pd.DataFrame())

    monkeypatch.setattr(sp, "run_vector_greedy_node_selection", fake_select)
    pipeline = sp.PhasedVGPipeline.__new__(sp.PhasedVGPipeline)
    pipeline.config = MagicMock()
    pipeline.config.metrics_csv = str(csv)
    pipeline.config.output_dir = str(tmp_path)
    pipeline.config.num_intermediate_nodes = 3
    pipeline.config.ring_width = (0.7, 1.3)
    pipeline.config.cv_scaling = "endpoint_span"
    pipeline.cv_names = ["dist", "ang"]
    pipeline.axis_labels = {}

    pipeline._phase1_vg()
    assert seen["cv_scaling"] == "endpoint_span"
