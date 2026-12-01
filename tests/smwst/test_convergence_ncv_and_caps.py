"""Convergence loaders handle any number of CVs, and `max_iter` also caps the swarm floor.

Synthetic run root: 4 iterations, 5 nodes, 3 CVs (more than the 2 of most tests); swarm files for the
interior nodes; an initial string.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from af_path.smwst import convergence_io as cio

CVS = ["d1", "d2", "theta"]
N_ITER, N_NODE = 4, 5
PROJECT = Path(__file__).resolve().parents[2]


def _write_csv(path, rows):
    path.write_text("node," + ",".join(CVS) + "\n"
                    + "".join(f"{i}," + ",".join(f"{v:.10f}" for v in row) + "\n" for i, row in enumerate(rows)))


@pytest.fixture
def run_root(tmp_path):
    rng = np.random.default_rng(3)
    smwst = tmp_path / "SMwST/results/smwst"
    strings = rng.normal(size=(N_ITER, N_NODE, 3))
    swarms = {}
    for it in range(N_ITER):
        d = smwst / f"iter_{it:03d}"
        d.mkdir(parents=True)
        _write_csv(d / f"string_{it:03d}.csv", strings[it])
        for n in range(1, N_NODE - 1):
            (d / f"node_{n:02d}").mkdir()
            sw = rng.normal(loc=it, scale=it + 1.0, size=(6, 3))
            swarms[(it, n)] = sw
            (d / f"node_{n:02d}/swarm_cvs.dat").write_text(
                "# swarm_idx " + " ".join(CVS) + "\n"
                + "".join(f"{k} " + " ".join(str(v) for v in row) + "\n" for k, row in enumerate(sw)))
    (tmp_path / "SMwST/inputs").mkdir(parents=True)
    initial = rng.normal(size=(N_NODE, 3))
    _write_csv(tmp_path / f"SMwST/inputs/initial_string_{N_NODE}_nodes.csv", initial)
    return tmp_path, strings, swarms, initial


def test_three_cv_strings_launch_points_and_swarm_means(run_root):
    root, strings, swarms, initial = run_root
    series, cols = cio.load_string_targets(root)
    assert cols == CVS and series.shape == (N_ITER, N_NODE, 3)
    np.testing.assert_allclose(series, strings, atol=1e-9)

    launch = cio.load_launch_strings(root)
    np.testing.assert_allclose(launch[0], initial, atol=1e-9)
    np.testing.assert_allclose(launch[1:], strings[:-1], atol=1e-9)

    means = cio.load_swarm_means(root, n_node=N_NODE)
    assert means.shape == (N_ITER, N_NODE, 3)
    assert np.isnan(means[:, 0]).all() and np.isnan(means[:, -1]).all()
    np.testing.assert_allclose(means[2, 1], swarms[(2, 1)].mean(axis=0))
    assert cio.string_node_count(root) == N_NODE
    np.testing.assert_array_equal(cio.load_swarm_means(root), means)   # node count from the run


def test_parse_swarm_cvs_keeps_every_cv(run_root):
    root, _, swarms, _ = run_root
    arr = cio.parse_swarm_cvs(root / "SMwST/results/smwst/iter_001/node_02/swarm_cvs.dat")
    np.testing.assert_allclose(arr, swarms[(1, 2)])


def test_detect_cv_columns_requires_a_cv(tmp_path):
    f = tmp_path / "string_000.csv"
    f.write_text("node\n0\n")
    with pytest.raises(ValueError, match="no CV columns"):
        cio.detect_cv_columns(f)


def test_swarm_std_max_iter_uses_only_the_first_iterations(run_root):
    root, _, swarms, _ = run_root
    expected = np.median([swarms[(it, n)].std(axis=0) for it in range(2) for n in range(1, N_NODE - 1)], axis=0)
    np.testing.assert_allclose(cio.load_swarm_std_root(root, n_node=N_NODE, max_iter=2), expected)
    full = np.median([sw.std(axis=0) for sw in swarms.values()], axis=0)
    np.testing.assert_allclose(cio.load_swarm_std_root(root, n_node=N_NODE), full)
    np.testing.assert_allclose(cio.load_swarm_std_root(root), full)    # node count from the run


def _string_convergence_module():
    spec = importlib.util.spec_from_file_location("string_convergence",
                                                  PROJECT / "scripts/SMwST/string_convergence.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_max_iter():
    sc = _string_convergence_module()
    roots = ["results/adk/apo/Path_A", "results/adk/holo/Path_A"]
    caps = sc._parse_max_iter(["results/adk/apo/Path_A=120"], roots)
    assert caps == {cio.resolve_root("results/adk/apo/Path_A"): 120}
    assert sc._parse_max_iter([], roots) == {}
    for bad in ("results/adk/apo/Path_A", "results/adk/apo/Path_A=0", "results/adk/apo/Path_A=x",
                "results/adk/apo/Path_B=10"):
        with pytest.raises(ValueError):
            sc._parse_max_iter([bad], roots)
