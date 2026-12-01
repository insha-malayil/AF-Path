"""Reference nodes of pmf_block_bootstrap.py --ref-string-root.

`reference_string` averages the chosen iterations of a per-iteration Calpha array (after an
optional CORE fit on node 0 of the first iteration) and superposes every averaged node on the
middle node. `load_reference_string` reads the run's Calpha cache and maps SMwST iteration
numbers (both ends included) to its rows. --orth-ref and --ref-string-root are exclusive.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from af_path.utils.kabsch import kabsch_align

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/Umbrella_Sampling/analyze/pmf_block_bootstrap.py"


@pytest.fixture(scope="module")
def pbb():
    spec = importlib.util.spec_from_file_location("pmf_block_bootstrap_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _synthetic(n_iter=6, n_nodes=5, n_ca=8, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_nodes, n_ca, 3)) * 3.0
    ca = np.empty((n_iter, n_nodes, n_ca, 3))
    for t in range(n_iter):
        for n in range(n_nodes):
            R = _rot(rng.normal(size=3), rng.uniform(0, np.pi))
            ca[t, n] = (base[n] + 0.2 * rng.normal(size=(n_ca, 3))) @ R.T + rng.normal(size=3)
    return ca


def _expected(ca, rows, core_idx=None):
    sel = ca[rows]
    if core_idx is not None:
        ref = ca[0, 0]
        sel = sel.copy()
        for t in range(sel.shape[0]):
            for n in range(sel.shape[1]):
                m, r = sel[t, n], ref
                mc, rc = m[core_idx].mean(0), r[core_idx].mean(0)
                a, b = m[core_idx] - mc, r[core_idx] - rc
                U, _, Vt = np.linalg.svd(a.T @ b)
                d = np.sign(np.linalg.det(Vt.T @ U.T))
                R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
                sel[t, n] = (m - mc) @ R.T + rc
    mean = sel.mean(0)
    mid = ca.shape[1] // 2
    return np.array([kabsch_align(mean[i], mean[mid]) for i in range(ca.shape[1])])


def test_reference_string_averages_rows_and_superposes_on_middle_node(pbb):
    ca = _synthetic()
    out = pbb.reference_string(ca, [2, 3, 4])
    assert out.shape == ca.shape[1:]
    np.testing.assert_allclose(out, _expected(ca, [2, 3, 4]), atol=1e-10)
    mid = ca.shape[1] // 2
    np.testing.assert_allclose(out[mid], ca[[2, 3, 4], mid].mean(0), atol=1e-10)
    assert not np.allclose(out, pbb.reference_string(ca, [1, 2, 3]))


def test_reference_string_core_fit_uses_node0_of_first_iteration(pbb):
    ca = _synthetic(seed=1)
    core = np.array([0, 1, 2, 5, 6])
    out = pbb.reference_string(ca, [1, 2], core_idx=core)
    np.testing.assert_allclose(out, _expected(ca, [1, 2], core), atol=1e-8)
    assert not np.allclose(out, pbb.reference_string(ca, [1, 2]), atol=1e-6)


def _fake_run(tmp_path, ca):
    res = tmp_path / "run/SMwST/results/smwst"
    for it in range(ca.shape[0]):
        d = res / f"iter_{it:03d}/node_00"
        d.mkdir(parents=True)
        (d / "equil.coor").write_text("")
    (res / "checkpoint.json").write_text(json.dumps({"last_completed_iter": ca.shape[0] - 1}))
    cache = tmp_path / "run/SMwST/analysis/string_convergence/ca_cache.npy"
    cache.parent.mkdir(parents=True)
    np.save(cache, ca.astype(np.float32))
    return tmp_path / "run", cache


def test_load_reference_string_window_is_inclusive_and_reads_cache_only(pbb, tmp_path):
    ca = _synthetic(n_iter=7)
    run, cache = _fake_run(tmp_path, ca)
    mtime = cache.stat().st_mtime_ns
    out = pbb.load_reference_string(run, 2, 4)
    np.testing.assert_array_equal(out, pbb.reference_string(np.load(cache), [2, 3, 4]))
    assert cache.stat().st_mtime_ns == mtime
    with pytest.raises(ValueError, match="not in the"):
        pbb.load_reference_string(run, 5, 7)


def test_load_reference_string_core_json_is_one_based(pbb, tmp_path):
    ca = _synthetic(n_iter=4, seed=2)
    run, cache = _fake_run(tmp_path, ca)
    cj = tmp_path / "core.json"
    cj.write_text(json.dumps({"core_residues": [[1, 3], [6, 7]]}))
    out = pbb.load_reference_string(run, 1, 3, core_json=cj)
    expect = pbb.reference_string(np.load(cache), [1, 2, 3], core_idx=np.array([0, 1, 2, 5, 6]))
    np.testing.assert_array_equal(out, expect)
    cj.write_text(json.dumps({"core_residues": [[1, 9]]}))
    with pytest.raises(ValueError, match="outside"):
        pbb.load_reference_string(run, 1, 3, core_json=cj)


def test_load_reference_string_without_cache_raises(pbb, tmp_path):
    ca = _synthetic(n_iter=3)
    run, cache = _fake_run(tmp_path, ca)
    cache.unlink()
    with pytest.raises(FileNotFoundError, match="Cα cache"):
        pbb.load_reference_string(run, 0, 1)
    assert not cache.exists()


BASE = ["--path-root", "r", "--config", "c.yaml", "--case-name", "run1"]


def test_ref_options_parse_and_exclude_orth_ref(pbb):
    a = pbb.parse_args(BASE + ["--ref-string-root", "r", "--ref-first-iter", "3",
                               "--ref-last-iter", "5", "--ref-core-json", "c.json"])
    assert (a.ref_first_iter, a.ref_last_iter, a.orth_ref) == (3, 5, None)
    with pytest.raises(SystemExit):
        pbb.parse_args(BASE + ["--orth-ref", "x.npy", "--ref-string-root", "r",
                               "--ref-first-iter", "3", "--ref-last-iter", "5"])
    with pytest.raises(SystemExit):
        pbb.parse_args(BASE + ["--ref-string-root", "r", "--ref-first-iter", "3"])
    with pytest.raises(SystemExit):
        pbb.parse_args(BASE + ["--ref-string-root", "r", "--ref-first-iter", "5",
                               "--ref-last-iter", "3"])
    for extra in (["--ref-first-iter", "3"], ["--ref-core-json", "c.json"],
                  ["--orth-ref", "x.npy", "--ref-last-iter", "4"]):
        with pytest.raises(SystemExit):
            pbb.parse_args(BASE + extra)
    assert pbb.parse_args(BASE + ["--orth-ref", "x.npy"]).ref_string_root is None
