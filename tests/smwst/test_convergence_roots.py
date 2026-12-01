"""Root-based Cα cache loader and the Cartesian-check selection of string_convergence.py.

Synthetic run roots: a cached Cα array (no MDAnalysis build needed), string targets for
two CVs, and a run-root layout <root>/SMwST/{results/smwst,inputs/nodes,analysis}.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from af_path.smwst import convergence_io as cio

pytest.importorskip("MDAnalysis")

PROJECT = Path(__file__).resolve().parents[2]
N_ITER, N_NODE, N_CA = 60, 5, 4


def _string_convergence_module():
    spec = importlib.util.spec_from_file_location("string_convergence",
                                                  PROJECT / "scripts/SMwST/string_convergence.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_root(root: Path, n_iter: int = N_ITER, n_node: int = N_NODE, seed: int = 0) -> np.ndarray:
    """Write a run root with string targets, completed iterations and a valid Cα cache."""
    rng = np.random.default_rng(seed)
    res = root / "SMwST/results/smwst"
    strings = np.cumsum(rng.normal(scale=0.1, size=(n_iter, n_node, 2)), axis=0)
    for it in range(n_iter):
        d = res / f"iter_{it:03d}"
        (d / "node_00").mkdir(parents=True)
        (d / "node_00/equil.coor").write_bytes(b"x")
        (d / f"string_{it:03d}.csv").write_text(
            "node,c1,c2\n" + "".join(f"{n},{a:.10f},{b:.10f}\n" for n, (a, b) in enumerate(strings[it])))
    (res / "checkpoint.json").write_text(json.dumps({"last_completed_iter": n_iter - 1}))
    nodes = root / "SMwST/inputs/nodes"
    nodes.mkdir(parents=True)
    for n in range(n_node):
        (nodes / f"node_{n:02d}_ion.psf").write_text("")
    ca = rng.normal(size=(n_iter, n_node, N_CA, 3)).astype(np.float32)
    cache = root / "SMwST/analysis/string_convergence/ca_cache.npy"
    cache.parent.mkdir(parents=True)
    np.save(cache, ca)
    return ca


def test_root_loader_reads_the_cache(tmp_path):
    root = tmp_path / "results/sys/apo/Path_X"
    ca = _make_root(root)
    by_root = cio.load_ca_cache_root(root)
    np.testing.assert_array_equal(by_root, ca)
    assert by_root.dtype == np.float32
    np.testing.assert_array_equal(cio.load_ca_cache_root(str(root), n_node=N_NODE), ca)


def test_root_loader_rebuilds_on_stale_iter_or_node_count(tmp_path):
    root = tmp_path / "run"
    _make_root(root)
    cache = root / "SMwST/analysis/string_convergence/ca_cache.npy"
    np.save(cache, np.zeros((N_ITER - 1, N_NODE, N_CA, 3), dtype=np.float32))
    with pytest.raises(cio.CoreJsonRequired):           # stale iteration count -> must rebuild
        cio.load_ca_cache_root(root)
    np.save(cache, np.zeros((N_ITER, N_NODE, N_CA, 3), dtype=np.float32))
    with pytest.raises(cio.CoreJsonRequired):           # node count differs from n_node
        cio.load_ca_cache_root(root, n_node=N_NODE + 1)


def test_count_node_psfs_ignores_other_files(tmp_path):
    for name in ("node_00_ion.psf", "node_01_ion.psf", "node_02.psf", "node_00_ion_old.psf"):
        (tmp_path / name).write_text("")
    assert cio._count_node_psfs(tmp_path) == 2
    assert cio.smwst_nodes_root(tmp_path) == tmp_path / "SMwST/inputs/nodes"


def test_analyze_root_cartesian_flags(tmp_path):
    sc = _string_convergence_module()
    root = tmp_path / "results/sys/holo/Path_X"
    _make_root(root)
    off = sc.analyze_root(str(root))                       # no flag: CV space only
    assert off["cartesian"] == {"available": False}
    assert off["onset_source"] == "cv-directedness"

    on = sc.analyze_root(str(root), cartesian=True)
    assert on["cartesian"]["available"] is True and on["cartesian"]["is_arbiter"] is False
    assert on["onset_of_record"] == off["onset_of_record"]
    assert on["label"] == "holo_Path_X"

    degen = sc.analyze_root(str(root), degenerate_cv=True)  # implies the Cartesian check
    assert degen["cartesian"]["available"] is True and degen["cartesian"]["is_arbiter"] is True
    if degen["cartesian"]["onset_directedness"] is not None:
        assert degen["onset_source"] == "cartesian (degenerate CV)"
        assert degen["onset_of_record"] == degen["cartesian"]["onset_directedness"]


@pytest.mark.parametrize("root_rel", ["results/adk/apo/Path_C", "results/adk/apo/Path_A"])
def test_no_root_name_turns_the_cartesian_check_on(tmp_path, root_rel):
    """Only the flags decide: a root is analyzed in CV space unless it is named."""
    sc = _string_convergence_module()
    root = tmp_path / root_rel
    _make_root(root)
    r = sc.analyze_root(str(root))
    assert r["cartesian"] == {"available": False}
    assert r["onset_source"] == "cv-directedness"
    named = sc.analyze_root(str(root), cartesian=True, degenerate_cv=True)
    assert named["cartesian"]["available"] is True and named["cartesian"]["is_arbiter"] is True


def test_degenerate_root_without_core_json_stops(tmp_path):
    sc = _string_convergence_module()
    root = tmp_path / "run"
    _make_root(root)
    (root / "SMwST/analysis/string_convergence/ca_cache.npy").unlink()
    with pytest.raises(SystemExit, match="core_json"):
        sc.analyze_root(str(root), degenerate_cv=True)
    r = sc.analyze_root(str(root), cartesian=True)          # non-degenerate: recorded, not fatal
    assert r["cartesian"]["available"] is False and "core_json" in r["cartesian"]["error"]


def test_parse_root_flags(tmp_path):
    sc = _string_convergence_module()
    roots = [str(tmp_path / "a"), "results/x/holo/Path_A"]
    assert sc._parse_root_flags([], roots, "--cartesian") == set()
    got = sc._parse_root_flags(["results/x/holo/Path_A", str(tmp_path / "a")], roots, "--cartesian")
    assert got == {cio.resolve_root("results/x/holo/Path_A"), tmp_path / "a"}
    with pytest.raises(ValueError, match="--degenerate-cv"):
        sc._parse_root_flags([str(tmp_path / "b")], roots, "--degenerate-cv")


def test_cli_cartesian_and_degenerate_flags(tmp_path):
    sc = _string_convergence_module()
    a, b = tmp_path / "sys/apo/A", tmp_path / "sys/apo/B"
    _make_root(a, seed=1)
    _make_root(b, seed=2)
    out = tmp_path / "out"
    assert sc.main(["--roots", str(a), str(b), "--out-dir", str(out), "--no-figures",
                    "--cartesian", str(a), "--degenerate-cv", str(b)]) == 0
    import yaml
    ya = yaml.safe_load((out / "string_convergence_apo_A.yaml").read_text())
    yb = yaml.safe_load((out / "string_convergence_apo_B.yaml").read_text())
    assert ya["cartesian"]["available"] is True and ya["cartesian"]["is_arbiter"] is False
    assert yb["cartesian"]["available"] is True and yb["cartesian"]["is_arbiter"] is True
    with pytest.raises(SystemExit):
        sc.main(["--roots", str(a), "--out-dir", str(out), "--cartesian", str(b)])
