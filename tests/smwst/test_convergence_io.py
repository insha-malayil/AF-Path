import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from af_path.smwst import convergence_io as cio

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORE_JSON = PROJECT_ROOT / "examples/adk/inputs/cv_definitions/core_domain_residues.json"

HAS_MDA = importlib.util.find_spec("MDAnalysis") is not None


def test_core_domain_json_spans_and_complement():
    cfg = json.loads(CORE_JSON.read_text())
    assert cfg["name"] == "core_domain_residues"
    spans = cfg["core_residues"]                      # list of [start, end] inclusive
    resids = set()
    for a, b in spans:
        resids.update(range(a, b + 1))
    # AdK CORE = complement of NMP(30-59) and LID(122-159) within 1..214
    nmp = set(range(30, 60))
    lid = set(range(122, 160))
    full = set(range(1, 215))
    assert resids == full - nmp - lid
    assert len(resids) == 214 - 30 - 38   # 146 CORE residues


def test_load_core_resids():
    resids = cio.load_core_resids(CORE_JSON)
    assert isinstance(resids, list)
    assert resids[0] == 1 and resids[-1] == 214
    assert 30 not in resids and 122 not in resids   # NMP/LID excluded
    assert len(resids) == 146


def test_load_core_resids_copy_relative_and_str_paths_agree(tmp_path):
    copy = tmp_path / "core.json"
    copy.write_text(CORE_JSON.read_text())
    rel = CORE_JSON.relative_to(PROJECT_ROOT)            # resolved against the repo root
    assert cio.load_core_resids(copy) == cio.load_core_resids(CORE_JSON)
    assert cio.load_core_resids(str(rel)) == cio.load_core_resids(CORE_JSON)


def test_load_core_resids_has_no_default():
    with pytest.raises(cio.CoreJsonRequired, match="--core-json"):
        cio.load_core_resids()


def test_load_ca_cache_needs_core_json_only_to_build(tmp_path):
    root = tmp_path / "Path_X"
    res = root / "SMwST/results/smwst"
    (res / "iter_000/node_00").mkdir(parents=True)
    (res / "iter_000/node_00/equil.coor").write_bytes(b"x")
    (res / "checkpoint.json").write_text(json.dumps({"last_completed_iter": 0}))
    pytest.importorskip("MDAnalysis")
    with pytest.raises(cio.CoreJsonRequired):           # no cache: must build -> needs JSON
        cio.load_ca_cache_root(root)
    cache = res.parent.parent / "analysis/string_convergence/ca_cache.npy"
    cache.parent.mkdir(parents=True)
    np.save(cache, np.zeros((1, 25, 3, 3), dtype=np.float32))
    assert cio.load_ca_cache_root(root).shape == (1, 25, 3, 3)   # valid cache: JSON not read


def test_project_root_is_correct():
    assert cio.project_root() == PROJECT_ROOT
    assert cio.resolve_root("results/x") == PROJECT_ROOT / "results/x"
    with pytest.raises(AttributeError):
        cio.NO_SUCH_NAME


def test_import_does_not_need_repo_root(tmp_path):
    """Importing convergence_io from outside the repo must not look for pyproject.toml."""
    code = ("import af_path.utils.config as c\n"
            "def boom(): raise RuntimeError('looked up root at import')\n"
            "c.resolve_project_root = boom\n"
            "import af_path.smwst.convergence_io as m\n"
            "print(m.load_core_resids.__name__)\n")
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "load_core_resids"


# --- iteration list + checkpoint ---

def test_list_complete_iters_drops_partial(tmp_path):
    smwst = tmp_path / "results" / "smwst"
    for it in range(3):
        for node in range(25):
            d = smwst / f"iter_{it:03d}" / f"node_{node:02d}"
            d.mkdir(parents=True)
            (d / "equil.coor").write_bytes(b"x")
    d = smwst / "iter_003" / "node_00"; d.mkdir(parents=True)
    (d / "equil.coor").write_bytes(b"x")
    (smwst / "checkpoint.json").write_text(json.dumps({"last_completed_iter": 2, "string": []}))
    iters = cio.list_complete_iters(smwst)
    assert iters == [0, 1, 2]


# --- Cartesian Ca cache + CORE-Kabsch alignment ---

@pytest.mark.skipif(not HAS_MDA, reason="MDAnalysis not installed")
def test_core_align_removes_rigid_motion():
    rng = np.random.default_rng(0)
    ca = rng.standard_normal((146, 3))
    theta = 0.3
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    rotated = ca @ R.T + np.array([5.0, -3.0, 2.0])
    aligned = cio.core_align(rotated, ca, core_idx=np.arange(146))
    np.testing.assert_allclose(aligned, ca, atol=1e-6)


# --- native-CV series + swarm spread loaders ---

def test_parse_swarm_cvs(tmp_path):
    f = tmp_path / "swarm_cvs.dat"
    f.write_text("# swarm_idx theta_NMP theta_LID\n0 68.7 134.4\n1 68.4 138.0\n2 69.0 137.1\n")
    arr = cio.parse_swarm_cvs(f)
    assert arr.shape == (3, 2)
    np.testing.assert_allclose(arr[0], [68.7, 134.4])


def test_core_indices_maps_present_resids():
    ref = np.array([1, 2, 3, 5, 8])
    core = np.array([2, 5, 8])
    idx = cio._core_indices(ref, core)
    np.testing.assert_array_equal(idx, [1, 3, 4])


def test_core_indices_raises_on_missing():
    ref = np.array([1, 2, 3])
    core = np.array([2, 9])
    with pytest.raises(ValueError, match="absent"):
        cio._core_indices(ref, core)
