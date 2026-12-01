"""extract_principal_curve.py averages iterations --conv-iter to --last-iter (both inclusive),
the same iterations refresh_nodes_from_converged.py averages for the same window.

Synthetic run root: iterations 0..11 with string_NNN.csv and node_NN/equil.coor files;
iteration 4 has neither (a gap inside the window).
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
EPC = ROOT / "scripts/SMwST/extract_principal_curve.py"
REFRESH = ROOT / "scripts/Umbrella_Sampling/prep/refresh_nodes_from_converged.py"
CVS = ["d1", "d2", "theta"]
N_NODE = 6
ITERS = [i for i in range(12) if i != 4]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def epc():
    return _load(EPC, "extract_principal_curve_under_test")


@pytest.fixture(scope="module")
def refresh():
    return _load(REFRESH, "refresh_nodes_from_converged_under_test")


@pytest.fixture
def run(tmp_path):
    rng = np.random.default_rng(7)
    base = np.stack([np.linspace(0.0, 10.0, N_NODE), np.linspace(5.0, -5.0, N_NODE) ** 2 / 5.0,
                     np.linspace(30.0, 90.0, N_NODE)], axis=1)
    smwst = tmp_path / "SMwST/results/smwst"
    strings = {}
    for it in ITERS:
        d = smwst / f"iter_{it:03d}"
        d.mkdir(parents=True)
        arr = base + rng.normal(scale=0.2, size=base.shape)
        strings[it] = arr
        df = pd.DataFrame(arr, columns=CVS)
        df.insert(0, "node", range(N_NODE))
        df.to_csv(d / f"string_{it:03d}.csv", index=False, float_format="%.10f")
        for n in range(N_NODE):
            (d / f"node_{n:02d}").mkdir()
            (d / f"node_{n:02d}/equil.coor").write_bytes(b"")
    (smwst / "iter_004").mkdir()
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("path_name: synthetic\ncv:\n  names: [" + ", ".join(CVS) + "]\n")
    return tmp_path, cfg, strings


def _run_epc(root, cfg, out, *extra):
    return subprocess.run([sys.executable, str(EPC), "--path-root", str(root), "--config", str(cfg),
                           "--out-dir", str(out), *extra], capture_output=True, text=True)


@pytest.mark.parametrize("c,last", [(3, 9), (4, 11), (0, 0), (5, 5), (2, None)])
def test_same_iteration_set_as_refresh(epc, refresh, run, c, last):
    root, _, _ = run
    smwst = root / "SMwST/results/smwst"
    got = epc.select_window_iters(ITERS, c, last)
    for n in range(N_NODE):
        assert refresh.list_post_conv_iters(smwst, c, last, n) == got
    hi = ITERS[-1] if last is None else last
    assert got == [it for it in ITERS if c <= it <= hi]


@pytest.mark.parametrize("c,last,msg", [(6, 5, "below"), (3, 12, "above the highest"),
                                       (4, 4, "no iteration strings")])
def test_window_errors(epc, c, last, msg):
    with pytest.raises(ValueError, match=msg):
        epc.select_window_iters(ITERS, c, last)


def test_cli_averages_c_to_l_inclusive(run, tmp_path):
    root, cfg, strings = run
    out = tmp_path / "out"
    r = _run_epc(root, cfg, out, "--conv-iter", "3", "--last-iter", "9")
    assert r.returncode == 0, r.stdout + r.stderr
    avg = pd.read_csv(out / "converged_avg_string.csv")[CVS].values
    expected = np.mean([strings[it] for it in (3, 5, 6, 7, 8, 9)], axis=0)
    np.testing.assert_allclose(avg, expected, atol=1e-8)
    assert "Averaging 6 post-convergence iterations (3-9)" in r.stdout


def test_cli_default_last_iter_is_highest_on_disk(run, tmp_path):
    root, cfg, _ = run
    a, b = tmp_path / "a", tmp_path / "b"
    assert _run_epc(root, cfg, a, "--conv-iter", "6").returncode == 0
    assert _run_epc(root, cfg, b, "--conv-iter", "6", "--last-iter", "11").returncode == 0
    assert (a / "converged_avg_string.csv").read_text() == (b / "converged_avg_string.csv").read_text()


@pytest.mark.parametrize("c,last", [("6", "5"), ("3", "12")])
def test_cli_bad_window_exits_1(run, tmp_path, c, last):
    root, cfg, _ = run
    out = tmp_path / "out"
    r = _run_epc(root, cfg, out, "--conv-iter", c, "--last-iter", last)
    assert r.returncode == 1
    assert "ERROR" in r.stdout and not out.exists()


def test_cli_has_last_iter():
    r = subprocess.run([sys.executable, str(EPC), "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "--last-iter" in r.stdout
