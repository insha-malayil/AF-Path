"""basin_check.py --config: the ligand.basin_check block drives every selection and threshold.

The script has no built-in selections or thresholds: --config is required. The holo
example config must hold the adenylate kinase + AP5A example values exactly, and the blank
templates must stop at their null values.
"""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from af_path.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]
HOLO_CFG = ROOT / "examples/adk/configs/holo/path_a.yaml"
TEMPLATES = sorted((ROOT / "configs/templates").glob("path_*.yaml"))


@pytest.fixture(scope="module")
def bc():
    spec = importlib.util.spec_from_file_location(
        "basin_check_under_test", ROOT / "scripts/SMwST/prep/basin_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def holo_cfg():
    return load_config(HOLO_CFG)


ADK_EXAMPLE = {
    "core_selection": "name CA and (resid 1:29 or resid 68:117 or resid 161:214) and segid PROT",
    "ligand_heavy": "resname AP5 and not name H*",
    "ligand_groups": {
        "anchor": "resname AP5 and name O1A O2A O3A O1B O2B O3B O1G O2G O3G O1D O2D O3D O1E O2E",
        "trap": "resname AP5 and name C1J C2J C3J C4J C5J O4J O3J O2J O5J",
        "pocket": "resname AP5 and name N9B C8B N7B C5B C6B N6B N1B C2B N3B C4B",
    },
    "pocket_selection": "segid PROT and name CA and resid 30:67",
    "trap_site_selection": "segid PROT and resid 84 and name OD1 OD2",
    "anchor_sites": {
        "Arg123": "segid PROT and resid 123 and name NH1 NH2 NE",
        "Arg156": "segid PROT and resid 156 and name NH1 NH2 NE",
        "Arg167": "segid PROT and resid 167 and name NH1 NH2 NE",
        "Lys13_NZ": "segid PROT and resid 13 and name NZ",
        "Ploop_bbN": "segid PROT and resid 7:13 and name N",
    },
    "thresholds": {
        "salt_cut_A": 3.5, "tether_cut_A": 4.5, "trap_cut_A": 3.5,
        "com_drift_floor_A": 0.5, "com_drift_k": 1.0, "anchor_trend_tol_A_per_ns": 0.7,
        "anchor_bound_frac": 0.5, "trap_frac": 0.7, "fallback_window_frac": 0.25,
    },
    "openness_band": {"node0_center_A": 18.0, "last_node_center_A": 7.5, "half_width_A": 5.0},
}


def test_holo_config_holds_the_adk_example_values(bc, holo_cfg):
    p = bc.params_from_config(holo_cfg)
    assert p == ADK_EXAMPLE
    assert list(p["anchor_sites"]) == list(ADK_EXAMPLE["anchor_sites"])   # JSON key order


@pytest.mark.parametrize("node, expected", [(0, (13.0, 23.0)), (24, (2.5, 12.5)), (12, (7.75, 17.75))])
def test_openness_band(bc, holo_cfg, node, expected):
    band = bc.params_from_config(holo_cfg)["openness_band"]
    assert bc.openness_expectation(node, 25, band) == pytest.approx(expected)


def _metrics(seed):
    rng = np.random.default_rng(seed)
    n = 50
    return {
        "rmsd": np.abs(rng.normal(0.5, 0.1, n)),
        "com": rng.normal(0.0, 0.3, (n, 3)),
        "anchor_dist": rng.normal(3.6, 0.4, n),
        "anchored_cnt": rng.integers(0, 3, n).astype(float),
        "site_bound_frac": {"Arg123": 0.2, "Arg156": 0.55, "Arg167": 0.1,
                            "Lys13_NZ": 0.4, "Ploop_bbN": 0.3},
        "trap_site_frac": 0.8,
        "pocket": rng.normal(20.0, 1.0, n),
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("node", [0, 12, 24])
def test_evaluate_with_config_matches_example_values(bc, holo_cfg, seed, node):
    p = bc.params_from_config(holo_cfg)
    m = _metrics(seed)
    assert bc.evaluate(m, node, 25, 500.0, 10.0, p) == bc.evaluate(m, node, 25, 500.0, 10.0,
                                                                   copy.deepcopy(ADK_EXAMPLE))


def test_parameter_set_is_required(bc):
    m = _metrics(0)
    with pytest.raises(TypeError):
        bc.evaluate(m, 0, 25, 500.0, 10.0)
    with pytest.raises(TypeError):
        bc.openness_expectation(0, 25)


def test_disabled_ligand_is_rejected(bc, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    cfg["ligand"]["enabled"] = False
    with pytest.raises(ValueError, match="ligand.enabled"):
        bc.params_from_config(cfg)


@pytest.mark.parametrize("path, key", [
    (("thresholds",), "trap_frac"),
    (("ligand_groups",), "anchor"),
    (("openness_band",), "half_width_A"),
    ((), "core_selection"),
])
def test_missing_key_fails_loudly(bc, holo_cfg, path, key):
    cfg = copy.deepcopy(holo_cfg)
    block = cfg["ligand"]["basin_check"]
    for k in path:
        block = block[k]
    del block[key]
    with pytest.raises(ValueError, match=key):
        bc.params_from_config(cfg)


def test_unknown_key_fails_loudly(bc, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    cfg["ligand"]["basin_check"]["thresholds"]["salt_cut"] = 3.5
    with pytest.raises(ValueError, match="unknown"):
        bc.params_from_config(cfg)


def test_non_numeric_threshold_fails_loudly(bc, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    cfg["ligand"]["basin_check"]["thresholds"]["salt_cut_A"] = "3.5"
    with pytest.raises(ValueError, match="salt_cut_A"):
        bc.params_from_config(cfg)


@pytest.mark.parametrize("tpl", TEMPLATES, ids=lambda p: p.name)
def test_template_block_is_all_null_and_stops_when_ligand_enabled(bc, tpl):
    raw = yaml.safe_load(tpl.read_text())
    sec = raw["ligand"]["basin_check"]
    assert set(sec) == set(bc._SECTION_KEYS)
    for key in ("ligand_groups", "thresholds", "openness_band"):
        assert all(v is None for v in sec[key].values()), key
    assert all(sec[k] is None for k in bc._SECTION_KEYS
               if k not in ("ligand_groups", "thresholds", "openness_band"))
    raw["ligand"]["enabled"] = True
    with pytest.raises(ValueError, match="REQUIRED when ligand.enabled"):
        bc.params_from_config(raw)


@pytest.mark.parametrize("tpl", TEMPLATES, ids=lambda p: p.name)
def test_template_key_sets_match_the_script(bc, tpl):
    sec = yaml.safe_load(tpl.read_text())["ligand"]["basin_check"]
    assert tuple(sec["thresholds"]) == bc._THRESHOLD_KEYS
    assert tuple(sec["ligand_groups"]) == bc._GROUP_KEYS
    assert tuple(sec["openness_band"]) == bc._BAND_KEYS


def test_cli_bad_config_exits_2_without_traceback(tmp_path):
    import subprocess
    import sys
    cfg = tmp_path / "c.yaml"
    cfg.write_text("ligand:\n  enabled: true\n  basin_check: null\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/SMwST/prep/basin_check.py"),
                        "--psf", "x.psf", "--dcd", "x.dcd", "--node-index", "0",
                        "--num-nodes", "2", "--config", str(cfg)],
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "ligand.basin_check" in r.stderr
    assert "Traceback" not in r.stderr


def test_cli_without_config_exits_2():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(ROOT / "scripts/SMwST/prep/basin_check.py"),
                        "--psf", "x.psf", "--dcd", "x.dcd", "--node-index", "0",
                        "--num-nodes", "2"],
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "--config" in r.stderr
