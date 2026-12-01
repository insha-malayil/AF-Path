"""refresh_ligand_medoid.py --config: every selection comes from ligand.basin_check.ligand_heavy,
system.n_residues (the Cα alignment set) and ligand.medoid, the node count from smwst.num_images.

The holo example config must give the adenylate kinase + AP5A selection set (joint atoms,
probe labels and order, mobility groups, node count), and the blank templates must stop at
their null values.
"""
import copy
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from af_path.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/Umbrella_Sampling/prep/refresh_ligand_medoid.py"
HOLO_CFG = ROOT / "examples/adk/configs/holo/path_a.yaml"
TEMPLATES = sorted((ROOT / "configs/templates").glob("path_*.yaml"))

PHOSPHATE_O = "resname AP5 and name O1A O2A O3A O1B O2B O3B O1G O2G O3G O1D O2D O3D O1E O2E"


@pytest.fixture(scope="module")
def rm():
    spec = importlib.util.spec_from_file_location("refresh_ligand_medoid_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def holo_cfg():
    return load_config(HOLO_CFG)


def test_holo_config_gives_the_example_selection_set(rm, holo_cfg):
    s = rm.spec_from_config(holo_cfg)
    assert s["ligand_heavy"] == "resname AP5 and not name H*"
    assert s["alignment_selection"] == "protein and name CA and resid 1-214"
    assert s["salt_bridge_sidechain_selection"] == (
        "segid PROT and (resid 13 88 123 156 167) and not name H* and not backbone")
    assert list(s["salt_bridge_probes"]) == ["Lys13", "Arg88", "Arg123", "Arg156", "Arg167"]   # CSV column order
    assert s["salt_bridge_probes"]["Lys13"] == "segid PROT and resid 13 and name NZ"
    assert s["salt_bridge_probes"]["Arg88"] == "segid PROT and resid 88 and name NH1 NH2 NE"
    assert s["probe_target"] == PHOSPHATE_O
    assert list(s["mobility_groups"]) == ["amp_end", "atp_end"]
    assert s["mobility_groups"]["atp_end"] == "resname AP5 and name N9A C8A N7A C5A C6A N6A N1A C2A N3A C4A"
    assert s["n_nodes"] == 25


def test_missing_medoid_key_fails_loudly(rm, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    del cfg["ligand"]["medoid"]["probe_target"]
    with pytest.raises(ValueError, match="probe_target"):
        rm.spec_from_config(cfg)


def test_alignment_selection_comes_from_n_residues(rm, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    cfg["system"]["n_residues"] = 50
    assert rm.spec_from_config(cfg)["alignment_selection"] == "protein and name CA and resid 1-50"
    del cfg["system"]["n_residues"]
    with pytest.raises(ValueError, match="system.n_residues"):
        rm.spec_from_config(cfg)


def test_alignment_selection_key_in_medoid_block_is_refused(rm, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    cfg["ligand"]["medoid"]["alignment_selection"] = "protein and name CA"
    with pytest.raises(ValueError, match="unknown \\['alignment_selection'\\]"):
        rm.spec_from_config(cfg)


def test_missing_basin_check_block_fails_loudly(rm, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    del cfg["ligand"]["basin_check"]
    with pytest.raises(ValueError, match="ligand.basin_check"):
        rm.spec_from_config(cfg)
    cfg = copy.deepcopy(holo_cfg)
    cfg["ligand"]["basin_check"]["ligand_heavy"] = None
    with pytest.raises(ValueError, match="ligand.basin_check.ligand_heavy"):
        rm.spec_from_config(cfg)


def test_apo_config_is_refused(rm, holo_cfg):
    cfg = copy.deepcopy(holo_cfg)
    cfg["ligand"]["enabled"] = False
    with pytest.raises(ValueError, match="ligand.enabled"):
        rm.spec_from_config(cfg)


@pytest.mark.parametrize("tpl", TEMPLATES, ids=lambda p: p.name)
def test_template_medoid_block_is_all_null(rm, tpl):
    sec = yaml.safe_load(tpl.read_text())["ligand"]["medoid"]
    assert tuple(sec) == rm._MEDOID_KEYS
    assert all(v is None for v in sec.values())


def test_cli_requires_config(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "--path-root", str(tmp_path / "run"),
                        "--conv-iter", "0"], capture_output=True, text=True)
    assert r.returncode == 2
    assert "--config" in r.stderr


def test_cli_bad_config_exits_2_before_touching_the_run(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("ligand:\n  enabled: true\n")
    root = tmp_path / "run"
    r = subprocess.run([sys.executable, str(SCRIPT), "--path-root", str(root),
                        "--conv-iter", "0", "--config", str(cfg)],
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "ligand.basin_check" in r.stderr
    assert "Traceback" not in r.stderr
    assert not root.exists()
