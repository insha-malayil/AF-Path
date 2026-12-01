"""refresh_nodes_from_converged.py and spline_images.py --config: the node count comes from
smwst.num_images, the residue count from system.n_residues, and the Cα selection is
"protein and name CA and resid 1-<n_residues>".

The adenylate kinase example configs must give 25 nodes, 214 residues and residues 1-214;
the blank templates must stop at their null system.n_residues; neither script keeps an
--n-nodes, --n-ca or --selection option or a default value of its own.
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
PREP = ROOT / "scripts/Umbrella_Sampling/prep"
SCRIPTS = {
    "refresh": PREP / "refresh_nodes_from_converged.py",
    "spline": PREP / "spline_images.py",
}
EXAMPLE_CFGS = sorted((ROOT / "examples/adk/configs").glob("*/path_*.yaml"))
TEMPLATES = sorted((ROOT / "configs/templates").glob("path_*.yaml"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS[name])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module", params=sorted(SCRIPTS))
def mod(request):
    return _load(request.param)


@pytest.mark.parametrize("cfg_path", EXAMPLE_CFGS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_example_configs_give_the_adk_values(mod, cfg_path):
    assert mod.node_geometry_from_config(load_config(cfg_path)) == (
        25, 214, "protein and name CA and resid 1-214")


def test_example_configs_found():
    assert any(p.parent.name == "apo" and p.stem == "path_a" for p in EXAMPLE_CFGS)
    assert any(p.parent.name == "holo" and p.stem == "path_a" for p in EXAMPLE_CFGS)


@pytest.mark.parametrize("tpl", TEMPLATES, ids=lambda p: p.stem)
def test_templates_stop_at_null_n_residues(mod, tpl):
    with pytest.raises(ValueError, match="n_residues"):
        mod.node_geometry_from_config(yaml.safe_load(tpl.read_text()))


def test_missing_or_bad_num_images_fails_loudly(mod):
    cfg = load_config(EXAMPLE_CFGS[0])
    for bad in (None, 0, True, "25"):
        c = copy.deepcopy(cfg)
        c["smwst"]["num_images"] = bad
        with pytest.raises(ValueError, match="smwst.num_images"):
            mod.node_geometry_from_config(c)
    c = copy.deepcopy(cfg)
    del c["smwst"]
    with pytest.raises(ValueError, match="smwst.num_images"):
        mod.node_geometry_from_config(c)


def test_bad_n_residues_fails_loudly(mod):
    cfg = load_config(EXAMPLE_CFGS[0])
    for bad in (0, True, "214"):
        c = copy.deepcopy(cfg)
        c["system"]["n_residues"] = bad
        with pytest.raises(ValueError, match="n_residues"):
            mod.node_geometry_from_config(c)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_cli_requires_config(name):
    out = subprocess.run([sys.executable, str(SCRIPTS[name]), "--help"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "--config" in out.stdout
    missing = subprocess.run([sys.executable, str(SCRIPTS[name]), "--path-root", "."],
                             capture_output=True, text=True, cwd=ROOT)
    assert missing.returncode != 0
    assert "--config" in missing.stderr
