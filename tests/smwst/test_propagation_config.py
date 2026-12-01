"""scripts/SMwST/prep/propagation_prep.py: the prep.propagation block of the holo example
config equals the driver's DEFAULTS, and the driver reads the block.
"""
import importlib.util
from pathlib import Path

import pytest
import yaml

pytest.importorskip("MDAnalysis")
ROOT = Path(__file__).resolve().parents[2]
HOLO_CFG = ROOT / "examples/adk/configs/holo/path_a.yaml"


@pytest.fixture(scope="module")
def prop():
    spec = importlib.util.spec_from_file_location(
        "propagation_prep_under_test", ROOT / "scripts/SMwST/prep/propagation_prep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _example_holo_config() -> dict:
    return yaml.safe_load(HOLO_CFG.read_text())


def test_example_propagation_block_equals_defaults(prop):
    block = _example_holo_config()["prep"]["propagation"]
    assert set(block) == set(prop.DEFAULTS)
    for key, default in prop.DEFAULTS.items():
        value = block[key]
        if isinstance(default, tuple):
            assert tuple(value) == default, key
        else:
            assert value == default and type(value) is type(default), key


def test_driver_reads_the_block(prop, tmp_path):
    config = {"smwst": {"num_images": 4}, "prep": {"his_patch_resids": [],
                                                   "propagation": {"cveq_steps": 1000, "ncpus": 2}},
              "ligand": {"resname": "LIG", "topology": str(tmp_path / "lig.str")}}
    drv = prop.Driver(tmp_path / "Path_X", config, tmp_path / "cfg.yaml", dry=True)
    assert drv.S["cveq_steps"] == 1000 and drv.S["ncpus"] == 2
    assert drv.S["extend_steps"] == prop.DEFAULTS["extend_steps"]
