"""Unit tests for the ligand-colvars emitter in 02_generate_colvars.py."""
import importlib.util
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT / "scripts" / "SMwST" / "prep" / "02_generate_colvars.py"


def _load():
    spec = importlib.util.spec_from_file_location("gen_colvars", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PAIRS = [
    {"protein_selection": "resid 30-35 and name CA", "ligand_selection": "name PA", "upper_wall": 5.0},
    {"protein_selection": "resid 120-125 and name CA", "ligand_selection": "name PG", "upper_wall": 5.0},
]


def test_monitor_only_has_distances_no_walls():
    mod = _load()
    text = mod.build_ligand_colvars(PAIRS, wall_constant=10.0, lig_resid=215, apply_walls=False)
    assert text.count("colvar {") == 2          # both distance colvars defined
    assert "lig_restraint_0" in text and "lig_restraint_1" in text
    assert "harmonicWalls" not in text          # zero-force monitor: NO walls
    assert "PA 215-215" in text and "PG 215-215" in text


def test_walls_mode_still_emits_harmonicwalls():
    mod = _load()
    text = mod.build_ligand_colvars(PAIRS, wall_constant=10.0, lig_resid=215, apply_walls=True)
    assert text.count("harmonicWalls") == 2
    assert "upperWalls 5.0" in text and "upperWallConstant 10.0" in text
