"""The SMwST prep job scripts take the config as a repo-relative or an absolute path.

Each script is run with bash up to its first input check (a fake NAMD on AFPATH_NAMD, a
SLURM_SUBMIT_DIR pointing at a scratch "repo"); the config is read before that check, so
a config that could not be opened would stop the script before its log header is written.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "scripts/SMwST/prep"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "af_path"\n')
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"smwst": {"num_images": 2}, "prep": {"slurm": {"cpus_per_task": 1}}}))
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    (fakebin / "namd3").write_text("#!/bin/bash\nexit 0\n")
    (fakebin / "namd3").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AFPATH_", "SLURM_"))}
    env.update(SLURM_SUBMIT_DIR=str(tmp_path), SLURM_ARRAY_TASK_ID="0",
               AFPATH_NAMD=str(fakebin / "namd3"), AFPATH_PYTHON=sys.executable)
    return cfg, env


def _config_arg(cfg, form):
    return str(cfg) if form == "absolute" else cfg.name


@pytest.mark.parametrize("form", ["relative", "absolute"])
@pytest.mark.parametrize("script, header, missing", [
    ("03_submit_minimize.sh", "Minimization: node_00 (run)", "Missing input file"),
    ("04_submit_equilibrate.sh", "Equilibration: node_00 (run)", "Missing minimization output"),
    ("05_submit_cv_equil.sh", "CV Equilibration: node_00 (run)", "Missing equilibration output"),
])
def test_stage_scripts_read_the_config_in_either_form(tmp_path, form, script, header, missing):
    cfg, env = _repo(tmp_path)
    res = subprocess.run(["bash", str(PREP / script), "run", _config_arg(cfg, form)],
                         env=env, cwd=tmp_path, capture_output=True, text=True)
    log = tmp_path / "run/SMwST/logs/prep" / f"node_00_{script.split('_', 2)[2][:-3]}.log"
    assert res.returncode == 1, res.stderr
    assert log.is_file(), res.stderr
    text = log.read_text()
    assert header in text and missing in text


@pytest.mark.parametrize("form", ["relative", "absolute"])
def test_gate_reads_num_images_in_either_form(tmp_path, form):
    cfg, env = _repo(tmp_path)
    res = subprocess.run(["bash", str(PREP / "_gate_validate.sh"), "run", _config_arg(cfg, form), "min", "NONE"],
                         env=env, cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 2, res.stdout + res.stderr
    assert "FAIL: 2/2 nodes failed validation" in res.stdout
    assert "node_01: missing/empty:.coor missing:.vel missing:.xsc missing-log" in res.stdout
