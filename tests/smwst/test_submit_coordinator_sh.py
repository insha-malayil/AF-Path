"""scripts/SMwST/slurm/submit_coordinator.sh with a fake `sbatch` on PATH (nothing is submitted).

The site flags come from af_path.utils.site.coordinator_site, so YAML null, empty and the
text "None"/"null" give no flag, exactly as on the Python side.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/SMwST/slurm/submit_coordinator.sh"

FAKE_SBATCH = r"""#!/bin/bash
# records argv (one JSON list per call); prints "<id>" or "<id>;<cluster>" like sbatch --parsable
"$FAKE_PY" -c 'import json,sys; open(sys.argv[1],"a").write(json.dumps(sys.argv[2:])+"\n")' "$FAKE_LOG" "$@"
for a in "$@"; do case "$a" in --cluster=*) echo "4242;${a#--cluster=}"; exit 0 ;; esac; done
echo 4242
"""

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _run(tmp_path, coordinator, account=None, env_extra=None, config_arg=None):
    cfg = {"slurm": {"account": account,
                     "coordinator": dict({"time": "24:00:00", "cpus": 1}, **coordinator),
                     "node_job": {"cluster": None, "partition": None}},
           "smwst": {"max_iter": 5}}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    fakebin = tmp_path / "bin"
    fakebin.mkdir(exist_ok=True)
    (fakebin / "sbatch").write_text(FAKE_SBATCH)
    (fakebin / "sbatch").chmod(0o755)
    log = tmp_path / "sbatch.log"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("AFPATH_", "SBATCH_", "SLURM_"))}
    env.update(PATH=f"{fakebin}:{env.get('PATH', '')}", FAKE_LOG=str(log),
               FAKE_PY=sys.executable, AFPATH_PYTHON=sys.executable)
    env.update(env_extra or {})
    out = subprocess.run(
        ["bash", str(SCRIPT), os.path.relpath(tmp_path / "run", ROOT),
         config_arg or os.path.relpath(cfg_path, ROOT)],
        env=env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    argv = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(argv) == 1
    return argv[0], out.stdout


def _site(argv):
    return [a for a in argv if a.startswith(("--cluster", "--partition", "--account"))]


@pytest.mark.parametrize("value", [None, "", "None", "null", "  "])
def test_null_like_values_and_no_env_give_no_flags(tmp_path, value):
    argv, stdout = _run(tmp_path, {"cluster": value, "partition": value}, account=value)
    assert _site(argv) == []
    assert not any("None" in a for a in argv)
    assert "squeue -j 4242" in stdout


def test_null_config_takes_site_env(tmp_path):
    argv, stdout = _run(tmp_path, {"cluster": None, "partition": None}, env_extra={
        "AFPATH_CPU_CLUSTER": "cpuclus", "AFPATH_CPU_PARTITION": "cpupart",
        "SBATCH_ACCOUNT": "ACCT_ENV"})
    assert _site(argv) == ["--cluster=cpuclus", "--partition=cpupart"]  # account via env
    assert argv[0] == "--parsable" and argv[1:3] == _site(argv)
    assert "squeue --cluster=cpuclus -j 4242" in stdout


def test_non_null_config_wins_over_env(tmp_path):
    argv, _ = _run(tmp_path, {"cluster": "cfgclus", "partition": "cfgpart"}, account="ACCT1",
                   env_extra={"AFPATH_CPU_CLUSTER": "envclus", "AFPATH_CPU_PARTITION": "envpart",
                              "SBATCH_ACCOUNT": "ACCT_ENV"})
    assert _site(argv) == ["--cluster=cfgclus", "--partition=cfgpart", "--account=ACCT1"]


def test_wrap_sources_hook_the_posix_way(tmp_path):
    argv, _ = _run(tmp_path, {"cluster": None, "partition": None})
    wrap = [a for a in argv if a.startswith("--wrap=")][0]
    assert 'then set -- namd; . "$AFPATH_SITE_SETUP"; fi' in wrap


def test_absolute_config_path_is_accepted(tmp_path):
    (tmp_path / "abs").mkdir()
    (tmp_path / "rel").mkdir()
    abs_cfg = str(tmp_path / "abs" / "cfg.yaml")
    argv_abs, stdout = _run(tmp_path / "abs", {"cluster": "cfgclus", "partition": "cfgpart"}, config_arg=abs_cfg)
    argv_rel, _ = _run(tmp_path / "rel", {"cluster": "cfgclus", "partition": "cfgpart"})
    assert _site(argv_abs) == _site(argv_rel) == ["--cluster=cfgclus", "--partition=cfgpart"]
    assert any(a.startswith("--time=24:00:00") for a in argv_abs)
    wrap = [a for a in argv_abs if a.startswith("--wrap=")][0]
    assert f"--config {abs_cfg} " in wrap
    assert "squeue --cluster=cfgclus -j 4242" in stdout
