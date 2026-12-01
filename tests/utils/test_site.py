"""Tests for af_path.utils.site: config > env > omit, and no ``--flag=None`` ever."""
import pytest

from af_path.utils import site

ENVS = ("AFPATH_GPU_CLUSTER", "AFPATH_GPU_PARTITION", "AFPATH_CPU_CLUSTER", "AFPATH_CPU_PARTITION")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)


def test_resolve_prefers_config_over_env(monkeypatch):
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "envcluster")
    assert site.resolve("cfgcluster", "AFPATH_GPU_CLUSTER") == "cfgcluster"


@pytest.mark.parametrize("cfg", [None, "", "  ", "None", "null"])
def test_resolve_falls_back_to_env(monkeypatch, cfg):
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "envcluster")
    assert site.resolve(cfg, "AFPATH_GPU_CLUSTER") == "envcluster"


@pytest.mark.parametrize("env", [None, "", "None"])
def test_resolve_none_when_nothing_set(monkeypatch, env):
    if env is not None:
        monkeypatch.setenv("AFPATH_GPU_CLUSTER", env)
    assert site.resolve(None, "AFPATH_GPU_CLUSTER") is None


def test_resolve_reads_env_at_call_time(monkeypatch):
    assert site.resolve(None, "AFPATH_GPU_CLUSTER") is None
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "later")
    assert site.resolve(None, "AFPATH_GPU_CLUSTER") == "later"


def test_sbatch_flags_order_and_omission():
    assert site.sbatch_flags("c", "p", "a") == ["--cluster=c", "--partition=p", "--account=a"]
    assert site.sbatch_flags("c", None) == ["--cluster=c"]
    assert site.sbatch_flags(None, "p") == ["--partition=p"]
    assert site.sbatch_flags(None, None, None) == []


@pytest.mark.parametrize("bad", [None, "", " ", "None", "null"])
def test_sbatch_flags_never_render_none(bad):
    flags = site.sbatch_flags(bad, bad, bad)
    assert flags == []
    assert site.sacct_cluster_flags(bad) == []
    assert site.sbatch_header_lines(bad, bad, bad) == ""


def test_sacct_cluster_flags():
    assert site.sacct_cluster_flags("gpuclus") == ["--cluster=gpuclus"]


def test_sbatch_header_lines():
    assert site.sbatch_header_lines("c", "p") == "#SBATCH --cluster=c\n#SBATCH --partition=p\n"


def test_gpu_job_site_null_config_and_env(monkeypatch):
    cfg = {"slurm": {"account": None, "node_job": {"cluster": None, "partition": None}}}
    assert site.gpu_job_site(cfg) == (None, None, None)
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "gpuclus")
    monkeypatch.setenv("AFPATH_GPU_PARTITION", "gpupart")
    assert site.gpu_job_site(cfg) == ("gpuclus", "gpupart", None)


def test_gpu_job_site_config_wins(monkeypatch):
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "other")
    cfg = {"slurm": {"account": "ACC1", "node_job": {"cluster": "gpuclus", "partition": "gpupart"}}}
    assert site.gpu_job_site(cfg) == ("gpuclus", "gpupart", "ACC1")


@pytest.mark.parametrize("cfg", [None, {}, {"slurm": None}, {"slurm": {"node_job": None}}])
def test_gpu_job_site_missing_sections(cfg):
    assert site.gpu_job_site(cfg) == (None, None, None)


def test_path_configs_have_null_site_values_and_resolve_from_env(monkeypatch):
    """The path config templates (configs/templates) and the example configs
    (examples/<system>/configs) carry no site values; the AFPATH_* environment
    supplies them."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "configs/templates").glob("path_*.yaml")) + sorted(
        root.glob("examples/*/configs/**/path_*.yaml"))
    assert files, "no path configs found"
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "gpuclus")
    monkeypatch.setenv("AFPATH_GPU_PARTITION", "gpupart")
    monkeypatch.setenv("AFPATH_CPU_CLUSTER", "cpuclus")
    monkeypatch.setenv("AFPATH_CPU_PARTITION", "cpupart")
    for f in files:
        cfg = yaml.safe_load(f.read_text())
        s = cfg["slurm"]
        assert s["account"] is None, f
        for key in ("cluster", "partition"):
            assert s["coordinator"][key] is None, f
            assert s["node_job"][key] is None, f
        assert site.gpu_job_site(cfg) == ("gpuclus", "gpupart", None)
        assert site.coordinator_site(cfg) == ("cpuclus", "cpupart", None)


@pytest.mark.parametrize("cfg", [None, {}, {"slurm": None}, {"slurm": {"coordinator": None}}])
def test_coordinator_site_missing_sections(cfg, monkeypatch):
    monkeypatch.delenv("AFPATH_CPU_CLUSTER", raising=False)
    monkeypatch.delenv("AFPATH_CPU_PARTITION", raising=False)
    assert site.coordinator_site(cfg) == (None, None, None)


def test_coordinator_site_config_beats_env_and_null_text_is_unset(monkeypatch):
    monkeypatch.setenv("AFPATH_CPU_CLUSTER", "envclus")
    monkeypatch.setenv("AFPATH_CPU_PARTITION", "envpart")
    cfg = {"slurm": {"account": "None", "coordinator": {"cluster": "cfgclus", "partition": "null"}}}
    assert site.coordinator_site(cfg) == ("cfgclus", "envpart", None)


@pytest.mark.parametrize("out, expected", [
    ("12345\n", ("12345", None)),
    ("12345;gpuclus\n", ("12345", "gpuclus")),
    (" 12345;  \n", ("12345", None)),
])
def test_parse_sbatch_parsable(out, expected):
    assert site.parse_sbatch_parsable(out) == expected


def test_cli_coordinator_flags(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import yaml

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"slurm": {"account": "ACCT1", "coordinator": {
        "cluster": None, "partition": "None"}}}))
    src = Path(site.__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if not k.startswith("AFPATH_")}
    env.update(PYTHONPATH=str(src), AFPATH_CPU_CLUSTER="envclus")
    run = lambda *a: subprocess.run([sys.executable, "-m", "af_path.utils.site", *a],
                                    env=env, capture_output=True, text=True, cwd=tmp_path)
    out = run("coordinator-flags", str(cfg))
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == ["--cluster=envclus", "--account=ACCT1"]
    assert run("bogus").returncode == 2
