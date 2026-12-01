"""smwst_coordinator: sbatch/sacct site flags come from config > AFPATH_GPU_* env > omitted.

No jobs are submitted: subprocess.run is replaced by a recorder.
"""
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def coord():
    spec = importlib.util.spec_from_file_location(
        "smwst_coordinator_under_test", ROOT / "scripts/SMwST/smwst_coordinator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def recorder(coord, monkeypatch):
    monkeypatch.delenv("AFPATH_GPU_CLUSTER", raising=False)
    monkeypatch.delenv("AFPATH_GPU_PARTITION", raising=False)
    calls = []

    def fake_run(cmd, capture_output=True, text=True):
        calls.append(cmd)
        if cmd[0] == "sbatch":
            return subprocess.CompletedProcess(cmd, 0, stdout="777;gpuclus\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="777|COMPLETED\n", stderr="")

    monkeypatch.setattr(coord.subprocess, "run", fake_run)
    monkeypatch.setattr(coord.time, "sleep", lambda s: None)
    return calls


def test_cli_max_iter_defaults_to_the_config(coord, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smwst_coordinator.py", "--config", "c.yaml", "--path-root", "r"])
    args = coord.parse_args()
    assert args.max_iter is None


def _config(account, cluster, partition):
    return {"slurm": {
        "account": account,
        "coordinator": {"cluster": None, "partition": None, "time": "24:00:00", "cpus": 1},
        "node_job": {"cluster": cluster, "partition": partition, "time": "00:15:00",
                     "gpus": 1, "cpus_per_task": 4},
    }}


def _run_once(coord, config, tmp_path):
    log = logging.getLogger("test_coord")
    node_cfg = coord.resolve_node_job_cfg(config)
    jid = coord.submit_node_job(env_file=str(tmp_path / "node.env"), run_node_script="run_node.sh",
                                slurm_cfg=node_cfg, iter_idx=3, node_idx=7,
                                log_dir=str(tmp_path), log=log, path_label="A")
    coord.poll_jobs({7: jid}, node_cfg["cluster"], poll_interval=0, log=log)
    return node_cfg


def _expected_argv(tmp_path):
    """sbatch argv for a node job with cluster, partition and account set in the config."""
    return ["sbatch", "--parsable", "--cluster=gpuclus", "--partition=gpupart", "--account=ACCT1",
            "--time=00:15:00", "--cpus-per-task=4", "--job-name=3_7_A",
            f"--output={tmp_path}/slurm_node_07_%j.out", f"--error={tmp_path}/slurm_node_07_%j.err",
            "run_node.sh", str(tmp_path / "node.env")]


def test_config_site_values_give_the_expected_argv(coord, recorder, tmp_path):
    _run_once(coord, _config("ACCT1", "gpuclus", "gpupart"), tmp_path)
    assert recorder[0] == _expected_argv(tmp_path)
    assert recorder[1][:2] == ["sacct", "--cluster=gpuclus"]


def test_null_config_plus_env_gives_the_same_argv_without_account(coord, recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "gpuclus")
    monkeypatch.setenv("AFPATH_GPU_PARTITION", "gpupart")
    _run_once(coord, _config(None, None, None), tmp_path)
    expected = [a for a in _expected_argv(tmp_path) if not a.startswith("--account")]
    assert recorder[0] == expected
    assert recorder[1][:2] == ["sacct", "--cluster=gpuclus"]   # same cluster as sbatch


def test_null_config_no_env_renders_no_site_flags(coord, recorder, tmp_path):
    node_cfg = _run_once(coord, _config(None, None, None), tmp_path)
    assert node_cfg["cluster"] is None and node_cfg["partition"] is None
    for cmd in recorder:
        for a in cmd:
            assert not a.startswith(("--cluster", "--partition", "--account")), cmd
            assert "None" not in a, cmd
    assert recorder[1][0] == "sacct" and recorder[1][1] == "-j"


def test_config_wins_over_env(coord, recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "elsewhere")
    _run_once(coord, _config(None, "gpuclus", None), tmp_path)
    assert "--cluster=gpuclus" in recorder[0]
    assert "--cluster=gpuclus" in recorder[1]


def test_resolve_node_job_cfg_does_not_mutate_config(coord):
    cfg = _config(None, None, None)
    coord.resolve_node_job_cfg(cfg)
    assert "account" not in cfg["slurm"]["node_job"]


def _submit_reporting(coord, node_cfg, tmp_path, node_idx=7):
    return coord.submit_node_job_reporting(
        env_file=str(tmp_path / "node.env"), run_node_script="run_node.sh",
        slurm_cfg=node_cfg, iter_idx=3, node_idx=node_idx,
        log_dir=str(tmp_path), log=logging.getLogger("test_coord"), path_label="A")


def test_sacct_polls_the_cluster_sbatch_reported_when_unset(coord, monkeypatch, tmp_path):
    """No config/env cluster, but sbatch routed the job to 'other' (e.g. SBATCH_CLUSTERS)."""
    calls = []

    def fake_run(cmd, capture_output=True, text=True):
        calls.append(cmd)
        if cmd[0] == "sbatch":
            return subprocess.CompletedProcess(cmd, 0, stdout="777;other\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="777|COMPLETED\n", stderr="")

    monkeypatch.delenv("AFPATH_GPU_CLUSTER", raising=False)
    monkeypatch.setattr(coord.subprocess, "run", fake_run)
    monkeypatch.setattr(coord.time, "sleep", lambda s: None)
    node_cfg = coord.resolve_node_job_cfg(_config(None, None, None))
    jid, cluster = _submit_reporting(coord, node_cfg, tmp_path)
    assert (jid, cluster) == ("777", "other")
    assert not any(a.startswith("--cluster") for a in calls[0])
    coord.poll_jobs({7: jid}, coord.poll_cluster({7: cluster}), poll_interval=0,
                    log=logging.getLogger("test_coord"))
    assert calls[1][:2] == ["sacct", "--cluster=other"]


def test_unreported_cluster_falls_back_to_resolved(coord, recorder, monkeypatch, tmp_path):
    monkeypatch.setattr(coord.subprocess, "run", lambda cmd, capture_output=True, text=True:
                        subprocess.CompletedProcess(cmd, 0, stdout="778\n", stderr=""))
    jid, cluster = _submit_reporting(coord, coord.resolve_node_job_cfg(
        _config(None, "gpuclus", None)), tmp_path)
    assert (jid, cluster) == ("778", "gpuclus")
    jid, cluster = _submit_reporting(coord, coord.resolve_node_job_cfg(
        _config(None, None, None)), tmp_path)
    assert (jid, cluster) == ("778", None)


def test_submit_node_job_returns_only_the_job_id(coord, recorder, tmp_path):
    node_cfg = coord.resolve_node_job_cfg(_config(None, "gpuclus", None))
    assert coord.submit_node_job(env_file="e", run_node_script="r", slurm_cfg=node_cfg,
                                 iter_idx=1, node_idx=0, log_dir=str(tmp_path),
                                 log=logging.getLogger("t")) == "777"


def test_poll_cluster_single_and_mixed(coord):
    assert coord.poll_cluster({0: "a", 1: "a"}) == "a"
    assert coord.poll_cluster({0: None, 1: None}) is None
    with pytest.raises(RuntimeError, match="different clusters"):
        coord.poll_cluster({0: "a", 1: "b"})
