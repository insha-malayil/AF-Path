"""Tests for the ColabFold sbatch coordinator with a fake sbatch/sacct (no jobs submitted)."""
import os
import subprocess

import pytest

import af_path.utils.colabfold_coordinator as cc


class _FakeSlurm:
    """Replaces subprocess.run: sbatch hands out job ids, sacct answers from `plan`."""

    def __init__(self, plan, sacct_ok=lambda poll: True, sbatch_fail_on=(), reply_cluster=None):
        self.plan = plan            # plan(job_index, poll) -> state or None
        # Like real sbatch, ";<cluster>" is printed only when the job went to a named
        # cluster: the --cluster flag, or `reply_cluster` (e.g. routed by SBATCH_CLUSTERS).
        self.reply_cluster = reply_cluster
        self.sacct_ok = sacct_ok
        self.sbatch_fail_on = set(sbatch_fail_on)  # sbatch call indices that fail
        self.sbatch_cmds = []
        self.sacct_cmds = []
        self.polls = 0
        self._index = {}

    def __call__(self, cmd, capture_output=True, text=True, check=False):
        if cmd[0] == "sbatch":
            n = len(self.sbatch_cmds)
            self.sbatch_cmds.append(cmd)
            if n in self.sbatch_fail_on:
                raise subprocess.CalledProcessError(1, cmd, output="", stderr="sbatch: error")
            jid = str(500 + n)
            self._index[jid] = n
            flag = [a.split("=", 1)[1] for a in cmd if a.startswith("--cluster=")]
            cluster = self.reply_cluster or (flag[0] if flag else None)
            out = f"{jid};{cluster}\n" if cluster else f"{jid}\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        self.polls += 1
        self.sacct_cmds.append(cmd)
        if self.polls > 50:
            raise AssertionError("coordinator is still polling (hang)")
        if not self.sacct_ok(self.polls):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="sacct: error")
        ids = cmd[cmd.index("-j") + 1].split(",")
        lines = [f"{j}|{self.plan(self._index[j], self.polls)}" for j in ids
                 if self.plan(self._index[j], self.polls) is not None]
        return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(lines) + "\n", stderr="")


@pytest.fixture
def slurm(monkeypatch):
    # Site variables are read at call time; start every test from an unset environment.
    monkeypatch.delenv("AFPATH_GPU_CLUSTER", raising=False)
    monkeypatch.delenv("AFPATH_GPU_PARTITION", raising=False)

    def install(plan, **kw):
        fake = _FakeSlurm(plan, **kw)
        monkeypatch.setattr(cc.subprocess, "run", fake)
        monkeypatch.setattr(cc.time, "sleep", lambda s: None)
        return fake
    return install


DIRS = ["/p/node_01_1/shuffle_01", "/p/node_02_2/shuffle_01"]


def test_script_path_is_absolute_and_exists():
    assert os.path.isabs(cc.per_node_script())
    assert os.path.isfile(cc.per_node_script())


def test_script_path_comes_from_the_resolved_project_root():
    from af_path.utils.config import resolve_project_root
    expected = resolve_project_root() / "scripts/Node_Preparation/slurm/per_node_colabfold.sh"
    assert cc.per_node_script() == str(expected)


def test_per_node_script_override_is_used_for_sbatch(slurm, monkeypatch, tmp_path):
    fake = slurm(lambda j, p: "COMPLETED")
    custom = tmp_path / "per_node_other.sh"
    custom.write_text("#!/bin/bash\n")
    monkeypatch.setattr(cc, "PER_NODE_SCRIPT", str(custom))
    assert cc.per_node_script() == str(custom)
    cc.submit_and_wait(DIRS, 5, 1, 3)
    assert all(cmd[2] == str(custom) for cmd in fake.sbatch_cmds)
    monkeypatch.setattr(cc, "PER_NODE_SCRIPT", None)
    assert cc.per_node_script().endswith("scripts/Node_Preparation/slurm/per_node_colabfold.sh")


def test_missing_script_raises_before_submitting(slurm, monkeypatch, tmp_path):
    fake = slurm(lambda j, p: "COMPLETED")
    monkeypatch.setattr(cc, "per_node_script", lambda: str(tmp_path / "missing.sh"))
    with pytest.raises(FileNotFoundError, match="missing.sh"):
        cc.submit_and_wait(DIRS, 5, 1, 3)
    assert fake.sbatch_cmds == []


def test_all_complete_returns_one_seed_per_dir(slurm):
    fake = slurm(lambda j, p: "RUNNING" if p < 2 else "COMPLETED")
    seeds = cc.submit_and_wait(DIRS, 5, 1, 3)
    assert len(seeds) == 2 and len(fake.sbatch_cmds) == 2
    # no site variables set: no cluster/partition flags, script right after --parsable
    assert fake.sbatch_cmds[0][2] == cc.per_node_script()
    assert not any(a.startswith(("--cluster", "--partition", "--account"))
                   for cmd in fake.sbatch_cmds + fake.sacct_cmds for a in cmd)


def test_gpu_cluster_env_goes_to_both_sbatch_and_sacct(slurm, monkeypatch):
    fake = slurm(lambda j, p: "COMPLETED")
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "gpuclus")
    monkeypatch.setenv("AFPATH_GPU_PARTITION", "gpupart")
    cc.submit_and_wait(DIRS, 5, 1, 3)
    for cmd in fake.sbatch_cmds:
        assert cmd[2:4] == ["--cluster=gpuclus", "--partition=gpupart"]
        assert cmd[4] == cc.per_node_script()
    assert all("--cluster=gpuclus" in cmd for cmd in fake.sacct_cmds)
    assert not any("--partition" in a for cmd in fake.sacct_cmds for a in cmd)


def test_sacct_polls_the_cluster_sbatch_reported(slurm):
    # No AFPATH_GPU_CLUSTER, but sbatch routed the job elsewhere (e.g. SBATCH_CLUSTERS):
    # sacct must query that cluster, not the local one.
    fake = slurm(lambda j, p: "COMPLETED", reply_cluster="other")
    cc.submit_and_wait(DIRS, 5, 1, 3)
    assert not any(a.startswith("--cluster") for cmd in fake.sbatch_cmds for a in cmd)
    assert fake.sacct_cmds and all(cmd[1] == "--cluster=other" for cmd in fake.sacct_cmds)


def test_reported_cluster_wins_over_resolved_for_sacct(slurm, monkeypatch):
    fake = slurm(lambda j, p: "COMPLETED", reply_cluster="other")
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", "gpuclus")
    cc.submit_and_wait(DIRS, 5, 1, 3)
    assert all("--cluster=gpuclus" in cmd for cmd in fake.sbatch_cmds)
    assert all(cmd[1] == "--cluster=other" for cmd in fake.sacct_cmds)


def test_retry_is_polled_on_its_own_reported_cluster(slurm):
    fake = slurm(lambda j, p: "FAILED" if j == 0 else "COMPLETED", reply_cluster="other")
    cc.submit_and_wait(DIRS, 5, 1, 3)
    assert len(fake.sbatch_cmds) == 3
    assert all(cmd[1] == "--cluster=other" for cmd in fake.sacct_cmds)


@pytest.mark.parametrize("value", ["", "  ", "None", "null"])
def test_empty_or_none_gpu_cluster_env_gives_no_flag(slurm, monkeypatch, value):
    fake = slurm(lambda j, p: "COMPLETED")
    monkeypatch.setenv("AFPATH_GPU_CLUSTER", value)
    cc.submit_and_wait(DIRS, 5, 1, 3)
    for cmd in fake.sbatch_cmds + fake.sacct_cmds:
        assert not any("--cluster" in a or "None" in a for a in cmd)


def test_initial_sbatch_failure_is_raised(slurm):
    fake = slurm(lambda j, p: "COMPLETED", sbatch_fail_on=(1,))
    with pytest.raises(subprocess.CalledProcessError):
        cc.submit_and_wait(DIRS, 5, 1, 3)
    assert fake.polls == 0


@pytest.mark.parametrize("state", ["PREEMPTED", "DEADLINE", "REVOKED"])
def test_preempted_deadline_revoked_are_retried_then_fail(slurm, state):
    fake = slurm(lambda j, p: state if j in (0, 2) else "COMPLETED")
    with pytest.raises(RuntimeError, match=state):
        cc.submit_and_wait(DIRS, 5, 1, 3, max_retries=1)
    assert len(fake.sbatch_cmds) == 3  # 2 originals + 1 retry of the first dir


def test_preempted_job_retry_can_succeed(slurm):
    fake = slurm(lambda j, p: "PREEMPTED" if j == 0 else "COMPLETED")
    seeds = cc.submit_and_wait(DIRS, 5, 1, 3, max_retries=2)
    assert len(seeds) == 2 and len(fake.sbatch_cmds) == 3


def test_failed_retry_submission_is_a_final_failure(slurm):
    fake = slurm(lambda j, p: "NODE_FAIL" if j == 0 else "COMPLETED", sbatch_fail_on=(2,))
    with pytest.raises(RuntimeError, match=f"{DIRS[0]}=sbatch_retry_failed:NODE_FAIL"):
        cc.submit_and_wait(DIRS, 5, 1, 3)
    assert len(fake.sbatch_cmds) == 3


def test_cancelled_by_user_state_keeps_the_first_word(slurm):
    slurm(lambda j, p: "CANCELLED by 12345" if j == 1 else "COMPLETED")
    with pytest.raises(RuntimeError, match=f"{DIRS[1]}=CANCELLED$"):
        cc.submit_and_wait(DIRS, 5, 1, 3, max_retries=0)


def test_sacct_failing_repeatedly_raises_instead_of_hanging(slurm):
    fake = slurm(lambda j, p: "COMPLETED", sacct_ok=lambda poll: False)
    with pytest.raises(RuntimeError, match="sacct failed 10 times in a row"):
        cc.submit_and_wait(DIRS, 5, 1, 3)
    assert fake.polls == cc.MAX_CONSECUTIVE_SACCT_FAILURES


def test_sacct_failure_counter_resets_after_success(slurm):
    # 9 failures, 1 success, 9 failures, then success with jobs complete
    ok = lambda poll: poll in (10, 20)
    fake = slurm(lambda j, p: "RUNNING" if p < 20 else "COMPLETED", sacct_ok=ok)
    assert len(cc.submit_and_wait(DIRS, 5, 1, 3)) == 2
    assert fake.polls == 20


def test_seed_log_is_appended_with_one_header(slurm, tmp_path):
    slurm(lambda j, p: "COMPLETED")
    log = tmp_path / "predictions" / "random_seeds.tsv"
    cc.submit_and_wait(DIRS[:1], 5, 1, 3, seed_log_path=str(log))
    cc.submit_and_wait(DIRS[1:], 5, 1, 3, seed_log_path=str(log))
    lines = log.read_text().splitlines()
    assert lines[0] == "pred_dir\tjob_id\trandom_seed"
    assert len(lines) == 3 and lines.count(lines[0]) == 1
    assert [line.split("\t")[0] for line in lines[1:]] == DIRS


def test_seed_log_has_a_row_for_every_submission_including_retries(slurm, tmp_path):
    fake = slurm(lambda j, p: "FAILED" if j == 0 else "COMPLETED")
    log = tmp_path / "random_seeds.tsv"
    seeds = cc.submit_and_wait(DIRS, 5, 1, 3, seed_log_path=str(log))
    rows = [line.split("\t") for line in log.read_text().splitlines()[1:]]
    assert [r[:2] for r in rows] == [[DIRS[0], "500"], [DIRS[1], "501"], [DIRS[0], "502"]]
    assert [int(r[2]) for r in rows[:2]] == seeds
    assert rows[2][2] == fake.sbatch_cmds[2][-1]  # the retry's seed


def test_seed_log_bare_filename(slurm, tmp_path, monkeypatch):
    slurm(lambda j, p: "COMPLETED")
    monkeypatch.chdir(tmp_path)
    cc.submit_and_wait(DIRS, 5, 1, 3, seed_log_path="random_seeds.tsv")
    assert (tmp_path / "random_seeds.tsv").is_file()
