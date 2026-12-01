"""default_n_jobs: an explicit value wins, else $SLURM_CPUS_PER_TASK, else 4."""
import pytest

from af_path.utils.structure_analysis import StructureAnalyzer, default_n_jobs


def test_explicit_value_wins(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    assert default_n_jobs(2) == 2
    assert default_n_jobs(-1) == -1


def test_slurm_allocation_when_unset(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    assert default_n_jobs(None) == 16


def test_four_outside_slurm(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    assert default_n_jobs(None) == 4
    assert default_n_jobs() == 4


@pytest.mark.parametrize("n_jobs, env, expected", [(None, "3", 3), (None, None, 4), (2, "3", 2)])
def test_process_pdbs_parallel_uses_the_same_rule(monkeypatch, n_jobs, env, expected):
    import af_path.utils.structure_analysis as sa
    if env is None:
        monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    else:
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", env)
    seen = {}

    class _Parallel:
        def __init__(self, n_jobs):
            seen["n_jobs"] = n_jobs

        def __call__(self, tasks):
            return list(tasks)
    monkeypatch.setattr(sa, "Parallel", _Parallel)
    monkeypatch.setattr(sa, "delayed", lambda f: lambda p: (str(p), None))
    assert StructureAnalyzer().process_pdbs_parallel([], [], {}, n_jobs=n_jobs) == {}
    assert seen["n_jobs"] == expected
