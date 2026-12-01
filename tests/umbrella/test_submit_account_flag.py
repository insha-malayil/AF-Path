"""setup_us.py / equil_images.py: a non-null slurm.account is passed as an sbatch CLI flag.

An exported SBATCH_ACCOUNT overrides the rendered `#SBATCH --account` line, so the config
value must be on the command line to win. A null account gives no flag (argv unchanged).
No jobs are submitted: prepare_* and subprocess.run are replaced.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test", ROOT / "scripts/Umbrella_Sampling/prep" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_run(calls):
    def run(cmd, capture_output=True, text=True, check=True):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{900 + len(calls)};gpuclus\n", stderr="")
    return run


@pytest.mark.parametrize("account, expected", [(None, []), ("ACCT1", ["--account=ACCT1"])])
def test_equil_images_account_flag(tmp_path, monkeypatch, account, expected):
    mod = _load("equil_images")
    (tmp_path / "Free_Energy/Umbrella_Sampling/c1/inputs/images_spline").mkdir(parents=True)
    (tmp_path / "Free_Energy/Umbrella_Sampling/c1/inputs/images_spline/image_000_ca.pdb").write_text("")
    monkeypatch.setattr(mod, "prepare_case", lambda **kw: {
        "manifest": "M", "array_sbatch": "A.sbatch", "validate_sbatch": "V.sbatch",
        "n_images_prepared": 1, "sbatch_account": account,
        "submit_marker": str(tmp_path / "MARK")})
    calls = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(sys, "argv", ["equil_images.py", "--path-root", str(tmp_path),
                                      "--config", "c.yaml", "--case-name", "c1"])
    assert mod.main() == 0
    assert calls[0] == ["sbatch", "--parsable", *expected, "A.sbatch"]
    assert calls[1] == ["sbatch", "--parsable", *expected, "--dependency=afterany:901", "V.sbatch"]


@pytest.mark.parametrize("account, expected", [(None, []), ("ACCT1", ["--account=ACCT1"])])
def test_setup_us_account_flag(tmp_path, monkeypatch, account, expected):
    mod = _load("setup_us")
    eq = tmp_path / "Free_Energy/Umbrella_Sampling/c1/inputs/images_equilibrated"
    eq.mkdir(parents=True)
    (eq / "image_000_eq.coor").write_text("")
    monkeypatch.setattr(mod, "prepare_us_production", lambda **kw: {
        "manifest": "M", "us_array_sbatch": "A.sbatch", "us_validate_sbatch": "V.sbatch",
        "n_windows_prepared": 1, "total_steps_per_window": 1,
        "total_simulation_ns_per_window": 1, "sbatch_account": account,
        "submit_marker": str(tmp_path / "MARK")})
    calls = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(sys, "argv", ["setup_us.py", "--path-root", str(tmp_path),
                                      "--config", "c.yaml", "--case-name", "c1"])
    assert mod.main() == 0
    assert calls[0] == ["sbatch", "--parsable", *expected, "A.sbatch"]
    assert calls[1] == ["sbatch", "--parsable", *expected, "--dependency=afterany:901", "V.sbatch"]


def test_setup_us_no_submit_hint_includes_account(tmp_path, monkeypatch, capsys):
    mod = _load("setup_us")
    eq = tmp_path / "Free_Energy/Umbrella_Sampling/c1/inputs/images_equilibrated"
    eq.mkdir(parents=True)
    (eq / "image_000_eq.coor").write_text("")
    monkeypatch.setattr(mod, "prepare_us_production", lambda **kw: {
        "manifest": "M", "us_array_sbatch": "A.sbatch", "us_validate_sbatch": "V.sbatch",
        "n_windows_prepared": 1, "total_steps_per_window": 1,
        "total_simulation_ns_per_window": 1, "sbatch_account": "ACCT1",
        "submit_marker": str(tmp_path / "MARK")})
    monkeypatch.setattr(sys, "argv", ["setup_us.py", "--path-root", str(tmp_path), "--config",
                                      "c.yaml", "--case-name", "c1", "--no-submit"])
    assert mod.main() == 0
    assert "sbatch --account=ACCT1 A.sbatch" in capsys.readouterr().out
