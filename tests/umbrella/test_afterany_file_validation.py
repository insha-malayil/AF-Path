"""US chains run the validator --dependency=afterany and decide success from output files.

setup_us.py / equil_images.py submit the validator with afterany, and each validator
must exit nonzero when a window's outputs are missing or incomplete. No jobs are submitted: subprocess.run is replaced by a fake sbatch, and the
rendered validate sbatch scripts are run with bash on tiny synthetic files.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from af_path.umbrella.us_prep import (
    render_us_sbatch_restart_validate,
    render_us_sbatch_validate,
)

ROOT = Path(__file__).resolve().parents[2]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test_afterany", ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_run(calls):
    def run(cmd, capture_output=True, text=True, check=True):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{900 + len(calls)};c\n", stderr="")
    return run


def _dep_flags(cmd):
    return [a for a in cmd if a.startswith("--dependency=")]


# ---------- submit side: dependency type ----------

def test_setup_us_restart_validate_is_afterany(tmp_path, monkeypatch):
    mod = _load("scripts/Umbrella_Sampling/prep/setup_us.py", "setup_us")
    us = tmp_path / "Free_Energy/Umbrella_Sampling/c1/us_production"
    us.mkdir(parents=True)
    (us / "image_000_us.restart.xsc").write_text("")
    monkeypatch.setattr(mod, "prepare_us_restart", lambda **kw: {
        "n_windows_prepared": 1, "target_ns": 1.0, "target_steps": 10,
        "per_image_last_step": {0: 5}, "us_restart_array_sbatch": "RA.sbatch",
        "us_restart_validate_sbatch": "RV.sbatch", "sbatch_account": None,
        "submit_marker": str(us / "SUBMITTED_us_restart_array")})
    calls = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_run(calls))
    monkeypatch.setattr(sys, "argv", ["setup_us.py", "--path-root", str(tmp_path),
                                      "--config", "c.yaml", "--case-name", "c1", "--restart"])
    assert mod.main() == 0
    assert calls[0] == ["sbatch", "--parsable", "RA.sbatch"]
    assert calls[1] == ["sbatch", "--parsable", "--dependency=afterany:901", "RV.sbatch"]


def test_no_afterok_in_us_submit_scripts():
    for rel in ("scripts/Umbrella_Sampling/prep/setup_us.py",
                "scripts/Umbrella_Sampling/prep/equil_images.py"):
        assert "--dependency=afterok" not in (ROOT / rel).read_text(), rel


# ---------- equil validator: validate_equil.py ----------

def _write_complete_equil(eq_dir, i, log_text="...\n[Partition 0][Node 0] End of program\n"):
    (eq_dir / "logs").mkdir(parents=True, exist_ok=True)
    for ext in (".coor", ".vel", ".xsc"):
        (eq_dir / f"image_{i:03d}_eq{ext}").write_text("x")
    (eq_dir / "logs" / f"image_{i:03d}_eq.log").write_text(log_text)


@pytest.fixture
def ve():
    return _load("scripts/Umbrella_Sampling/analyze/validate_equil.py", "validate_equil")


def test_equil_outputs_complete(tmp_path, ve):
    _write_complete_equil(tmp_path, 3)
    assert ve.namd_output_problems(tmp_path, 3) == ""


@pytest.mark.parametrize("breakage, expected", [
    (lambda d: (d / "image_003_eq.vel").unlink(), "missing:.vel"),
    (lambda d: (d / "image_003_eq.xsc").unlink(), "missing:.xsc"),
    (lambda d: (d / "image_003_eq.coor").write_text(""), "missing/empty:.coor"),
    (lambda d: (d / "logs/image_003_eq.log").unlink(), "missing-log"),
    (lambda d: (d / "logs/image_003_eq.log").write_text("Info: running\n"), "run-not-finished"),
    (lambda d: (d / "logs/image_003_eq.log").write_text("FATAL ERROR: x\nEnd of program\n"),
     "FATAL-in-log"),
])
def test_equil_outputs_incomplete(tmp_path, ve, breakage, expected):
    _write_complete_equil(tmp_path, 3)
    breakage(tmp_path)
    assert expected in ve.namd_output_problems(tmp_path, 3)


def _equil_case(tmp_path, monkeypatch, ve, n_images):
    case = tmp_path / "Free_Energy/Umbrella_Sampling/c1/inputs"
    eq = case / "images_equilibrated"
    spline = case / "images_spline"
    eq.mkdir(parents=True)
    spline.mkdir(parents=True)
    images = {}
    for i in range(n_images):
        (spline / f"image_{i:03d}_ca.pdb").write_text("")
        images[i] = {"cv_targets": [0.0], "node_psf": str(tmp_path / "n.psf"), "nearest_node": 0}
    (eq / "MANIFEST.yaml").write_text(__import__("yaml").safe_dump({"images": images}))
    monkeypatch.setattr(ve, "load_config", lambda p: {"cv": {"names": ["cv1"]}})
    monkeypatch.setattr(ve, "require_n_residues", lambda c: 10)
    measured = []

    def fake_measure(**kw):
        measured.append(kw["coor_path"])
        return [0.0], __import__("numpy").zeros((10, 3)), 0.1
    monkeypatch.setattr(ve, "measure_final_ca_and_cvs", fake_measure)
    monkeypatch.setattr(sys, "argv", ["validate_equil.py", "--path-root", str(tmp_path),
                                      "--config", "c.yaml", "--case-name", "c1"])
    return eq, measured


def test_validate_equil_main_passes_on_complete(tmp_path, monkeypatch, ve):
    eq, measured = _equil_case(tmp_path, monkeypatch, ve, 1)
    _write_complete_equil(eq, 0)
    assert ve.main() == 0
    assert len(measured) == 1


def test_validate_equil_main_fails_on_unfinished_run(tmp_path, monkeypatch, ve, capsys):
    # A crash after stage 1 leaves image_<i>_eq.coor on disk (NAMD writes it after
    # every minimize/run block) but the log never reaches "End of program" or the
    # last-stage marker.
    eq, measured = _equil_case(tmp_path, monkeypatch, ve, 1)
    _write_complete_equil(eq, 0, log_text="--- Stage 2: thermalize ---\n")
    assert ve.main() == 1
    assert measured == []
    assert "run-not-finished" in capsys.readouterr().err
    assert "incomplete NAMD output" in (eq / "validation/summary.txt").read_text()


def test_validate_equil_main_fails_on_zero_images(tmp_path, monkeypatch, ve):
    _equil_case(tmp_path, monkeypatch, ve, 0)
    assert ve.main() == 1


# NAMD 3.0.2 can segfault after a clean shutdown: the log ends right after the final
# velocity write, with no "End of program".
SEGFAULT_TAIL = ("WRITING EXTENDED SYSTEM TO OUTPUT FILE AT STEP 7500\n"
                 "WRITING COORDINATES TO OUTPUT FILE AT STEP 7500\n"
                 "CLOSING COORDINATE DCD FILE image_003_eq.dcd\n"
                 "WRITING VELOCITIES TO OUTPUT FILE AT STEP 7500\n")


@pytest.mark.parametrize("stage_marker", [
    "=== CV equilibration complete for image_003 ===",
    "=== Minimize + thermalize complete for image_003 ===",
])
def test_equil_post_shutdown_segfault_passes(tmp_path, ve, stage_marker):
    _write_complete_equil(tmp_path, 3, log_text=f"--- Stage 2 ---\n{stage_marker}\n{SEGFAULT_TAIL}")
    assert ve.namd_output_problems(tmp_path, 3) == ""


@pytest.mark.parametrize("log_text", [
    # marker printed, killed before NAMD's final output writes
    "=== CV equilibration complete for image_003 ===\nWRITING EXTENDED SYSTEM TO OUTPUT FILE\n",
    # a velocity write before the marker (restart writes say RESTART FILE; this is not the end)
    "WRITING VELOCITIES TO OUTPUT FILE AT STEP 5000\n--- Stage 2: thermalize ---\n",
    # another image's marker
    "=== CV equilibration complete for image_004 ===\n" + SEGFAULT_TAIL,
])
def test_equil_unfinished_logs_fail(tmp_path, ve, log_text):
    _write_complete_equil(tmp_path, 3, log_text=log_text)
    assert "run-not-finished" in ve.namd_output_problems(tmp_path, 3)


def test_equil_fatal_with_segfault_tail_fails(tmp_path, ve):
    _write_complete_equil(tmp_path, 3, log_text=(
        "FATAL ERROR: x\n=== CV equilibration complete for image_003 ===\n" + SEGFAULT_TAIL))
    assert "FATAL-in-log" in ve.namd_output_problems(tmp_path, 3)


def _age(paths, seconds):
    for f in paths:
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns - seconds * 10**9, st.st_mtime_ns - seconds * 10**9))


def _equil_files(d, i):
    return [d / f"image_{i:03d}_eq{e}" for e in (".coor", ".vel", ".xsc")] + [
        d / "logs" / f"image_{i:03d}_eq.log"]


def test_equil_stale_outputs_older_than_marker_fail(tmp_path, ve):
    from af_path.umbrella.submit_marker import read_submit_marker, write_submit_marker
    _write_complete_equil(tmp_path, 3)
    _age(_equil_files(tmp_path, 3), 3600)        # left by an earlier attempt
    write_submit_marker(tmp_path / "SUBMITTED_equil_array", [3])
    problems = ve.namd_output_problems(tmp_path, 3, read_submit_marker(tmp_path / "SUBMITTED_equil_array"))
    assert "stale:image_003_eq.coor" in problems and "stale:image_003_eq.log" in problems


def test_equil_fresh_outputs_and_unlisted_images_pass(tmp_path, ve):
    from af_path.umbrella.submit_marker import read_submit_marker, write_submit_marker
    marker = tmp_path / "SUBMITTED_equil_array"
    write_submit_marker(marker, [3])
    _age([marker], 3600)
    _write_complete_equil(tmp_path, 3)            # written by this attempt
    _write_complete_equil(tmp_path, 5)
    _age(_equil_files(tmp_path, 5), 7200)         # not resubmitted: not checked for age
    sub = read_submit_marker(marker)
    assert ve.namd_output_problems(tmp_path, 3, sub) == ""
    assert ve.namd_output_problems(tmp_path, 5, sub) == ""


def test_validate_equil_main_fails_on_stale_outputs(tmp_path, monkeypatch, ve, capsys):
    eq, measured = _equil_case(tmp_path, monkeypatch, ve, 1)
    _write_complete_equil(eq, 0)
    _age(_equil_files(eq, 0), 3600)
    (eq / "SUBMITTED_equil_array").write_text("0\n")
    assert ve.main() == 1
    assert measured == []
    assert "stale:" in capsys.readouterr().err


# ---------- submit side: marker is written before the array is submitted ----------

def _marker_checking_run(calls, marker, expected):
    def run(cmd, capture_output=True, text=True, check=True):
        if not calls:
            assert marker.read_text().split() == expected, "marker missing before sbatch"
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{900 + len(calls)};c\n", stderr="")
    return run


def test_equil_images_writes_marker_before_submit(tmp_path, monkeypatch):
    mod = _load("scripts/Umbrella_Sampling/prep/equil_images.py", "equil_images")
    spline = tmp_path / "Free_Energy/Umbrella_Sampling/c1/inputs/images_spline"
    spline.mkdir(parents=True)
    for i in range(3):
        (spline / f"image_{i:03d}_ca.pdb").write_text("")
    marker = tmp_path / "SUBMITTED_equil_array"
    monkeypatch.setattr(mod, "prepare_case", lambda **kw: {
        "manifest": "M", "array_sbatch": "A.sbatch", "validate_sbatch": "V.sbatch",
        "n_images_prepared": 2, "sbatch_account": None, "submit_marker": str(marker)})
    calls = []
    monkeypatch.setattr(mod.subprocess, "run", _marker_checking_run(calls, marker, ["0", "2"]))
    monkeypatch.setattr(sys, "argv", ["equil_images.py", "--path-root", str(tmp_path),
                                      "--config", "c.yaml", "--case-name", "c1",
                                      "--image-index", "0,2"])
    assert mod.main() == 0
    assert len(calls) == 2


@pytest.mark.parametrize("restart", [False, True])
def test_setup_us_writes_marker_before_submit(tmp_path, monkeypatch, restart):
    mod = _load("scripts/Umbrella_Sampling/prep/setup_us.py", "setup_us")
    case = tmp_path / "Free_Energy/Umbrella_Sampling/c1"
    (case / "inputs/images_equilibrated").mkdir(parents=True)
    (case / "inputs/images_equilibrated/image_000_eq.coor").write_text("")
    (case / "us_production").mkdir()
    (case / "us_production/image_000_us.restart.xsc").write_text("")
    marker = tmp_path / "MARK"
    common = {"sbatch_account": None, "submit_marker": str(marker), "n_windows_prepared": 1}
    monkeypatch.setattr(mod, "prepare_us_production", lambda **kw: {
        **common, "manifest": "M", "us_array_sbatch": "A.sbatch", "us_validate_sbatch": "V.sbatch",
        "total_steps_per_window": 1, "total_simulation_ns_per_window": 1})
    monkeypatch.setattr(mod, "prepare_us_restart", lambda **kw: {
        **common, "target_ns": 1.0, "target_steps": 10, "per_image_last_step": {0: 5},
        "us_restart_array_sbatch": "RA.sbatch", "us_restart_validate_sbatch": "RV.sbatch"})
    calls = []
    monkeypatch.setattr(mod.subprocess, "run", _marker_checking_run(calls, marker, ["0"]))
    monkeypatch.setattr(sys, "argv", ["setup_us.py", "--path-root", str(tmp_path), "--config",
                                      "c.yaml", "--case-name", "c1"] + (["--restart"] if restart else []))
    assert mod.main() == 0
    assert len(calls) == 2


# ---------- US production validators (rendered sbatch, run with bash) ----------

def _write_us_window(us, stem, log_text="=== US production complete for image ===\nEnd of program\n"):
    (us / "logs").mkdir(parents=True, exist_ok=True)
    for ext in (".coor", ".xsc", ".dcd"):
        (us / f"{stem}{ext}").write_text("x")
    (us / "logs" / f"{stem}.log").write_text(log_text)


def _run(script, env_extra=None):
    env = {**os.environ, **(env_extra or {})}
    return subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)


US_BREAKAGES = [
    (lambda us, s: (us / f"{s}.dcd").unlink(), "missing/empty:.dcd"),
    (lambda us, s: (us / f"{s}.xsc").unlink(), "missing:.xsc"),
    (lambda us, s: (us / f"{s}.coor").write_text(""), "missing/empty:.coor"),
    (lambda us, s: (us / "logs" / f"{s}.log").unlink(), "missing-log"),
    (lambda us, s: (us / "logs" / f"{s}.log").write_text("--- running ---\n"),
     "no-completion-marker"),
    (lambda us, s: (us / "logs" / f"{s}.log").write_text(
        "FATAL ERROR: x\n=== US production complete for image ===\n"), "FATAL-in-log"),
]


def _render_us_validate(tmp_path, n_images=2):
    us = tmp_path / "us_production"
    (us / "validation").mkdir(parents=True)
    script = tmp_path / "us_validate.sbatch"
    render_us_sbatch_validate(out_path=script, job_name="v", us_dir=str(us),
                              project_root=str(tmp_path), n_images=n_images)
    return us, script


def test_us_validate_passes_on_complete(tmp_path):
    us, script = _render_us_validate(tmp_path)
    for i in range(2):
        _write_us_window(us, f"image_{i:03d}_us")
    r = _run(script)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2/2 windows complete" in r.stdout


@pytest.mark.parametrize("breakage, expected", US_BREAKAGES)
def test_us_validate_fails_on_incomplete(tmp_path, breakage, expected):
    us, script = _render_us_validate(tmp_path)
    for i in range(2):
        _write_us_window(us, f"image_{i:03d}_us")
    breakage(us, "image_001_us")
    r = _run(script)
    assert r.returncode != 0
    assert "MISSING image 001" in r.stdout and expected in r.stdout
    assert "FAIL: 1/2 US windows incomplete" in r.stderr


US_SEGFAULT_LOG = ("=== US production complete for image_001 ===\n"
                   "WRITING EXTENDED SYSTEM TO OUTPUT FILE AT STEP 2500000\n"
                   "WRITING VELOCITIES TO OUTPUT FILE AT STEP 2500000\n")


def test_us_validate_accepts_post_shutdown_segfault(tmp_path):
    us, script = _render_us_validate(tmp_path)
    _write_us_window(us, "image_000_us")
    _write_us_window(us, "image_001_us", log_text=US_SEGFAULT_LOG)
    r = _run(script)
    assert r.returncode == 0, r.stdout + r.stderr


def test_us_validate_fails_when_killed_after_marker(tmp_path):
    us, script = _render_us_validate(tmp_path)
    _write_us_window(us, "image_000_us")
    _write_us_window(us, "image_001_us", log_text=(
        "WRITING VELOCITIES TO OUTPUT FILE AT STEP 0\n=== US production complete for image_001 ===\n"))
    r = _run(script)
    assert r.returncode != 0
    assert "MISSING image 001: run-not-finished" in r.stdout


def _us_files(us, stem):
    return [us / f"{stem}{e}" for e in (".coor", ".xsc", ".dcd")] + [us / "logs" / f"{stem}.log"]


def test_us_validate_fails_on_stale_outputs(tmp_path):
    us, script = _render_us_validate(tmp_path, n_images=3)
    for i in range(3):
        _write_us_window(us, f"image_{i:03d}_us")
    _age(_us_files(us, "image_002_us"), 3600)   # earlier attempt, resubmitted -> stale
    _age(_us_files(us, "image_001_us"), 3600)   # earlier attempt, not resubmitted -> fine
    marker = us / "SUBMITTED_us_array"
    marker.write_text("0 2\n")
    _age([marker], 60)
    r = _run(script)
    assert r.returncode != 0, r.stdout
    assert "MISSING image 002: stale:image_002_us.coor stale:image_002_us.xsc" in r.stdout
    assert "MISSING image 000" not in r.stdout and "MISSING image 001" not in r.stdout
    assert "FAIL: 1/3 US windows incomplete" in r.stderr


def test_us_validate_without_marker_notes_it(tmp_path):
    us, script = _render_us_validate(tmp_path)
    for i in range(2):
        _write_us_window(us, f"image_{i:03d}_us")
    r = _run(script)
    assert r.returncode == 0 and "NOTE: no submission marker" in r.stdout


def test_us_validate_fails_on_zero_windows(tmp_path):
    us, script = _render_us_validate(tmp_path, n_images=0)
    r = _run(script)
    assert r.returncode != 0
    assert "FAIL: 0 US windows to check" in r.stderr


def _render_restart_validate(tmp_path, indices=(0, 7)):
    us = tmp_path / "us_production"
    (us / "validation").mkdir(parents=True)
    script = tmp_path / "us_restart_validate.sbatch"
    render_us_sbatch_restart_validate(
        out_path=script, job_name="rv", us_dir=str(us), project_root=str(tmp_path),
        path_root=str(tmp_path), case_name="c1", image_indices=list(indices), target_steps=100)
    marker = tmp_path / "merge_called"
    stub = tmp_path / "fake_python.sh"
    stub.write_text(f'#!/bin/bash\necho "$@" > {marker}\n')
    stub.chmod(0o755)
    return us, script, marker, {"AFPATH_PYTHON": str(stub)}


def test_restart_validate_merges_when_complete(tmp_path):
    us, script, marker, env = _render_restart_validate(tmp_path)
    for i in (0, 7):
        _write_us_window(us, f"image_{i:03d}_us_part2")
    r = _run(script, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert marker.exists()
    assert "--image-index 0,7" in marker.read_text()
    assert "--target-step 100" in marker.read_text()


@pytest.mark.parametrize("breakage, expected", US_BREAKAGES)
def test_restart_validate_fails_and_skips_merge(tmp_path, breakage, expected):
    us, script, marker, env = _render_restart_validate(tmp_path)
    for i in (0, 7):
        _write_us_window(us, f"image_{i:03d}_us_part2")
    breakage(us, "image_007_us_part2")
    r = _run(script, env)
    assert r.returncode != 0
    assert "MISSING image 7" in r.stdout and expected in r.stdout
    assert "merge NOT run" in r.stderr
    assert not marker.exists()


def test_restart_validate_fails_on_stale_part2_and_skips_merge(tmp_path):
    us, script, marker, env = _render_restart_validate(tmp_path)
    for i in (0, 7):
        _write_us_window(us, f"image_{i:03d}_us_part2")
    _age(_us_files(us, "image_007_us_part2"), 3600)
    (us / "SUBMITTED_us_restart_array").write_text("0 7\n")
    _age([us / "SUBMITTED_us_restart_array"], 60)
    r = _run(script, env)
    assert r.returncode != 0
    assert "MISSING image 7: stale:image_007_us_part2.coor" in r.stdout
    assert "merge NOT run" in r.stderr
    assert not marker.exists()


def test_restart_validate_fails_on_zero_windows(tmp_path):
    us, script, marker, env = _render_restart_validate(tmp_path, indices=())
    r = _run(script, env)
    assert r.returncode != 0
    assert "merge NOT run" in r.stderr
    assert not marker.exists()
