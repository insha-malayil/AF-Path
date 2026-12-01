"""Rendered US/equil sbatch scripts: site lines only when set, no site values baked in."""
import shutil
import subprocess

import pytest

from af_path.umbrella import image_prep, us_prep

SITE_PREFIXES = ("#SBATCH --cluster", "#SBATCH --partition", "#SBATCH --account")


def _render_all(tmp_path, **site):
    common = dict(manifest_path=str(tmp_path / "M.yaml"), namd_template=str(tmp_path / "t.namd"),
                  struct_dir=str(tmp_path), toppar_dir=str(tmp_path))
    out = {}
    out["us_array"] = tmp_path / "us_array.sbatch"
    us_prep.render_us_sbatch_array(out["us_array"], "j", "0,1", str(tmp_path), str(tmp_path),
                                   total_steps=10, **common, **site)
    out["us_validate"] = tmp_path / "us_validate.sbatch"
    us_prep.render_us_sbatch_validate(out["us_validate"], "j", str(tmp_path), str(tmp_path), 2, **site)
    out["us_restart"] = tmp_path / "us_restart.sbatch"
    us_prep.render_us_sbatch_restart_array(out["us_restart"], "j", "0,1", str(tmp_path),
                                           target_steps=20, equil_dir=str(tmp_path), **common, **site)
    out["us_restart_validate"] = tmp_path / "us_restart_validate.sbatch"
    us_prep.render_us_sbatch_restart_validate(out["us_restart_validate"], "j", str(tmp_path),
                                              str(tmp_path), str(tmp_path), "run1", [0, 1], 20, **site)
    out["equil_array"] = tmp_path / "equil_array.sbatch"
    image_prep.render_sbatch_array_script(out["equil_array"], "j", "0,1", str(tmp_path),
                                          cv_bias_names=["restraint_a"], cart_bias_name="r",
                                          k_cv=1.0, k_cart=1.0, **common, **site)
    out["equil_validate"] = tmp_path / "equil_validate.sbatch"
    image_prep.render_sbatch_validate_script(out["equil_validate"], "j", "v.py", str(tmp_path),
                                             "c.yaml", "run1", str(tmp_path), **site)
    return {k: v.read_text() for k, v in out.items()}


@pytest.mark.parametrize("site", [{}, {"cluster": None, "partition": None, "account": None},
                                  {"cluster": "", "partition": "None", "account": "null"}])
def test_no_site_lines_when_unset(tmp_path, site):
    for name, text in _render_all(tmp_path, **site).items():
        lines = text.splitlines()
        assert not any(l.startswith(SITE_PREFIXES) for l in lines), name
        assert "=None" not in text and "=null" not in text, name   # (/dev/null is legitimate)
        assert lines[1].startswith("#SBATCH --job-name=") and lines[2].startswith("#SBATCH --nodes="), name


def test_site_lines_follow_the_job_name(tmp_path):
    texts = _render_all(tmp_path, cluster="gpuclus", partition="gpupart")
    for name, text in texts.items():
        lines = text.splitlines()
        assert lines[2:5] == ["#SBATCH --cluster=gpuclus", "#SBATCH --partition=gpupart",
                              "#SBATCH --nodes=1"], name
        assert "--account" not in text, name


def test_no_site_values_or_absolute_binaries(tmp_path):
    for name, text in _render_all(tmp_path).items():
        for bad in ("#SBATCH --account", "#SBATCH --cluster", "#SBATCH --partition",
                    "module load", "NAMD=/"):
            assert bad not in text, (name, bad)
    texts = _render_all(tmp_path)
    for name in ("us_array", "us_restart", "equil_array"):
        assert "\nNAMD=${AFPATH_NAMD:-namd3}\n" in texts[name]
        assert 'if [ -n "${AFPATH_SITE_SETUP:-}" ]; then source "$AFPATH_SITE_SETUP" namd; fi' in texts[name]
        assert 'NODE_IDX=$("${AFPATH_PYTHON:-python3}" -c' in texts[name]
    assert '"${AFPATH_PYTHON:-python3}" v.py' in texts["equil_validate"]
    assert '"${AFPATH_PYTHON:-python3}" ' in texts["us_restart_validate"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_rendered_scripts_are_valid_bash(tmp_path):
    _render_all(tmp_path, cluster="gpuclus", partition="gpupart")
    for f in tmp_path.glob("*.sbatch"):
        r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, (f.name, r.stderr)
