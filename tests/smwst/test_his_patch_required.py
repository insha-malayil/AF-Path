"""prep.his_patch_resids is REQUIRED: a missing or null key stops the build with a clear message.

HIS protonation has no default, so neither 01_run_build_all.sh nor
propagation_prep.py may fall back to "every HIS is HSD" when the key is absent.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "scripts/SMwST/prep/01_run_build_all.sh"

CASES = [
    ("prep:\n  his_patch_resids: null\n", None),
    ("prep:\n  solvate_padding: 15\n", None),
    ("x: 1\n", None),
    ("prep:\n  his_patch_resids: 126\n", None),
    ("prep:\n  his_patch_resids: []\n", ""),
    ("prep:\n  his_patch_resids: [126, 134, 172]\n", "126 134 172"),
]


def _his_block():
    lines = BUILD_SH.read_text().splitlines()
    start = next(k for k, s in enumerate(lines) if s.startswith("HIS_RESIDS=$($PYTHON -c '"))
    end = next(k for k in range(start, len(lines)) if lines[k] == "' \"$CONFIG\")")
    return "\n".join(lines[start:end + 1])


@pytest.mark.parametrize("yaml_text, expected", CASES)
def test_build_all_his_block(tmp_path, yaml_text, expected):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml_text)
    script = (f"set -euo pipefail\nPYTHON={sys.executable}\nCONFIG={cfg}\n{_his_block()}\n"
              'echo "HIS=[$HIS_RESIDS]"\n')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    if expected is None:
        assert r.returncode != 0
        assert "ERROR: prep.his_patch_resids" in r.stderr
        assert "Traceback" not in r.stderr
        assert "HIS=" not in r.stdout
    else:
        assert r.returncode == 0, r.stderr
        assert f"HIS=[{expected}]" in r.stdout


@pytest.fixture(scope="module")
def prop():
    spec = importlib.util.spec_from_file_location(
        "propagation_prep_under_test", ROOT / "scripts/SMwST/prep/propagation_prep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("yaml_text, expected", CASES)
def test_propagation_prep_his(prop, yaml_text, expected):
    import yaml
    cfg = yaml.safe_load(yaml_text)
    if expected is None:
        with pytest.raises(SystemExit) as e:
            prop.his_patch_resids(cfg)
        assert "prep.his_patch_resids" in str(e.value)
    else:
        assert " ".join(str(r) for r in prop.his_patch_resids(cfg)) == expected
