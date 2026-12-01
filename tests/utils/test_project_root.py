"""resolve_project_root: checkout, AFPATH_ROOT and working-directory lookup."""
from pathlib import Path

import pytest

from af_path.utils import config as cfg

ROOT = Path(__file__).resolve().parents[2]


def _fake_checkout(path: Path, name: str = "af_path") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "0"\n')
    return path


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """Pretend af_path was installed non-editable into a site-packages folder."""
    site = tmp_path / "env/lib/site-packages/af_path/utils"
    site.mkdir(parents=True)
    monkeypatch.setattr(cfg, "__file__", str(site / "config.py"))
    monkeypatch.delenv("AFPATH_ROOT", raising=False)
    return tmp_path


def test_checkout_found_from_source_location(monkeypatch):
    monkeypatch.delenv("AFPATH_ROOT", raising=False)
    assert cfg.resolve_project_root() == ROOT


def test_installed_uses_afpath_root(installed, monkeypatch):
    repo = _fake_checkout(installed / "clone")
    monkeypatch.setenv("AFPATH_ROOT", str(repo))
    assert cfg.resolve_project_root() == repo.resolve()


def test_installed_bad_afpath_root_is_an_error(installed, monkeypatch):
    monkeypatch.setenv("AFPATH_ROOT", str(installed / "nowhere"))
    with pytest.raises(RuntimeError, match="AFPATH_ROOT"):
        cfg.resolve_project_root()


def test_installed_uses_working_directory(installed, monkeypatch):
    repo = _fake_checkout(installed / "clone")
    (repo / "configs").mkdir()
    monkeypatch.chdir(repo / "configs")
    assert cfg.resolve_project_root() == repo.resolve()


def test_other_projects_pyproject_is_ignored(installed, monkeypatch):
    other = _fake_checkout(installed / "other", name="something_else")
    monkeypatch.chdir(other)
    with pytest.raises(RuntimeError, match="AFPATH_ROOT"):
        cfg.resolve_project_root()
