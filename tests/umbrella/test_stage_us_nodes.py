"""scripts/Umbrella_Sampling/prep/stage_us_nodes.py: SMwST/inputs/nodes -> US inputs/nodes."""
import importlib.util
import os
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
N = 3


@pytest.fixture(scope="module")
def us():
    spec = importlib.util.spec_from_file_location(
        "stage_us_nodes_under_test", ROOT / "scripts/Umbrella_Sampling/prep/stage_us_nodes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def path_root(tmp_path):
    root = tmp_path / "Path_X"
    src = root / "SMwST/inputs/nodes"
    src.mkdir(parents=True)
    for i in range(N + 1):                      # one extra node that must not be copied
        for ext in ("psf", "pdb"):
            (src / f"node_{i:02d}_ion.{ext}").write_text(f"{i} {ext}\n")
    (src / "node_00_cveq.coor").write_text("not a US input\n")
    return root


def _dest(root):
    return root / "Free_Energy/Umbrella_Sampling/inputs/nodes"


def test_copy_is_byte_identical_and_limited_to_num_images(us, path_root):
    assert us.stage_us_nodes(path_root, N) == "copied"
    dest = _dest(path_root)
    assert not dest.is_symlink()
    assert sorted(p.name for p in dest.iterdir()) == sorted(us.node_files(N))
    assert len(us.node_files(N)) == 2 * N
    for name in us.node_files(N):
        assert (dest / name).read_bytes() == (path_root / "SMwST/inputs/nodes" / name).read_bytes()


def test_existing_target_is_left_alone(us, path_root, tmp_path, capsys):
    dest = _dest(path_root)
    dest.mkdir(parents=True)
    (dest / "node_00_ion.pdb").write_text("refreshed\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"smwst": {"num_images": N}}))
    assert us.main([str(path_root), str(cfg)]) == 0
    assert "already exists" in capsys.readouterr().out
    assert sorted(p.name for p in dest.iterdir()) == ["node_00_ion.pdb"]
    assert (dest / "node_00_ion.pdb").read_text() == "refreshed\n"


def test_existing_symlink_is_left_alone(us, path_root, tmp_path):
    dest = _dest(path_root)
    dest.parent.mkdir(parents=True)
    os.symlink(tmp_path / "does_not_exist", dest)        # even a dangling link counts
    assert us.stage_us_nodes(path_root, N) == "exists"
    assert os.readlink(dest) == str(tmp_path / "does_not_exist")


def test_link(us, path_root, tmp_path, capsys):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"smwst": {"num_images": N}}))
    assert us.main([str(path_root), str(cfg), "--link"]) == 0
    assert "WARNING" in capsys.readouterr().out
    dest = _dest(path_root)
    assert dest.is_symlink()
    assert Path(os.readlink(dest)) == (path_root / "SMwST/inputs/nodes").resolve()


def test_missing_source_writes_nothing(us, path_root, tmp_path):
    (path_root / "SMwST/inputs/nodes/node_01_ion.psf").unlink()
    with pytest.raises(FileNotFoundError, match="node_01_ion.psf"):
        us.stage_us_nodes(path_root, N)
    assert not _dest(path_root).exists()
    assert not _dest(path_root).parent.exists()


def test_dry_run_writes_nothing(us, path_root, tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"smwst": {"num_images": N}}))
    assert us.main([str(path_root), str(cfg), "--dry-run"]) == 0
    assert us.main([str(path_root), str(cfg), "--dry-run", "--link"]) == 0
    assert not _dest(path_root).exists() and not _dest(path_root).is_symlink()
