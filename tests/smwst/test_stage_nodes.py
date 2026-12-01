"""scripts/SMwST/prep/00_stage_nodes.py: selected nodes -> SMwST/inputs/structures/node_NN.pdb.

Tiny synthetic PDBs (one CA atom each, distinct per node) in the layout node selection
writes (selection_pipeline.py: endpoint_A_start.pdb, node_NN.pdb, endpoint_B_end.pdb,
nodes.csv). The holo-route tests (--graft-ligand) use 4-CA nodes and a reference holo PDB
with a one-atom ligand.
"""
import importlib.util
import shutil
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def stage():
    spec = importlib.util.spec_from_file_location(
        "stage_nodes_under_test", ROOT / "scripts/SMwST/prep/00_stage_nodes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pdb(x: float) -> str:
    return (f"ATOM      1  CA  ALA A   1    {x:8.3f}{0.0:8.3f}{0.0:8.3f}"
            f"{1.00:6.2f}{0.00:6.2f}      PROT\nEND\n")


def _selected_nodes(root: Path, n_total: int, with_csv: bool = True) -> Path:
    sel = root / "selected_nodes"
    st = sel / "structures"
    st.mkdir(parents=True)
    names = ["endpoint_A_start.pdb"] + [f"node_{i:02d}.pdb" for i in range(1, n_total - 1)] \
        + ["endpoint_B_end.pdb"]
    for i, name in enumerate(names):
        (st / name).write_text(_pdb(float(i)))
    if with_csv:
        rows = ["node_idx,node_label,PDB,pdb_dest,source_cluster,plddt"]
        rows += [f"{i},n{i},/src/{i}.pdb,{name},c,90.0" for i, name in enumerate(names)]
        (sel / "nodes.csv").write_text("\n".join(rows) + "\n")
    return sel


@pytest.mark.parametrize("with_csv", [True, False])
def test_mapping_and_byte_identical_copy(stage, tmp_path, with_csv):
    sel = _selected_nodes(tmp_path, 5, with_csv=with_csv)
    mapping = stage.plan_mapping(sel, num_images=5)
    assert [(s.name, d) for s, d in mapping] == [
        ("endpoint_A_start.pdb", "node_00.pdb"), ("node_01.pdb", "node_01.pdb"),
        ("node_02.pdb", "node_02.pdb"), ("node_03.pdb", "node_03.pdb"),
        ("endpoint_B_end.pdb", "node_04.pdb")]
    out = tmp_path / "out"
    stage.stage_nodes(mapping, out)
    for src, dest in mapping:
        assert (out / dest).read_bytes() == src.read_bytes()
    assert sorted(p.name for p in out.iterdir()) == [f"node_{i:02d}.pdb" for i in range(5)]


def test_structures_dir_is_accepted_too(stage, tmp_path):
    sel = _selected_nodes(tmp_path, 3)
    assert len(stage.plan_mapping(sel / "structures", 3)) == 3


def test_refuses_to_overwrite_without_force(stage, tmp_path):
    sel = _selected_nodes(tmp_path, 3)
    out = tmp_path / "out"
    out.mkdir()
    (out / "node_01.pdb").write_text("keep me\n")
    mapping = stage.plan_mapping(sel, 3)
    with pytest.raises(FileExistsError, match="--force"):
        stage.stage_nodes(mapping, out)
    assert (out / "node_01.pdb").read_text() == "keep me\n"
    assert not (out / "node_00.pdb").exists()          # nothing copied
    stage.stage_nodes(mapping, out, force=True)
    assert (out / "node_01.pdb").read_bytes() == (sel / "structures/node_01.pdb").read_bytes()


def test_dry_run_writes_nothing(stage, tmp_path):
    sel = _selected_nodes(tmp_path, 3)
    out = tmp_path / "out"
    assert stage.main(["--selected-dir", str(sel), "--out-dir", str(out), "--dry-run"]) == 0
    assert not out.exists()


def test_num_images_mismatch_and_gaps_raise(stage, tmp_path):
    sel = _selected_nodes(tmp_path, 4)
    with pytest.raises(ValueError, match="num_images = 5"):
        stage.plan_mapping(sel, num_images=5)
    (sel / "nodes.csv").unlink()
    (sel / "structures/node_01.pdb").unlink()        # node 1 missing -> indices 0,2,3
    with pytest.raises(ValueError, match="not 0..2"):
        stage.plan_mapping(sel)


def test_cli_with_path_root_and_config(stage, tmp_path, capsys):
    path_root = tmp_path / "Path_X"
    _selected_nodes(path_root / "Node_Selection", 4)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"output_dir": str(path_root / "Node_Selection"),
                                   "smwst": {"num_images": 4}}))
    assert stage.main([str(path_root), str(cfg)]) == 0
    out = path_root / "SMwST/inputs/structures"
    assert sorted(p.name for p in out.iterdir()) == [f"node_{i:02d}.pdb" for i in range(4)]
    assert "WARNING" not in capsys.readouterr().err
    assert stage.main([str(path_root), str(cfg)]) == 1          # second run refuses


@pytest.mark.parametrize("bad", ["../escape.pdb", "/abs/node.pdb", "sub/node_01.pdb"])
def test_pdb_dest_must_be_a_plain_name(stage, tmp_path, bad):
    sel = _selected_nodes(tmp_path, 3)
    csv_path = sel / "nodes.csv"
    csv_path.write_text(csv_path.read_text().replace(",node_01.pdb,", f",{bad},"))
    with pytest.raises(ValueError, match="plain file name"):
        stage.plan_mapping(sel, 3)


def test_force_reports_leftover_higher_nodes(stage, tmp_path, capsys):
    sel = _selected_nodes(tmp_path, 3)
    out = tmp_path / "out"
    out.mkdir()
    (out / "node_05.pdb").write_text("from a longer path\n")
    stage.stage_nodes(stage.plan_mapping(sel, 3), out, force=True)
    assert "node_05.pdb" in capsys.readouterr().out
    assert (out / "node_05.pdb").read_text() == "from a longer path\n"   # never deleted


def test_cli_null_num_images_is_an_error(stage, tmp_path, capsys):
    path_root = tmp_path / "Path_X"
    _selected_nodes(path_root / "Node_Selection", 4)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"smwst": {"num_images": None}}))
    assert stage.main([str(path_root), str(cfg)]) == 1
    assert "smwst.num_images is missing or null" in capsys.readouterr().err
    assert not (path_root / "SMwST").exists()


# ---- holo route: --graft-ligand -----------------------------------------------------

_CA4 = [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0), (6.0, 3.0, 0.0), (9.0, 3.0, 2.0)]


def _protein_pdb(shift: float, ligand: bool = False) -> str:
    lines = [f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    {x + shift:8.3f}{y:8.3f}{z:8.3f}"
             f"{1.00:6.2f}{0.00:6.2f}      PROT\n" for i, (x, y, z) in enumerate(_CA4)]
    if ligand:
        lines.append(f"HETATM{5:5d}  PA  LIG A 215    {4.0 + shift:8.3f}{3.0:8.3f}{6.0:8.3f}"
                     f"{1.00:6.2f}{0.00:6.2f}      LIG\n")
    return "".join(lines) + "END\n"


def _holo_case(tmp_path, n_total=4):
    """apo selected_nodes (4-CA nodes, extra report file), a reference holo PDB, a holo config."""
    sel = _selected_nodes(tmp_path / "apo", n_total)
    names = ["endpoint_A_start.pdb"] + [f"node_{i:02d}.pdb" for i in range(1, n_total - 1)] \
        + ["endpoint_B_end.pdb"]
    for i, name in enumerate(names):                 # node i shifted by 0.1*i A in x
        (sel / "structures" / name).write_text(_protein_pdb(0.1 * i))
    (sel / "path_quality_report.txt").write_text("report\n")
    ref = tmp_path / "ref_holo.pdb"
    ref.write_text(_protein_pdb(20.0, ligand=True))
    cfg = tmp_path / "holo.yaml"
    cfg.write_text(yaml.safe_dump({
        "smwst": {"num_images": n_total},
        "ligand": {"enabled": True, "source_pdb": str(ref), "resname": "LIG", "resid": 215,
                   "grafting": {"superimpose_selection": "protein and name CA"}}}))
    return sel, cfg, tmp_path / "holo" / "Path_X"


def test_graft_ligand_copies_selected_nodes_and_grafts(stage, tmp_path):
    pytest.importorskip("MDAnalysis")
    sel, cfg, path_root = _holo_case(tmp_path)
    assert stage.main([str(path_root), str(cfg), "--graft-ligand",
                       "--selected-dir", str(sel)]) == 0
    copied = path_root / "Node_Selection/selected_nodes"
    for src in [p for p in sel.rglob("*") if p.is_file()]:
        assert (copied / src.relative_to(sel)).read_bytes() == src.read_bytes()
    out = path_root / "SMwST/inputs/structures"
    assert sorted(p.name for p in out.iterdir()) == [f"node_{i:02d}.pdb" for i in range(4)]
    for i, (src, _) in enumerate(stage.plan_mapping(sel, 4)):
        text = (out / f"node_{i:02d}.pdb").read_text()
        assert text.count(" CA  ALA ") == 4 and text.count(" PA  LIG ") == 1
        # the ligand lands in the node's own frame (reference was shifted by +20 A in x)
        pa = [ln for ln in text.splitlines() if " PA  LIG " in ln][0]
        assert abs(float(pa[30:38]) - (4.0 + 0.1 * i)) < 1e-2


def test_graft_ligand_refuses_existing_outputs(stage, tmp_path, capsys):
    pytest.importorskip("MDAnalysis")
    sel, cfg, path_root = _holo_case(tmp_path)
    args = [str(path_root), str(cfg), "--graft-ligand", "--selected-dir", str(sel)]
    out = path_root / "SMwST/inputs/structures"
    out.mkdir(parents=True)
    (out / "node_02.pdb").write_text("keep me\n")
    assert stage.main(args) == 1
    assert "--force" in capsys.readouterr().err
    assert (out / "node_02.pdb").read_text() == "keep me\n"
    assert not (path_root / "Node_Selection").exists()         # nothing copied either
    (out / "node_02.pdb").unlink()
    dest_sel = path_root / "Node_Selection/selected_nodes"
    dest_sel.mkdir(parents=True)
    (dest_sel / "nodes.csv").write_text("other\n")
    assert stage.main(args) == 1                                 # non-empty selected_nodes/
    assert (dest_sel / "nodes.csv").read_text() == "other\n"
    assert not (out / "node_00.pdb").exists()
    assert stage.main(args + ["--force"]) == 0
    assert (dest_sel / "nodes.csv").read_bytes() == (sel / "nodes.csv").read_bytes()


def test_ligand_enabled_config_needs_graft_flag(stage, tmp_path, capsys):
    sel, cfg, path_root = _holo_case(tmp_path)
    assert stage.main([str(path_root), str(cfg), "--selected-dir", str(sel)]) == 1
    assert "--graft-ligand" in capsys.readouterr().err
    assert not path_root.exists()


def test_graft_flag_needs_ligand_enabled_and_a_config(stage, tmp_path, capsys):
    sel, cfg, path_root = _holo_case(tmp_path)
    data = yaml.safe_load(cfg.read_text())
    data["ligand"]["enabled"] = False
    cfg.write_text(yaml.safe_dump(data))
    assert stage.main([str(path_root), str(cfg), "--graft-ligand",
                       "--selected-dir", str(sel)]) == 1
    assert "ligand.enabled: true" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        stage.main(["--selected-dir", str(sel), "--out-dir", str(tmp_path / "o"),
                    "--graft-ligand"])


def test_graft_ligand_dry_run_writes_nothing(stage, tmp_path):
    pytest.importorskip("MDAnalysis")
    sel, cfg, path_root = _holo_case(tmp_path)
    assert stage.main([str(path_root), str(cfg), "--graft-ligand", "--selected-dir", str(sel),
                       "--dry-run"]) == 0
    assert not path_root.exists()


def test_graft_ligand_without_selected_dir_uses_own_folder(stage, tmp_path, capsys):
    pytest.importorskip("MDAnalysis")
    sel, cfg, path_root = _holo_case(tmp_path)
    own = path_root / "Node_Selection"
    own.mkdir(parents=True)
    shutil.copytree(sel, own / "selected_nodes")
    assert stage.main([str(path_root), str(cfg), "--graft-ligand"]) == 0
    assert "(no copy)" in capsys.readouterr().out
    assert len(list((path_root / "SMwST/inputs/structures").glob("node_*.pdb"))) == 4
