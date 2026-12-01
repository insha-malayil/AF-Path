"""configs/templates/*.yaml: blank templates raise an error until filled in, and load once filled.

The tests fill the placeholders themselves (tmp files), so they need no protein data.
"""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from af_path.nodes.config import load_phased_vg_config
from af_path.sampling.config import load_config as load_sampling_config
from af_path.utils.config import load_config as load_path_config

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "configs/templates"
PATH_TEMPLATES = sorted(TEMPLATES.glob("path_*.yaml"))


def _raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def test_templates_exist():
    assert [p.name for p in PATH_TEMPLATES] == ["path_geometric.yaml", "path_pca.yaml", "path_rmsd.yaml"]
    assert (TEMPLATES / "sampling_config.yaml").is_file()


@pytest.mark.parametrize("tpl", PATH_TEMPLATES + [TEMPLATES / "sampling_config.yaml"], ids=lambda p: p.name)
def test_no_example_protein_values_left(tpl):
    text = tpl.read_text().lower()
    for leftover in ("214", "642", "theta_", "nmp", "q1_", "q2_", "4ake", "1ake", "adk/"):
        assert leftover not in text, f"{tpl.name} still contains {leftover!r}"


@pytest.mark.parametrize("tpl", PATH_TEMPLATES, ids=lambda p: p.name)
def test_required_fields_are_null_and_shared_values_consistent(tpl):
    cfg = _raw(tpl)
    assert cfg["system"]["n_residues"] is None
    assert cfg["prep"]["his_patch_resids"] is None
    assert all(case["n_images"] is None for case in cfg["umbrella_sampling"]["cases"].values())
    assert cfg["metrics_csv"].endswith("/Sampling_Enrichment/final/all_metrics_with_ref.csv")
    assert cfg["metrics_csv"].startswith(cfg["sampling_dir"])
    assert "max_iter" in cfg["smwst"]
    assert cfg["node_selection"]["num_intermediate_nodes"] == cfg["smwst"]["num_images"] - 2
    assert set(cfg["smwst"]["force_constant_overrides"]) == set(cfg["cv"]["names"])
    if "definition_files" in cfg["cv"]:
        assert set(cfg["cv"]["definition_files"]) == set(cfg["cv"]["names"])
    targets = {t["name"] for t in _raw(TEMPLATES / "sampling_config.yaml")["enrichment"]["targets"]}
    assert {cfg["endpoint_A"]["target"], cfg["endpoint_B"]["target"]} == targets


@pytest.mark.parametrize("tpl", PATH_TEMPLATES, ids=lambda p: p.name)
def test_blank_path_template_stops_node_selection_at_a_placeholder(tpl):
    with pytest.raises(FileNotFoundError, match="<protein>"):
        load_phased_vg_config(str(tpl))


@pytest.mark.parametrize("tpl", [p for p in PATH_TEMPLATES if "pca" not in p.name], ids=lambda p: p.name)
def test_blank_path_template_stops_cv_definition_loading(tpl):
    with pytest.raises(FileNotFoundError, match="<"):
        load_path_config(tpl)


def test_blank_sampling_template_stops_at_a_placeholder():
    with pytest.raises(FileNotFoundError, match="<"):
        load_sampling_config(str(TEMPLATES / "sampling_config.yaml"))


def _fill_path_template(tpl: Path, tmp_path: Path, n_residues) -> Path:
    """Fill the input placeholders of a path template with tiny tmp files."""
    cfg = _raw(tpl)
    cols = list(cfg["cv_columns"])
    pool = tmp_path / "all_metrics_with_ref.csv"
    pd.DataFrame({
        "PDB": ["/x/a.pdb", "/x/m.pdb", "/x/b.pdb"], "plddt": [100.0, 90.0, 100.0],
        "target": [cfg["endpoint_A"]["target"], "", cfg["endpoint_B"]["target"]],
        "round_num": [-1, 0, -1], cols[0]: [1.0, 2.0, 3.0], cols[1]: [3.0, 2.0, 1.0],
    }).to_csv(pool, index=False)
    metrics_json = tmp_path / "metrics.json"
    metrics_json.write_text(json.dumps({"basics": {"full_index": {"start": 1, "end": 10}}}))
    cfg.update(metrics_csv=str(pool), sampling_dir=str(tmp_path), source_a3m=str(tmp_path / "x.a3m"),
               output_dir=str(tmp_path / "Node_Selection"))
    if cfg.get("structure_metrics_config"):
        cfg["structure_metrics_config"] = str(metrics_json)
    cfg["system"]["n_residues"] = n_residues
    out = tmp_path / tpl.name
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


@pytest.mark.parametrize("tpl", PATH_TEMPLATES, ids=lambda p: p.name)
def test_filled_path_template_loads_but_null_n_residues_still_stops(tpl, tmp_path):
    with pytest.raises(ValueError, match="system.n_residues is null"):
        load_phased_vg_config(str(_fill_path_template(tpl, tmp_path, None)))
    cfg = load_phased_vg_config(str(_fill_path_template(tpl, tmp_path, 10)))
    assert cfg.n_ca == 10
    assert cfg.endpoint_A.pdb_path == "/x/a.pdb" and cfg.endpoint_B.pdb_path == "/x/b.pdb"
    assert cfg.num_intermediate_nodes == _raw(tpl)["smwst"]["num_images"] - 2


def test_filled_sampling_template_loads(tmp_path):
    cfg = _raw(TEMPLATES / "sampling_config.yaml")
    metrics_json = tmp_path / "metrics.json"
    metrics_json.write_text(json.dumps({"basics": {"full_index": {"start": 1, "end": 10}}}))
    cfg["general"]["structure_metrics_config"] = str(metrics_json)
    out = tmp_path / "sampling_config.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    loaded = load_sampling_config(str(out))
    assert (loaded.residue_start, loaded.residue_end) == (1, 10)
    assert [t.name for t in loaded.enrichment.targets] == ["state_A", "state_B"]


def test_sampling_template_documents_n_jobs_as_unset():
    general = _raw(TEMPLATES / "sampling_config.yaml")["general"]
    assert "n_jobs" in general and general["n_jobs"] is None
