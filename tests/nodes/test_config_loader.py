"""load_phased_vg_config: key validation, endpoint entries, defaults and cv_scaling."""
import numpy as np
import pandas as pd
import pytest
import yaml

from af_path.nodes import config as config_module
from af_path.nodes.config import load_phased_vg_config, node_dir_name


def _write_config(tmp_path, **overrides):
    pool = tmp_path / "pool.csv"
    pd.DataFrame({
        "PDB": ["/x/a.pdb", "/x/b.pdb", "/x/c.pdb"],
        "plddt": [95.0, 90.0, 95.0],
        "target": ["open", "", "closed"],
        "round_num": [-1, 0, -1],
        "dist": [16.2, 12.0, 7.4],
        "ang": [38.5, 20.0, 61.0],
    }).to_csv(pool, index=False)
    cfg = {
        "path_name": "t",
        "output_dir": str(tmp_path / "out"),
        "sampling_dir": str(tmp_path),
        "metrics_csv": str(pool),
        "source_a3m": "unused.a3m",
        "cv_columns": ["dist", "ang"],
        "endpoint_A": {"target": "open"},
        "endpoint_B": {"target": "closed"},
        "node_selection": {},
    }
    cfg.update(overrides)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_unknown_node_selection_key_raises(tmp_path):
    with pytest.raises(ValueError, match="ring_widht"):
        load_phased_vg_config(_write_config(tmp_path, node_selection={"ring_widht": [0.8, 1.2]}))


def test_known_node_selection_keys_are_read(tmp_path):
    cfg = load_phased_vg_config(_write_config(tmp_path, node_selection={
        "num_intermediate_nodes": 5, "plddt_threshold": 80.0, "density_top_k": 3,
        "ring_width": [0.8, 1.2], "cv_scaling": "endpoint_span",
    }))
    assert (cfg.num_intermediate_nodes, cfg.vg_plddt_threshold, cfg.density_top_k) == (5, 80.0, 3)
    assert cfg.ring_width == (0.8, 1.2)
    assert cfg.cv_scaling == "endpoint_span"


def test_omitted_values_take_the_dataclass_defaults(tmp_path):
    cfg = load_phased_vg_config(_write_config(tmp_path))
    fields = config_module.PhasedVGConfig.__dataclass_fields__
    assert cfg.ring_width == fields["ring_width"].default == config_module.DEFAULT_RING_WIDTH
    for name in ("num_intermediate_nodes", "vg_plddt_threshold", "density_top_k", "n_jobs", "cv_source"):
        assert getattr(cfg, name) == fields[name].default


@pytest.mark.parametrize("section,key", [
    ("node_voting", "rmsd_treshold"),
    ("post_voting", "num_model"),
    ("gap_analysis", "threshold"),
    ("hybrid_msa", "ratio"),
    ("node_replacement", "plddt"),
    ("pca", "components"),
])
def test_unknown_key_in_any_section_raises(tmp_path, section, key):
    with pytest.raises(ValueError, match=f"{section}.*{key}"):
        load_phased_vg_config(_write_config(tmp_path, **{section: {key: 1}}))


@pytest.mark.parametrize("section", [
    "node_selection", "node_voting", "post_voting", "gap_analysis",
    "hybrid_msa", "node_replacement", "pca",
])
def test_null_section_gives_the_defaults(tmp_path, section):
    cfg = load_phased_vg_config(_write_config(tmp_path, **{section: None}))
    assert cfg.node_voting == config_module.NodeVotingConfig()
    assert cfg.node_replacement == config_module.NodeReplacementConfig()
    assert cfg.ring_width == config_module.DEFAULT_RING_WIDTH


def test_hybrid_msa_seed_base_default_and_override(tmp_path):
    assert load_phased_vg_config(_write_config(tmp_path)).hybrid_msa.seed_base == 42
    cfg = load_phased_vg_config(_write_config(tmp_path, hybrid_msa={"seed_base": 7}))
    assert cfg.hybrid_msa.seed_base == 7


def test_unknown_top_level_key_raises(tmp_path):
    with pytest.raises(ValueError, match="node_seletion"):
        load_phased_vg_config(_write_config(tmp_path, node_seletion={}))


def test_other_stage_sections_are_accepted_without_warnings(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(
        config_module.logger, "warning", lambda msg, *args: messages.append(msg % args)
    )
    load_phased_vg_config(_write_config(
        tmp_path, description="d", cv={"type": "geometric"}, prep={}, smwst={},
        umbrella_sampling={}, ligand=None, slurm={}, linear_morph={},
        system={"ref_open": "x.pdb", "n_residues": 3},
    ))
    assert messages == []


def test_endpoint_accepts_plain_target_name(tmp_path):
    cfg = load_phased_vg_config(_write_config(tmp_path, endpoint_A="open", endpoint_B="closed"))
    assert cfg.endpoint_A.pdb_path == "/x/a.pdb"
    assert cfg.endpoint_B.pdb_path == "/x/c.pdb"


def test_endpoint_mapping_without_target_names_the_endpoint(tmp_path):
    with pytest.raises(ValueError, match="endpoint_B"):
        load_phased_vg_config(_write_config(tmp_path, endpoint_B={"pdb_path": "/x/c.pdb"}))


def test_endpoint_cv_values_hold_cvs_and_plddt_but_not_bookkeeping_columns(tmp_path):
    cfg = load_phased_vg_config(_write_config(tmp_path))
    assert cfg.endpoint_A.cv_values == {"plddt": 95.0, "dist": 16.2, "ang": 38.5}
    assert cfg.endpoint_B.cv_values == {"plddt": 95.0, "dist": 7.4, "ang": 61.0}


def test_config_default_is_no_scaling(tmp_path):
    assert load_phased_vg_config(_write_config(tmp_path)).cv_scaling is None


def test_config_rejects_unknown_scaling_mode(tmp_path):
    with pytest.raises(ValueError, match="cv_scaling"):
        load_phased_vg_config(_write_config(tmp_path, node_selection={"cv_scaling": "minmax"}))


def test_config_default_cv_normalisation_is_range(tmp_path):
    cfg = load_phased_vg_config(_write_config(tmp_path))
    assert cfg.cv_normalisation == "range"
    assert config_module.PhasedVGConfig.__dataclass_fields__["cv_normalisation"].default == "range"


def test_config_reads_cv_normalisation_none(tmp_path):
    cfg = load_phased_vg_config(_write_config(tmp_path, node_selection={"cv_normalisation": "none"}))
    assert cfg.cv_normalisation == "none"


def test_config_rejects_unknown_cv_normalisation(tmp_path):
    with pytest.raises(ValueError, match="cv_normalisation"):
        load_phased_vg_config(_write_config(tmp_path, node_selection={"cv_normalisation": "zscore"}))


def test_node_dir_name_format():
    assert node_dir_name(3, "3") == "node_03_3"
    assert node_dir_name(np.int64(0), "A") == "node_00_A"
    assert node_dir_name(24, "B") == "node_24_B"


def test_null_n_residues_raises_but_missing_key_auto_detects(tmp_path):
    # configs/templates leave system.n_residues null (REQUIRED): stop at load time.
    with pytest.raises(ValueError, match="system.n_residues is null"):
        load_phased_vg_config(_write_config(tmp_path, system={"ref_open": "x.pdb", "n_residues": None}))
    # Key absent (or 0): node selection auto-detects the CA count.
    assert load_phased_vg_config(_write_config(tmp_path, system={"ref_open": "x.pdb"})).n_ca == 0
