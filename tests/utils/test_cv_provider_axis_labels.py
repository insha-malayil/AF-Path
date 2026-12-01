"""StructureMetricsCVProvider axis labels carry each CV type's unit; untyped CVs,
composites and unknown names get the bare name."""
import json

import pytest

from af_path.utils.cv_provider import StructureMetricsCVProvider

# One criterion per CV type, in the StructureAnalyzer JSON schema
CRITERIA = {
    "distance": {"indices": {"set1": [5, 6, 7], "set2": [20]}},
    "angle": {"indices": {"domain1": [3], "domain2": [30], "hinge": [15]}},
    "dihedral": {"indices": {"group1": [2], "group2": [10], "group3": [27], "group4": [40]}},
    "phi_angle": {"indices": [18]},
    "rmsd": {"superposition_indices": [{"start": 1, "end": 20}], "rmsd_indices": [{"start": 21, "end": 50}]},
    "all_atom_rmsd": {"superposition_indices": [{"start": 1, "end": 20}], "rmsd_indices": [{"start": 21, "end": 50}]},
}


def _provider(tmp_path, criteria, composite=None):
    cfg = {
        "basics": {"plddt_threshold": 0, "full_index": {"start": 1, "end": 50}},
        "filter_criteria": criteria,
    }
    if composite:
        cfg["composite_metrics"] = composite
    path = tmp_path / "cv_defs.json"
    path.write_text(json.dumps(cfg))
    return StructureMetricsCVProvider(str(path))


@pytest.mark.parametrize("cv_type, unit", [
    ("distance", "Å"), ("rmsd", "Å"), ("all_atom_rmsd", "Å"),
    ("angle", "°"), ("dihedral", "°"), ("phi_angle", "°"),
])
def test_axis_label_carries_the_unit_of_the_cv_type(tmp_path, cv_type, unit):
    p = _provider(tmp_path, [{"name": "cv1", "type": cv_type, **CRITERIA[cv_type]}])
    assert p.axis_label("cv1") == f"cv1 ({unit})"


def test_unknown_cv_falls_back_to_bare_name(tmp_path):
    p = _provider(tmp_path, [{"name": "d_ab", "type": "distance", **CRITERIA["distance"]}])
    assert p.axis_label("not_a_declared_cv") == "not_a_declared_cv"


def test_untyped_criterion_falls_back_to_bare_name(tmp_path):
    p = _provider(tmp_path, [{"name": "mystery", **CRITERIA["distance"]}])
    assert p.axis_label("mystery") == "mystery"


def test_composite_metric_falls_back_to_bare_name(tmp_path):
    """Composites are in cv_names but carry no geometric type."""
    p = _provider(
        tmp_path,
        [{"name": "d_ab", "type": "distance", **CRITERIA["distance"]},
         {"name": "theta_abc", "type": "angle", **CRITERIA["angle"]}],
        composite=[{"name": "combo", "components": [
            {"metric": "d_ab", "weight": 0.5}, {"metric": "theta_abc", "weight": 0.5}]}],
    )
    assert p.cv_names == ["d_ab", "theta_abc", "combo"]
    assert p.axis_label("combo") == "combo"
