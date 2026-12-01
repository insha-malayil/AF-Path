"""cv.definition_files: pick the criterion by CV name when a JSON holds several."""

import json

import pytest

from af_path.utils.config import _resolve_cv_definitions


def _write(tmp_path, criteria):
    path = tmp_path / "defs.json"
    path.write_text(json.dumps({"filter_criteria": criteria}))
    return path


def test_single_criterion_is_used_whatever_its_name(tmp_path):
    path = _write(tmp_path, [{"name": "q1_angle", "type": "angle",
                              "indices": {"domain1": [1], "domain2": [2], "hinge": [3]}}])
    config = {"cv": {"definition_files": {"theta_NMP": str(path)}}}
    _resolve_cv_definitions(config, tmp_path)
    assert config["cv"]["definitions"]["theta_NMP"] == {
        "type": "angle", "domain1": [1], "domain2": [2], "hinge": [3]}


def test_several_criteria_are_matched_by_cv_name(tmp_path):
    path = _write(tmp_path, [
        {"name": "dist", "type": "distance", "indices": {"set1": [140], "set2": [60]}},
        {"name": "dih", "type": "dihedral",
         "indices": {"group1": [1], "group2": [2], "group3": [3], "group4": [4]}},
    ])
    config = {"cv": {"definition_files": {"dist": str(path), "dih": str(path)}}}
    _resolve_cv_definitions(config, tmp_path)
    assert config["cv"]["definitions"]["dist"]["type"] == "distance"
    assert config["cv"]["definitions"]["dih"] == {
        "type": "dihedral", "group1": [1], "group2": [2], "group3": [3], "group4": [4]}


def test_group_atom_choices_are_carried(tmp_path):
    path = _write(tmp_path, [
        {"name": "sc", "type": "distance", "set1_atom": "NZ", "set2_atom": "CA",
         "indices": {"set1": [140], "set2": [60]}},
        {"name": "other", "type": "distance", "indices": {"set1": [1], "set2": [2]}},
    ])
    config = {"cv": {"definition_files": {"sc": str(path)}}}
    _resolve_cv_definitions(config, tmp_path)
    defn = config["cv"]["definitions"]["sc"]
    assert defn["set1_atom"] == "NZ" and defn["set2_atom"] == "CA"


def test_several_criteria_without_a_matching_name_raise(tmp_path):
    path = _write(tmp_path, [
        {"name": "a", "type": "distance", "indices": {"set1": [1], "set2": [2]}},
        {"name": "b", "type": "distance", "indices": {"set1": [3], "set2": [4]}},
    ])
    config = {"cv": {"definition_files": {"zzz": str(path)}}}
    with pytest.raises(ValueError, match="0 named 'zzz'"):
        _resolve_cv_definitions(config, tmp_path)
