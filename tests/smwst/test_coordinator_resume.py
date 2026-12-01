"""smwst_coordinator: a rerun with checkpoint.json starts at the iteration after the saved one.

No jobs are submitted: the first Colvars write of the first iteration raises a sentinel.
"""
import argparse
import importlib.util
import json
import logging
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def coord():
    spec = importlib.util.spec_from_file_location(
        "smwst_coordinator_resume_under_test", ROOT / "scripts/SMwST/smwst_coordinator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FirstIteration(Exception):
    """Raised by the fake Colvars writer; carries the iteration folder and the node centers."""


def test_rerun_starts_after_the_checkpointed_iteration(coord, monkeypatch, tmp_path):
    """With last_completed_iter=4 saved, the coordinator's first iteration is 5, on the saved string."""
    results = tmp_path / "run" / "SMwST" / "results" / "smwst"
    results.mkdir(parents=True)
    saved_string = [[0.0, 1.0], [0.5, 1.5], [1.0, 2.0]]
    (results / "checkpoint.json").write_text(
        json.dumps({"last_completed_iter": 4, "string": saved_string}))

    def fake_writer(node_idx, centers, output_path, config, **kwargs):
        raise FirstIteration(Path(output_path).parent.parent.name, np.asarray(centers))

    monkeypatch.setattr(coord, "resolve_project_root", lambda: tmp_path)
    monkeypatch.setattr(coord, "get_colvars_writer", lambda config: fake_writer)
    config = {
        "smwst": {"num_images": 3, "num_swarms": 2, "num_swarm_steps": 10, "kappa": 0.1,
                  "default_force_constant": 10.0, "force_constants": "fixed"},
        "cv": {"type": "geometric", "names": ["cv1", "cv2"]},
        "slurm": {"node_job": {"cluster": None, "partition": None}},
    }
    args = argparse.Namespace(path_root="run", max_iter=10)

    with pytest.raises(FirstIteration) as stop:
        coord.run_coordinator(args, config, logging.getLogger("test_coord_resume"))

    iter_dir, centers = stop.value.args
    assert iter_dir == "iter_005"
    np.testing.assert_array_equal(centers, saved_string[0])
    assert not (results / "convergence.csv").exists()   # header is written only on a fresh start
