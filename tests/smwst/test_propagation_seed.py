"""scripts/SMwST/prep/propagation_prep.py: stage order, incl. the seed node (--start N-1).

Logic only: every stage that would run VMD, NAMD or basin_check.py is replaced by a
recorder, so no external program is called.
"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("MDAnalysis")
ROOT = Path(__file__).resolve().parents[2]
N = 4


@pytest.fixture(scope="module")
def prop():
    spec = importlib.util.spec_from_file_location(
        "propagation_prep_under_test", ROOT / "scripts/SMwST/prep/propagation_prep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def driver(prop, tmp_path):
    config = {"smwst": {"num_images": N}, "prep": {"his_patch_resids": []},
              "ligand": {"resname": "LIG", "topology": str(tmp_path / "lig.str")}}
    drv = prop.Driver(tmp_path / "Path_X", config, tmp_path / "cfg.yaml", dry=False)
    calls = []
    for stage in ("graft", "build", "minimize", "equilibrate", "cv_equil_hold"):
        setattr(drv, stage, lambda i, *a, _s=stage: calls.append((_s, i)))
    drv.make_min_constraints = lambda i: calls.append(("min_constraints", i)) or Path("mck")
    drv.basin_check = lambda i, **kw: calls.append(("basin", i)) or "PASS"
    drv.calls = calls
    return drv


def _touch_seed_build(drv):
    drv.struct_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("_ion.psf", "_ion.pdb", "_constraints.pdb"):
        (drv.struct_dir / f"node_{N - 1:02d}{suffix}").write_text("x\n")


def test_seed_runs_without_graft_and_build(driver):
    _touch_seed_build(driver)
    driver.run(start=N - 1, stop=N - 2)
    seed = [s for s, i in driver.calls if i == N - 1]
    assert seed == ["min_constraints", "minimize", "equilibrate", "cv_equil_hold", "basin"]
    nxt = [s for s, i in driver.calls if i == N - 2]
    assert nxt == ["graft", "build", "min_constraints", "minimize", "equilibrate",
                   "cv_equil_hold", "basin"]


def test_seed_needs_the_01_build(driver):
    with pytest.raises(SystemExit, match="01_run_build_all.sh"):
        driver.run(start=N - 1, stop=N - 1)
    assert driver.calls == []


def test_default_start_reuses_an_existing_seed_hold(driver):
    with pytest.raises(SystemExit, match=f"--start {N - 1}"):
        driver.run(start=N - 2, stop=N - 2)                 # no seed hold on disk yet
    driver.struct_dir.mkdir(parents=True, exist_ok=True)
    (driver.struct_dir / f"node_{N - 1:02d}_cveq.coor").write_text("x\n")
    driver.run(start=N - 2, stop=0)
    assert {i for _, i in driver.calls} == {N - 2, 1, 0}     # the seed is never re-run
    assert [s for s, i in driver.calls if i == 0][:2] == ["graft", "build"]


def test_completed_seed_is_skipped_on_resume(driver):
    _touch_seed_build(driver)
    (driver.struct_dir / f"node_{N - 1:02d}_cveq.coor").write_text("x\n")
    (driver.log_dir / f"node_{N - 1:02d}_basin.json").write_text('{"VERDICT": "PASS"}')
    driver.run(start=N - 1, stop=N - 1)
    assert driver.calls == []


@pytest.mark.parametrize("start,stop", [(N, 0), (1, 2), (0, -1)])
def test_out_of_range_start_stop(driver, start, stop):
    with pytest.raises(SystemExit, match="stop <= start"):
        driver.run(start=start, stop=stop)


def _basin_result(trap_site_frac, pocket_A, node):
    """A basin_check.evaluate() result for the AdK holo example parameters."""
    import numpy as np
    from af_path.utils.config import load_config
    spec = importlib.util.spec_from_file_location(
        "basin_check_for_propagation", ROOT / "scripts/SMwST/prep/basin_check.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    p = bc.params_from_config(load_config(ROOT / "examples/adk/configs/holo/path_a.yaml"))
    rng = np.random.default_rng(0)
    n = 50
    m = {"rmsd": np.abs(rng.normal(0.5, 0.1, n)), "com": rng.normal(0.0, 0.3, (n, 3)),
         "anchor_dist": np.full(n, 6.0), "anchored_cnt": np.zeros(n),
         "site_bound_frac": {k: 0.0 for k in p["anchor_sites"]},
         "trap_site_frac": trap_site_frac, "pocket": rng.normal(pocket_A, 0.5, n)}
    return bc.evaluate(m, node, 25, 500.0, 10.0, p)


@pytest.mark.parametrize("trap_site_frac, stops_without_extension", [(0.9, True), (0.0, False)])
def test_failed_trap_site_check_stops_the_chain(driver, trap_site_frac, stops_without_extension):
    import json
    res = _basin_result(trap_site_frac, 20.0, node=24)
    assert res["VERDICT"] == "FAIL"
    assert res["C4_trap_site"]["pass"] is (not stops_without_extension)
    driver.log_dir.mkdir(parents=True, exist_ok=True)
    (driver.log_dir / "node_01_basin.json").write_text(json.dumps(res))
    driver.basin_check = lambda i, **kw: driver.calls.append(("basin", i)) or "FAIL"
    driver.extend_hold = lambda i, n: driver.calls.append(("extend", i))
    assert driver.process_node(1) is False
    n_ext = sum(1 for s, i in driver.calls if s == "extend")
    assert n_ext == (0 if stops_without_extension else driver.S["max_extensions"])
