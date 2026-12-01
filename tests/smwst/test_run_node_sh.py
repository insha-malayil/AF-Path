"""scripts/SMwST/slurm/run_node.sh decides success from NAMD's output files, not its exit code.

The coordinator sees the SLURM job state, so the job script must exit 0 whenever the equil (and swarm) outputs are complete
and nonzero whenever they are not. A fake NAMD on AFPATH_NAMD writes the files and the log.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/SMwST/slurm/run_node.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

FAKE_NAMD = r"""#!/bin/bash
# fake namd3: last argument is the NAMD script; FAKE_MODE and FAKE_RC steer the outcome
script="${@: -1}"
echo "$@" >> "$OUTPUT_DIR/namd_args.txt"
label=$(printf "node_%02d" "$NODE_IDX")
case "$script" in
    *equil*)
        marker="=== SMwST equilibration complete for $label ==="
        for ext in coor vel xsc; do
            [ "$FAKE_MODE" = nocoor ] && [ $ext = coor ] && continue
            echo x > "$OUTPUT_DIR/equil.$ext"
        done ;;
    *)
        marker="=== Swarm phase complete for $label: $NUM_SWARMS trajectories written ==="
        { echo "# swarm_idx cv1 cv2"
          n=$NUM_SWARMS; [ "$FAKE_MODE" = shortswarm ] && n=1
          for s in $(seq 0 $((n - 1))); do echo "$s 1.0 2.0"; done
        } > "$OUTPUT_DIR/swarm_cvs.dat" ;;
esac
echo "Info: running"
[ "$FAKE_MODE" = fatal ] && echo "FATAL ERROR: boom"
echo "$marker"
case "$FAKE_MODE" in
    killed) ;;
    segv) echo "WRITING VELOCITIES TO OUTPUT FILE AT STEP 1000" ;;
    *) echo "WRITING VELOCITIES TO OUTPUT FILE AT STEP 1000"; echo "[Partition 0][Node 0] End of program" ;;
esac
exit "${FAKE_RC:-0}"
"""


def _run(tmp_path, mode="ok", rc=0, endpoint=0, num_swarms=3, cpus=None):
    fakebin = tmp_path / "bin"
    fakebin.mkdir(exist_ok=True)
    namd = fakebin / "namd3"
    namd.write_text(FAKE_NAMD)
    namd.chmod(0o755)
    out = tmp_path / "iter_001" / "node_03"
    out.mkdir(parents=True, exist_ok=True)
    env_file = tmp_path / "node_03.env"
    env_file.write_text("\n".join([
        "export NODE_IDX=3",
        f"export OUTPUT_DIR={out}",
        f"export IS_ENDPOINT={endpoint}",
        f"export NUM_SWARMS={num_swarms}",
        f"export COLVARS_EQUIL_CONF={tmp_path}/eq.conf",
        f"export COLVARS_SWARM_CONF={tmp_path}/sw.conf",
        f"export TOPPAR_DIR={tmp_path}/toppar",
        f"export STRUCT_DIR={tmp_path}/nodes",
        f"export NAMD_EQUIL_SCRIPT={tmp_path}/equil.namd",
        f"export NAMD_SWARM_SCRIPT={tmp_path}/swarm.namd",
    ]) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AFPATH_", "SLURM_"))}
    env.update(AFPATH_NAMD=str(namd), FAKE_MODE=mode, FAKE_RC=str(rc))
    if cpus is not None:
        env["SLURM_CPUS_PER_TASK"] = str(cpus)
    res = subprocess.run(["bash", str(SCRIPT), str(env_file)], env=env, cwd=tmp_path,
                         capture_output=True, text=True)
    return res, out


@pytest.mark.parametrize("cpus, expected", [(None, "+p4"), (2, "+p2"), (16, "+p16")])
def test_namd_threads_follow_the_job_cpus(tmp_path, cpus, expected):
    res, out = _run(tmp_path, cpus=cpus)
    assert res.returncode == 0, res.stdout + res.stderr
    calls = (out / "namd_args.txt").read_text().splitlines()
    assert len(calls) == 2 and all(c.split()[0] == expected for c in calls)
    assert f"({expected})" in res.stdout


@pytest.mark.parametrize("mode", ["ok", "segv"])
def test_complete_outputs_pass_despite_nonzero_namd_exit(tmp_path, mode):
    res, out = _run(tmp_path, mode=mode, rc=139)
    assert res.returncode == 0, res.stdout + res.stderr
    assert (out / ".done").is_file()
    assert "Equil phase complete (NAMD rc=139)" in res.stdout
    assert "Swarm phase complete (NAMD rc=139)" in res.stdout
    assert len((out / "swarm_cvs.dat").read_text().splitlines()) == 4


def test_endpoint_node_skips_the_swarm(tmp_path):
    res, out = _run(tmp_path, mode="segv", rc=139, endpoint=1)
    assert res.returncode == 0, res.stdout + res.stderr
    assert (out / ".done").is_file()
    assert "Swarm SKIPPED" in res.stdout
    assert not (out / "swarm_cvs.dat").exists()


@pytest.mark.parametrize("mode, expected", [
    ("nocoor", "missing/empty:equil.coor"),
    ("killed", "run-not-finished"),
    ("fatal", "FATAL-in-log"),
])
def test_incomplete_equil_fails_despite_zero_namd_exit(tmp_path, mode, expected):
    res, out = _run(tmp_path, mode=mode, rc=0)
    assert res.returncode != 0
    assert f"ERROR: Equil phase failed for node_03 (rc=0):" in res.stdout
    assert expected in res.stdout
    assert not (out / ".done").exists()
    assert not (out / "swarm_cvs.dat").exists()      # the swarm phase was not started


def test_short_swarm_table_fails(tmp_path):
    res, out = _run(tmp_path, mode="shortswarm", rc=0)
    assert res.returncode != 0
    assert "ERROR: Swarm phase failed for node_03 (rc=0):" in res.stdout
    assert "swarm_cvs.dat-rows:1/3" in res.stdout
    assert not (out / ".done").exists()
