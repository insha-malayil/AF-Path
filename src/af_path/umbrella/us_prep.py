"""US production helpers.

Used by scripts/Umbrella_Sampling/prep/setup_us.py. Each window is a per-image
umbrella: one harmonic bias on the RMSD to the window's spline image at k_prod
(``force_constant``) and no Cα position restraint. The windows start from the
states produced by equil_images.py (in the AdK example, minimized and
thermalized images; with cv_equil_ps > 0, a CV-restrained equilibration with
cv_equil_k_cv and cv_equil_k_cart follows). The module writes the per-window
production colvars configs, the US MANIFEST.yaml, and the SLURM array and
validation sbatch scripts (from scratch, or as a restart/extension). It does not
submit jobs; setup_us.py does. The PMF along the spline arc length is computed
afterwards with MBAR (see mbar_analysis.py).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from af_path.smwst.colvars import require_n_residues
from af_path.umbrella.ligand import build_ligand_export_block
from af_path.umbrella.submit_marker import US_RESTART_SUBMIT_MARKER, US_SUBMIT_MARKER
from af_path.utils.config import load_config, resolve_project_root
from af_path.utils.site import gpu_job_site, sbatch_header_lines
from af_path.utils.md_protocol import md_export_block

__all__ = [
    "validate_case_for_us",
    "build_production_colvars",
    "prepare_us_production",
    "prepare_us_restart",
    "render_us_sbatch_array",
    "render_us_sbatch_validate",
    "render_us_sbatch_restart_array",
    "render_us_sbatch_restart_validate",
    "read_last_step_from_xsc",
]


def read_last_step_from_xsc(xsc_path) -> int:
    """Parse the NAMD .restart.xsc file to get the step at which the restart
    checkpoint was written.

    .restart.xsc format:
        line 1: comment (# NAMD extended system configuration restart file)
        line 2: comment (# step orig_x ...)
        line 3: <step> <coordinates>

    The first whitespace-separated token of line 3 is the integer step.
    Raises FileNotFoundError if the file is missing, ValueError if the
    contents don't match the expected layout.
    """
    path = Path(xsc_path)
    if not path.exists():
        raise FileNotFoundError(f"restart xsc file not found: {path}")
    lines = path.read_text().splitlines()
    if len(lines) < 3:
        raise ValueError(
            f"malformed .restart.xsc (expected at least 3 lines, got {len(lines)}): {path}"
        )
    tokens = lines[2].split()
    if not tokens:
        raise ValueError(
            f"malformed .restart.xsc (line 3 is blank): {path}"
        )
    try:
        return int(tokens[0])
    except ValueError:
        raise ValueError(
            f"line 3 first token {tokens[0]!r} is not a valid integer step: {path}"
        )


def validate_case_for_us(case: dict, case_name: str, n_equilibrated: int) -> None:
    """Check that a case is ready for US production: cv_method set, N matches
    equilibrated-image count, force_constant + simulation_ns present.

    Raises ValueError with a clear message on any issue.
    """
    if case.get("cv_method") != "rmsd_to_image":
        raise ValueError(
            f"case {case_name}: cv_method must be 'rmsd_to_image' for US "
            f"production, got {case.get('cv_method')!r}"
        )
    if case.get("n_images") != n_equilibrated:
        raise ValueError(
            f"case {case_name}: n_images={case.get('n_images')} does not match "
            f"{n_equilibrated} equilibrated image outputs on disk"
        )
    for required in ("force_constant", "simulation_ns"):
        if required not in case:
            raise ValueError(
                f"case {case_name}: missing required key '{required}' for US production"
            )


def build_production_colvars(
    spline_image_pdb: str,
    k_prod: float,
    output_path: str,
    ca_resid_range: tuple[int, int],
    traj_freq: int = 100,
    restart_freq: int = 5000,
) -> None:
    """Emit a single-bias colvars config: rmsd-to-spline-image harmonic at k_prod.

    Production US bias: confines sampling to a ~√(kT/k)
    tube around the spline image. No CV-space bias (the rmsd-to-image harmonic
    implicitly confines every Cα degree of freedom).
    """
    lo, hi = ca_resid_range
    content = f"""# Production US colvars: rmsd-to-spline-image harmonic, k={k_prod}
colvarsTrajFrequency    {traj_freq}
colvarsRestartFrequency {restart_freq}

colvar {{
  name rmsd_spline
  rmsd {{
    atoms {{
      psfSegID PROT
      atomNameResidueRange CA {lo}-{hi}
    }}
    refPositionsFile {spline_image_pdb}
  }}
}}

harmonic {{
  name    restraint_rmsd_spline
  colvars rmsd_spline
  centers 0.0
  forceConstant {k_prod:.4f}
}}
"""
    Path(output_path).write_text(content)


US_SBATCH_ARRAY_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
{site_sbatch_lines}#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time={time}
#SBATCH --array={array_spec}
#SBATCH --output={us_dir}/logs/image_%a_slurm.out
#SBATCH --error={us_dir}/logs/image_%a_slurm.out

if [ -n "${{AFPATH_SITE_SETUP:-}}" ]; then source "$AFPATH_SITE_SETUP" namd; fi
NAMD={namd_binary}
MANIFEST={manifest_path}
NAMD_TEMPLATE={namd_template}

export IMAGE_IDX=$SLURM_ARRAY_TASK_ID
IMG=$(printf "image_%03d" $IMAGE_IDX)

# Read MANIFEST.yaml to resolve per-image nearest-node index
NODE_IDX=$("${{AFPATH_PYTHON:-python3}}" -c "import yaml; print(yaml.safe_load(open('$MANIFEST'))['images'][$IMAGE_IDX]['nearest_node'])")
NODE_LABEL=$(printf "node_%02d" $NODE_IDX)

export NODE_IDX
export NODE_LABEL
export STRUCT_DIR={struct_dir}
export TOPPAR_DIR={toppar_dir}
export OUTPUT_DIR={us_dir}

# Starting coords from equilibrated output of equil_images.py
export START_PDB={equil_dir}/starting_states/${{IMG}}_start.pdb
export START_COOR={equil_dir}/${{IMG}}_eq.coor
export START_VEL={equil_dir}/${{IMG}}_eq.vel
export START_XSC={equil_dir}/${{IMG}}_eq.xsc

export COLVARS_CONF={us_dir}/colvars/${{IMG}}_us_colvars.conf

# 2 fs timestep -> 500 steps per ps -> 500000 steps per ns
export TOTAL_STEPS={total_steps}

# Ligand (holo only; empty block for apo)
{ligand_export_block}{md_export_block}

cd $OUTPUT_DIR
$NAMD +p4 +devices 0 $NAMD_TEMPLATE > $OUTPUT_DIR/logs/${{IMG}}_us.log 2>&1
"""


def render_us_sbatch_array(
    out_path,
    job_name: str,
    array_spec: str,
    us_dir: str,
    equil_dir: str,
    manifest_path: str,
    namd_template: str,
    struct_dir: str,
    toppar_dir: str,
    total_steps: int,
    namd_binary: str = "${AFPATH_NAMD:-namd3}",
    time: str = "06:00:00",
    ligand_export_block: str = "",
    md_export_block: str = "",
    cluster: str | None = None,
    partition: str | None = None,
    account: str | None = None,
) -> None:
    """Emit the SLURM array sbatch for US production.

    Paths are resolved to absolute here. ``namd_binary`` is written verbatim, so the
    default shell expression resolves at job run time. ``cluster``/``partition``/
    ``account`` become ``#SBATCH`` lines only when set (see af_path.utils.site).
    """
    content = US_SBATCH_ARRAY_TEMPLATE.format(
        job_name=job_name,
        site_sbatch_lines=sbatch_header_lines(cluster, partition, account),
        array_spec=array_spec,
        us_dir=str(Path(us_dir).resolve()),
        equil_dir=str(Path(equil_dir).resolve()),
        manifest_path=str(Path(manifest_path).resolve()),
        namd_template=str(Path(namd_template).resolve()),
        struct_dir=str(Path(struct_dir).resolve()),
        toppar_dir=str(Path(toppar_dir).resolve()),
        namd_binary=namd_binary,
        total_steps=int(total_steps),
        time=time,
        ligand_export_block=ligand_export_block,
        md_export_block=md_export_block,
    )
    Path(out_path).write_text(content)
    Path(out_path).chmod(0o755)


US_SBATCH_VALIDATE_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
{site_sbatch_lines}#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output={us_dir}/validation/slurm.out

cd {project_root}

# Check each expected output exists and the NAMD log ended cleanly.
# It does not compute the PMF (run_mbar.py does, as a separate step).
# This job runs after the array ends and decides completion from the files below.
# It also runs after a cancelled array: windows listed in the submission marker
# (written by setup_us.py before submitting) must have outputs newer than it.
if [ {n_images} -le 0 ]; then
    echo "FAIL: 0 US windows to check" >&2
    exit 1
fi
MARKER="{us_dir}/{submit_marker}"
submitted=""
if [ -f "$MARKER" ]; then
    submitted=" $(cat "$MARKER") "
else
    echo "NOTE: no submission marker $MARKER; outputs from an earlier attempt are not told apart"
fi
n_ok=0
n_missing=0
for i in $(seq -f "%03g" 0 $(({n_images} - 1))); do
    out="{us_dir}/image_${{i}}_us"
    log="{us_dir}/logs/image_${{i}}_us.log"
    reasons=""
    [ -s "$out.coor" ] || reasons="$reasons missing/empty:.coor"
    [ -f "$out.xsc" ]  || reasons="$reasons missing:.xsc"
    [ -s "$out.dcd" ]  || reasons="$reasons missing/empty:.dcd"
    if [ -f "$log" ]; then
        if ! grep -q "US production complete" "$log"; then
            reasons="$reasons no-completion-marker"
        elif ! grep -q "End of program" "$log" && ! awk '/US production complete/ {{m = 1}}
                m && /WRITING VELOCITIES TO OUTPUT FILE AT STEP/ {{v = 1}} END {{exit !v}}' "$log"; then
            # The log has neither "End of program" nor the final velocity write after the
            # completion marker (how a NAMD 3.0.2 run that segfaults after a clean shutdown ends).
            reasons="$reasons run-not-finished"
        fi
        if grep -q "FATAL ERROR" "$log"; then reasons="$reasons FATAL-in-log"; fi
    else
        reasons="$reasons missing-log"
    fi
    case "$submitted" in *" $((10#$i)) "*)
        for f in "$out.coor" "$out.xsc" "$out.dcd" "$log"; do
            if [ -e "$f" ] && [ ! "$f" -nt "$MARKER" ]; then reasons="$reasons stale:${{f##*/}}"; fi
        done ;;
    esac
    if [ -z "$reasons" ]; then
        n_ok=$((n_ok + 1))
    else
        n_missing=$((n_missing + 1))
        echo "MISSING image $i:$reasons (log_end=$(tail -1 "$log" 2>/dev/null || echo MISSING))"
    fi
done
echo "US production validation: $n_ok/{n_images} windows complete ($n_missing missing)"
if [ $n_missing -ne 0 ]; then
    echo "FAIL: $n_missing/{n_images} US windows incomplete" >&2
    exit 1
fi
"""


def render_us_sbatch_validate(
    out_path,
    job_name: str,
    us_dir: str,
    project_root: str,
    n_images: int,
    cluster: str | None = None,
    partition: str | None = None,
    account: str | None = None,
) -> None:
    """Emit a small dependent sbatch that sanity-checks that every US production
    output exists and finished cleanly. Does NOT compute the PMF; that is
    run_mbar.py (separate step, CPU-only, runs after all windows finish).

    Pass the same cluster as the array job: ``--dependency`` does not cross clusters."""
    content = US_SBATCH_VALIDATE_TEMPLATE.format(
        job_name=job_name,
        site_sbatch_lines=sbatch_header_lines(cluster, partition, account),
        us_dir=str(Path(us_dir).resolve()),
        project_root=str(Path(project_root).resolve()),
        n_images=int(n_images),
        submit_marker=US_SUBMIT_MARKER,
    )
    Path(out_path).write_text(content)
    Path(out_path).chmod(0o755)


US_SBATCH_RESTART_ARRAY_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
{site_sbatch_lines}#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time={time}
#SBATCH --array={array_spec}
#SBATCH --output={us_dir}/logs/image_%a_slurm_restart.out
#SBATCH --error={us_dir}/logs/image_%a_slurm_restart.out

# Target total step count (rendered at submission time, same for every task)
TARGET_STEPS={target_steps}

if [ -n "${{AFPATH_SITE_SETUP:-}}" ]; then source "$AFPATH_SITE_SETUP" namd; fi
NAMD={namd_binary}
MANIFEST={manifest_path}
NAMD_TEMPLATE={namd_template}

export IMAGE_IDX=$SLURM_ARRAY_TASK_ID
IMG=$(printf "image_%03d" $IMAGE_IDX)

# Read MANIFEST.yaml to resolve per-image nearest-node index
NODE_IDX=$("${{AFPATH_PYTHON:-python3}}" -c "import yaml; print(yaml.safe_load(open('$MANIFEST'))['images'][$IMAGE_IDX]['nearest_node'])")
NODE_LABEL=$(printf "node_%02d" $NODE_IDX)

export NODE_IDX
export NODE_LABEL
export STRUCT_DIR={struct_dir}
export TOPPAR_DIR={toppar_dir}
export OUTPUT_DIR={us_dir}

# Restart-mode inputs: read the step from each image's own .restart.xsc
export RESTART_MODE=on
export RESTART_PREFIX=$OUTPUT_DIR/${{IMG}}_us
_XSC="$OUTPUT_DIR/${{IMG}}_us.restart.xsc"
if [ ! -f "$_XSC" ]; then
    echo "ERROR: restart xsc missing for ${{IMG}}: $_XSC" >&2
    exit 1
fi
export LAST_STEP=$(awk 'NR==3 {{print $1}}' "$_XSC")
export TOTAL_STEPS=$((TARGET_STEPS - LAST_STEP))

# NAMD's `coordinates` directive runs regardless of RESTART_MODE and needs a text
# PDB for the atom names; positions come from bincoordinates ($restart_prefix.restart.coor).
export EQUIL_DIR={equil_dir}
export START_PDB=$EQUIL_DIR/starting_states/${{IMG}}_start.pdb

# Unused in restart mode, but the template's else-branch references them and Tcl resolves
# every variable while parsing; set them to the equilibration outputs as the from-scratch
# sbatch does.
export START_COOR=$EQUIL_DIR/${{IMG}}_eq.coor
export START_VEL=$EQUIL_DIR/${{IMG}}_eq.vel
export START_XSC=$EQUIL_DIR/${{IMG}}_eq.xsc

export COLVARS_CONF=$OUTPUT_DIR/colvars/${{IMG}}_us_colvars.conf

# Ligand (holo only; empty block for apo)
{ligand_export_block}{md_export_block}

cd $OUTPUT_DIR
$NAMD +p4 +devices 0 $NAMD_TEMPLATE > $OUTPUT_DIR/logs/${{IMG}}_us_part2.log 2>&1
"""


def render_us_sbatch_restart_array(
    out_path,
    job_name: str,
    array_spec: str,
    us_dir: str,
    manifest_path: str,
    namd_template: str,
    struct_dir: str,
    toppar_dir: str,
    target_steps: int,
    equil_dir: str,
    time: str = "06:00:00",
    namd_binary: str = "${AFPATH_NAMD:-namd3}",
    ligand_export_block: str = "",
    md_export_block: str = "",
    cluster: str | None = None,
    partition: str | None = None,
    account: str | None = None,
) -> None:
    """Emit the SLURM array sbatch for US production RESTART.

    Paths are resolved to absolute here. ``namd_binary`` is written verbatim (the
    default shell expression resolves at job run time); ``cluster``/``partition``/
    ``account`` become ``#SBATCH`` lines only when set.

    equil_dir must point at the equilibration output directory (the one whose
    starting_states/ sub-directory holds the real text PDB files). NAMD's
    `coordinates` directive is always-executed and consumes START_PDB for atom
    names, so it must be a text PDB, never a binary .restart.coor.
    """
    content = US_SBATCH_RESTART_ARRAY_TEMPLATE.format(
        job_name=job_name,
        site_sbatch_lines=sbatch_header_lines(cluster, partition, account),
        array_spec=array_spec,
        us_dir=str(Path(us_dir).resolve()),
        equil_dir=str(Path(equil_dir).resolve()),
        manifest_path=str(Path(manifest_path).resolve()),
        namd_template=str(Path(namd_template).resolve()),
        struct_dir=str(Path(struct_dir).resolve()),
        toppar_dir=str(Path(toppar_dir).resolve()),
        namd_binary=namd_binary,
        target_steps=int(target_steps),
        time=time,
        ligand_export_block=ligand_export_block,
        md_export_block=md_export_block,
    )
    Path(out_path).write_text(content)
    Path(out_path).chmod(0o755)


US_SBATCH_RESTART_VALIDATE_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
{site_sbatch_lines}#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output={validate_out}

cd {project_root}

# Step 1: completeness check on the _part2 NAMD outputs.
# This job runs after the array ends and decides completion from the files below;
# merge_us_parts.py then also checks each window reached --target-step.
# It also runs after a cancelled array: windows listed in the submission marker
# (written by setup_us.py --restart before submitting) must have outputs newer than it.
if [ {n_images} -le 0 ]; then
    echo "FAIL: 0 restarted windows to check; merge NOT run" >&2
    exit 1
fi
MARKER="{us_dir}/{submit_marker}"
submitted=""
if [ -f "$MARKER" ]; then
    submitted=" $(cat "$MARKER") "
else
    echo "NOTE: no submission marker $MARKER; outputs from an earlier attempt are not told apart"
fi
n_ok=0
n_missing=0
for i in {image_indices_space}; do
    img=$(printf "image_%03d" $i)
    out="{us_dir}/${{img}}_us_part2"
    log="{us_dir}/logs/${{img}}_us_part2.log"
    reasons=""
    [ -s "$out.coor" ] || reasons="$reasons missing/empty:.coor"
    [ -f "$out.xsc" ]  || reasons="$reasons missing:.xsc"
    [ -s "$out.dcd" ]  || reasons="$reasons missing/empty:.dcd"
    if [ -f "$log" ]; then
        if ! grep -q "US production complete" "$log"; then
            reasons="$reasons no-completion-marker"
        elif ! grep -q "End of program" "$log" && ! awk '/US production complete/ {{m = 1}}
                m && /WRITING VELOCITIES TO OUTPUT FILE AT STEP/ {{v = 1}} END {{exit !v}}' "$log"; then
            # The log has neither "End of program" nor the final velocity write after the
            # completion marker (how a NAMD 3.0.2 run that segfaults after a clean shutdown ends).
            reasons="$reasons run-not-finished"
        fi
        if grep -q "FATAL ERROR" "$log"; then reasons="$reasons FATAL-in-log"; fi
    else
        reasons="$reasons missing-log"
    fi
    case "$submitted" in *" $((10#$i)) "*)
        for f in "$out.coor" "$out.xsc" "$out.dcd" "$log"; do
            if [ -e "$f" ] && [ ! "$f" -nt "$MARKER" ]; then reasons="$reasons stale:${{f##*/}}"; fi
        done ;;
    esac
    if [ -z "$reasons" ]; then
        n_ok=$((n_ok + 1))
    else
        n_missing=$((n_missing + 1))
        echo "MISSING image $i:$reasons (log_end=$(tail -1 "$log" 2>/dev/null || echo MISSING))"
    fi
done
echo "Restart validation: $n_ok/{n_images} windows complete ($n_missing missing)"
if [ $n_missing -ne 0 ]; then
    echo "FAIL: $n_missing/{n_images} restarted windows incomplete; merge NOT run" >&2
    exit 1
fi

# Step 2: inline merge (only runs if step 1 passed)
"${{AFPATH_PYTHON:-python3}}" {project_root}/scripts/Umbrella_Sampling/analyze/merge_us_parts.py \\
    --path-root {path_root} \\
    --case-name {case_name} \\
    --image-index {image_indices_comma} \\
    --target-step {target_steps}
"""


def render_us_sbatch_restart_validate(
    out_path,
    job_name: str,
    us_dir: str,
    project_root: str,
    path_root: str,
    case_name: str,
    image_indices: list[int],
    target_steps: int,
    cluster: str | None = None,
    partition: str | None = None,
    account: str | None = None,
) -> None:
    """Emit the dependent validate+merge sbatch for US production RESTART.

    On successful per-image completeness check, inline-invokes
    `merge_us_parts.py` with the same --target-step baked into the
    restart array sbatch. Pass the same cluster as the restart array job
    (``--dependency`` does not cross clusters).
    """
    us_dir_resolved = str(Path(us_dir).resolve())
    validate_out = str((Path(us_dir_resolved) / "validation" / "restart_slurm.out").resolve())
    content = US_SBATCH_RESTART_VALIDATE_TEMPLATE.format(
        job_name=job_name,
        site_sbatch_lines=sbatch_header_lines(cluster, partition, account),
        us_dir=us_dir_resolved,
        project_root=str(Path(project_root).resolve()),
        path_root=str(Path(path_root).resolve()),
        case_name=case_name,
        image_indices_space=" ".join(str(i) for i in image_indices),
        image_indices_comma=",".join(str(i) for i in image_indices),
        n_images=len(image_indices),
        target_steps=int(target_steps),
        validate_out=validate_out,
        submit_marker=US_RESTART_SUBMIT_MARKER,
    )
    Path(out_path).write_text(content)
    Path(out_path).chmod(0o755)


def _load_case(config_path: str, case_name: str) -> tuple[dict, dict]:
    """Load the path config and return (config, its umbrella_sampling case `case_name`)."""
    config = load_config(config_path)
    cases = config["umbrella_sampling"]["cases"]
    if case_name not in cases:
        raise KeyError(
            f"case {case_name!r} not found in {config_path}. "
            f"Available: {list(cases.keys())}"
        )
    return config, cases[case_name]


def _production_run_inputs(path_root_p: Path, config: dict) -> tuple[Path, Path, Path, Path, str]:
    """Return (project_root, nodes_dir, toppar_dir, namd_template, ligand_export_block).

    The ligand export block is empty for apo systems.
    """
    project_root = resolve_project_root()
    nodes_dir = path_root_p / "SMwST" / "inputs" / "nodes"
    toppar_dir = path_root_p / "SMwST" / "inputs" / "toppar"
    namd_template = project_root / "scripts" / "Umbrella_Sampling" / "namd" / "us_production.namd"
    ligand_export_block = build_ligand_export_block(
        config=config,
        project_root=project_root,
        path_root=path_root_p,
        struct_dir=nodes_dir,
    )
    return project_root, nodes_dir, toppar_dir, namd_template, ligand_export_block


def prepare_us_production(
    path_root: str,
    config_path: str,
    case_name: str,
    image_indices: list[int],
) -> dict:
    """Orchestrator: prepare per-window US production inputs + sbatch, for the
    given image indices. Returns dict with manifest, us_array_sbatch,
    us_validate_sbatch, submit_marker (the file the submitter writes just before
    submitting the array; see af_path.umbrella.submit_marker), n_windows_prepared,
    and sbatch_account (``slurm.account``
    or None; the submitter passes it as ``--account`` so that a config value beats
    ``SBATCH_ACCOUNT``, which would override the ``#SBATCH --account`` line).

    Requires: equil_images.py already ran (produces images_equilibrated/
    outputs + MANIFEST.yaml) and validation passed.
    """
    path_root_p = Path(path_root).resolve()
    config, case = _load_case(config_path, case_name)

    case_dir = path_root_p / "Free_Energy" / "Umbrella_Sampling" / case_name
    equil_dir = case_dir / "inputs" / "images_equilibrated"

    # Validate that equilibration has produced outputs.
    equil_coors = sorted(equil_dir.glob("image_*_eq.coor"))
    n_equilibrated = len(equil_coors)
    if n_equilibrated == 0:
        raise FileNotFoundError(
            f"no image_*_eq.coor files found in {equil_dir}. "
            f"Run equil_images.py for case {case_name} first."
        )
    validate_case_for_us(case, case_name, n_equilibrated=n_equilibrated)

    # Load MANIFEST from equilibration (per-image nearest-node info)
    equil_manifest_path = equil_dir / "MANIFEST.yaml"
    if not equil_manifest_path.exists():
        raise FileNotFoundError(
            f"equilibration MANIFEST missing: {equil_manifest_path}"
        )
    equil_manifest = yaml.safe_load(equil_manifest_path.read_text())

    # Resolve US production output dir
    us_dir = (case_dir / "us_production").resolve()
    (us_dir / "colvars").mkdir(parents=True, exist_ok=True)
    (us_dir / "logs").mkdir(parents=True, exist_ok=True)
    (us_dir / "validation").mkdir(parents=True, exist_ok=True)

    # Per-window colvars
    spline_dir = case_dir / "inputs" / "images_spline"
    k_prod = float(case["force_constant"])
    n_residues = require_n_residues(config)
    ca_resid_range = (1, n_residues)

    entries = {}
    for i in image_indices:
        img_info = equil_manifest["images"].get(i)
        if img_info is None:
            raise KeyError(
                f"image {i} not in equilibration MANIFEST; did you run "
                f"equil_images.py for this index?"
            )
        spline_pdb = spline_dir / f"image_{i:03d}_ca.pdb"
        if not spline_pdb.exists():
            raise FileNotFoundError(f"spline image missing: {spline_pdb}")

        colvars_out = us_dir / "colvars" / f"image_{i:03d}_us_colvars.conf"
        build_production_colvars(
            spline_image_pdb=str(spline_pdb.resolve()),
            k_prod=k_prod,
            output_path=str(colvars_out),
            ca_resid_range=ca_resid_range,
        )
        entries[i] = {
            "nearest_node": img_info["nearest_node"],
            "node_psf": img_info["node_psf"],
            "spline_image_pdb": str(spline_pdb.resolve()),
            "colvars_conf": str(colvars_out.resolve()),
        }

    # Write US MANIFEST (references equilibration MANIFEST for starting coords).
    # equil_ns is the burn-in the MBAR analysis discards from each window; NAMD runs the
    # full simulation_ns, so the equil/production split is an analysis-time convention.
    manifest_path = us_dir / "MANIFEST.yaml"
    with open(manifest_path, "w") as f:
        yaml.safe_dump({
            "path_name": config.get("path_name", path_root_p.name),
            "case_name": case_name,
            "equilibration_dir": str(equil_dir.resolve()),
            "n_images": n_equilibrated,
            "params": {
                "k_prod": k_prod,
                "simulation_ns": float(case["simulation_ns"]),
                "equil_ns": float(case.get("equil_ns", 0)),
                "production_ns": float(case["simulation_ns"]) - float(case.get("equil_ns", 0)),
            },
            "images": {int(i): v for i, v in entries.items()},
        }, f, sort_keys=False)

    # Emit sbatch scripts
    simulation_ns = float(case["simulation_ns"])
    # 2 fs timestep: 500 steps/ps, 500000 steps/ns
    total_steps = int(simulation_ns * 500_000)

    project_root, nodes_dir, toppar_dir, namd_template, ligand_export_block = (
        _production_run_inputs(path_root_p, config)
    )

    # One GPU-class cluster for the array and its validate job (--dependency cannot cross clusters)
    cluster, partition, account = gpu_job_site(config)

    array_spec = ",".join(str(i) for i in image_indices)
    us_array_sbatch = case_dir / "us_array.sbatch"
    render_us_sbatch_array(
        out_path=us_array_sbatch,
        job_name=f"us_{case_name}",
        array_spec=array_spec,
        us_dir=str(us_dir),
        equil_dir=str(equil_dir.resolve()),
        manifest_path=str(manifest_path),
        namd_template=str(namd_template),
        struct_dir=str(nodes_dir),
        toppar_dir=str(toppar_dir),
        total_steps=total_steps,
        time=str(case.get("walltime") or "06:00:00"),   # SLURM wall time per window job
        ligand_export_block=ligand_export_block,
        md_export_block=md_export_block(config),
        cluster=cluster,
        partition=partition,
        account=account,
    )

    us_validate_sbatch = case_dir / "us_validate.sbatch"
    render_us_sbatch_validate(
        out_path=us_validate_sbatch,
        job_name=f"us_validate_{case_name}",
        us_dir=str(us_dir),
        project_root=str(project_root),
        n_images=n_equilibrated,
        cluster=cluster,
        partition=partition,
        account=account,
    )

    return {
        "manifest": str(manifest_path),
        "us_array_sbatch": str(us_array_sbatch),
        "us_validate_sbatch": str(us_validate_sbatch),
        "submit_marker": str(us_dir / US_SUBMIT_MARKER),
        "n_windows_prepared": len(image_indices),
        "total_steps_per_window": total_steps,
        "total_simulation_ns_per_window": simulation_ns,
        "sbatch_account": account,
    }


def prepare_us_restart(
    path_root: str,
    config_path: str,
    case_name: str,
    image_indices: list[int],
    target_ns: float | None = None,
) -> dict:
    """Orchestrator: prepare restart inputs + sbatches for a set of images
    whose US production run needs to continue until reaching `target_ns`.

    Both use cases flow through here:
      * Resume after timeout: omit `target_ns`; defaults to the case's
        configured `simulation_ns`.
      * Extend for more sampling: pass `target_ns` explicitly.

    Does NOT submit; the CLI (setup_us.py) is responsible for sbatching
    the returned scripts.

    Returns dict with us_restart_array_sbatch, us_restart_validate_sbatch,
    submit_marker, target_ns, target_steps, n_windows_prepared, per_image_last_step and
    sbatch_account (see prepare_us_production).
    """
    path_root_p = Path(path_root).resolve()
    config, case = _load_case(config_path, case_name)

    case_dir = path_root_p / "Free_Energy" / "Umbrella_Sampling" / case_name
    us_dir = (case_dir / "us_production").resolve()

    # Must have a prior production MANIFEST
    manifest_path = us_dir / "MANIFEST.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"production MANIFEST missing: {manifest_path}. "
            f"Run setup_us.py for case {case_name} first (from-scratch, not --restart)."
        )

    # Load existing production MANIFEST to learn where equilibration outputs live
    # (NAMD's coordinates directive needs the equilibration's start PDB for
    # topology, even in restart mode).
    production_manifest = yaml.safe_load(manifest_path.read_text())
    equil_dir = production_manifest.get("equilibration_dir")
    if not equil_dir:
        raise ValueError(
            f"production MANIFEST missing 'equilibration_dir' key: {manifest_path}. "
            f"Re-run setup_us.py (without --restart) to regenerate the MANIFEST."
        )

    # target_ns defaults to YAML value
    if target_ns is None:
        target_ns = float(case["simulation_ns"])
    target_steps = int(target_ns * 500_000)

    # Per-image pre-flight: restart xsc exists + no stale _part2 + target > current
    errors = []
    stale = []
    past_target = []
    per_image_last_step: dict[int, int] = {}
    for i in image_indices:
        xsc = us_dir / f"image_{i:03d}_us.restart.xsc"
        if not xsc.exists():
            errors.append(f"image_{i:03d} (no checkpoint at {xsc})")
            continue
        per_image_last_step[i] = read_last_step_from_xsc(xsc)
        # A window already at/past the target has nothing to restart, so it is not
        # also reported for stale _part2 files.
        if per_image_last_step[i] >= target_steps:
            past_target.append(
                f"image_{i:03d} at step {per_image_last_step[i]} >= target {target_steps}"
            )
            continue
        # A killed restart may have written any of the _part2.* files (the .dcd is only
        # flushed at dcdfreq intervals), so any of them marks the window as stale.
        if any(us_dir.glob(f"image_{i:03d}_us_part2.*")):
            stale.append(f"image_{i:03d}")

    if errors:
        raise FileNotFoundError(
            "restart checkpoints missing for: " + "; ".join(errors)
        )
    if past_target:
        raise ValueError(
            f"windows already past target step ({target_steps}): "
            + "; ".join(past_target)
            + f". Pass --target-ns > {target_ns} to extend them further."
        )
    if stale:
        raise RuntimeError(
            "stale _part2 files detected for: " + ", ".join(stale) + ". "
            "Delete the image_<i>_us_part2.* files manually to retry from "
            "the original .restart.* checkpoints, or merge them before retrying."
        )

    # Ensure validation dir exists (the inline-merge needs a place to log)
    (us_dir / "validation").mkdir(exist_ok=True)

    project_root, nodes_dir, toppar_dir, namd_template, ligand_export_block = (
        _production_run_inputs(path_root_p, config)
    )

    # One GPU-class cluster for the array and its validate job (--dependency cannot cross clusters)
    cluster, partition, account = gpu_job_site(config)

    array_spec = ",".join(str(i) for i in image_indices)
    restart_array_sbatch = case_dir / "us_restart_array.sbatch"
    render_us_sbatch_restart_array(
        out_path=restart_array_sbatch,
        job_name=f"us_restart_{case_name}",
        array_spec=array_spec,
        us_dir=str(us_dir),
        manifest_path=str(manifest_path),
        namd_template=str(namd_template),
        struct_dir=str(nodes_dir),
        toppar_dir=str(toppar_dir),
        target_steps=target_steps,
        time=str(case.get("walltime") or "06:00:00"),   # SLURM wall time per window job
        equil_dir=equil_dir,
        ligand_export_block=ligand_export_block,
        md_export_block=md_export_block(config),
        cluster=cluster,
        partition=partition,
        account=account,
    )

    restart_validate_sbatch = case_dir / "us_restart_validate.sbatch"
    render_us_sbatch_restart_validate(
        out_path=restart_validate_sbatch,
        job_name=f"us_restart_validate_{case_name}",
        us_dir=str(us_dir),
        project_root=str(project_root),
        path_root=str(path_root_p),
        case_name=case_name,
        image_indices=image_indices,
        target_steps=target_steps,
        cluster=cluster,
        partition=partition,
        account=account,
    )

    return {
        "us_restart_array_sbatch": str(restart_array_sbatch),
        "us_restart_validate_sbatch": str(restart_validate_sbatch),
        "submit_marker": str(us_dir / US_RESTART_SUBMIT_MARKER),
        "target_ns": target_ns,
        "target_steps": target_steps,
        "n_windows_prepared": len(image_indices),
        "per_image_last_step": per_image_last_step,
        "sbatch_account": account,
    }
