"""Per-image starting-state helpers for umbrella sampling.

Used by scripts/Umbrella_Sampling/prep/equil_images.py. For each spline image
of the converged string, the module builds a solvated starting state (nearest
node with its Cα replaced by the image) that is minimized (stage 1) and
thermalized (stage 2) under a Cα position restraint; the AdK example uses only
these two stages (cv_equil_ps: 0). An optional stage 3 (cv_equil_ps > 0; 100 ps
when the key is absent) runs MD under a CV bias (cv_equil_k_cv) plus an
rmsd-to-image bias (cv_equil_k_cart). The module also
writes the colvars config, a MANIFEST.yaml, and the SLURM array and validation
scripts that run and check the equilibration.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Sequence

import MDAnalysis as mda
import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import CubicSpline

from af_path.smwst.colvars import require_n_residues
from af_path.umbrella.submit_marker import EQUIL_SUBMIT_MARKER
from af_path.utils.config import resolve_project_root
from af_path.utils.kabsch import kabsch_align
from af_path.utils.site import gpu_job_site, sbatch_header_lines
from af_path.utils.md_protocol import md_export_block

__all__ = [
    "find_nearest_node",
    "kabsch_align",
    "compute_node_arc_lengths",
    "overwrite_ca_positions",
    "build_starting_state",
    "build_dual_bias_colvars",
    "validate_case_config",
    "write_manifest",
    "render_sbatch_array_script",
    "render_sbatch_validate_script",
    "prepare_case",
]


def find_nearest_node(image_arc: float, node_arcs: np.ndarray) -> int:
    """Return index of the node whose arc length is closest to image_arc.

    Parameters
    ----------
    image_arc : arc length of the image (Å)
    node_arcs : 1-D array of arc lengths of all nodes (Å)
    """
    return int(np.argmin(np.abs(node_arcs - image_arc)))


def compute_node_arc_lengths(node_ca: np.ndarray, ref_idx: int | None = None) -> np.ndarray:
    """Kabsch-align all nodes to a common reference, then return cumulative
    Cα-RMSD arc lengths.

    Parameters
    ----------
    node_ca : (n_nodes, n_ca, 3) coordinates
    ref_idx : alignment reference (default: middle node)
    """
    n_nodes = node_ca.shape[0]
    if ref_idx is None:
        ref_idx = n_nodes // 2
    aligned = np.zeros_like(node_ca)
    for i in range(n_nodes):
        aligned[i] = kabsch_align(node_ca[i], node_ca[ref_idx])
    arc = np.zeros(n_nodes)
    for i in range(1, n_nodes):
        diff = aligned[i] - aligned[i - 1]
        arc[i] = arc[i - 1] + float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
    return arc


def overwrite_ca_positions(
    universe: mda.Universe,
    new_ca_positions: np.ndarray,
    ca_selection: str = "protein and name CA",
) -> None:
    """Overwrite the Cα atom positions in-place. Sidechain + solvent untouched.

    Raises
    ------
    ValueError if the number of CA atoms doesn't match new_ca_positions rows.
    """
    ca = universe.select_atoms(ca_selection)
    if len(ca) != new_ca_positions.shape[0]:
        raise ValueError(
            f"CA count mismatch: universe has {len(ca)} CA atoms but "
            f"new positions has {new_ca_positions.shape[0]} rows"
        )
    ca.positions = new_ca_positions


def fast_write_pdb_ca_edits(
    template_pdb_path: str | list[str],
    output_pdb_path: str,
    new_ca_positions: np.ndarray | None = None,
    ca_b_factor: float = 0.0,
    non_ca_b_factor: float = 0.0,
    *,
    ca_resid_range: tuple[int, int],
    ligand_resid: int | None = None,
    ligand_resname: str | None = None,
    ligand_b_factor: float = 1.0,
    new_ligand_positions: np.ndarray | None = None,
) -> None:
    """Fast line-by-line PDB writer that overwrites Cα positions and/or the
    B-factor column, copying all other lines verbatim from a template PDB.

    Much faster than MDAnalysis's PDB writer for large solvated systems,
    because MDAnalysis re-serializes the entire topology. Only Cα positions
    (and ligand heavy atoms) and the B-factor column change; every other
    character is copied from the template.

    Parameters
    ----------
    template_pdb_path : path to a PDB file with the correct atom count and order,
                        OR a pre-read list of lines (cache-friendly for repeated
                        writes against the same template)
    output_pdb_path   : destination
    new_ca_positions  : (n_ca, 3) overwrite positions for Cα atoms;
                        None = keep template positions
    ca_b_factor       : value to write into B-factor column for Cα atoms
    non_ca_b_factor   : value to write into B-factor column for all other atoms
    ca_resid_range    : residue-id range treated as protein Cα (inclusive)
    ligand_resid      : if not None, also stamp B=ligand_b_factor on every atom
                        with this residue id AND residue name ligand_resname
                        whose name does not start with 'H' (i.e. ligand heavy
                        atoms).
    ligand_resname    : ligand residue name (config ligand.resname); required
                        when ligand_resid is given. The resid alone is not
                        enough: other residues (e.g. a water in another
                        segment) can share it.
    ligand_b_factor   : B-factor value for ligand heavy atoms when
                        ligand_resid is given (default 1.0 kcal/mol/Å²).
    new_ligand_positions : (n_lig_heavy, 3) overwrite positions for ligand heavy
                        atoms when ligand_resid is given, so the text PDB used
                        as NAMD `consref` matches start.coor.
                        None = keep template positions (apo).
    """
    if ligand_resid is not None and not ligand_resname:
        raise ValueError(
            "fast_write_pdb_ca_edits: ligand_resname is required when ligand_resid "
            "is given (the resid alone can match other residues, e.g. water)"
        )
    ca_count = 0
    lig_count = 0
    lo, hi = ca_resid_range
    # Accept either a path or a pre-read list of lines
    if isinstance(template_pdb_path, (list, tuple)):
        source_lines = template_pdb_path
    else:
        with open(template_pdb_path) as fin:
            source_lines = fin.readlines()

    out_lines: list[str] = []
    for line in source_lines:
        # Accept ATOM and HETATM records, so a ligand written as HETATM
        # keeps its restraint.
        if line.startswith("ATOM") or line.startswith("HETATM"):
            atom_name = line[12:16].strip()
            try:
                resid = int(line[22:26])
            except ValueError:
                resid = -1
            is_ca = atom_name == "CA" and lo <= resid <= hi
            is_lig_heavy = (
                ligand_resid is not None
                and resid == ligand_resid
                and line[17:21].strip() == ligand_resname
                and not atom_name.startswith("H")
            )
            if is_ca and new_ca_positions is not None:
                x, y, z = new_ca_positions[ca_count]
                line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
                ca_count += 1
            if is_lig_heavy and new_ligand_positions is not None:
                x, y, z = new_ligand_positions[lig_count]
                line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
                lig_count += 1
            if is_ca:
                b = ca_b_factor
            elif is_lig_heavy:
                b = ligand_b_factor
            else:
                b = non_ca_b_factor
            # PDB B-factor column: chars 61-66 (0-indexed 60-65, 6 wide)
            line = line[:60] + f"{b:6.2f}" + line[66:]
        out_lines.append(line)

    with open(output_pdb_path, "w") as fout:
        fout.writelines(out_lines)

    if new_ca_positions is not None and ca_count != len(new_ca_positions):
        raise ValueError(
            f"fast_write_pdb_ca_edits: expected {len(new_ca_positions)} Cα "
            f"atoms in template (resid {lo}-{hi}), found {ca_count}"
        )
    if new_ligand_positions is not None and lig_count != len(new_ligand_positions):
        raise ValueError(
            f"fast_write_pdb_ca_edits: expected {len(new_ligand_positions)} "
            f"ligand heavy atoms in template (resname {ligand_resname} "
            f"resid {ligand_resid}), "
            f"found {lig_count}"
        )


def _read_xsc_box(xsc_path) -> tuple[float, float, float] | None:
    """Return the orthorhombic box lengths (a, b, c) from the first data line of a NAMD .xsc
    (None if the file has no data line)."""
    with open(xsc_path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            # NAMD XSC: step a_x a_y a_z b_x b_y b_z c_x c_y c_z o_x o_y o_z ...
            return float(parts[1]), float(parts[5]), float(parts[9])
    return None


def build_starting_state(
    node_psf: str,
    node_pdb: str,
    node_coor: str,
    node_vel: str,
    node_xsc: str,
    spline_image_pdb: str,
    out_dir: str,
    image_idx: int,
    ca_restraint_k: float,
    ca_selection: str,
    *,
    ca_resid_range: tuple[int, int],
    cached_node_data: dict | None = None,
    ligand_resid: int | None = None,
    ligand_resname: str | None = None,
    ligand_b_factor: float = 1.0,
) -> dict:
    """Construct a fully-solvated starting state with Cα at the spline image.

    Loads the nearest node's solvated system, Kabsch-aligns the spline image's
    Cα to the node's current Cα, overwrites the node's Cα positions with the
    aligned spline Cα, writes new coor binary file, symlinks vel+xsc from the
    node (unchanged), and writes a CA-restraint PDB.

    ca_selection   : protein Cα atoms, e.g. "protein and name CA and resid 1-<n_residues>"
    ca_resid_range : the same residues as (first, last), for the PDB writer
    ligand_resid, ligand_resname : holo ligand (config ligand.resid / ligand.resname);
                     its heavy atoms get B=ligand_b_factor in the restraint PDB.
                     Both are needed: another residue (e.g. a water) can share the resid.

    Returns a dict of the written file paths (keys: start_pdb, start_coor,
    start_vel, start_xsc, restraint_pdb).

    cached_node_data, if provided, must be a dict with keys:
      'universe' (mda.Universe): pre-loaded node universe (will be mutated)
      'positions' (np.ndarray):  positions to reset the universe to each call
      'box'       (list[float]): 6-element unit cell [a, b, c, 90, 90, 90]
    When provided, skips loading node_psf/pdb/coor and reading node_xsc.
    """
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    if cached_node_data is not None:
        u = cached_node_data["universe"]
        # Reset positions from cache (previous call may have overwritten CA)
        u.atoms.positions = cached_node_data["positions"].copy()
        u.dimensions = list(cached_node_data["box"])
    else:
        # Load node system with binary coordinates
        u = mda.Universe(node_psf, node_pdb)
        u_coor = mda.Universe(node_psf, node_coor)
        u.atoms.positions = u_coor.atoms.positions.copy()

        # Read xsc for box dimensions
        box = _read_xsc_box(node_xsc)
        if box is not None:
            u.dimensions = [box[0], box[1], box[2], 90.0, 90.0, 90.0]

    # Load spline image Cα positions
    u_img = mda.Universe(spline_image_pdb)
    img_ca = u_img.select_atoms("name CA")
    node_ca_pos = u.select_atoms(ca_selection).positions

    if len(img_ca) != len(node_ca_pos):
        raise ValueError(
            f"CA count mismatch: node has {len(node_ca_pos)} CA, "
            f"image has {len(img_ca)}"
        )

    # Kabsch-align image CA to node's current CA positions
    aligned_img_ca = kabsch_align(img_ca.positions, node_ca_pos)

    # Overwrite node's CA with aligned image CA (in the MDAnalysis universe,
    # so the .coor written below has the correct positions).
    overwrite_ca_positions(u, aligned_img_ca, ca_selection=ca_selection)

    # Write new coor in NAMDBIN format (MDAnalysis picks the NAMDBIN writer
    # from the .coor extension).
    start_coor = out_dir_p / f"image_{image_idx:03d}_start.coor"
    u.atoms.write(str(start_coor))

    # Write start.pdb and ca_restraint.pdb via the fast line-by-line writer
    # that copies the node template and overwrites only the Cα positions and
    # the B-factor column. When a cache is provided, the pre-read template
    # lines are reused for every image.
    pdb_template = (cached_node_data["pdb_lines"]
                    if cached_node_data is not None
                       and "pdb_lines" in cached_node_data
                    else node_pdb)

    # Holo: copy the seed's ligand heavy-atom positions (from `u`) into
    # start.pdb (NAMD `consref`) and ca_restraint.pdb (NAMD `conskfile`), so the
    # k=1 ligand restraint during minimize/thermalize holds the ligand where it
    # starts.
    new_ligand_positions = None
    if ligand_resid is not None:
        if not ligand_resname:
            raise ValueError(
                "build_starting_state: ligand_resname is required when ligand_resid "
                "is given (the resid alone can match other residues, e.g. water)"
            )
        lig_heavy_sel = (f"resname {ligand_resname} and resid {ligand_resid} "
                         f"and not name H*")
        lig_atoms = u.select_atoms(lig_heavy_sel)
        new_ligand_positions = lig_atoms.positions.copy()

    start_pdb = out_dir_p / f"image_{image_idx:03d}_start.pdb"
    fast_write_pdb_ca_edits(
        template_pdb_path=pdb_template,
        output_pdb_path=str(start_pdb),
        new_ca_positions=aligned_img_ca,
        ca_b_factor=0.0,
        non_ca_b_factor=0.0,
        ca_resid_range=ca_resid_range,
        ligand_resid=ligand_resid,
        ligand_resname=ligand_resname,
        ligand_b_factor=0.0,  # start.pdb encodes positions only, no restraint k
        new_ligand_positions=new_ligand_positions,
    )

    restraint_pdb = out_dir_p / f"image_{image_idx:03d}_ca_restraint.pdb"
    fast_write_pdb_ca_edits(
        template_pdb_path=pdb_template,
        output_pdb_path=str(restraint_pdb),
        new_ca_positions=aligned_img_ca,
        ca_b_factor=ca_restraint_k,
        non_ca_b_factor=0.0,
        ca_resid_range=ca_resid_range,
        ligand_resid=ligand_resid,
        ligand_resname=ligand_resname,
        ligand_b_factor=ligand_b_factor,
        new_ligand_positions=new_ligand_positions,
    )

    # Symlink vel + xsc from node (unchanged)
    start_vel = out_dir_p / f"image_{image_idx:03d}_start.vel"
    start_xsc = out_dir_p / f"image_{image_idx:03d}_start.xsc"
    for target, src in [(start_vel, node_vel), (start_xsc, node_xsc)]:
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(Path(src).resolve())

    return {
        "start_pdb": str(start_pdb),
        "start_coor": str(start_coor),
        "start_vel": str(start_vel),
        "start_xsc": str(start_xsc),
        "restraint_pdb": str(restraint_pdb),
    }


def build_dual_bias_colvars(
    config: dict,
    cv_targets: Sequence[float],
    image_idx: int,
    spline_image_pdb: str,
    k_cv: float,
    k_cart: float,
    output_path: str,
    refs_dir: str | None = None,
) -> None:
    """Emit a colvars.conf with CV harmonic (block A) + rmsd-to-spline harmonic (block B).

    Block A is produced by the SMwST colvars writer selected for the config
    (af_path.smwst.colvars.get_colvars_writer); its force constants are patched
    from the default 0.0 to k_cv.

    Block B is an inline rmsd-to-image harmonic at center 0 with k_cart.
    """
    from af_path.smwst.colvars import get_colvars_writer

    cv_names = config["cv"]["names"]
    cv_type = config["cv"]["type"]
    n_residues = require_n_residues(config)

    writer = get_colvars_writer(config)
    writer_kwargs: dict = {}
    if cv_type == "pca_cartesian":
        if refs_dir is not None:
            writer_kwargs["mean_ca_pdb"] = os.path.join(refs_dir, "mean_ca.pdb")
        writer_kwargs["cv_names"] = list(cv_names)
    elif cv_type == "rmsd" and refs_dir is not None:
        writer_kwargs["refs_dir"] = refs_dir

    # Write block A to a temp file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".conf", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        writer(image_idx, list(cv_targets), tmp_path, config, **writer_kwargs)
        block_a = Path(tmp_path).read_text()
    finally:
        os.unlink(tmp_path)

    # Patch forceConstant of each restraint_<cv_name> block from 0.0 to k_cv.
    # Relies on the SMwST colvars writer emitting `name <restraint_X>` BEFORE
    # the `forceConstant` line in each harmonic block. The post-loop count
    # check raises if that ordering does not hold (otherwise the CV
    # biases would stay at 0).
    restraint_names = {f"restraint_{cv}" for cv in cv_names}
    patched: list[str] = []
    current_restraint = None
    n_patched = 0
    for line in block_a.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("name "):
            nm = stripped.split(None, 1)[1]
            current_restraint = nm if nm in restraint_names else None
        if current_restraint and stripped.startswith("forceConstant "):
            indent = line[: len(line) - len(line.lstrip())]
            patched.append(f"{indent}forceConstant {k_cv:.4f}\n")
            n_patched += 1
            continue
        patched.append(line)
    if n_patched != len(restraint_names):
        raise RuntimeError(
            f"build_dual_bias_colvars: expected to patch {len(restraint_names)} "
            f"forceConstant lines (one per CV restraint), patched {n_patched}. "
            f"Check that the SMwST colvars writer emits `name restraint_<cv>` "
            f"before `forceConstant` inside each harmonic block."
        )
    block_a_patched = "".join(patched)

    # Block B: rmsd-to-spline harmonic
    block_b = f"""
# --- rmsd-to-spline-image harmonic (Cartesian bias) ---
colvar {{
  name rmsd_spline
  rmsd {{
    atoms {{
      psfSegID PROT
      atomNameResidueRange CA 1-{n_residues}
    }}
    refPositionsFile {spline_image_pdb}
  }}
}}

harmonic {{
  name    restraint_rmsd_spline
  colvars rmsd_spline
  centers 0.0
  forceConstant {k_cart:.4f}
}}
"""
    Path(output_path).write_text(block_a_patched + block_b)


def validate_case_config(case: dict, case_name: str, n_spline_images: int) -> None:
    """Validate a case config entry. Raises ValueError with a clear message
    on any issue so the user sees it before any SLURM submission."""
    if case.get("cv_method") != "rmsd_to_image":
        raise ValueError(
            f"case {case_name}: cv_method must be 'rmsd_to_image', "
            f"got {case.get('cv_method')!r}"
        )
    if case.get("n_images") != n_spline_images:
        raise ValueError(
            f"case {case_name}: n_images={case.get('n_images')} does not match "
            f"{n_spline_images} files in images_spline/"
        )


def write_manifest(
    out_path,
    path_name: str,
    case_name: str,
    params: dict,
    entries: dict,
) -> None:
    """Write MANIFEST.yaml summarizing per-image setup.

    entries: dict[image_idx -> dict(nearest_node, cv_targets, node_psf, ...)]
    """
    data = {
        "path_name": path_name,
        "case_name": case_name,
        "params": params,
        "images": {int(i): v for i, v in entries.items()},
    }
    with open(out_path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


SBATCH_ARRAY_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
{site_sbatch_lines}#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time={time}
#SBATCH --array={array_spec}
#SBATCH --output={case_dir}/inputs/images_equilibrated/logs/image_%a_slurm.out
#SBATCH --error={case_dir}/inputs/images_equilibrated/logs/image_%a_slurm.out

if [ -n "${{AFPATH_SITE_SETUP:-}}" ]; then source "$AFPATH_SITE_SETUP" namd; fi
NAMD={namd_binary}
MANIFEST={manifest_path}
NAMD_TEMPLATE={namd_template}

export IMAGE_IDX=$SLURM_ARRAY_TASK_ID
IMG=$(printf "image_%03d" $IMAGE_IDX)

# Read MANIFEST.yaml to resolve per-image paths
NODE_IDX=$("${{AFPATH_PYTHON:-python3}}" -c "import yaml; print(yaml.safe_load(open('$MANIFEST'))['images'][$IMAGE_IDX]['nearest_node'])")
NODE_LABEL=$(printf "node_%02d" $NODE_IDX)

export NODE_IDX
export NODE_LABEL
export STRUCT_DIR={struct_dir}
export TOPPAR_DIR={toppar_dir}
export OUTPUT_DIR={case_dir}/inputs/images_equilibrated
export START_PDB=$OUTPUT_DIR/starting_states/${{IMG}}_start.pdb
export START_COOR=$OUTPUT_DIR/starting_states/${{IMG}}_start.coor
export START_VEL=$OUTPUT_DIR/starting_states/${{IMG}}_start.vel
export START_XSC=$OUTPUT_DIR/starting_states/${{IMG}}_start.xsc
export CA_RESTRAINT_PDB=$OUTPUT_DIR/starting_states/${{IMG}}_ca_restraint.pdb
export CA_RESTRAINT_K={ca_restraint_k}
export COLVARS_CONF=$OUTPUT_DIR/colvars/${{IMG}}_colvars.conf
export SPLINE_CA_PDB={case_dir}/inputs/images_spline/${{IMG}}_ca.pdb
export CV_BIAS_NAMES="{cv_bias_names}"
export CART_BIAS_NAME="{cart_bias_name}"
export K_CV={k_cv}
export K_CART={k_cart}
export MINIMIZE_STEPS={minimize_steps}
export THERMALIZE_STEPS={thermalize_steps}
export CVEQ_STEPS={cveq_steps}

# Ligand (holo only; empty block for apo)
{ligand_export_block}{md_export_block}

cd $OUTPUT_DIR
$NAMD +p4 +devices 0 $NAMD_TEMPLATE > $OUTPUT_DIR/logs/${{IMG}}_eq.log 2>&1
"""


def render_sbatch_array_script(
    out_path,
    job_name: str,
    array_spec: str,
    case_dir: str,
    manifest_path: str,
    namd_template: str,
    struct_dir: str,
    toppar_dir: str,
    cv_bias_names: list[str],
    cart_bias_name: str,
    k_cv: float,
    k_cart: float,
    ca_restraint_k: float = 100.0,
    minimize_steps: int = 5000,
    thermalize_steps: int = 2500,
    cveq_steps: int = 50000,
    namd_binary: str = "${AFPATH_NAMD:-namd3}",
    time: str = "00:30:00",
    ligand_export_block: str = "",
    md_export_block: str = "",
    cluster: str | None = None,
    partition: str | None = None,
    account: str | None = None,
) -> None:
    """Emit the SLURM array script for per-image NAMD runs.

    All paths (case_dir, manifest_path, namd_template, struct_dir, toppar_dir)
    must be absolute: SLURM copies the script to a spool directory and
    relative paths become unresolvable.

    ``namd_binary`` is written verbatim (the default shell expression resolves at
    job run time). ``cluster``/``partition``/``account`` become ``#SBATCH`` lines
    only when set (see af_path.utils.site).

    cv_bias_names is a list of colvars bias names (e.g. ["restraint_<cv1>",
    "restraint_<cv2>"]) that will be zeroed during minimize/thermalize
    and set to k_cv for dual-bias equilibration.

    cart_bias_name is the single rmsd-to-spline bias name (typically
    "restraint_rmsd_spline"); set to k_cart in stage 3.
    """
    content = SBATCH_ARRAY_TEMPLATE.format(
        job_name=job_name,
        site_sbatch_lines=sbatch_header_lines(cluster, partition, account),
        array_spec=array_spec,
        case_dir=str(Path(case_dir).resolve()),
        manifest_path=str(Path(manifest_path).resolve()),
        namd_template=str(Path(namd_template).resolve()),
        struct_dir=str(Path(struct_dir).resolve()),
        toppar_dir=str(Path(toppar_dir).resolve()),
        cv_bias_names=" ".join(cv_bias_names),
        cart_bias_name=cart_bias_name,
        k_cv=f"{k_cv:.4f}",
        k_cart=f"{k_cart:.4f}",
        ca_restraint_k=f"{ca_restraint_k:.4f}",
        minimize_steps=int(minimize_steps),
        thermalize_steps=int(thermalize_steps),
        cveq_steps=int(cveq_steps),
        ligand_export_block=ligand_export_block,
        md_export_block=md_export_block,
        namd_binary=namd_binary,
        time=time,
    )
    Path(out_path).write_text(content)
    Path(out_path).chmod(0o755)


SBATCH_VALIDATE_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
{site_sbatch_lines}#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output={path_root}/Free_Energy/Umbrella_Sampling/{case_name}/inputs/images_equilibrated/validation/slurm.out

# cd to project root so relative paths in config (e.g. the cv.definition_files JSONs)
# resolve correctly (SLURM runs from a spool directory otherwise).
cd {project_root}

"${{AFPATH_PYTHON:-python3}}" {validate_script} \\
    --path-root {path_root} \\
    --config    {config} \\
    --case-name {case_name} \\
    --image-index {image_index_arg}
"""


def render_sbatch_validate_script(
    out_path,
    job_name: str,
    validate_script: str,
    path_root: str,
    config: str,
    case_name: str,
    project_root: str,
    image_index_arg: str = "all",
    cluster: str | None = None,
    partition: str | None = None,
    account: str | None = None,
) -> None:
    """Emit the dependent validation sbatch script.

    project_root is the absolute path to the AF-Path project top (the working
    directory where relative paths in config.yaml resolve, e.g.
    reference/<system>/cv_definitions/). The emitted sbatch cds there before
    invoking the validator. Pass the same cluster as the array job
    (``--dependency`` does not cross clusters).
    """
    content = SBATCH_VALIDATE_TEMPLATE.format(
        job_name=job_name,
        site_sbatch_lines=sbatch_header_lines(cluster, partition, account),
        validate_script=validate_script,
        path_root=str(Path(path_root).resolve()),
        config=str(Path(config).resolve()),
        case_name=case_name,
        project_root=str(Path(project_root).resolve()),
        image_index_arg=image_index_arg,
    )
    Path(out_path).write_text(content)
    Path(out_path).chmod(0o755)


def prepare_case(
    path_root: str,
    config_path: str,
    case_name: str,
    image_indices: list[int],
) -> dict:
    """Orchestrator: prepare all inputs for a CV-equil run on given image indices.

    Returns a dict with keys: manifest, array_sbatch, validate_sbatch, submit_marker
    (the file the submitter writes just before submitting the array; see
    af_path.umbrella.submit_marker), n_images_prepared,
    sbatch_account (``slurm.account`` or None; the submitter passes it as ``--account``
    so that a config value beats ``SBATCH_ACCOUNT``).
    """
    from af_path.utils.config import load_config

    path_root_p = Path(path_root).resolve()
    config = load_config(config_path)
    n_residues = require_n_residues(config)
    ca_selection = f"protein and name CA and resid 1-{n_residues}"

    # Resolve case
    cases = config["umbrella_sampling"]["cases"]
    if case_name not in cases:
        raise KeyError(f"case {case_name!r} not found in {config_path}. "
                       f"Available: {list(cases.keys())}")
    case = cases[case_name]

    case_dir = path_root_p / "Free_Energy" / "Umbrella_Sampling" / case_name

    # Make output subdirs
    spline_dir = case_dir / "inputs" / "images_spline"
    cv_equil_dir = case_dir / "inputs" / "images_equilibrated"
    for sub in ["starting_states", "colvars", "logs", "validation"]:
        (cv_equil_dir / sub).mkdir(parents=True, exist_ok=True)

    # Validate config against on-disk spline images
    spline_pdbs = sorted(spline_dir.glob("image_*_ca.pdb"))
    n_spline = len(spline_pdbs)
    validate_case_config(case, case_name, n_spline_images=n_spline)

    # Auto-load PCA model when needed (cv_type=pca_cartesian paths use a
    # module-level cache in src/af_path/smwst/colvars/pca.py that must be
    # populated before the writer is invoked). The model file lives at
    # <path_root>/Node_Selection/pca_cache/pca_model.npz by convention.
    if config.get("cv", {}).get("type") == "pca_cartesian":
        pca_model_path = path_root_p / "Node_Selection" / "pca_cache" / "pca_model.npz"
        if not pca_model_path.exists():
            raise FileNotFoundError(
                f"PCA model required for cv_type=pca_cartesian but not found: "
                f"{pca_model_path}. Run node selection "
                f"(scripts/Node_Preparation/run_node_selection.py) for this path first; "
                f"it fits and caches the PCA model."
            )
        from af_path.smwst.colvars.pca import set_pca_model
        set_pca_model(str(pca_model_path))

    # Load the smoothed converged string + arc lengths
    cv_names = config["cv"]["names"]
    principal_curve_csv = path_root_p / "Free_Energy" / "Principal_Curve" / "results" / "principal_curve_200pts.csv"
    if not principal_curve_csv.exists():
        raise FileNotFoundError(f"smoothed converged string CSV missing: {principal_curve_csv}")

    arc_csv_path = spline_dir / "arc_length.csv"
    if not arc_csv_path.exists():
        raise FileNotFoundError(f"arc_length.csv missing: {arc_csv_path}")
    arc_csv = pd.read_csv(arc_csv_path)
    image_arcs = arc_csv["arc_length_angstrom"].values

    # Load node CA positions to compute node arc lengths
    nodes_dir = path_root_p / "SMwST" / "inputs" / "nodes"
    n_nodes = int(config["smwst"]["num_images"])
    node_ca = []
    for j in range(n_nodes):
        psf = nodes_dir / f"node_{j:02d}_ion.psf"
        pdb = nodes_dir / f"node_{j:02d}_ion.pdb"
        if not psf.exists() or not pdb.exists():
            raise FileNotFoundError(f"node {j} PSF/PDB missing: {psf} or {pdb}")
        u = mda.Universe(str(psf), str(pdb))
        node_ca.append(u.select_atoms(ca_selection).positions.copy())
    node_ca_arr = np.array(node_ca)
    node_arcs = compute_node_arc_lengths(node_ca_arr)

    # Per-image setup. Pre-compute each image's nearest node. Loading a
    # solvated node dominates prep time, so each unique nearest node is loaded
    # once and reused by all images that share it.
    refs_dir = str(path_root_p / "SMwST" / "inputs" / "refs")
    nearest_by_image = {
        i: find_nearest_node(image_arcs[i], node_arcs) for i in image_indices
    }
    unique_nodes = sorted(set(nearest_by_image.values()))
    print(f"  Pre-loading {len(unique_nodes)} unique nearest-node systems "
          f"(from {len(image_indices)} images)...")

    ligand_enabled = bool(config.get("ligand", {}).get("enabled", False))

    def _seed_coor(j: int) -> Path:
        """Coordinates the window's starting state is built from.

        Holo (free-ligand) US seeds each window from the joint protein+ligand
        medoid frame (node_NN_medoid.coor) when one is present. Being a single
        equilibrated frame, it keeps the side-chain contacts and the ligand pose
        mutually consistent. The spline image stays the restraint reference (the
        seed's Cα are overwritten with it in build_starting_state), so only the
        medoid's side chains and ligand are used. Apo (ligand.enabled false), or
        holo without a medoid file, uses node_NN_cveq.coor.
        """
        medoid = nodes_dir / f"node_{j:02d}_medoid.coor"
        if ligand_enabled and medoid.is_file():
            return medoid
        return nodes_dir / f"node_{j:02d}_cveq.coor"

    def _load_node_cache(j: int) -> dict:
        psf = nodes_dir / f"node_{j:02d}_ion.psf"
        pdb = nodes_dir / f"node_{j:02d}_ion.pdb"
        coor = _seed_coor(j)
        print(f"    node {j:02d}: seed = {coor.name}")
        xsc = nodes_dir / f"node_{j:02d}_cveq.xsc"
        u = mda.Universe(str(psf), str(pdb))
        u_coor = mda.Universe(str(psf), str(coor))
        u.atoms.positions = u_coor.atoms.positions.copy()
        # Read box dimensions from xsc
        box_a, box_b, box_c = _read_xsc_box(xsc) or (0.0, 0.0, 0.0)
        # Pre-read the template PDB lines into memory; fast_write_pdb_ca_edits
        # reuses this list for every image that maps to this node.
        with open(pdb) as f:
            pdb_lines = f.readlines()
        return {
            "universe": u,
            "positions": u.atoms.positions.copy(),
            "box": [box_a, box_b, box_c, 90.0, 90.0, 90.0],
            "pdb_lines": pdb_lines,
        }

    node_cache: dict[int, dict] = {j: _load_node_cache(j) for j in unique_nodes}

    # The smoothed converged string is the same for every image: read it and build one
    # CubicSpline per CV here, then evaluate it per image in the loop below.
    pc_df = pd.read_csv(principal_curve_csv)
    if "s" not in pc_df.columns:
        raise KeyError(f"smoothed converged string CSV {principal_curve_csv} has no 's' column")
    missing_cv_cols = [c for c in cv_names if c not in pc_df.columns]
    if missing_cv_cols:
        raise KeyError(
            f"CV columns {missing_cv_cols} not in {principal_curve_csv} "
            f"(has: {list(pc_df.columns)})"
        )
    s_col = pc_df["s"].values
    pc_splines = {c: CubicSpline(s_col, pc_df[c].values) for c in cv_names}

    # Case-level force constants used by every image.
    ca_restraint_k = case.get("cv_equil_ca_restraint_k", 100.0)
    k_cv_val = case.get("cv_equil_k_cv", 50.0)
    k_cart_val = case.get("cv_equil_k_cart", 10.0)

    # Ligand info (holo only). For apo, get_ligand_resid / get_ligand_resname
    # return None and build_ligand_export_block returns "" (no ligand block in
    # the sbatch).
    from af_path.umbrella.ligand import (
        build_ligand_export_block,
        get_ligand_resid,
        get_ligand_resname,
    )
    ligand_resid = get_ligand_resid(config)
    ligand_resname = get_ligand_resname(config)

    node_psf_by_idx = {
        j: str(nodes_dir / f"node_{j:02d}_ion.psf") for j in unique_nodes
    }

    entries = {}
    for i in image_indices:
        s_i = i / (n_spline - 1)
        cv_targets = [float(pc_splines[c](s_i)) for c in cv_names]
        j = nearest_by_image[i]

        # Build starting state using the cached node universe
        build_starting_state(
            node_psf=node_psf_by_idx[j],
            node_pdb=str(nodes_dir / f"node_{j:02d}_ion.pdb"),
            node_coor=str(_seed_coor(j)),
            node_vel=str(nodes_dir / f"node_{j:02d}_cveq.vel"),
            node_xsc=str(nodes_dir / f"node_{j:02d}_cveq.xsc"),
            spline_image_pdb=str(spline_pdbs[i]),
            out_dir=str(cv_equil_dir / "starting_states"),
            image_idx=i,
            ca_restraint_k=ca_restraint_k,
            ca_selection=ca_selection,
            ca_resid_range=(1, n_residues),
            cached_node_data=node_cache[j],
            ligand_resid=ligand_resid,
            ligand_resname=ligand_resname,
        )

        # Build colvars config
        build_dual_bias_colvars(
            config=config,
            cv_targets=cv_targets,
            image_idx=i,
            spline_image_pdb=str(spline_pdbs[i]),
            k_cv=k_cv_val,
            k_cart=k_cart_val,
            output_path=str(cv_equil_dir / "colvars" / f"image_{i:03d}_colvars.conf"),
            refs_dir=refs_dir,
        )

        entries[i] = {
            "nearest_node": int(j),
            "cv_targets": cv_targets,
            "node_psf": node_psf_by_idx[j],
        }

    # Write MANIFEST
    manifest_path = cv_equil_dir / "MANIFEST.yaml"
    write_manifest(
        manifest_path,
        path_name=config.get("path_name", path_root_p.name),
        case_name=case_name,
        params={
            "k_cv": case.get("cv_equil_k_cv", 50.0),
            "k_cart": case.get("cv_equil_k_cart", 10.0),
            "cv_equil_ps": case.get("cv_equil_ps", 100),
            "minimize_steps": case.get("cv_equil_minimize_steps", 5000),
            "thermalize_ps": case.get("cv_equil_thermalize_ps", 5),
        },
        entries=entries,
    )

    # Emit sbatch scripts
    array_spec = ",".join(str(i) for i in image_indices)
    array_sbatch = case_dir / "equil_array.sbatch"
    project_root = resolve_project_root()
    cv_bias_names = [f"restraint_{n}" for n in cv_names]
    k_cv_val = float(case.get("cv_equil_k_cv", 50.0))
    k_cart_val = float(case.get("cv_equil_k_cart", 10.0))
    minimize_steps_val = int(case.get("cv_equil_minimize_steps", 5000))
    thermalize_ps = float(case.get("cv_equil_thermalize_ps", 5.0))
    thermalize_steps_val = int(thermalize_ps * 500)  # 2 fs timestep: 500 steps per ps
    cv_equil_ps = float(case.get("cv_equil_ps", 100.0))
    cveq_steps_val = int(cv_equil_ps * 500)
    ca_restraint_k_val = float(case.get("cv_equil_ca_restraint_k", 100.0))

    ligand_export_block = build_ligand_export_block(
        config=config,
        project_root=project_root,
        path_root=path_root_p,
        struct_dir=nodes_dir,
    )
    # One GPU-class cluster for the array and its validate job (--dependency cannot cross clusters)
    site_cluster, site_partition, site_account = gpu_job_site(config)
    render_sbatch_array_script(
        out_path=array_sbatch,
        job_name=f"equil_{case_name}",
        array_spec=array_spec,
        case_dir=str(case_dir),
        manifest_path=str(manifest_path),
        namd_template=str(project_root / "scripts" / "Umbrella_Sampling" / "namd" / "equil_image.namd"),
        struct_dir=str(nodes_dir),
        toppar_dir=str(path_root_p / "SMwST" / "inputs" / "toppar"),
        cv_bias_names=cv_bias_names,
        cart_bias_name="restraint_rmsd_spline",
        k_cv=k_cv_val,
        k_cart=k_cart_val,
        ca_restraint_k=ca_restraint_k_val,
        minimize_steps=minimize_steps_val,
        thermalize_steps=thermalize_steps_val,
        cveq_steps=cveq_steps_val,
        ligand_export_block=ligand_export_block,
        md_export_block=md_export_block(config),
        cluster=site_cluster,
        partition=site_partition,
        account=site_account,
    )

    validate_sbatch = case_dir / "equil_validate.sbatch"
    render_sbatch_validate_script(
        out_path=validate_sbatch,
        job_name=f"equil_validate_{case_name}",
        validate_script=str(project_root / "scripts" / "Umbrella_Sampling" / "analyze" / "validate_equil.py"),
        path_root=str(path_root_p),
        config=config_path,
        case_name=case_name,
        project_root=str(project_root),
        image_index_arg="all" if len(image_indices) == n_spline else array_spec,
        cluster=site_cluster,
        partition=site_partition,
        account=site_account,
    )

    return {
        "manifest": str(manifest_path),
        "array_sbatch": str(array_sbatch),
        "validate_sbatch": str(validate_sbatch),
        "submit_marker": str(cv_equil_dir / EQUIL_SUBMIT_MARKER),
        "n_images_prepared": len(image_indices),
        "sbatch_account": site_account,
    }
