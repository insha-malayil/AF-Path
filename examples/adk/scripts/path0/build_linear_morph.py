#!/usr/bin/env python3
"""
build_linear_morph.py: Generate n_frames Cartesian-linearly-interpolated frames
between two crystal endpoints (open + closed), for use as SMwST initial nodes
in a Path_0 control run.

Reads:
  examples/adk/configs/apo/path_0.yaml  ->  linear_morph block (n_frames, endpoints, atom_set, output paths)

Writes:
  <output_structures_dir>/node_NN.pdb       (N or backbone or Cα atoms, per atom_set)
  <output_string_csv>                       (node, theta_NMP, theta_LID; n_frames rows)
  <output_diagnostics_dir>/config_snapshot.yaml
  <output_diagnostics_dir>/morph_frames.csv (α, theta_NMP, theta_LID, rmsd_to_open_ca, rmsd_to_closed_ca)
  <log_dir>/build_linear_morph.log
  <log_dir>/morph_alignment.log

Usage:
  python examples/adk/scripts/path0/build_linear_morph.py examples/adk/configs/apo/path_0.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

import csv
import json
import logging

from af_path.utils.config import resolve_project_root


# ---------- Helper functions ----------

def read_atoms(pdb_path, atom_names):
    """Parse a PDB file. Return (resids, atom_names_per_res, coords).

    Reads ATOM records, picks the atoms matching `atom_names` (in the order given)
    for each residue. The two source crystals (4AKE, 1AKE in examples/adk/inputs/apo/)
    are pre-cleaned (no alt locations, no inserts). The parse reads fixed PDB
    columns, so input PDBs must have no alt locations or insertion codes.

    Parameters
    ----------
    pdb_path : str
    atom_names : list of str
        e.g. ["CA"] for Cα-only, or ["N","CA","C","O"] for backbone.

    Returns
    -------
    resids : list of int
        Residue sequence numbers in order of appearance.
    atom_names_per_res : list of str
        Flat list, length len(resids) * len(atom_names).
        For resid R and atom_name A, the entry at index resids.index(R)*len(atom_names) + atom_names.index(A) is A.
    coords : np.ndarray shape (len(resids) * len(atom_names), 3)

    Notes
    -----
    As a side effect, sets ``read_atoms._last_resnames`` (list of str, length
    ``len(resids)``) as a function attribute. Each entry is the 3-letter
    residue name for the corresponding entry in *resids*, in the same order.
    ``write_pdb`` reads this attribute to recover residue names without
    requiring a 4th return value. Each call overwrites the previous one. If
    you need resnames from two PDBs in sequence, capture
    ``read_atoms._last_resnames`` immediately after each call.
    """
    wanted = list(atom_names)
    per_res = {}  # resid -> {atom_name: (x, y, z)}
    resid_order = []
    resnames = {}  # resid -> 3-letter residue name (kept for write_pdb)

    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in wanted:
                continue
            resname = line[17:20].strip()
            resid = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            if resid not in per_res:
                per_res[resid] = {}
                resid_order.append(resid)
                resnames[resid] = resname
            per_res[resid][atom_name] = (x, y, z)

    # Validate: every residue must have every wanted atom
    missing = []
    for r in resid_order:
        for a in wanted:
            if a not in per_res[r]:
                missing.append((r, a))
    if missing:
        raise ValueError(
            f"Missing atoms in {pdb_path}: {missing[:5]}{' ...' if len(missing) > 5 else ''}"
        )

    # Stash resnames on the function so write_pdb can recover them. Avoids a 4th
    # return value while keeping the API tight.
    read_atoms._last_resnames = [resnames[r] for r in resid_order]

    coords = np.zeros((len(resid_order) * len(wanted), 3))
    atom_names_per_res = []
    for i, r in enumerate(resid_order):
        for j, a in enumerate(wanted):
            coords[i * len(wanted) + j] = per_res[r][a]
            atom_names_per_res.append(a)

    return resid_order, atom_names_per_res, coords


def kabsch(P, Q):
    """Compute the rigid-body transform R, t that minimizes ||R·P + t − Q||.

    Uses standard SVD-based Kabsch. Handles the reflection case (det < 0) by
    flipping the sign of the third singular vector. Returns the post-transform
    RMSD as a convenience.

    Parameters
    ----------
    P, Q : np.ndarray shape (N, 3)

    Returns
    -------
    R : np.ndarray (3, 3)
    t : np.ndarray (3,)
    rmsd : float
    """
    if P.shape != Q.shape:
        raise ValueError(f"shape mismatch: P {P.shape} vs Q {Q.shape}")

    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ

    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cQ - R @ cP

    aligned = (R @ P.T).T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return R, t, rmsd


def interpolate_frames(coords_open, coords_closed_aligned, n_frames):
    """Linearly interpolate between two coordinate sets.

    Frame k uses α = k / (n_frames − 1), so frame 0 = coords_open exactly and
    frame n_frames−1 = coords_closed_aligned exactly.

    Parameters
    ----------
    coords_open : np.ndarray shape (M, 3)
    coords_closed_aligned : np.ndarray shape (M, 3)
    n_frames : int (≥ 2)

    Returns
    -------
    np.ndarray shape (n_frames, M, 3)
    """
    if coords_open.shape != coords_closed_aligned.shape:
        raise ValueError(
            f"shape mismatch: {coords_open.shape} vs {coords_closed_aligned.shape}")
    if n_frames < 2:
        raise ValueError(f"n_frames must be ≥ 2, got {n_frames}")

    alphas = np.linspace(0.0, 1.0, n_frames).reshape(n_frames, 1, 1)
    # broadcasting: (n_frames, 1, 1) * (1, M, 3) -> (n_frames, M, 3)
    return (1 - alphas) * coords_open[None, :, :] + alphas * coords_closed_aligned[None, :, :]


def write_pdb(coords, resids, residue_names, atom_names, output_path):
    """Write a PDB file in the project's per-node-PDB format (psfgen-compatible).

    Format mirrors `scripts/SMwST/prep/00_create_refs.py::write_ca_pdb` (segID=PROT,
    chain A, single conformation, no header). When atom_names contains more than
    one entry, each residue gets one ATOM record per atom in the given order.

    Parameters
    ----------
    coords : np.ndarray shape (N*M, 3)
        Flat coords, with atoms grouped by residue: atom 0 = (res 0, atom_names[0]),
        atom 1 = (res 0, atom_names[1]), ..., atom M = (res 1, atom_names[0]), ...
    resids : list of int, length N
    residue_names : list of str, length N (3-letter; e.g. "MET")
    atom_names : list of str, length M (e.g. ["N","CA","C","O"])
    output_path : str
    """
    n_res = len(resids)
    n_atoms_per_res = len(atom_names)
    expected = n_res * n_atoms_per_res
    if coords.shape != (expected, 3):
        raise ValueError(
            f"coords shape {coords.shape} doesn't match {n_res}*{n_atoms_per_res}={expected} atoms")
    if len(residue_names) != n_res:
        raise ValueError(f"residue_names length {len(residue_names)} != n_res {n_res}")

    with open(output_path, "w") as f:
        serial = 1
        for i, (resid, resname) in enumerate(zip(resids, residue_names)):
            for j, aname in enumerate(atom_names):
                x, y, z = coords[i * n_atoms_per_res + j]
                # PDB ATOM format. Columns (1-indexed): 1-6 record, 7-11 serial,
                # 13-16 atom name (left-justified for >2-char names), 18-20 resName,
                # 22 chainID, 23-26 resSeq, 31-38 x, 39-46 y, 47-54 z,
                # 55-60 occ, 61-66 bfac, 73-76 segID.
                # The atom-name column is fiddly: 1-2 char names get a leading space.
                if len(aname) >= 4:
                    aname_field = aname[:4]
                else:
                    aname_field = (" " + aname).ljust(4)
                f.write(
                    f"ATOM  {serial:5d} {aname_field} {resname:>3s} A{resid:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}      PROT\n"
                )
                serial += 1
        f.write("END\n")


def _extract_ca_to_ref(src_pdb, out_path):
    """Extract Cα ATOM records from a heavy-atom crystal PDB to a Cα-only ref PDB.

    Output matches ``af_path.smwst.refs.extract_ca_pdb``: each kept line is
    truncated/padded to 72 chars and "PROT" appended as the segID, followed by a
    trailing END record. These refs are the ``refPositionsFile`` for the
    anchored-endpoint Cα-RMSD restraint used in ``05_cv_equil.namd`` (node_00 ->
    ref_open_ca, node_24 -> ref_closed_ca). ``00_create_refs.py`` emits these for
    ``cv.type: rmsd`` and for ``cv.type: geometric`` when endpoints are anchored;
    For Path_0 (a standalone linear-morph control) this script emits them.
    """
    kept = []
    with open(src_pdb) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[12:16].strip() != "CA":
                continue
            kept.append(line[:72].ljust(72) + "PROT\n")
    with open(out_path, "w") as f:
        for line in kept:
            f.write(line)
        f.write("END\n")
    return len(kept)


def compute_cvs_direct(coords_ca, cv_definitions):
    """Compute θ_NMP and θ_LID from a single frame's Cα coordinates.

    Both angles are defined identically: given three residue subsets (domain1,
    domain2, hinge), compute their geometric centers (centers of mass with
    equal weights, Cα-only), then the angle between vectors
    (domain1_COM − hinge_COM) and (domain2_COM − hinge_COM).

    Parameters
    ----------
    coords_ca : np.ndarray shape (214, 3)
        Cα coords in residue order 1..214 (resid 1 at index 0).
    cv_definitions : dict
        Parsed `examples/adk/inputs/cv_definitions/geometric_config.json`. Must contain
        a `filter_criteria` list with entries named "q1_angle" (theta_NMP) and
        "q2_angle" (theta_LID), each with `indices.domain1`, `indices.domain2`,
        and `indices.hinge` (1-based PDB residue numbers).

    Returns
    -------
    dict {"theta_NMP": float (degrees), "theta_LID": float (degrees)}
    """
    name_map = {"q1_angle": "theta_NMP", "q2_angle": "theta_LID"}
    result = {}
    for criterion in cv_definitions["filter_criteria"]:
        name = criterion["name"]
        if name not in name_map:
            continue
        idx = criterion["indices"]
        # 1-based PDB resids -> 0-based array indices
        d1 = np.array([coords_ca[r - 1] for r in idx["domain1"]])
        d2 = np.array([coords_ca[r - 1] for r in idx["domain2"]])
        hinge = np.array([coords_ca[r - 1] for r in idx["hinge"]])

        com_d1 = d1.mean(axis=0)
        com_d2 = d2.mean(axis=0)
        com_hinge = hinge.mean(axis=0)

        v1 = com_d1 - com_hinge
        v2 = com_d2 - com_hinge
        cos_theta = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        cos_theta = max(-1.0, min(1.0, cos_theta))  # clamp for safety
        theta_deg = float(np.degrees(np.arccos(cos_theta)))
        result[name_map[name]] = theta_deg

    if set(result.keys()) != {"theta_NMP", "theta_LID"}:
        raise ValueError(
            f"cv_definitions must define both q1_angle and q2_angle; got {result.keys()}")
    return result


# ---------- Main orchestration ----------

def _resolve_path(maybe_relative, project_root):
    """Resolve a possibly-relative path against project_root."""
    p = Path(maybe_relative)
    return p if p.is_absolute() else project_root / p


def _setup_logging(log_dir):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    main_log = log_dir / "build_linear_morph.log"
    align_log = log_dir / "morph_alignment.log"

    # Reset the root logger between runs.
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(main_log, mode="w")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    root.setLevel(logging.INFO)

    return main_log, align_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=str, help="Path to path_0.yaml")
    parser.add_argument("--atoms", choices=["backbone", "ca"], default=None)
    parser.add_argument("--n-frames", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--kabsch-align", dest="kabsch_align", action="store_true", default=None,
                        help="Kabsch-align closed crystal onto open before interpolation "
                             "(default; CV-clean linear morph in the open-crystal coordinate frame)")
    parser.add_argument("--no-kabsch-align", dest="kabsch_align", action="store_false",
                        help="Skip Kabsch alignment; interpolate between the raw crystal "
                             "coordinates directly. The protein 'translates+rotates' between "
                             "frames in 3D, but CV values are unchanged (angles between domain "
                             "COMs are rotation/translation-invariant). Useful when you want "
                             "the morph's global bounding box to match an AF-derived path's "
                             "without changing solvate_padding.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    project_root = resolve_project_root()

    cfg = yaml.safe_load(open(config_path))
    lm = cfg["linear_morph"]

    atoms = args.atoms or lm.get("atom_set", "backbone")
    n_frames = args.n_frames or lm.get("n_frames", cfg["smwst"]["num_images"])
    log_dir = args.log_dir or lm["log_dir"]
    log_dir = _resolve_path(log_dir, project_root)
    # kabsch_align: True (default) -> align closed to open before interp (canonical "linear morph"
    # in the open-frame coord system). False -> interpolate raw coords directly (frames spread
    # in 3D between the two crystals' PDB-emitted positions; CVs unchanged because they're
    # rotation/translation-invariant, but the bounding box ends up larger to accommodate the
    # spread; useful for matching an AF-derived path's box).
    if args.kabsch_align is not None:
        kabsch_align = args.kabsch_align
    else:
        kabsch_align = lm.get("kabsch_align", True)

    main_log, align_log = _setup_logging(log_dir)
    log = logging.getLogger(__name__)

    log.info("build_linear_morph starting; atoms=%s n_frames=%d dry_run=%s kabsch_align=%s",
             atoms, n_frames, args.dry_run, kabsch_align)

    if atoms == "ca":
        atom_names = ["CA"]
    elif atoms == "backbone":
        atom_names = ["N", "CA", "C", "O"]
    else:
        raise ValueError(f"invalid atoms={atoms}")

    open_pdb = _resolve_path(lm["endpoint_open"], project_root)
    closed_pdb = _resolve_path(lm["endpoint_closed"], project_root)
    cv_defs_path = _resolve_path(
        lm.get("cv_definitions", "examples/adk/inputs/cv_definitions/geometric_config.json"),
        project_root)

    log.info("reading open: %s", open_pdb)
    resids_open, anames_open, atoms_open = read_atoms(str(open_pdb), atom_names)
    resnames_open = list(read_atoms._last_resnames)
    log.info("reading closed: %s", closed_pdb)
    resids_closed, _, atoms_closed = read_atoms(str(closed_pdb), atom_names)

    if resids_open != resids_closed:
        raise ValueError("resid sets differ between open and closed PDBs")

    # Extract Cα subset for alignment + CV computation regardless of kabsch flag.
    # For atoms=ca, atoms_open IS the Cα array. For atoms=backbone, Cα is extracted.
    if atoms == "ca":
        ca_open = atoms_open
        ca_closed = atoms_closed
    else:
        ca_idx = [i for i, n in enumerate(anames_open) if n == "CA"]
        ca_open = atoms_open[ca_idx]
        ca_closed = atoms_closed[ca_idx]

    if kabsch_align:
        # Standard linear morph: align closed to open first, then interpolate in the
        # open's coordinate frame. The protein doesn't "translate" between frames in 3D;
        # it just morphs conformation.
        R, t, ca_rmsd = kabsch(ca_closed, ca_open)
        log.info("Kabsch: Cα-RMSD after alignment = %.4f Å", ca_rmsd)
        with open(align_log, "w") as f:
            f.write(f"Mode: Kabsch-aligned (closed -> open)\n")
            f.write(f"R =\n{R}\n")
            f.write(f"t = {t}\n")
            f.write(f"Cα-RMSD after alignment = {ca_rmsd:.6f} Å\n")
            f.write(f"resid count = {len(resids_open)}\n")
        atoms_closed_for_interp = (R @ atoms_closed.T).T + t
    else:
        # No Kabsch: interpolate raw coords. Frame 0 = open at its PDB position;
        # frame N-1 = closed at its PDB position. Intermediate frames span 3D between
        # the two crystals' centroids. CV values are unaffected (rotation/translation-
        # invariant) but the global bounding box is larger.
        # Still record Kabsch diagnostics for traceability.
        R, t, ca_rmsd_kabsch = kabsch(ca_closed, ca_open)
        ca_rmsd_raw = float(np.sqrt(np.mean(np.sum((ca_closed - ca_open) ** 2, axis=1))))
        centroid_offset = float(np.linalg.norm(ca_closed.mean(axis=0) - ca_open.mean(axis=0)))
        log.info("No Kabsch (raw-coord morph): Cα-RMSD raw=%.4f Å, "
                 "centroid offset=%.4f Å (Kabsch would have given %.4f Å RMSD post-align)",
                 ca_rmsd_raw, centroid_offset, ca_rmsd_kabsch)
        with open(align_log, "w") as f:
            f.write(f"Mode: NO Kabsch alignment (raw-coord linear morph)\n")
            f.write(f"Cα-RMSD raw (no alignment) = {ca_rmsd_raw:.6f} Å\n")
            f.write(f"Centroid offset (closed - open) = {centroid_offset:.6f} Å\n")
            f.write(f"For reference, Kabsch alignment WOULD have given:\n")
            f.write(f"  R =\n{R}\n")
            f.write(f"  t = {t}\n")
            f.write(f"  Cα-RMSD after alignment = {ca_rmsd_kabsch:.6f} Å\n")
            f.write(f"  (Kabsch transform recorded but NOT applied to the morph.)\n")
            f.write(f"resid count = {len(resids_open)}\n")
        atoms_closed_for_interp = atoms_closed  # raw, no transform

    # Generate frames
    frames = interpolate_frames(atoms_open, atoms_closed_for_interp, n_frames)
    log.info("generated %d frames, atom-count per frame = %d", n_frames, frames.shape[1])

    # For diagnostic rmsd_to_closed_ca: when kabsch_align=True, closed has been
    # rotated/translated to the open frame, so frame_24 == ca_closed_aligned at α=1.
    # When kabsch_align=False, frame_24 == ca_closed (raw), so use that.
    if kabsch_align:
        ca_closed_in_frame = frames[-1] if atoms == "ca" else frames[-1][ca_idx]
    else:
        ca_closed_in_frame = ca_closed

    # Compute CVs per frame (extract Cα subset first if atoms=backbone)
    with open(cv_defs_path) as f:
        cv_defs = json.load(f)
    morph_rows = []
    for k in range(n_frames):
        alpha = k / (n_frames - 1)
        frame_coords = frames[k]
        if atoms == "ca":
            ca_frame = frame_coords
        else:
            ca_frame = frame_coords[ca_idx]
        cvs = compute_cvs_direct(ca_frame, cv_defs)
        rmsd_open = float(np.sqrt(np.mean(np.sum((ca_frame - ca_open) ** 2, axis=1))))
        rmsd_closed = float(np.sqrt(np.mean(np.sum((ca_frame - ca_closed_in_frame) ** 2, axis=1))))
        morph_rows.append({
            "frame": k, "alpha": alpha,
            "theta_NMP": cvs["theta_NMP"], "theta_LID": cvs["theta_LID"],
            "rmsd_to_open_ca": rmsd_open, "rmsd_to_closed_ca": rmsd_closed,
        })

    # Write morph_frames.csv (always; even in dry-run)
    diag_dir = _resolve_path(lm["output_diagnostics_dir"], project_root)
    diag_dir.mkdir(parents=True, exist_ok=True)
    morph_csv = diag_dir / "morph_frames.csv"
    with open(morph_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(morph_rows[0].keys()))
        w.writeheader()
        for row in morph_rows:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v
                        for k, v in row.items()})
    log.info("wrote diagnostics: %s", morph_csv)

    # Snapshot the resolved config (always)
    snap_path = diag_dir / "config_snapshot.yaml"
    with open(snap_path, "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False)

    # Emit anchored-endpoint Cα reference PDBs. The 05_cv_equil colvars on
    # node_00 and node_24 use these as refPositionsFile for the k=5 Cα-RMSD
    # anchor. Derived path: inputs/structures -> inputs/refs.
    structures_dir = _resolve_path(lm["output_structures_dir"], project_root)
    refs_dir = structures_dir.parent / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    n_open = _extract_ca_to_ref(str(open_pdb), str(refs_dir / "ref_open_ca.pdb"))
    n_closed = _extract_ca_to_ref(str(closed_pdb), str(refs_dir / "ref_closed_ca.pdb"))
    log.info("wrote anchor refs: %d Cα -> %s, %d Cα -> %s",
             n_open, refs_dir / "ref_open_ca.pdb",
             n_closed, refs_dir / "ref_closed_ca.pdb")

    if args.dry_run:
        log.info("dry-run mode: skipping PDB writes")
        return 0

    # Write the 25 morph PDBs + the initial_string CSV
    structures_dir.mkdir(parents=True, exist_ok=True)
    for k in range(n_frames):
        out_pdb = structures_dir / f"node_{k:02d}.pdb"
        # Flatten frame_coords for write_pdb (it expects (N*M, 3))
        write_pdb(frames[k], resids_open, resnames_open, atom_names, str(out_pdb))
    log.info("wrote %d morph PDBs to %s", n_frames, structures_dir)

    string_csv = _resolve_path(lm["output_string_csv"], project_root)
    string_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(string_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "theta_NMP", "theta_LID"])
        for row in morph_rows:
            w.writerow([row["frame"],
                        f"{row['theta_NMP']:.10f}",
                        f"{row['theta_LID']:.10f}"])
    log.info("wrote SMwST initial string: %s", string_csv)

    log.info("build_linear_morph complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
