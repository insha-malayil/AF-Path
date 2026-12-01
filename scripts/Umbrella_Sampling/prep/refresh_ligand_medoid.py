#!/usr/bin/env python3
"""refresh_ligand_medoid.py -- pick a joint protein+ligand medoid seed per node (holo US).

Holo (ligand) runs only. Run after refresh_nodes_from_converged.py and before
equil_images.py for holo free-ligand Umbrella Sampling.

The selections come from the path config (--config): the ligand heavy atoms from
``ligand.basin_check.ligand_heavy``, the Cα alignment set from ``system.n_residues``
("protein and name CA and resid 1-<n_residues>") and the rest from ``ligand.medoid``
(salt_bridge_sidechain_selection, salt_bridge_probes, probe_target, mobility_groups);
the node count from ``smwst.num_images``.

Two distinct artifacts, kept separate
-------------------------------------
  - Restraint reference = the iteration-averaged, splined Cα. Produced by the
    sibling script `refresh_nodes_from_converged.py` (Cα-only mean -> spline_images).
    Averaging is correct there: it is only a smooth target the harmonic bias pulls
    toward, never physical atoms. This script does not touch it.
  - Seed (starting) structure = a single real converged frame whose protein side
    chains and ligand come from the same snapshot, so the equilibrated protein-ligand
    salt bridges travel intact and there is no graft seam. This is what this script
    builds: `node_NN_medoid.{coor,pdb}`.

The seed is a medoid, a frame from the trajectory, because averaging the coordinates of a
flexible group distorts its rings and bonds.

What it does, per node NN, over the post-convergence window [conv_iter, last_iter]
-------------------------------------------------------------------------------
  1. Read the chassis (SMwST/inputs/nodes/node_NN_ion.{psf,pdb}); seed Cα frame.
  2. For each iter's equil.coor, compute the Cα->seed Kabsch transform and apply
     that same rigid transform to the whole frame, so protein and ligand are
     carried together into one common (seed) frame, relative geometry preserved.
  3. Joint selection = ligand heavy atoms + salt-bridge side-chain heavy atoms
     (ligand.medoid.salt_bridge_sidechain_selection).
     Joint medoid = the single frame with min RMSD (over the joint set) to the
     joint per-atom mean. A real frame -> physical bonds + equilibrated salt bridges.
  4. Unimodality guard on the ligand-heavy pose distribution (leader clustering by
     ligand RMSD). If multimodal, take the medoid of the most-populated cluster and
     flag the node (a global mean could fall in an unphysical gap between poses).
  5. Write the medoid frame's full system to SMwST/inputs/nodes/node_NN_medoid.coor
     (NAMDBIN) + node_NN_medoid.pdb (text). image_prep.py sources the seed from
     these when present (holo only); cveq.* are left untouched.
  6. Diagnostics CSV: medoid iter, medoid-vs-mean RMSD, per-group ligand mobility
     (<label>_rmsf), cluster count + populations (unimodality verdict), and the
     medoid frame's salt-bridge probe distances (sb_<label>), so each node's
     ligand stationarity + salt-bridge integrity are visible at seed time.

This script is holo-only by construction (it selects a ligand). apo never invokes
it and image_prep only looks for node_NN_medoid.* when ligand.enabled is true.

Read inputs:  SMwST/inputs/nodes/node_NN_ion.{psf,pdb},
              SMwST/results/smwst/iter_NNN/node_NN/equil.coor
Write:        SMwST/inputs/nodes/node_NN_medoid.{coor,pdb}
              SMwST/inputs/nodes/medoid_diagnostics/joint_medoid_summary.csv

Usage (cwd = project root):
  python scripts/Umbrella_Sampling/prep/refresh_ligand_medoid.py \\
      --path-root <holo_run_dir> --config configs/<protein>/<variant>/<path>.yaml \\
      --conv-iter <first_converged_iter> --last-iter <last_iter> \\
      [--cluster-cutoff 2.0] [--unimodal-frac 0.7] [--dry-run]

  Pass --last-iter explicitly: the default is the highest iteration on disk,
  which changes when SMwST is extended. --dry-run writes the CSV only (no
  .coor/.pdb). Normally the window matches the one given to
  refresh_nodes_from_converged.py.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array

from af_path.smwst.colvars import require_n_residues
from af_path.utils.config import load_config
from af_path.utils.kabsch import kabsch_rotation

warnings.filterwarnings("ignore")

# --- selection set -----------------------------------------------------------
_MEDOID_KEYS = ("salt_bridge_sidechain_selection", "salt_bridge_probes", "probe_target",
                "mobility_groups")


def _selection(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty selection string, got {value!r}")
    return value


def _label_map(value, where: str) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{where} must be a non-empty mapping label -> selection, got {value!r}")
    for k, v in value.items():
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{where}.{k} must be a non-empty selection string, got {v!r}")
    return {str(k): v for k, v in value.items()}


def spec_from_config(config: dict) -> dict:
    """Selection set from a loaded path config: ligand heavy atoms from
    ligand.basin_check.ligand_heavy, the Cα alignment set from system.n_residues
    ("protein and name CA and resid 1-<n_residues>"), the rest from ligand.medoid,
    the node count from smwst.num_images. Every key is required; raises ValueError
    naming the key."""
    lig = config.get("ligand") or {}
    if lig.get("enabled") is not True:
        raise ValueError("ligand.enabled is not true: the medoid seed is for holo (ligand) runs only")
    basin = lig.get("basin_check")
    if not isinstance(basin, dict):
        raise ValueError(f"ligand.basin_check must be a mapping with a ligand_heavy key, got {basin!r}")
    lig_heavy = _selection(basin.get("ligand_heavy"), "ligand.basin_check.ligand_heavy")
    sec = lig.get("medoid")
    if not isinstance(sec, dict):
        raise ValueError(f"ligand.medoid must be a mapping with keys {list(_MEDOID_KEYS)}, got {sec!r}")
    missing = [k for k in _MEDOID_KEYS if k not in sec]
    unknown = [k for k in sec if k not in _MEDOID_KEYS]
    null = [k for k in _MEDOID_KEYS if k in sec and sec[k] is None]
    if missing or unknown or null:
        raise ValueError(f"ligand.medoid: missing {missing}, unknown {unknown}, null {null} "
                         f"(REQUIRED when ligand.enabled is true; no defaults)")
    for k in ("salt_bridge_sidechain_selection", "probe_target"):
        _selection(sec[k], f"ligand.medoid.{k}")
    n_nodes = (config.get("smwst") or {}).get("num_images")
    if isinstance(n_nodes, bool) or not isinstance(n_nodes, int) or n_nodes < 1:
        raise ValueError(f"smwst.num_images must be a positive integer, got {n_nodes!r}")
    n_residues = require_n_residues(config)
    if isinstance(n_residues, bool) or not isinstance(n_residues, int) or n_residues < 1:
        raise ValueError(f"system.n_residues must be a positive integer, got {n_residues!r}")
    return {
        "ligand_heavy": lig_heavy,
        "alignment_selection": f"protein and name CA and resid 1-{n_residues}",
        "salt_bridge_sidechain_selection": sec["salt_bridge_sidechain_selection"],
        "salt_bridge_probes": _label_map(sec["salt_bridge_probes"], "ligand.medoid.salt_bridge_probes"),
        "probe_target": sec["probe_target"],
        "mobility_groups": _label_map(sec["mobility_groups"], "ligand.medoid.mobility_groups"),
        "n_nodes": n_nodes,
    }


def load_spec(config_path) -> dict:
    """Load a path config with af_path's loader and return its medoid selection set."""
    return spec_from_config(load_config(config_path))


# --- math --------------------------------------------------------------------

def kabsch_transform(seed_ca: np.ndarray, iter_ca: np.ndarray):
    """Return (R, iter_centroid, seed_centroid) mapping iter frame onto seed frame."""
    sc, ic = seed_ca.mean(0), iter_ca.mean(0)
    R = kabsch_rotation(iter_ca - ic, seed_ca - sc)
    return R, ic, sc


def apply_transform(pos: np.ndarray, R, ic, sc) -> np.ndarray:
    return (pos - ic) @ R.T + sc


def pose_rmsd(coords: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-frame RMSD of (n,natom,3) coords to a single (natom,3) ref. No alignment
    (the frames are already protein-aligned to the seed)."""
    diff = coords - ref
    return np.sqrt((diff ** 2).sum(axis=2).mean(axis=1))


def leader_cluster(coords: np.ndarray, cutoff: float):
    """Leader clustering on per-frame pose RMSD. Returns (labels, order, sizes):
    order = cluster ids sorted by size (largest first), sizes = frames per cluster id.
    coords already protein-aligned, shape (n, natom, 3)."""
    n = coords.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = pose_rmsd(coords, coords[i])
    labels = -np.ones(n, dtype=int)
    k = 0
    # seed clusters from the most "central" frames first (lowest mean distance)
    for i in np.argsort(D.mean(axis=1)):
        if labels[i] != -1:
            continue
        members = np.where((D[i] < cutoff) & (labels == -1))[0]
        labels[members] = k
        k += 1
    sizes = np.array([(labels == c).sum() for c in range(k)])
    order = np.argsort(-sizes)
    return labels, order, sizes


def cluster_medoid(coords_joint: np.ndarray, member_idx: np.ndarray) -> int:
    """Index (into the full frame list) of the joint-medoid among member_idx."""
    sub = coords_joint[member_idx]
    mean = sub.mean(axis=0)
    return int(member_idx[np.argmin(pose_rmsd(sub, mean))])


# --- io ----------------------------------------------------------------------

def list_iters(results_dir: Path, conv_iter: int, last_iter: int | None, node: int) -> list[int]:
    iters = []
    for d in sorted(results_dir.glob("iter_*")):
        try:
            it = int(d.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if it < conv_iter or (last_iter is not None and it > last_iter):
            continue
        if (d / f"node_{node:02d}" / "equil.coor").is_file():
            iters.append(it)
    return iters


def min_dist(u: mda.Universe, sel_a: str, sel_b: str) -> float:
    a, b = u.select_atoms(sel_a), u.select_atoms(sel_b)
    if a.n_atoms == 0 or b.n_atoms == 0:
        return float("nan")
    return float(distance_array(a.positions, b.positions).min())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path-root", type=Path, required=True,
                    help="the holo run folder, e.g. results/<protein>/<variant>/Path_A")
    ap.add_argument("--conv-iter", type=int, required=True,
                    help="first post-convergence iter (inclusive)")
    ap.add_argument("--last-iter", type=int, default=None,
                    help="last iter inclusive (default: highest on disk)")
    ap.add_argument("--config", type=Path, required=True,
                    help="path config; selections from ligand.basin_check.ligand_heavy and "
                         "ligand.medoid, Cα alignment set 'protein and name CA and resid "
                         "1-<n_residues>' from system.n_residues, node count from "
                         "smwst.num_images")
    ap.add_argument("--cluster-cutoff", type=float, default=2.0,
                    help="ligand-heavy RMSD (Å) cutoff for the unimodality leader clustering")
    ap.add_argument("--unimodal-frac", type=float, default=0.7,
                    help="top-cluster population fraction at/above which the pose is called unimodal")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute + write the diagnostics CSV only; do NOT write any node_NN_medoid.{coor,pdb}")
    args = ap.parse_args()

    try:
        spec = load_spec(args.config)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {args.config}: {exc}", file=sys.stderr)
        return 2
    n_nodes = spec["n_nodes"]
    selection = spec["alignment_selection"]

    path_root = args.path_root.resolve()
    nodes_dir = path_root / "SMwST" / "inputs" / "nodes"
    results_dir = path_root / "SMwST" / "results" / "smwst"
    if not nodes_dir.is_dir() or not results_dir.is_dir():
        print(f"ERROR: expected {nodes_dir} and {results_dir}", file=sys.stderr)
        return 1
    diag_dir = nodes_dir / "medoid_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    sb_sel = spec["salt_bridge_sidechain_selection"]
    print(f"Path root:     {path_root}")
    print(f"Window:        [{args.conv_iter}, {args.last_iter or 'auto'}]")
    print(f"Ligand heavy:  '{spec['ligand_heavy']}'")
    print(f"Salt-bridge sidechain: '{sb_sel}'")
    print(f"Dry run:       {args.dry_run}\n")

    # per-residue salt-bridge probe selections for the diagnostic (charged tips)
    sb_probe = spec["salt_bridge_probes"]

    rows: list[dict] = []
    for ni in range(n_nodes):
        psf = nodes_dir / f"node_{ni:02d}_ion.psf"
        pdb = nodes_dir / f"node_{ni:02d}_ion.pdb"
        if not psf.is_file() or not pdb.is_file():
            print(f"  [ERR] node {ni:02d}: missing {psf} or {pdb}", file=sys.stderr)
            return 1
        u = mda.Universe(str(psf), str(pdb))
        ca = u.select_atoms(selection)
        lig = u.select_atoms(spec["ligand_heavy"])
        sb = u.select_atoms(sb_sel)
        empty = [name for name, grp in (("alignment_selection", ca), ("ligand_heavy", lig),
                                        ("salt_bridge_sidechain_selection", sb)) if grp.n_atoms == 0]
        if empty:
            print(f"ERROR: {args.config}: node {ni:02d}: selections match no atoms: {empty}",
                  file=sys.stderr)
            return 2
        joint = lig + sb
        seed_ca = ca.positions.copy()

        iters = list_iters(results_dir, args.conv_iter, args.last_iter, ni)
        if len(iters) < 5:
            print(f"  [ERR] node {ni:02d}: only {len(iters)} post-conv iters (need >=5): {iters}",
                  file=sys.stderr)
            return 1

        lig_coords = np.full((len(iters), lig.n_atoms, 3), np.nan)
        joint_coords = np.full((len(iters), joint.n_atoms, 3), np.nan)
        for ii, it in enumerate(iters):
            coor = results_dir / f"iter_{it:03d}" / f"node_{ni:02d}" / "equil.coor"
            try:
                u.load_new(str(coor), format="NAMDBIN")
            except Exception as exc:
                print(f"  [WARN] node {ni:02d} iter {it} load fail: {exc}", file=sys.stderr)
                continue
            R, ic, sc = kabsch_transform(seed_ca, ca.positions.copy())
            lig_coords[ii] = apply_transform(lig.positions.copy(), R, ic, sc)
            joint_coords[ii] = apply_transform(joint.positions.copy(), R, ic, sc)
        valid = np.all(np.isfinite(joint_coords), axis=(1, 2))
        iters = [it for it, v in zip(iters, valid) if v]
        lig_coords, joint_coords = lig_coords[valid], joint_coords[valid]
        if len(iters) < 5:
            print(f"  [ERR] node {ni:02d}: <5 iters loaded", file=sys.stderr)
            return 1

        # --- unimodality guard on the ligand pose ---
        labels, order, sizes = leader_cluster(lig_coords, args.cluster_cutoff)
        top_frac = float(sizes[order[0]] / len(iters))
        unimodal = bool(top_frac >= args.unimodal_frac)
        if unimodal:
            member_idx = np.arange(len(iters))
        else:
            member_idx = np.where(labels == order[0])[0]   # most-populated cluster

        # --- joint medoid (real frame; over the chosen members) ---
        medoid_local = cluster_medoid(joint_coords, member_idx)
        medoid_iter = iters[medoid_local]
        joint_mean = joint_coords[member_idx].mean(axis=0)
        medoid_joint_rmsd = float(pose_rmsd(joint_coords[medoid_local:medoid_local + 1], joint_mean)[0])
        lig_mean = lig_coords[member_idx].mean(axis=0)
        medoid_lig_rmsd = float(pose_rmsd(lig_coords[medoid_local:medoid_local + 1], lig_mean)[0])

        # per-group mobility across the window (RMSF of each group's COM proxy)
        def end_rmsf(sel: str) -> float:
            idx = u.select_atoms(sel).indices
            # map ligand atom indices into lig_coords columns
            lig_idx = {gi: c for c, gi in enumerate(lig.indices)}
            cols = [lig_idx[i] for i in idx if i in lig_idx]
            if not cols:
                return float("nan")
            sub = lig_coords[:, cols, :].mean(axis=1)     # COM proxy per frame
            return float(np.sqrt(((sub - sub.mean(0)) ** 2).sum(1).mean()))
        rmsf = {k: end_rmsf(sel) for k, sel in spec["mobility_groups"].items()}

        # --- load the medoid frame (full system), measure salt bridges, write seed ---
        coor = results_dir / f"iter_{medoid_iter:03d}" / f"node_{ni:02d}" / "equil.coor"
        u.load_new(str(coor), format="NAMDBIN")
        # distance from each charged side-chain tip to the nearest probe-target atom
        sb_dists = {k: round(min_dist(u, sel, spec["probe_target"]), 2) for k, sel in sb_probe.items()}

        flag = "OK" if unimodal else "MULTIMODAL"
        rows.append(dict(
            node=ni, n_iters_used=len(iters), medoid_iter=medoid_iter,
            joint_medoid_rmsd_to_mean=round(medoid_joint_rmsd, 3),
            lig_medoid_rmsd_to_mean=round(medoid_lig_rmsd, 3),
            n_clusters=int(len(sizes)), top_cluster_frac=round(top_frac, 3),
            unimodal=unimodal, flag=flag,
            **{f"{k}_rmsf": round(v, 3) for k, v in rmsf.items()},
            **{f"sb_{k}": v for k, v in sb_dists.items()},
        ))

        if not args.dry_run:
            out_coor = nodes_dir / f"node_{ni:02d}_medoid.coor"
            out_pdb = nodes_dir / f"node_{ni:02d}_medoid.pdb"
            u.atoms.write(str(out_pdb))
            u.atoms.write(str(out_coor))   # NAMDBIN by .coor extension

        sb_str = " ".join(f"{k}={v}" for k, v in sb_dists.items())
        rmsf_str = " ".join(f"{k}={v:.2f}" for k, v in rmsf.items())
        print(f"  node {ni:02d}: {len(iters)} iters | medoid iter {medoid_iter:3d} | "
              f"joint d2mean {medoid_joint_rmsd:.2f} Å | clusters {len(sizes)} "
              f"(top {top_frac:.0%}) {flag:10s} | rmsf {rmsf_str} | {sb_str}")

    df = pd.DataFrame(rows)
    csv = diag_dir / "joint_medoid_summary.csv"
    df.to_csv(csv, index=False)
    print(f"\nWrote {csv}")
    n_flag = int((df["flag"] != "OK").sum())
    print(f"Nodes flagged multimodal: {n_flag} / {len(df)}"
          + ("" if n_flag == 0 else f"  -> {list(df.loc[df['flag'] != 'OK', 'node'])}"))
    if args.dry_run:
        print("DRY RUN: no node_NN_medoid.{coor,pdb} written.")
    else:
        print(f"Wrote node_NN_medoid.{{coor,pdb}} for {len(df)} nodes in {nodes_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
