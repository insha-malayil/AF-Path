#!/usr/bin/env python3
"""
refresh_nodes_from_converged.py -- write the converged-mean SMwST Cα into the US node files.

Second step of the US stage (after stage_us_nodes.py). Replace the Cα positions in each
    <path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes/node_NN_ion.pdb
with the post-convergence iteration average of that node's Cα coordinates,
taken from
    <path-root>/SMwST/results/smwst/iter_NNN/node_NN/equil.coor

Why this exists
---------------
spline_images.py fits the US images through node_NN_ion.pdb; these carry the
Cα of the initial nodes, and this script replaces them with the
post-convergence mean.

What it does, per node
----------------------
1. Read the existing chassis (PSF + PDB) and extract the seed Cα positions.
2. For each post-convergence iter T (conv_iter to last_iter), read the
   per-iter equil.coor (NAMDBIN), extract the Cα positions, Kabsch-align
   to the seed Cα frame, store.
3. Average aligned Cα across iters per atom.
4. Back up the chassis to node_NN_ion.seed_backup.pdb (only if no backup
   exists). Then overwrite the chassis with the new Cα positions; every other
   atom (backbone N/C/O, hydrogens, side chains, waters, ions) keeps its seed
   position. PSF unchanged.
5. Diagnostics: per-node Cα-RMSD between seed and converged-mean, per-node
   projection onto (rmsd_open, rmsd_closed), 2D plot showing the shift.

Outputs
-------
- Modified files:
      <path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes/node_NN_ion.pdb
- Backup files (one-time):
      <path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes/node_NN_ion.seed_backup.pdb
- Diagnostics dir:
      <path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes/refresh_diagnostics/
        seed_vs_converged_summary.csv
        seed_vs_converged_2d.png
        seed_vs_converged_rmsd_open.png

Config
------
--config (path config YAML) gives the node count (smwst.num_images) and the
residue count (system.n_residues); the Cα selection is
"protein and name CA and resid 1-<n_residues>".

Notes
-----
- Pass --last-iter explicitly: the default is the highest iteration on disk,
  which changes whenever SMwST is extended.
- Free_Energy/Umbrella_Sampling/inputs/nodes must already exist; stage_us_nodes.py
  creates it (a copy of SMwST/inputs/nodes, or with --link a symlink to it). When it
  is a symlink to SMwST/inputs/nodes, a refresh (and --restore) rewrites the SMwST
  chassis files themselves.
- The seed backup is written only once, so a second non-dry run takes the
  already-refreshed chassis as its seed.
- conv_iter is the first SMwST iteration after the string has converged
  (see the SMwST convergence analysis).

Usage
-----
  python refresh_nodes_from_converged.py \\
      --path-root <run_dir> --config <path_config.yaml> \\
      --conv-iter <first_converged_iter> --last-iter <last_iter> \\
      --ref-open <open_ref.pdb> --ref-closed <closed_ref.pdb> \\
      [--dry-run]

  --dry-run writes only the diagnostics; --restore reverts every chassis
  from its seed backup.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import MDAnalysis as mda
from MDAnalysis.analysis import rms

from af_path.smwst.colvars import require_n_residues
from af_path.utils.config import load_config
from af_path.utils.kabsch import kabsch_align


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def node_geometry_from_config(config: dict) -> tuple[int, int, str]:
    """Return (n_nodes, n_residues, ca_selection) from a loaded path config.

    n_nodes is smwst.num_images, n_residues is system.n_residues, and ca_selection is
    "protein and name CA and resid 1-<n_residues>". Raises ValueError naming a
    missing or invalid key."""
    n_nodes = (config.get("smwst") or {}).get("num_images")
    if isinstance(n_nodes, bool) or not isinstance(n_nodes, int) or n_nodes < 1:
        raise ValueError(f"smwst.num_images must be a positive integer, got {n_nodes!r}")
    n_residues = require_n_residues(config)
    if isinstance(n_residues, bool) or not isinstance(n_residues, int) or n_residues < 1:
        raise ValueError(f"system.n_residues must be a positive integer, got {n_residues!r}")
    return n_nodes, n_residues, f"protein and name CA and resid 1-{n_residues}"


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def ca_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """Cα RMSD between two (N, 3) coordinate sets, no further alignment."""
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def list_post_conv_iters(results_dir: Path, conv_iter: int, last_iter: int | None,
                         node_idx: int) -> list[int]:
    """Return iters where node `node_idx` has an equil.coor file, in [conv_iter, last_iter]."""
    iters = []
    for d in sorted(results_dir.glob("iter_*")):
        try:
            it = int(d.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if it < conv_iter:
            continue
        if last_iter is not None and it > last_iter:
            continue
        if (d / f"node_{node_idx:02d}" / "equil.coor").is_file():
            iters.append(it)
    return iters


def load_iter_ca(results_dir: Path, iter_idx: int, node_idx: int,
                 universe: mda.Universe, ca_atoms: mda.AtomGroup) -> np.ndarray | None:
    """Load Cα positions from one iter's equil.coor. Returns None on failure."""
    coor = results_dir / f"iter_{iter_idx:03d}" / f"node_{node_idx:02d}" / "equil.coor"
    if not coor.is_file():
        return None
    try:
        universe.load_new(str(coor), format="NAMDBIN")
    except Exception as exc:
        print(f"  [WARN] iter {iter_idx} node {node_idx} load fail: {exc}", file=sys.stderr)
        return None
    return ca_atoms.positions.copy()


def update_chassis_pdb(chassis_psf: Path, chassis_pdb: Path, out_pdb: Path,
                        new_ca_positions: np.ndarray, selection: str) -> None:
    """Load chassis (PSF + PDB), overwrite Cα positions, write to out_pdb.

    Uses a write-to-temp + atomic-rename pattern so that the destination is
    never partially overwritten (safe even when out_pdb == chassis_pdb)."""
    u = mda.Universe(str(chassis_psf), str(chassis_pdb))
    ca = u.select_atoms(selection)
    if ca.n_atoms != new_ca_positions.shape[0]:
        raise ValueError(
            f"Cα count mismatch: chassis has {ca.n_atoms}, new has {new_ca_positions.shape[0]}"
        )
    ca.atoms.positions = new_ca_positions
    tmp = out_pdb.parent / f"{out_pdb.stem}.refresh_tmp{out_pdb.suffix}"
    u.atoms.write(str(tmp))
    tmp.replace(out_pdb)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def write_summary_csv(summary_rows: list[dict], path: Path) -> None:
    df = pd.DataFrame(summary_rows)
    df.to_csv(path, index=False, float_format="%.5f")


def plot_2d_shift(seed_proj: np.ndarray, conv_proj: np.ndarray, out: Path,
                  open_name: str, closed_name: str) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 7.5))
    for i in range(seed_proj.shape[0]):
        ax.annotate(
            "",
            xy=(conv_proj[i, 0], conv_proj[i, 1]),
            xytext=(seed_proj[i, 0], seed_proj[i, 1]),
            arrowprops=dict(arrowstyle="->", color="gray", lw=0.7, alpha=0.6),
        )
    ax.scatter(seed_proj[:, 0], seed_proj[:, 1], color="tab:red",
               marker="o", s=42, edgecolor="white", lw=0.6, zorder=4,
               label="seed")
    ax.scatter(conv_proj[:, 0], conv_proj[:, 1], color="tab:green",
               marker="s", s=42, edgecolor="white", lw=0.6, zorder=5,
               label="converged-mean (post-conv iters)")
    ax.set_xlabel(f"CA-RMSD to {open_name} [Å]")
    ax.set_ylabel(f"CA-RMSD to {closed_name} [Å]")
    ax.set_title("Seed vs converged-mean nodes in common (rmsd_open, rmsd_closed) space")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_rmsd_open_per_node(seed_proj: np.ndarray, conv_proj: np.ndarray, out: Path,
                            open_name: str) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    n = seed_proj.shape[0]
    ax.plot(np.arange(n), seed_proj[:, 0], color="tab:red", marker="o",
            ms=5, lw=1.4, label="seed")
    ax.plot(np.arange(n), conv_proj[:, 0], color="tab:green", marker="s",
            ms=5, lw=1.4, label="converged-mean")
    ax.set_xlabel("node index")
    ax.set_ylabel(f"CA-RMSD to {open_name} [Å]")
    ax.set_title("rmsd_open per node: seed vs converged-mean")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Restore (undo) mode
# ---------------------------------------------------------------------------

def restore_from_backups(nodes_dir: Path, n_nodes: int) -> int:
    """Copy node_NN_ion.seed_backup.pdb -> node_NN_ion.pdb for every node.
    Returns count of restored files."""
    n_restored = 0
    for ni in range(n_nodes):
        backup = nodes_dir / f"node_{ni:02d}_ion.seed_backup.pdb"
        target = nodes_dir / f"node_{ni:02d}_ion.pdb"
        if not backup.is_file():
            print(f"  [SKIP] node {ni:02d}: no backup at {backup}")
            continue
        shutil.copy2(backup, target)
        n_restored += 1
        print(f"  restored node {ni:02d}")
    return n_restored


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Refresh inputs/nodes/node_NN_ion.pdb Cα positions to the "
            "post-convergence iteration average from SMwST/results/smwst/."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--path-root", required=True, type=Path,
                    help="Path root, e.g. results/adk/apo/Path_A")
    ap.add_argument("--conv-iter", type=int, default=None,
                    help="First post-convergence iter (inclusive). Required unless --restore.")
    ap.add_argument("--last-iter", type=int, default=None,
                    help="Last iter to include (inclusive). Default: highest iter on disk.")
    ap.add_argument("--config", required=True, type=Path,
                    help="Path config YAML: node count from smwst.num_images, residue count "
                         "from system.n_residues (Cα selection 'protein and name CA and resid "
                         "1-<n_residues>'). A relative path is taken from the project root.")
    ap.add_argument("--ref-open", type=Path, default=None,
                    help="Open-state reference PDB for the diagnostics (relative to the current "
                         "directory). Required unless --restore, e.g. "
                         "examples/adk/inputs/apo/open_4ake.pdb for the AdK example.")
    ap.add_argument("--ref-closed", type=Path, default=None,
                    help="Closed-state reference PDB for the diagnostics (relative to the current "
                         "directory). Required unless --restore, e.g. "
                         "examples/adk/inputs/apo/closed_1ake.pdb for the AdK example.")
    ap.add_argument("--dry-run", action="store_true",
                    help=("Compute everything and WRITE the diagnostics CSV + PNGs to "
                          "refresh_diagnostics/, but do NOT modify or back up any *_ion.pdb file. "
                          "Use this first to preview the seed-to-converged shift."))
    ap.add_argument("--restore", action="store_true",
                    help="Restore node_NN_ion.pdb from node_NN_ion.seed_backup.pdb. Use to undo a prior refresh.")
    args = ap.parse_args()

    try:
        n_nodes, n_ca, selection = node_geometry_from_config(load_config(args.config))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {args.config}: {exc}", file=sys.stderr)
        return 2

    path_root = args.path_root.resolve()
    nodes_dir = path_root / "Free_Energy" / "Umbrella_Sampling" / "inputs" / "nodes"
    smwst_results = path_root / "SMwST" / "results" / "smwst"
    if not nodes_dir.is_dir():
        print(f"ERROR: nodes dir missing: {nodes_dir}", file=sys.stderr)
        return 1

    # ----- Restore mode short-circuits everything else -----
    if args.restore:
        print(f"Restoring chassis files in {nodes_dir} from seed backups ...")
        n_restored = restore_from_backups(nodes_dir, n_nodes)
        print(f"Restored {n_restored} chassis files.")
        return 0

    if args.conv_iter is None:
        print("ERROR: --conv-iter required (unless --restore).", file=sys.stderr)
        return 1
    if args.ref_open is None or args.ref_closed is None:
        print("ERROR: --ref-open and --ref-closed are required (unless --restore): the open- "
              "and closed-state reference PDBs for the diagnostics.", file=sys.stderr)
        return 1
    if not smwst_results.is_dir():
        print(f"ERROR: SMwST results dir missing: {smwst_results}", file=sys.stderr)
        return 1

    diag_dir = nodes_dir / "refresh_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    # Load reference Cα for projection diagnostics
    ref_open_pdb = args.ref_open if args.ref_open.is_absolute() else (
        Path.cwd() / args.ref_open
    ).resolve()
    ref_closed_pdb = args.ref_closed if args.ref_closed.is_absolute() else (
        Path.cwd() / args.ref_closed
    ).resolve()
    if not ref_open_pdb.is_file() or not ref_closed_pdb.is_file():
        print(f"ERROR: reference PDBs missing: {ref_open_pdb} or {ref_closed_pdb}",
              file=sys.stderr)
        return 1
    ca_open = mda.Universe(str(ref_open_pdb)).select_atoms("protein and name CA").positions.copy()
    ca_closed = mda.Universe(str(ref_closed_pdb)).select_atoms("protein and name CA").positions.copy()
    for name, ca_ref in (("ref_open", ca_open), ("ref_closed", ca_closed)):
        if ca_ref.shape[0] != n_ca:
            print(f"ERROR: {name} has {ca_ref.shape[0]} Cα, expected {n_ca}.", file=sys.stderr)
            return 1

    # ----- Per-node loop -----
    summary_rows: list[dict] = []
    seed_ca_per_node = np.zeros((n_nodes, n_ca, 3))
    conv_ca_per_node = np.zeros((n_nodes, n_ca, 3))

    print(f"Path root:        {path_root}")
    print(f"Nodes dir:        {nodes_dir}")
    print(f"SMwST results:    {smwst_results}")
    print(f"Conv iter range:  [{args.conv_iter}, {args.last_iter or 'auto'}]")
    print(f"Dry run:          {args.dry_run}")
    print()

    for ni in range(n_nodes):
        psf = nodes_dir / f"node_{ni:02d}_ion.psf"
        pdb = nodes_dir / f"node_{ni:02d}_ion.pdb"
        if not psf.is_file() or not pdb.is_file():
            print(f"  [ERR] node {ni:02d}: missing PSF or PDB ({psf}, {pdb})",
                  file=sys.stderr)
            return 1

        u = mda.Universe(str(psf), str(pdb))
        ca = u.select_atoms(selection)
        if ca.n_atoms != n_ca:
            print(
                f"  [ERR] node {ni:02d}: selection '{selection}' returned "
                f"{ca.n_atoms} atoms, expected {n_ca}",
                file=sys.stderr,
            )
            return 1
        seed_ca = ca.positions.copy()
        seed_ca_per_node[ni] = seed_ca

        iters = list_post_conv_iters(smwst_results, args.conv_iter, args.last_iter, ni)
        if len(iters) < 5:
            print(
                f"  [ERR] node {ni:02d}: only {len(iters)} post-conv iters available "
                f"(need >= 5). Iters: {iters}",
                file=sys.stderr,
            )
            return 1

        # Load all iter Cα, align to seed frame, average
        aligned_per_iter = np.full((len(iters), n_ca, 3), np.nan)
        for ii, it in enumerate(iters):
            iter_ca = load_iter_ca(smwst_results, it, ni, u, ca)
            if iter_ca is None:
                continue
            aligned_per_iter[ii] = kabsch_align(iter_ca, seed_ca)
        # `u.load_new(...)` above has mutated `u`'s coordinates to the last iter's
        # equil.coor, so `u` no longer holds the chassis's seed positions.
        # aligned_per_iter holds .copy()'d Cα positions for every iter, and
        # update_chassis_pdb below opens a fresh Universe from the chassis PDB on disk.
        valid_mask = np.all(np.isfinite(aligned_per_iter), axis=(1, 2))
        if valid_mask.sum() < 5:
            print(
                f"  [ERR] node {ni:02d}: only {int(valid_mask.sum())} iters loaded successfully",
                file=sys.stderr,
            )
            return 1
        mean_ca = aligned_per_iter[valid_mask].mean(axis=0)
        std_per_iter_ca_rmsd = float(np.std([
            ca_rmsd(aligned_per_iter[i], mean_ca) for i in np.where(valid_mask)[0]
        ]))
        conv_ca_per_node[ni] = mean_ca

        seed_open = rms.rmsd(seed_ca, ca_open, superposition=True)
        seed_closed = rms.rmsd(seed_ca, ca_closed, superposition=True)
        conv_open = rms.rmsd(mean_ca, ca_open, superposition=True)
        conv_closed = rms.rmsd(mean_ca, ca_closed, superposition=True)
        seed_to_conv_rmsd = ca_rmsd(seed_ca, mean_ca)

        summary_rows.append(dict(
            node=ni,
            n_iters_used=int(valid_mask.sum()),
            seed_rmsd_open=seed_open,
            seed_rmsd_closed=seed_closed,
            conv_rmsd_open=conv_open,
            conv_rmsd_closed=conv_closed,
            seed_to_conv_ca_rmsd=seed_to_conv_rmsd,
            std_iter_to_mean_rmsd=std_per_iter_ca_rmsd,
        ))

        # Backup + write
        backup = nodes_dir / f"node_{ni:02d}_ion.seed_backup.pdb"
        if not args.dry_run:
            if not backup.is_file():
                shutil.copy2(pdb, backup)
            update_chassis_pdb(psf, pdb, pdb, mean_ca, selection)
        # seed_to_conv_rmsd is the actual positional shift in the seed coordinate
        # frame (no superposition); it measures how far the chassis Cα are about
        # to move. The rmsd_open / rmsd_closed values, by contrast, are computed
        # with superposition (rotation-invariant CV projections).
        print(
            f"  node {ni:02d}: {int(valid_mask.sum())} iters | "
            f"seed->conv Cα shift (no superposition) = {seed_to_conv_rmsd:.3f} Å | "
            f"std(iter->mean) = {std_per_iter_ca_rmsd:.3f} Å | "
            f"rmsd_open seed->conv: {seed_open:.3f} -> {conv_open:.3f}"
        )

    # ----- Diagnostics -----
    summary_csv = diag_dir / "seed_vs_converged_summary.csv"
    write_summary_csv(summary_rows, summary_csv)
    print(f"\nWrote {summary_csv}")

    seed_proj = np.array([[r["seed_rmsd_open"], r["seed_rmsd_closed"]] for r in summary_rows])
    conv_proj = np.array([[r["conv_rmsd_open"], r["conv_rmsd_closed"]] for r in summary_rows])

    plot_2d_shift(seed_proj, conv_proj, diag_dir / "seed_vs_converged_2d.png",
                  ref_open_pdb.stem, ref_closed_pdb.stem)
    plot_rmsd_open_per_node(seed_proj, conv_proj, diag_dir / "seed_vs_converged_rmsd_open.png",
                            ref_open_pdb.stem)
    print(f"Wrote diagnostic plots in {diag_dir}")

    # Aggregate stats
    rmsds = np.array([r["seed_to_conv_ca_rmsd"] for r in summary_rows])
    print()
    print(f"Per-node seed->converged Cα-RMSD: "
          f"mean {rmsds.mean():.3f} Å, max {rmsds.max():.3f} Å (node {int(np.argmax(rmsds))})")
    if args.dry_run:
        print("DRY RUN: chassis PDB files were NOT modified.")
    else:
        print(
            f"Chassis PDBs updated. Originals saved as node_NN_ion.seed_backup.pdb in "
            f"{nodes_dir}.\nTo undo: python {Path(__file__).name} --path-root {path_root} "
            f"--config {args.config} --restore"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
