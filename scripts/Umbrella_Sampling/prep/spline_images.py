#!/usr/bin/env python3
"""
spline_images.py -- Interpolate the converged SMwST nodes to N Cα-only US images.

Reads node_NN_ion.{psf,pdb} for every node from
<path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes/ (created by
stage_us_nodes.py; run refresh_nodes_from_converged.py first so these carry the
converged-mean Cα),
fits a natural-boundary cubic spline through the nodes in Cartesian Cα space,
and writes N equally spaced Cα-only images that serve as the per-window
restraint centers for equil_images.py and setup_us.py.

Method
------
1. Load all N_nodes converged node structures (full ion.pdb), extract CA positions
2. Align every node to a common reference (middle node by default) via Kabsch
3. For each of the 3 × n_Cα coordinates, fit a cubic spline with 'natural'
   boundary conditions (2nd derivative = 0 at endpoints) parameterized by
   cumulative Cα-RMSD arc length through the aligned nodes
4. Evaluate the spline at N_images equal-arc-length points
5. Write one Cα-only PDB per image + an arc_length.csv manifest

Why natural BC?
---------------
scipy.interpolate.CubicSpline's default is 'not-a-knot', which can overshoot
at the path ends, so the first and last image spacings come out much larger
than the mean spacing. 'natural' forces zero curvature at the endpoints and
flattens the interpolation there, giving near-uniform spacing throughout.

Relationship to the smoothed converged string
---------------------------------------------
The smoothed converged string is a CV-space spline of the nodes. This script does
a Cartesian-space spline of the same nodes. The two can differ slightly
at path bends because CV-space smoothness ≠ Cartesian-space smoothness
(CVs are nonlinear functions of Cα positions). equil_images.py pulls each image
toward its CV target on the smoothed converged string only when the case sets cv_equil_ps > 0.

Usage
-----
  python spline_images.py \\
      --path-root <run_dir> --config <path_config.yaml> \\
      --n-images  <N> \\
      [--case-name <case>] [--spline-bc natural] [--align-to <node>]

  <N> must equal umbrella_sampling.cases.<case>.n_images in the config
  (equil_images.py checks this). --config gives the node count
  (smwst.num_images) and the residue count (system.n_residues); the Cα
  selection is "protein and name CA and resid 1-<n_residues>".

Output
------
  <path-root>/Free_Energy/Umbrella_Sampling/<case-name>/inputs/images_spline/   (default case run1)
    image_000_ca.pdb  ...  image_<N-1>_ca.pdb
    arc_length.csv              # image index, arc length (Å)
    spline_diagnostics.csv      # inter-image spacing report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from scipy.interpolate import CubicSpline

from af_path.smwst.colvars import require_n_residues
from af_path.utils.config import load_config
from af_path.utils.kabsch import kabsch_rotation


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


def rmsd_after_alignment(p1: np.ndarray, p2: np.ndarray) -> float:
    """Cα RMSD between two (N, 3) coordinate sets after optimal Kabsch alignment."""
    c1 = p1 - p1.mean(axis=0)
    c2 = p2 - p2.mean(axis=0)
    R = kabsch_rotation(c1, c2)
    aligned = c1 @ R.T
    return float(np.sqrt(np.mean(np.sum((aligned - c2) ** 2, axis=1))))


def load_node_ca_positions(nodes_dir: Path, n_nodes: int, n_ca_expected: int,
                           selection: str) -> np.ndarray:
    """Load CA positions from node_XX_ion.{psf,pdb} files. Returns (n_nodes, n_ca, 3)."""
    positions = []
    for i in range(n_nodes):
        psf = nodes_dir / f"node_{i:02d}_ion.psf"
        pdb = nodes_dir / f"node_{i:02d}_ion.pdb"
        if not psf.is_file() or not pdb.is_file():
            raise FileNotFoundError(f"Missing PSF or PDB for node {i}: {psf} / {pdb}")
        u = mda.Universe(str(psf), str(pdb))
        ca = u.select_atoms(selection)
        if len(ca) != n_ca_expected:
            raise ValueError(
                f"Node {i}: expected {n_ca_expected} Cα atoms, got {len(ca)} "
                f"from selection '{selection}'"
            )
        positions.append(ca.positions.copy())
    return np.array(positions)


def align_all_to_reference(ca_positions: np.ndarray, ref_idx: int) -> np.ndarray:
    """Kabsch-align all frames in ca_positions to the frame at ref_idx."""
    ref = ca_positions[ref_idx] - ca_positions[ref_idx].mean(axis=0)
    aligned = np.zeros_like(ca_positions)
    for i in range(ca_positions.shape[0]):
        p = ca_positions[i] - ca_positions[i].mean(axis=0)
        R = kabsch_rotation(p, ref)
        aligned[i] = p @ R.T
    return aligned


def cumulative_arc_length(aligned: np.ndarray) -> np.ndarray:
    """Cumulative Cα RMSD arc length along the aligned node sequence. Returns (n_nodes,)."""
    n = aligned.shape[0]
    arc = np.zeros(n)
    for i in range(1, n):
        diff = aligned[i] - aligned[i - 1]
        arc[i] = arc[i - 1] + np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))
    return arc


def spline_interpolate(aligned: np.ndarray, arc: np.ndarray,
                       n_images: int, bc_type: str = 'natural') -> tuple[np.ndarray, np.ndarray]:
    """Per-coordinate cubic spline through aligned nodes, evaluated at n_images
    equal-arc-length points. Returns (new_structures, new_arc)."""
    flat = aligned.reshape(aligned.shape[0], -1)  # (n_nodes, n_ca * 3)
    splines = [CubicSpline(arc, flat[:, j], bc_type=bc_type) for j in range(flat.shape[1])]
    new_arc = np.linspace(0.0, arc[-1], n_images)
    new_flat = np.array([s(new_arc) for s in splines]).T  # (n_images, n_ca * 3)
    new_structures = new_flat.reshape(n_images, aligned.shape[1], aligned.shape[2])
    return new_structures, new_arc


def write_image_pdbs(new_structures: np.ndarray, template_psf: Path,
                     template_pdb: Path, selection: str, output_dir: Path) -> None:
    """Write each interpolated image as a Cα-only PDB, using template topology."""
    template = mda.Universe(str(template_psf), str(template_pdb))
    ca_template = template.select_atoms(selection)
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, coords in enumerate(new_structures):
        ca_template.atoms.positions = coords
        out = output_dir / f"image_{i:03d}_ca.pdb"
        ca_template.atoms.write(str(out))


def write_diagnostics(new_structures: np.ndarray, new_arc: np.ndarray,
                      output_dir: Path) -> dict:
    """Write arc_length.csv and spline_diagnostics.csv; return summary stats."""
    n = new_structures.shape[0]

    # arc_length.csv
    with (output_dir / "arc_length.csv").open("w") as f:
        f.write("image,arc_length_angstrom\n")
        for i, a in enumerate(new_arc):
            f.write(f"{i},{a:.6f}\n")

    # spline_diagnostics.csv: consecutive inter-image Cα RMSD
    spacings = []
    with (output_dir / "spline_diagnostics.csv").open("w") as f:
        f.write("pair_index,image_i,image_j,ca_rmsd_angstrom\n")
        for i in range(n - 1):
            r = rmsd_after_alignment(new_structures[i], new_structures[i + 1])
            spacings.append(r)
            f.write(f"{i},{i},{i+1},{r:.6f}\n")
    spacings = np.array(spacings)

    return {
        "n_images": n,
        "total_arc_length": float(new_arc[-1]),
        "mean_spacing": float(spacings.mean()),
        "max_spacing": float(spacings.max()),
        "min_spacing": float(spacings.min()),
        "std_spacing": float(spacings.std()),
        "cv_spacing": float(spacings.std() / spacings.mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Natural-BC cubic spline through SMwST nodes to N Cα-only images "
                    "for per-image US.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--path-root", required=True, type=Path,
                        help="Path root directory, e.g. results/adk/apo/Path_A")
    parser.add_argument("--n-images", type=int, required=True,
                        help="Number of spline-interpolated images to produce (AdK example: 75 apo "
                             "A/B/C, 100 Path 0 and holo).")
    parser.add_argument("--config", required=True, type=Path,
                        help="Path config YAML: node count from smwst.num_images, residue count "
                             "from system.n_residues (Cα selection 'protein and name CA and resid "
                             "1-<n_residues>'). A relative path is taken from the project root.")
    parser.add_argument("--align-to", type=int, default=None,
                        help="Node index to use as common alignment reference. Default: middle node.")
    parser.add_argument("--spline-bc", type=str, default="natural",
                        choices=["natural", "clamped", "not-a-knot"],
                        help="Cubic spline boundary condition. Use 'natural' to avoid endpoint overshoot.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory. Default: "
                             "<path-root>/Free_Energy/Umbrella_Sampling/<case-name>/inputs/images_spline/")
    parser.add_argument("--case-name", type=str, default="run1",
                        help="Case directory name under Umbrella_Sampling/.")
    args = parser.parse_args()

    try:
        n_nodes, n_ca, selection = node_geometry_from_config(load_config(args.config))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {args.config}: {exc}", file=sys.stderr)
        return 2

    # Resolve paths
    path_root = args.path_root.resolve()
    nodes_dir = path_root / "Free_Energy" / "Umbrella_Sampling" / "inputs" / "nodes"
    if not nodes_dir.is_dir():
        print(f"ERROR: nodes directory not found: {nodes_dir}", file=sys.stderr)
        return 1

    case_name = args.case_name
    if args.output_dir is None:
        output_dir = path_root / "Free_Energy" / "Umbrella_Sampling" / case_name / "inputs" / "images_spline"
    else:
        output_dir = args.output_dir.resolve()

    ref_idx = args.align_to if args.align_to is not None else n_nodes // 2

    # Load nodes
    print(f"Loading {n_nodes} node Cα coordinates from {nodes_dir} ...")
    ca_positions = load_node_ca_positions(nodes_dir, n_nodes, n_ca, selection)
    print(f"  Loaded {ca_positions.shape[0]} nodes × {ca_positions.shape[1]} Cα × 3 coords")

    # Align
    print(f"Kabsch-aligning all nodes to node {ref_idx} ...")
    aligned = align_all_to_reference(ca_positions, ref_idx)

    # Arc length
    arc = cumulative_arc_length(aligned)
    print(f"  Total arc length through {n_nodes} aligned nodes: {arc[-1]:.3f} Å")
    node_spacings = np.diff(arc)
    print(f"  Node spacing: mean {node_spacings.mean():.3f} Å, "
          f"max {node_spacings.max():.3f} Å, CV {node_spacings.std()/node_spacings.mean():.2f}")

    # Spline
    print(f"Fitting per-coordinate cubic spline (bc={args.spline_bc}) and sampling {args.n_images} images ...")
    new_structures, new_arc = spline_interpolate(aligned, arc, args.n_images, bc_type=args.spline_bc)

    # Write PDBs
    template_psf = nodes_dir / "node_00_ion.psf"
    template_pdb = nodes_dir / "node_00_ion.pdb"
    print(f"Writing {args.n_images} Cα-only PDBs to {output_dir} ...")
    write_image_pdbs(new_structures, template_psf, template_pdb, selection, output_dir)

    # Diagnostics
    stats = write_diagnostics(new_structures, new_arc, output_dir)
    print()
    print("=" * 64)
    print("Spline complete.")
    print(f"  Output dir:       {output_dir}")
    print(f"  Images written:   {stats['n_images']}")
    print(f"  Total arc length: {stats['total_arc_length']:.3f} Å")
    print(f"  Inter-image Cα RMSD:")
    print(f"    mean = {stats['mean_spacing']:.3f} Å")
    print(f"    max  = {stats['max_spacing']:.3f} Å")
    print(f"    min  = {stats['min_spacing']:.3f} Å")
    print(f"    std  = {stats['std_spacing']:.3f} Å")
    print(f"    CV   = {stats['cv_spacing']:.2f}")

    # Advisory
    if stats['max_spacing'] > 0.5:
        print()
        print(f"  WARNING: max spacing {stats['max_spacing']:.3f} Å > 0.5 Å target. "
              f"Consider increasing --n-images or investigating endpoint behavior "
              f"(try --spline-bc natural if you haven't).")
    elif stats['cv_spacing'] > 0.3:
        print()
        print(f"  Note: spacing CV {stats['cv_spacing']:.2f} > 0.3. Non-uniform spacing; "
              f"mild but acceptable. MBAR overlap should still be adequate.")
    else:
        print()
        print("  Spacing looks uniform.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
