#!/usr/bin/env python3
"""Generate per-node ligand positional-restraint files for holo SMwST.

Reads <PATH_ROOT>/SMwST/inputs/nodes/node_NN_ion.pdb (and node_NN_cveq.coor for
post05) and writes the files next to them.

Phases:
  pre05   : only emit node_XX_ligand_constraints.pdb (B=1.0 on ligand heavy atoms,
            0.0 elsewhere). Run after step 01_build_psf_solvate, before step 05;
            this PDB is the consKFile for step 05's ligand positional restraint.
  post05  : only emit node_XX_cveq.pdb (PDB with cveq.coor coordinates, used as
            consRef by SMwST and US). Requires step 05 output (_cveq.coor).
  all     : both (default).

Only needed for a ligand positional restraint: smwst_coordinator.py applies it when both
files exist, and the umbrella option for an optional positional restraint on the ligand
(ligand.us_restraint: positional) reads them. Free-ligand
runs do not need it.

Usage (from the project root):
    python scripts/SMwST/prep/generate_ligand_constraints.py \\
        <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml [--phase pre05|post05|all]
"""

import argparse
import struct
import sys

from af_path.utils.config import load_config, resolve_project_root


def read_namdbin(path):
    """Read NAMDBIN (.coor/.vel) file. Returns list of (x, y, z) tuples."""
    with open(path, "rb") as f:
        n_atoms = struct.unpack("i", f.read(4))[0]
        coords = []
        for _ in range(n_atoms):
            x, y, z = struct.unpack("ddd", f.read(24))
            coords.append((x, y, z))
    return coords


def read_pdb_lines(path):
    """Read PDB file, return all lines."""
    with open(path) as f:
        return f.readlines()


def make_ligand_constraints_pdb(pdb_lines, ligand_resname):
    """Create constraints PDB: B=1.0 for ligand heavy atoms, 0.0 for everything else."""
    out_lines = []
    for line in pdb_lines:
        if line.startswith("ATOM") or line.startswith("HETATM"):
            resname = line[17:21].strip()
            atom_name = line[12:16].strip()
            if resname == ligand_resname and not atom_name.startswith("H"):
                # Ligand heavy atom: B = 1.00
                new_line = line[:60] + "  1.00" + line[66:]
            else:
                # Everything else: B = 0.00
                new_line = line[:60] + "  0.00" + line[66:]
            out_lines.append(new_line)
        else:
            out_lines.append(line)
    return out_lines


def make_consref_pdb(pdb_lines, coords):
    """Create PDB with coordinates replaced from NAMDBIN, for use as consRef."""
    out_lines = []
    atom_idx = 0
    for line in pdb_lines:
        if line.startswith("ATOM") or line.startswith("HETATM"):
            x, y, z = coords[atom_idx]
            # PDB format: x=30:38, y=38:46, z=46:54 (8.3f each)
            new_line = (
                line[:30]
                + f"{x:8.3f}{y:8.3f}{z:8.3f}"
                + line[54:]
            )
            out_lines.append(new_line)
            atom_idx += 1
        else:
            out_lines.append(line)
    return out_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path_root", help="Path root (e.g. results/adk/holo/Path_A)")
    parser.add_argument("config", help="Config YAML path")
    parser.add_argument("--phase", choices=["pre05", "post05", "all"], default="all",
                        help="Which artifacts to emit (default: all)")
    args = parser.parse_args()

    PROJECT = resolve_project_root()
    path_root = PROJECT / args.path_root
    config = load_config(args.config)
    phase = args.phase

    ligand_config = config.get("ligand", {})
    if not ligand_config.get("enabled", False):
        print("ERROR: ligand.enabled is not true in config")
        sys.exit(1)

    ligand_resname = ligand_config["resname"]
    n_nodes = config["smwst"]["num_images"]
    nodes_dir = path_root / "SMwST" / "inputs" / "nodes"

    print(f"Generating ligand constraint files for {n_nodes} nodes")
    print(f"  Ligand resname: {ligand_resname}")
    print(f"  Nodes dir: {nodes_dir}")

    n_heavy = 0
    emit_constraints = phase in ("pre05", "all")
    emit_consref = phase in ("post05", "all")
    n_constraints = 0
    n_consref = 0
    for ni in range(n_nodes):
        label = f"node_{ni:02d}"
        ion_pdb = nodes_dir / f"{label}_ion.pdb"
        cveq_coor = nodes_dir / f"{label}_cveq.coor"

        if not ion_pdb.exists():
            print(f"  WARNING: {ion_pdb} not found, skipping")
            continue

        pdb_lines = read_pdb_lines(ion_pdb)
        artifacts = []

        if emit_constraints:
            constraints_lines = make_ligand_constraints_pdb(pdb_lines, ligand_resname)
            out_constraints = nodes_dir / f"{label}_ligand_constraints.pdb"
            with open(out_constraints, "w") as f:
                f.writelines(constraints_lines)
            artifacts.append(out_constraints.name)
            n_constraints += 1
            if ni == 0:
                n_heavy = sum(
                    1 for line in constraints_lines
                    if (line.startswith("ATOM") or line.startswith("HETATM"))
                    and "  1.00" in line[58:66]
                )
                print(f"  Ligand heavy atoms restrained: {n_heavy}")

        if emit_consref:
            if not cveq_coor.exists():
                print(f"  WARNING: {cveq_coor} not found, skipping consref for {label}")
            else:
                coords = read_namdbin(cveq_coor)
                consref_lines = make_consref_pdb(pdb_lines, coords)
                out_consref = nodes_dir / f"{label}_cveq.pdb"
                with open(out_consref, "w") as f:
                    f.writelines(consref_lines)
                artifacts.append(out_consref.name)
                n_consref += 1

        if artifacts:
            print(f"  {label}: " + " + ".join(artifacts))

    print(f"\nDone. phase={phase}: wrote {n_constraints} ligand_constraints + {n_consref} cveq PDBs.")


if __name__ == "__main__":
    main()
