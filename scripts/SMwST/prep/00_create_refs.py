#!/usr/bin/env python3
"""Create the reference PDB files needed by the Colvars writers.

Writes, under <PATH_ROOT>/SMwST/inputs/refs/, depending on cv.type:

- pca_cartesian: mean_ca.pdb (Cα-only mean structure from
  <PATH_ROOT>/Node_Selection/pca_cache/pca_model.npz)
- rmsd: ref_open_ca.pdb, ref_closed_ca.pdb (Cα-only copies of system.ref_open/ref_closed)
- geometric: the same two Cα refs when smwst.anchor_endpoints.enabled is true (they
  define the endpoint Cα-RMSD anchor); otherwise nothing, because geometric CVs are
  defined by atom groups.

If <PATH_ROOT>/SMwST/inputs/toppar/ has no par_all36m_prot.prm, it also copies the
toppar files from <repo>/reference/toppar/ (the same source as 01_run_build_all.sh; fill
it with fetch_charmm_toppar.py). Run before 02_generate_colvars.py.

Usage:
    python scripts/SMwST/prep/00_create_refs.py <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml
"""

import shutil
import sys

import numpy as np

from af_path.utils.config import load_config, resolve_project_root
from af_path.smwst.colvars import require_n_residues
from af_path.smwst.refs import create_crystal_anchor_refs


def write_ca_pdb(coords: np.ndarray, output_path: str, n_residues: int) -> None:
    """Write a Cα-only PDB file from a flat coordinate array.

    Parameters
    ----------
    coords : (3*N,) array of x,y,z coordinates
    output_path : path to write PDB
    n_residues : number of residues
    """
    with open(output_path, "w") as f:
        for i in range(n_residues):
            x, y, z = coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]
            f.write(
                f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}      PROT\n"
            )
        f.write("END\n")


def main():
    if len(sys.argv) < 3:
        print("Usage: python 00_create_refs.py <PATH_ROOT> <CONFIG>")
        print("  e.g. python 00_create_refs.py results/<protein>/<variant>/<Path_X> configs/<protein>/<variant>/<path>.yaml")
        sys.exit(1)

    path_root_name = sys.argv[1]
    config_path = sys.argv[2]
    PROJECT = resolve_project_root()
    PATH_ROOT = PROJECT / path_root_name

    config = load_config(config_path)

    cv_type = config["cv"]["type"]
    refs_dir = PATH_ROOT / "SMwST" / "inputs" / "refs"
    toppar_dir = PATH_ROOT / "SMwST" / "inputs" / "toppar"

    print(f"Creating reference files for {path_root_name} (CV type: {cv_type})")

    toppar_dir.mkdir(parents=True, exist_ok=True)
    if not (toppar_dir / "par_all36m_prot.prm").exists():
        src = PROJECT / "reference" / "toppar"
        if src.exists():
            print("Copying toppar files from reference/toppar/...")
            for f in src.iterdir():
                shutil.copy2(str(f), str(toppar_dir / f.name))
        else:
            print(f"WARNING: No toppar files found at {src}")

    if cv_type == "pca_cartesian":
        refs_dir.mkdir(parents=True, exist_ok=True)
        pca_model_path = (
            PATH_ROOT / "Node_Selection" / "pca_cache" / "pca_model.npz"
        )
        print(f"Loading PCA model from {pca_model_path}")
        pca_data = np.load(str(pca_model_path))
        mean_coords = pca_data["mean"]  # (3*N_atoms,)

        mean_ca_pdb = str(refs_dir / "mean_ca.pdb")
        n_residues = require_n_residues(config)
        write_ca_pdb(mean_coords, mean_ca_pdb, n_residues)
        print(f"  Written mean_ca.pdb ({n_residues} Cα atoms)")

    elif cv_type == "rmsd":
        ref_open = str((PROJECT / config["system"]["ref_open"]).resolve())
        ref_closed = str((PROJECT / config["system"]["ref_closed"]).resolve())
        create_crystal_anchor_refs(ref_open, ref_closed, refs_dir)
        print(f"  Created ref_open_ca.pdb + ref_closed_ca.pdb in {refs_dir}")

    elif cv_type == "geometric":
        anchor_cfg = config["smwst"].get("anchor_endpoints", {})
        if anchor_cfg.get("enabled", False):
            ref_open = str((PROJECT / config["system"]["ref_open"]).resolve())
            ref_closed = str((PROJECT / config["system"]["ref_closed"]).resolve())
            create_crystal_anchor_refs(ref_open, ref_closed, refs_dir)
            print(f"  Created endpoint-anchor Cα refs (geometric + anchored) in {refs_dir}")
        else:
            print("  No reference PDBs needed for geometric CVs (endpoints not anchored).")

    else:
        print(f"  Unknown CV type: {cv_type}")
        sys.exit(1)

    print("Done.")


if __name__ == "__main__":
    main()
