"""Colvars writer factory -- dispatches by CV type from config -- plus blocks shared by the writers."""

from __future__ import annotations


def require_n_residues(config: dict) -> int:
    """Return ``system.n_residues`` from the config.

    Writers select Cα atoms as residues ``1-n_residues``. There is no default: a
    config without the key raises ValueError.
    """
    n_residues = config.get("system", {}).get("n_residues")
    if n_residues is None:
        raise ValueError(
            "config system.n_residues is required (number of protein residues, numbered from 1) "
            "to select Cα atoms in the colvars file."
        )
    return n_residues


def anchor_lines(n_residues: int, anchor_ref_pdb: str, force_constant) -> list[str]:
    """Colvars lines for the endpoint anchor: Cα RMSD to a crystal reference, harmonic at 0."""
    return [
        "# --- Endpoint anchor: CA RMSD to crystal reference ---",
        "colvar {",
        "  name anchor_rmsd",
        "  rmsd {",
        "    atoms {",
        "      psfSegID PROT",
        f"      atomNameResidueRange CA 1-{n_residues}",
        "    }",
        f"    refPositionsFile {anchor_ref_pdb}",
        "  }",
        "}",
        "",
        "harmonic {",
        "  name restraint_anchor_rmsd",
        "  colvars anchor_rmsd",
        "  centers 0.0",
        f"  forceConstant {force_constant}",
        "}",
        "",
    ]


def get_colvars_writer(config: dict):
    """Return the write_colvars_config function for the CV type.

    Parameters
    ----------
    config : parsed config.yaml

    Returns
    -------
    Callable with signature:
        write_colvars_config(node_idx, centers, output_path, config, **kwargs)
    """
    cv_type = config["cv"]["type"]
    if cv_type == "geometric":
        from .geometric import write_colvars_config
    elif cv_type == "pca_cartesian":
        from .pca import write_colvars_config
    elif cv_type == "rmsd":
        from .rmsd import write_colvars_config
    else:
        raise ValueError(f"Unknown CV type: {cv_type!r}")
    return write_colvars_config
