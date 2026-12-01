"""Geometric colvars writer -- angle, distance and dihedral CVs from config definitions.

Generates NAMD colvars configuration files for geometric collective variables
(angles, distances and dihedrals between atom groups). Atom group definitions
are read from config["cv"]["definitions"].
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

from . import anchor_lines, require_n_residues


def _contiguous_spans(residues: Sequence[int], cv_name: str, group_key: str
                      ) -> list[tuple[int, int]]:
    """Split a residue list into contiguous (first, last) spans.

    A discontiguous selection is emitted as one range per contiguous span (e.g.
    [1..20, 170..190] gives two ranges), never as a single min-max range, which would
    also select every residue in the gap.
    """
    if not residues:
        raise ValueError(
            f"CV {cv_name!r} group {group_key!r} has an empty residue set; "
            "a colvar atom group must select at least one residue."
        )
    ordered = sorted(set(int(r) for r in residues))
    spans: list[tuple[int, int]] = []
    start = prev = ordered[0]
    for r in ordered[1:]:
        if r == prev + 1:
            prev = r
            continue
        spans.append((start, prev))
        start = prev = r
    spans.append((start, prev))
    return spans


def _group_block(residues: Sequence[int], atom_name: str, cv_name: str,
                 group_key: str, indent: str = "    ") -> list[str]:
    """Emit one colvars atom-group block selecting `atom_name` over `residues`.

    One ``atomNameResidueRange`` line per contiguous span; Colvars accumulates them.
    """
    lines = [f"{indent}{group_key} {{", f"{indent}  psfSegID PROT"]
    for first, last in _contiguous_spans(residues, cv_name, group_key):
        lines.append(f"{indent}  atomNameResidueRange {atom_name} {first}-{last}")
    lines.append(f"{indent}}}")
    return lines


def write_colvars_config(
    node_idx: int,
    centers: Sequence[float],
    output_path: Union[str, Path],
    config: dict,
    **kwargs,
) -> None:
    """Write a NAMD colvars configuration file for one string image.

    Reads CV definitions from config["cv"]["definitions"]. Each definition
    specifies the CV type and the atom groups:

    For angle CVs::

        hinge_angle:
          type: "angle"
          hinge: [...]               # group2 (vertex)
          domain1: [...]             # group1
          domain2: [...]             # group3

    For distance CVs::

        domain_distance:
          type: "distance"
          set1: [...]                # group1
          set2: [...]                # group2

    For dihedral CVs (group order sets the sign)::

        pseudo_dihedral:
          type: "dihedral"
          group1: [...]
          group2: [...]
          group3: [...]
          group4: [...]

    Any group may name the atom it selects with "<key>_atom" (e.g. hinge_atom: "CB"); default CA.

    Force constants are set to 0.0 (the NAMD script controls ramping).

    Parameters
    ----------
    node_idx    : image index (for naming / comments)
    centers     : CV center values for this image
    output_path : where to write the file
    config      : parsed config.yaml dict
    **kwargs    : optional overrides:
        traj_freq            : colvars trajectory output frequency (default 500)
        restart_freq         : colvars restart output frequency (default 5000)
        anchor_ref_pdb       : absolute path to crystal reference PDB for endpoint
                               anchoring. When provided, an rmsd colvar + harmonic
                               bias block is appended. None = no anchor (default).
        anchor_force_constant: force constant for the anchor RMSD restraint
                               (default 5.0 kcal/mol/A^2).
    """
    traj_freq = kwargs.get("traj_freq", 500)
    restart_freq = kwargs.get("restart_freq", 5000)
    anchor_ref_pdb = kwargs.get("anchor_ref_pdb", None)
    anchor_force_constant = kwargs.get("anchor_force_constant", 5.0)

    cv_names = config["cv"]["names"]
    definitions = config["cv"]["definitions"]

    lines: list[str] = []
    lines.append(f"# Colvars configuration for string image {node_idx}")
    lines.append(f"colvarsTrajFrequency {traj_freq}")
    lines.append(f"colvarsRestartFrequency {restart_freq}")
    lines.append("")

    # --- Colvar definitions ---
    for cv_name in cv_names:
        defn = definitions[cv_name]
        cv_type = defn["type"]

        lines.append("colvar {")
        lines.append(f"  name {cv_name}")

        # Each group may name the atom it selects via "<key>_atom"; the default is CA.
        if cv_type == "angle":
            # group1 = domain1, group2 = hinge, group3 = domain2
            group_specs = [
                ("group1", "domain1"),
                ("group2", "hinge"),
                ("group3", "domain2"),
            ]
        elif cv_type == "distance":
            group_specs = [("group1", "set1"), ("group2", "set2")]
        elif cv_type == "dihedral":
            # Four ordered atom groups; colvars takes their centers of geometry
            # (a pseudo-dihedral over residue-group centroids). The group order IS the
            # sign convention, so it must match af_path.utils.structure_analysis exactly or the
            # emitted center and the offline value disagree in sign.
            group_specs = [(f"group{i}", f"group{i}") for i in (1, 2, 3, 4)]
        else:
            raise ValueError(
                f"Unsupported geometric CV type: {cv_type!r} for CV {cv_name!r}"
            )

        lines.append(f"  {cv_type} {{")
        for gkey, defn_key in group_specs:
            atom_name = defn.get(f"{defn_key}_atom", "CA")
            lines.extend(
                _group_block(defn[defn_key], atom_name, cv_name, gkey)
            )
        lines.append("  }")

        lines.append("}")
        lines.append("")

    # --- Harmonic bias blocks ---
    for cv_idx, cv_name in enumerate(cv_names):
        bias_name = f"restraint_{cv_name}"
        lines.append("harmonic {")
        lines.append(f"  name {bias_name}")
        lines.append(f"  colvars {cv_name}")
        lines.append(f"  centers {centers[cv_idx]:.10f}")
        lines.append("  forceConstant 0.0000")
        lines.append("}")
        lines.append("")

    # --- Endpoint anchor: CA RMSD to crystal reference ---
    if anchor_ref_pdb is not None:
        lines.extend(anchor_lines(require_n_residues(config), anchor_ref_pdb, anchor_force_constant))

    with open(output_path, "w") as fh:
        fh.write("\n".join(lines))
