"""Shared helpers for routing ligand (holo) information into the US pipeline.

For apo systems, the helpers below all return None / empty string. For holo
systems (config["ligand"]["enabled"] = True), they emit a block of bash
`export LIGAND_*` statements that the per-image / per-window sbatch sources at
run time. The NAMD templates check `[info exists env(LIGAND_*)]`:
`equil_image.namd` reads LIGAND_TOPPAR and LIGAND_COLVARS_CONF;
`us_production.namd` also reads LIGAND_CONSTRAINTS_PDB / LIGAND_CONSREF.

The path conventions match the SMwST coordinator's ligand environment
(scripts/SMwST/smwst_coordinator.py). The coordinator adds the positional
restraint when its files exist; this module adds it when
ligand.us_restraint is "positional".

Path conventions
----------------
- LIGAND_TOPPAR             = {project_root}/{config["ligand"]["topology"]}
- LIGAND_COLVARS_CONF       = {path_root}/SMwST/inputs/colvars_ligand_restraint.conf
- LIGAND_CONSTRAINTS_PDB    = {struct_dir}/{NODE_LABEL}_ligand_constraints.pdb
- LIGAND_CONSREF            = {struct_dir}/{NODE_LABEL}_cveq.pdb

The CONSTRAINTS_PDB and CONSREF paths use `${NODE_LABEL}` as a literal bash
variable expansion so the per-array-task `NODE_IDX` lookup determines which
node's file to use at sbatch-run time.
"""
from __future__ import annotations

from pathlib import Path


def get_ligand_resid(config: dict) -> int | None:
    """Return the ligand residue id for holo systems, None for apo."""
    if not config.get("ligand", {}).get("enabled", False):
        return None
    resid = config["ligand"].get("resid")
    if resid is None:
        raise KeyError("ligand.enabled is True but ligand.resid not set in config")
    return int(resid)


def get_ligand_resname(config: dict) -> str | None:
    """Return the ligand residue name for holo systems, None for apo."""
    if not config.get("ligand", {}).get("enabled", False):
        return None
    resname = config["ligand"].get("resname")
    if not resname:
        raise KeyError("ligand.enabled is True but ligand.resname not set in config")
    return str(resname)


def build_ligand_export_block(
    config: dict,
    project_root: Path,
    path_root: Path,
    struct_dir: Path,
) -> str:
    """Emit the bash `export LIGAND_*=...` block for a per-image / per-window
    sbatch.

    Returns an empty string for apo (no ligand), so the apo sbatch has no
    ligand block. For holo, returns 2-5 `export` lines. The CONSTRAINTS_PDB and
    CONSREF lines use a literal `${NODE_LABEL}` so each array task picks up the
    correct per-node file after its NODE_IDX is resolved.

    Whether US production uses a free ligand or the optional positional
    restraint on the ligand is declared in config, not inferred from files:
      ligand.us_restraint == "none"        (default) -> free ligand.
          Only LIGAND_TOPPAR (params) and LIGAND_COLVARS_CONF
          (the ligand pocket distances: zero-force monitors, or flat-bottom walls
          when ligand.restraints.apply_walls is true) are emitted; no positional
          restraint in production. (Per-image equilibration is separate: its CA-restraint
          PDB holds the ligand heavy atoms at k=1 during minimize/thermalize,
          see image_prep.build_starting_state.)
      ligand.us_restraint == "positional"  -> optional positional restraint on the ligand. Also
          emits LIGAND_CONSTRAINTS_PDB / LIGAND_CONSREF (k=1 positional restraint).

    LIGAND_TOPPAR / LIGAND_COLVARS_CONF are emitted for any holo run regardless of
    us_restraint (params are always needed; the pocket colvars are always loaded).
    """
    if not config.get("ligand", {}).get("enabled", False):
        return ""

    us_restraint = str(config["ligand"].get("us_restraint", "none")).lower()
    if us_restraint not in ("none", "positional"):
        raise ValueError(
            f"ligand.us_restraint must be 'none' or 'positional', got {us_restraint!r}")

    lig_toppar = (project_root / config["ligand"]["topology"]).resolve()
    lig_colvars = (path_root / "SMwST" / "inputs" / "colvars_ligand_restraint.conf").resolve()

    lines = [
        'export LIGAND_ENABLED=true',
        f'export LIGAND_TOPPAR="{lig_toppar}"',
    ]
    if lig_colvars.exists():
        lines.append(f'export LIGAND_COLVARS_CONF="{lig_colvars}"')

    # Positional restraint on the ligand: emitted ONLY when
    # ligand.us_restraint is "positional", never on file existence. Parameterized by
    # NODE_LABEL (resolves at sbatch-task time; caller exports
    # NODE_LABEL=$(printf "node_%02d" $NODE_IDX) before this block).
    if us_restraint == "positional":
        struct_dir_abs = struct_dir.resolve()
        lines.append(f'export LIGAND_CONSTRAINTS_PDB="{struct_dir_abs}/${{NODE_LABEL}}_ligand_constraints.pdb"')
        lines.append(f'export LIGAND_CONSREF="{struct_dir_abs}/${{NODE_LABEL}}_cveq.pdb"')

    return "\n".join(lines)
