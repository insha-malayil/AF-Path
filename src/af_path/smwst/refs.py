"""Creation of Cα-only reference PDBs used by SMwST colvars.

RMSD-type paths, and geometric paths with smwst.anchor_endpoints enabled, read the
endpoint Cα-RMSD references <PATH_ROOT>/SMwST/inputs/refs/ref_open_ca.pdb and ref_closed_ca.pdb.
"""
from __future__ import annotations

from pathlib import Path


def extract_ca_pdb(src_pdb: str | Path, out_pdb: str | Path) -> int:
    """Write a Cα-only PDB from a full PDB. Returns the number of Cα atoms.

    Forces segID 'PROT', the segment name the colvars writers select (``psfSegID PROT``).
    """
    ca_lines: list[str] = []
    with open(src_pdb) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
                ca_lines.append(line[:72].ljust(72) + "PROT\n")
    with open(out_pdb, "w") as f:
        f.writelines(ca_lines)
        f.write("END\n")
    return len(ca_lines)


def create_crystal_anchor_refs(
    ref_open_pdb: str | Path,
    ref_closed_pdb: str | Path,
    refs_dir: str | Path,
) -> tuple[Path, Path]:
    """Create ref_open_ca.pdb and ref_closed_ca.pdb in refs_dir; return their paths."""
    refs_dir = Path(refs_dir)
    refs_dir.mkdir(parents=True, exist_ok=True)
    open_out = refs_dir / "ref_open_ca.pdb"
    closed_out = refs_dir / "ref_closed_ca.pdb"
    extract_ca_pdb(ref_open_pdb, open_out)
    extract_ca_pdb(ref_closed_pdb, closed_out)
    return open_out, closed_out
