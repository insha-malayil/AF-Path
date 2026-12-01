#!/usr/bin/env python3
"""stage_us_nodes.py -- create the US node folder from the prepared SMwST nodes.

First step of the US stage, before refresh_nodes_from_converged.py and
spline_images.py, which both read
    <path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes/node_NN_ion.{psf,pdb}
for NN = 00 .. N-1 (N = smwst.num_images). This script creates that folder from
    <path-root>/SMwST/inputs/nodes/node_NN_ion.{psf,pdb}

Default: copy the 2N files byte for byte into a new folder, so the refresh rewrites
only the US copies.

--link: make inputs/nodes a symlink to SMwST/inputs/nodes instead. The refresh then
rewrites the SMwST node_NN_ion.pdb files through the link (its seed backups land
there too), so later SMwST prep reads the refreshed Cα.

If inputs/nodes already exists (folder or symlink) nothing is changed and the script
exits 0. Nothing is written if any source file is missing.

Usage
-----
  python scripts/Umbrella_Sampling/prep/stage_us_nodes.py \\
      <path-root> configs/<protein>/<variant>/<path>.yaml [--link] [--dry-run]
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import sys
from pathlib import Path

from af_path.utils.config import load_config


def node_files(num_images: int) -> list[str]:
    """node_NN_ion.psf and node_NN_ion.pdb for NN = 00 .. num_images-1."""
    return [f"node_{i:02d}_ion.{ext}" for i in range(num_images) for ext in ("psf", "pdb")]


def stage_us_nodes(path_root: Path, num_images: int, link: bool = False,
                   dry_run: bool = False) -> str:
    """Create <path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes.

    Returns "exists", "copied" or "linked" ("would copy" / "would link" with dry_run).
    Raises FileNotFoundError (nothing written) if a source file is missing.
    """
    path_root = Path(path_root)
    src_dir = path_root / "SMwST" / "inputs" / "nodes"
    dest = path_root / "Free_Energy" / "Umbrella_Sampling" / "inputs" / "nodes"
    if dest.exists() or dest.is_symlink():
        return "exists"
    names = node_files(num_images)
    missing = [n for n in names if not (src_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(names)} node files missing in {src_dir} "
            f"(e.g. {missing[0]}); nothing written")
    if dry_run:
        return "would link" if link else "would copy"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if link:
        os.symlink(src_dir.resolve(), dest, target_is_directory=True)
        return "linked"
    dest.mkdir()
    for n in names:
        shutil.copyfile(src_dir / n, dest / n)
        if not filecmp.cmp(src_dir / n, dest / n, shallow=False):
            raise RuntimeError(f"copy of {src_dir / n} to {dest / n} is not byte-identical")
    return "copied"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Create <path-root>/Free_Energy/Umbrella_Sampling/inputs/nodes/ from "
                    "<path-root>/SMwST/inputs/nodes/ (node_NN_ion.psf/.pdb, NN < smwst.num_images).")
    ap.add_argument("path_root", type=Path, help="e.g. results/<protein>/<variant>/<path_name>")
    ap.add_argument("config", type=Path, help="path config YAML (reads smwst.num_images)")
    ap.add_argument("--link", action="store_true",
                    help="make inputs/nodes a symlink to SMwST/inputs/nodes instead of a copy, "
                         "so equil_images.py, which reads SMwST/inputs/nodes, also sees the "
                         "refreshed C-alpha (the SMwST node files are modified)")
    ap.add_argument("--dry-run", action="store_true", help="report what would be done, write nothing")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    num_images = (config.get("smwst") or {}).get("num_images")
    if num_images is None:
        print(f"ERROR: smwst.num_images is missing or null in {args.config}", file=sys.stderr)
        return 1
    path_root = args.path_root.resolve()
    dest = path_root / "Free_Energy" / "Umbrella_Sampling" / "inputs" / "nodes"
    src_dir = path_root / "SMwST" / "inputs" / "nodes"

    try:
        result = stage_us_nodes(path_root, int(num_images), link=args.link, dry_run=args.dry_run)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if result == "exists":
        kind = f"symlink to {os.readlink(dest)}" if dest.is_symlink() else "folder"
        print(f"{dest} already exists ({kind}); nothing changed.")
        return 0
    prefix = "Dry run: would " if args.dry_run else ""
    if result in ("copied", "would copy"):
        print(f"{prefix or 'Copied '}{'copy ' if prefix else ''}{2 * int(num_images)} files "
              f"(node_NN_ion.psf/.pdb, NN = 00 .. {int(num_images) - 1:02d})\n"
              f"  from {src_dir}\n  to   {dest}")
    else:
        print(f"{prefix or 'Linked '}{'link ' if prefix else ''}{dest} -> {src_dir.resolve()}")
        print(f"WARNING: {dest} is a symlink to {src_dir.resolve()}: "
              "refresh_nodes_from_converged.py (and its --restore) will rewrite the SMwST "
              "node_NN_ion.pdb files through it.")
    if not args.dry_run:
        print("Next: refresh_nodes_from_converged.py, then spline_images.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
