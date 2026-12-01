#!/usr/bin/env python3
"""Stage the selected nodes as SMwST input structures (first step of SMwST prep).

Node selection writes the path to <Node_Selection>/selected_nodes/:

    structures/endpoint_A_start.pdb, structures/node_01.pdb ... node_<N-2>.pdb,
    structures/endpoint_B_end.pdb, and nodes.csv (node_idx -> pdb_dest)

01_run_build_all.sh (01_determine_box.tcl, 01_build_psf_solvate.tcl) reads
<PATH_ROOT>/SMwST/inputs/structures/node_00.pdb ... node_<N-1>.pdb. This script makes
that copy:

    endpoint_A_start.pdb -> node_00.pdb
    node_NN.pdb          -> node_NN.pdb      (NN = 01 .. N-2)
    endpoint_B_end.pdb   -> node_<N-1>.pdb

Each file is copied byte for byte (no alignment, no atom or hydrogen edits; optional
alignment is a later step, 00_align_nodes.py, run by 01_run_build_all.sh when
prep.align_nodes is true). The node order comes from nodes.csv when it exists, else
from the file names above. N must equal smwst.num_images when a config is given.

Holo route (--graft-ligand; needs <PATH_ROOT> <CONFIG> with ligand.enabled true). A holo
path reuses the nodes selected for the apo path, and its SMwST input structures carry
the ligand:

    1. --selected-dir (the apo path's Node_Selection/selected_nodes/) is copied byte for
       byte to <PATH_ROOT>/Node_Selection/selected_nodes/ (every file in it and in its
       structures/). 02_generate_colvars.py reads nodes.csv there and
       propagation_prep.py reads structures/ there. Skipped when --selected-dir is
       omitted or already is that folder.
    2. Each node gets the ligand of ligand.source_pdb (resname/resid from the config),
       superimposed on ligand.grafting.superimpose_selection; the node keeps its own
       frame (af_path.smwst.grafting.graft_ligand_from_reference). The result is
       written as node_NN.pdb with the same mapping as above.

Then run 01_run_build_all.sh (aligns when prep.align_nodes is true), 02_generate_colvars.py,
and propagation_prep.py (seed node N-1 first, then N-2 .. 0). Without --graft-ligand a
config with ligand.enabled true is refused.

Existing node_NN.pdb files in the output folder are never overwritten unless --force
is given; nothing is copied if any target exists (holo route: also if the destination
selected_nodes/ folder is not empty). --force does not delete anything: a node_NN.pdb
with NN >= N left by an earlier, longer path stays and is reported (01 only reads
node_00 .. node_<N-1>). --dry-run prints the mapping only.

Usage (from the project root):
    python scripts/SMwST/prep/00_stage_nodes.py <PATH_ROOT> configs/<protein>/<variant>/<path>.yaml
        reads <PATH_ROOT>/Node_Selection/selected_nodes/ (the folder 02_generate_colvars.py
        also reads) and writes <PATH_ROOT>/SMwST/inputs/structures/
    python scripts/SMwST/prep/00_stage_nodes.py --selected-dir <.../selected_nodes> --out-dir <dir> [--num-images N]
        explicit folders (no config); --selected-dir may also be the structures/ folder itself
    python scripts/SMwST/prep/00_stage_nodes.py <PATH_ROOT> configs/<protein>/holo/<path>.yaml \
        --graft-ligand --selected-dir results/<protein>/apo/<path_name>/Node_Selection/selected_nodes
        holo route: copies the apo selected nodes to <PATH_ROOT>/Node_Selection/selected_nodes/
        and writes the grafted <PATH_ROOT>/SMwST/inputs/structures/node_NN.pdb
Options: --force (overwrite existing node_NN.pdb), --dry-run (print the mapping only)
"""

from __future__ import annotations

import argparse
import csv
import filecmp
import re
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ENDPOINT_A = "endpoint_A_start.pdb"
ENDPOINT_B = "endpoint_B_end.pdb"
_NODE_RE = re.compile(r"^node_(\d+)\.pdb$")


def _structures_dir(selected_dir: Path) -> Path:
    """Accept either selected_nodes/ or selected_nodes/structures/."""
    return selected_dir / "structures" if (selected_dir / "structures").is_dir() else selected_dir


def plan_mapping(selected_dir: Path, num_images: Optional[int] = None) -> List[Tuple[Path, str]]:
    """Return [(source PDB, destination file name)] in node order 0 .. N-1.

    Uses <selected_nodes>/nodes.csv (columns node_idx, pdb_dest) when present, else the
    file names written by node selection. Raises ValueError if the set of nodes is not
    exactly 0 .. N-1, a source file is missing, or N differs from num_images.
    """
    selected_dir = Path(selected_dir)
    struct_dir = _structures_dir(selected_dir)
    if not struct_dir.is_dir():
        raise ValueError(f"selected-nodes structures folder not found: {struct_dir}")
    nodes_csv = struct_dir.parent / "nodes.csv"

    if nodes_csv.is_file():
        with open(nodes_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or not {"node_idx", "pdb_dest"} <= set(rows[0]):
            raise ValueError(f"{nodes_csv} needs columns node_idx and pdb_dest")
        order = sorted((int(r["node_idx"]), r["pdb_dest"]) for r in rows)
        source = f"{nodes_csv.name}"
    else:
        names = sorted(p.name for p in struct_dir.glob("*.pdb"))
        inner = sorted(int(m.group(1)) for n in names if (m := _NODE_RE.match(n)))
        if ENDPOINT_A not in names or ENDPOINT_B not in names:
            raise ValueError(
                f"{struct_dir} must hold {ENDPOINT_A} and {ENDPOINT_B} (no nodes.csv found)")
        n_total = len(inner) + 2
        order = ([(0, ENDPOINT_A)] + [(i, f"node_{i:02d}.pdb") for i in inner]
                 + [(n_total - 1, ENDPOINT_B)])
        source = "file names"

    idx = [i for i, _ in order]
    if idx != list(range(len(order))):
        raise ValueError(f"node indices from {source} are not 0..{len(order) - 1}: {idx}")
    if order[0][1] != ENDPOINT_A or order[-1][1] != ENDPOINT_B:
        raise ValueError(
            f"node 0 must be {ENDPOINT_A} and node {len(order) - 1} {ENDPOINT_B} "
            f"(got {order[0][1]}, {order[-1][1]} from {source})")
    if num_images is not None and len(order) != int(num_images):
        raise ValueError(
            f"{len(order)} selected nodes in {struct_dir} but smwst.num_images = {num_images}")

    mapping = []
    for i, name in order:
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"pdb_dest for node {i} must be a plain file name inside "
                             f"{struct_dir}, got {name!r}")
        src = struct_dir / name
        if not src.is_file():
            raise ValueError(f"missing selected-node structure for node {i}: {src}")
        mapping.append((src, f"node_{i:02d}.pdb"))
    return mapping


def stage_nodes(mapping: List[Tuple[Path, str]], out_dir: Path, force: bool = False,
                dry_run: bool = False) -> List[Path]:
    """Copy each source to out_dir/<dest> byte for byte; return the destination paths.

    Refuses (FileExistsError, nothing copied) if any destination exists and force is
    False. With dry_run nothing is written; existing targets are only reported.
    """
    out_dir = Path(out_dir)
    dests = [out_dir / d for _, d in mapping]
    existing = [d for d in dests if d.exists()]
    if dry_run:
        if existing:
            print(f"  note: {len(existing)} of {len(dests)} target files already exist in "
                  f"{out_dir}; a real run needs --force to overwrite them")
        return dests
    if existing and not force:
        raise FileExistsError(
            f"{len(existing)} of {len(dests)} target files already exist in {out_dir} "
            f"(e.g. {existing[0].name}); nothing copied. Use --force to overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for (src, _), dest in zip(mapping, dests):
        shutil.copyfile(src, dest)
        if not filecmp.cmp(src, dest, shallow=False):
            raise RuntimeError(f"copy of {src} to {dest} is not byte-identical")
    extra = sorted(p.name for p in out_dir.glob("node_*.pdb")
                   if (m := _NODE_RE.match(p.name)) and int(m.group(1)) >= len(mapping))
    if extra:
        print(f"  note: {out_dir} also holds {', '.join(extra)} (not part of this "
              f"{len(mapping)}-node path; left in place, 01 does not read them)")
    return dests


def plan_selected_copy(selected_dir: Path, dest_dir: Path) -> List[Tuple[Path, Path]]:
    """Return [(source file, destination file)] for copying a selected_nodes/ folder.

    Covers the regular files directly in selected_dir and in selected_dir/structures/.
    Raises ValueError if selected_dir has no structures/ folder.
    """
    selected_dir, dest_dir = Path(selected_dir), Path(dest_dir)
    if not (selected_dir / "structures").is_dir():
        raise ValueError(f"--selected-dir must be a selected_nodes/ folder holding structures/ "
                         f"for --graft-ligand, got {selected_dir}")
    pairs = [(f, dest_dir / f.name) for f in sorted(selected_dir.iterdir()) if f.is_file()]
    pairs += [(f, dest_dir / "structures" / f.name)
              for f in sorted((selected_dir / "structures").iterdir()) if f.is_file()]
    return pairs


def copy_selected(pairs: List[Tuple[Path, Path]], dest_dir: Path, force: bool = False,
                  dry_run: bool = False) -> None:
    """Copy each (source, destination) byte for byte.

    Refuses (FileExistsError, nothing copied) if dest_dir holds any file and force is
    False. With dry_run nothing is written.
    """
    dest_dir = Path(dest_dir)
    existing = sorted(p for p in dest_dir.rglob("*") if p.is_file()) if dest_dir.is_dir() else []
    if dry_run:
        if existing:
            print(f"  note: {dest_dir} already holds {len(existing)} files; a real run needs "
                  f"--force to overwrite them")
        return
    if existing and not force:
        raise FileExistsError(
            f"{dest_dir} already holds {len(existing)} files (e.g. {existing[0].name}); "
            f"nothing copied. Use --force to overwrite.")
    for src, dest in pairs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        if not filecmp.cmp(src, dest, shallow=False):
            raise RuntimeError(f"copy of {src} to {dest} is not byte-identical")


def graft_nodes(mapping: List[Tuple[Path, str]], out_dir: Path, config: dict, project_root: Path,
                force: bool = False, dry_run: bool = False) -> List[Path]:
    """Graft the reference ligand onto each source and write out_dir/<dest>.

    Same refusal and dry-run rules as stage_nodes. Stops at the first node that fails.
    """
    from af_path.smwst.grafting import graft_ligand_from_reference, reference_ligand_pdb

    out_dir = Path(out_dir)
    dests = [out_dir / d for _, d in mapping]
    existing = [d for d in dests if d.exists()]
    lig = config.get("ligand") or {}
    print(f"  ligand {lig.get('resname')} {lig.get('resid')} from "
          f"{reference_ligand_pdb(config, project_root)}")
    print(f"  superimpose on {(lig.get('grafting') or {}).get('superimpose_selection')}")
    if dry_run:
        if existing:
            print(f"  note: {len(existing)} of {len(dests)} target files already exist in "
                  f"{out_dir}; a real run needs --force to overwrite them")
        return dests
    if existing and not force:
        raise FileExistsError(
            f"{len(existing)} of {len(dests)} target files already exist in {out_dir} "
            f"(e.g. {existing[0].name}); nothing grafted. Use --force to overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for (src, _), dest in zip(mapping, dests):
        qc = graft_ligand_from_reference(src, dest, config, project_root)
        print(f"  {src.name:24s} -> {dest.name}  (CORE-align RMSD {qc['core_align_rmsd']:.2f} A, "
              f"{qc['n_ligand_atoms']} ligand atoms)")
    extra = sorted(p.name for p in out_dir.glob("node_*.pdb")
                   if (m := _NODE_RE.match(p.name)) and int(m.group(1)) >= len(mapping))
    if extra:
        print(f"  note: {out_dir} also holds {', '.join(extra)} (not part of this "
              f"{len(mapping)}-node path; left in place, 01 does not read them)")
    return dests


def _parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Copy Node_Selection/selected_nodes/structures/ to SMwST/inputs/structures/ "
                    "as node_00.pdb ... node_<N-1>.pdb (apo route), or with --graft-ligand "
                    "copy the apo selected nodes into <PATH_ROOT> and write ligand-grafted "
                    "node_NN.pdb (holo route).")
    ap.add_argument("path_root", nargs="?", help="e.g. results/<protein>/<variant>/<path_name>")
    ap.add_argument("config", nargs="?", help="path config YAML (reads smwst.num_images)")
    ap.add_argument("--selected-dir", type=Path,
                    help="selected_nodes/ (or its structures/) folder; overrides <PATH_ROOT>")
    ap.add_argument("--out-dir", type=Path,
                    help="output folder; overrides <PATH_ROOT>/SMwST/inputs/structures")
    ap.add_argument("--num-images", type=int, help="expected node count (default: smwst.num_images)")
    ap.add_argument("--force", action="store_true", help="overwrite existing node_NN.pdb files")
    ap.add_argument("--dry-run", action="store_true", help="print the mapping, write nothing")
    ap.add_argument("--graft-ligand", action="store_true",
                    help="holo route: copy --selected-dir to <PATH_ROOT>/Node_Selection/"
                         "selected_nodes/ and graft the ligand of ligand.source_pdb onto every "
                         "node (needs <PATH_ROOT> <CONFIG> with ligand.enabled true)")
    args = ap.parse_args(argv)
    if (args.path_root is None) != (args.config is None):
        ap.error("give both <PATH_ROOT> and <CONFIG>, or neither")
    if args.graft_ligand and args.path_root is None:
        ap.error("--graft-ligand needs <PATH_ROOT> and <CONFIG> (the ligand settings come from "
                 "the config)")
    if args.path_root is None and (args.selected_dir is None or args.out_dir is None):
        ap.error("without <PATH_ROOT> <CONFIG>, give both --selected-dir and --out-dir")
    return args


def main(argv=None) -> int:
    args = _parse_args(argv)
    num_images = args.num_images
    selected_dir, out_dir = args.selected_dir, args.out_dir
    config = project = copy_dest = None

    if args.path_root is not None:
        import yaml

        from af_path.utils.config import resolve_project_root

        project = resolve_project_root()
        path_root = Path(args.path_root)
        path_root = path_root if path_root.is_absolute() else project / path_root
        config_path = Path(args.config)
        config_path = config_path if config_path.is_absolute() else project / config_path
        config = yaml.safe_load(config_path.read_text())
        ligand_enabled = bool((config.get("ligand") or {}).get("enabled", False))
        if ligand_enabled and not args.graft_ligand:
            print(f"ERROR: ligand.enabled is true in {config_path}: a holo path needs "
                  "--graft-ligand (and --selected-dir <apo .../Node_Selection/selected_nodes>), "
                  "which also writes the ligand into every node_NN.pdb", file=sys.stderr)
            return 1
        if args.graft_ligand and not ligand_enabled:
            print(f"ERROR: --graft-ligand needs ligand.enabled: true in {config_path}",
                  file=sys.stderr)
            return 1
        if num_images is None:
            num_images = (config.get("smwst") or {}).get("num_images")
            if num_images is None:
                print(f"ERROR: smwst.num_images is missing or null in {config_path} "
                      "(or pass --num-images)", file=sys.stderr)
                return 1
        own_selected = path_root / "Node_Selection" / "selected_nodes"
        if (args.graft_ligand and selected_dir is not None
                and Path(selected_dir).resolve() != own_selected.resolve()):
            copy_dest = own_selected
        if selected_dir is None:
            selected_dir = own_selected
            out_cfg = config.get("output_dir")
            if out_cfg and (project / out_cfg).resolve() != (path_root / "Node_Selection").resolve():
                print(f"WARNING: config output_dir {out_cfg} is not <PATH_ROOT>/Node_Selection; "
                      f"reading {selected_dir} (the folder 02_generate_colvars.py reads)",
                      file=sys.stderr)
        if out_dir is None:
            out_dir = path_root / "SMwST" / "inputs" / "structures"

    if args.graft_ligand:
        return _main_graft(args, selected_dir, out_dir, num_images, config, project, copy_dest)

    try:
        mapping = plan_mapping(selected_dir, num_images)
        print(f"{'Dry run: would stage' if args.dry_run else 'Staging'} {len(mapping)} nodes")
        print(f"  from {_structures_dir(Path(selected_dir))}")
        print(f"  to   {out_dir}")
        for src, dest in mapping:
            print(f"  {src.name:24s} -> {dest}")
        stage_nodes(mapping, out_dir, force=args.force, dry_run=args.dry_run)
    except (ValueError, FileExistsError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not args.dry_run:
        print(f"Done: {len(mapping)} files copied (byte-identical). "
              f"Next: sbatch scripts/SMwST/prep/01_run_build_all.sh <PATH_ROOT> <CONFIG>")
    return 0


def _main_graft(args, selected_dir, out_dir, num_images, config, project, copy_dest) -> int:
    """Holo route: copy the selected nodes into <PATH_ROOT>, then graft the ligand."""
    from af_path.smwst.grafting import reference_ligand_pdb

    try:
        mapping = plan_mapping(selected_dir, num_images)
        reference_ligand_pdb(config, project)      # fail before anything is written
        copy_pairs = plan_selected_copy(selected_dir, copy_dest) if copy_dest else []
        verb = "Dry run: would" if args.dry_run else "Will"
        if copy_dest:
            print(f"{verb} copy {len(copy_pairs)} files of the selected nodes")
            print(f"  from {Path(selected_dir)}")
            print(f"  to   {copy_dest}")
        else:
            print(f"Selected nodes already in place: {Path(selected_dir)} (no copy)")
        out_dir = Path(out_dir)
        dests = [out_dir / d for _, d in mapping]
        if not args.dry_run and not args.force:
            existing = [d for d in dests if d.exists()]
            if existing:
                raise FileExistsError(
                    f"{len(existing)} of {len(dests)} target files already exist in {out_dir} "
                    f"(e.g. {existing[0].name}); nothing copied or grafted. Use --force to "
                    f"overwrite.")
        if copy_dest:
            copy_selected(copy_pairs, copy_dest, force=args.force, dry_run=args.dry_run)
        print(f"{verb} graft {len(mapping)} nodes")
        print(f"  from {_structures_dir(Path(selected_dir))}")
        print(f"  to   {out_dir}")
        if args.dry_run:
            for src, dest in mapping:
                print(f"  {src.name:24s} -> {dest}")
        graft_nodes(mapping, out_dir, config, project, force=args.force, dry_run=args.dry_run)
    except (ValueError, FileExistsError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not args.dry_run:
        print(f"Done: {len(mapping)} nodes grafted. "
              f"Next: sbatch scripts/SMwST/prep/01_run_build_all.sh <PATH_ROOT> <CONFIG>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
