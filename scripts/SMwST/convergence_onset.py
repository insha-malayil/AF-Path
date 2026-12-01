#!/usr/bin/env python
"""Convergence onset of an SMwST string from its per-iteration Calpha coordinates.

Computes, for each input string run, the earliest iteration from which the Cartesian
Calpha string has stopped drifting away from its starting position:

  1. --max-iter iterations of the per-iteration Calpha string are analyzed (all of
     them if the run is shorter). Inputs named by --superpose are first superposed
     on the CORE Calpha atoms (--core-json) of node 0 at the first iteration (Kabsch fit,
     applied to all Calpha atoms of every node and iteration); other inputs are used as
     read.
  2. The iterations are grouped into non-overlapping blocks of --block-size iterations
     (a trailing partial block is dropped) and each block is averaged node by node.
     Block k is placed at iteration k * B + B / 2, with B the block size.
  3. D(k) is the symmetric curve-to-curve distance between block-mean string k and
     block-mean string 0: for each interior node of one string, the distance to the
     polyline through all nodes of the other string, averaged over the interior nodes,
     averaged over the two directions and divided by sqrt(number of Calpha atoms)
     (Angstrom per atom). Interior nodes are all nodes except the first and the last.
  4. For each block center tau, an ordinary least-squares line is fitted to D over the
     blocks from tau to the last block (only fits with at least --min-blocks blocks).
     A fit is flat when |slope| <= --flat-slope Angstrom per 100 iterations.
  5. The onset is the earliest tau from which this fit and every later fit are flat.
     No onset is reported if the last fit is not flat.

Inputs (any number of each):
  --roots ROOT     an SMwST run root written by the pipeline. The Calpha string is the
                   CORE-aligned Calpha array of the run, read with
                   af_path.smwst.convergence_io.load_ca_cache_root (the array that
                   string_convergence.py --cartesian uses, cached in
                   ROOT/SMwST/analysis/string_convergence/ca_cache.npy; it is built from
                   ROOT/SMwST/results/smwst/iter_NNN/node_MM/equil.coor and
                   ROOT/SMwST/inputs/nodes/node_MM_ion.psf when missing or stale, which
                   needs --core-json). The label is <apo|holo>_<last folder of ROOT>, or
                   the last folder alone.
  --arrays FILE    a .npy array of per-iteration Calpha strings, shaped
                   (n_iter, n_node, n_atom, 3) or (n_iter, n_node, n_atom * 3), Angstrom.
                   The label is the file name without extension.
The numbers of iterations, nodes and Calpha atoms are taken from the array.

Outputs: one line per input on stdout (iterations read and used, onset, and whether
onset + --post-onset-iters iterations lie within the run). With --out-json, a JSON file
with the settings ("rule"), the onset per label ("onsets") and per label the block
centers, D(k), every fit (tau, slope in Angstrom per 100 iterations, flat) and the
onset ("inputs").

Usage:
  python scripts/SMwST/convergence_onset.py --roots <run_dir> [<run_dir> ...] \\
      [--arrays <strings.npy> ...] [--superpose <run_dir or strings.npy> ...] \\
      [--core-json <core_residues.json>] [--out-json <onsets.json>]

Relative --roots, --core-json and --superpose roots resolve against the repo root;
--arrays and --out-json resolve against the current folder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from af_path.smwst import convergence_io as cio
from af_path.utils.kabsch import kabsch_rotation

DEFAULT_MAX_ITER = 130
DEFAULT_BLOCK_SIZE = 10
DEFAULT_FLAT_SLOPE = 0.2        # Angstrom per 100 iterations
DEFAULT_MIN_BLOCKS = 3
DEFAULT_POST_ONSET = 30


# ------------------------------------------------------------------------ superposition
def core_superpose(strings: np.ndarray, core_idx: np.ndarray) -> np.ndarray:
    """Superpose every node of every iteration on the CORE atoms of node 0, iteration 0.

    `strings` is (n_iter, n_node, n_atom, 3). Each frame is moved as
    (frame - core_com) @ R.T + ref_core_com, with R the Kabsch rotation of the centered
    CORE atoms onto those of the reference frame.
    """
    ref = strings[0, 0]
    r_core = ref[core_idx]
    r_com = r_core.mean(axis=0)
    b = r_core - r_com
    out = np.empty_like(strings)
    for t in range(strings.shape[0]):
        for n in range(strings.shape[1]):
            frame = strings[t, n]
            m_core = frame[core_idx]
            m_com = m_core.mean(axis=0)
            R = kabsch_rotation(m_core - m_com, b)
            out[t, n] = (frame - m_com) @ R.T + r_com
    return out


def core_indices_from_resids(core_resids, ca_resids) -> np.ndarray:
    """Positions in the Calpha array of each CORE residue ID."""
    return cio._core_indices(np.asarray(ca_resids), np.asarray(core_resids))


def root_ca_resids(root) -> np.ndarray:
    """Residue IDs of the Calpha atoms of node 0 of a run root, in array order."""
    import warnings
    import MDAnalysis as mda
    psf = cio.smwst_nodes_root(root) / "node_00_ion.psf"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # topology only: no coordinate reader
        return mda.Universe(str(psf)).select_atoms(cio.CA_SELECTION).resids


# ------------------------------------------------------------------------- string drift
def _point_to_polyline(p: np.ndarray, nodes: np.ndarray) -> float:
    """Smallest Euclidean distance from point p (D,) to the polyline through nodes (M, D)."""
    a, b = nodes[:-1], nodes[1:]
    ab = b - a
    ap = p - a
    denom = (ab * ab).sum(1)
    denom[denom == 0] = 1.0
    t = np.clip((ap * ab).sum(1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(p[None, :] - proj, axis=1).min()


def _curve_to_curve(s_from: np.ndarray, s_to: np.ndarray, n_atom: int) -> float:
    """Mean over the interior nodes of s_from of the distance to polyline(s_to), per atom."""
    interior = range(1, s_from.shape[0] - 1)
    d = [_point_to_polyline(s_from[i], s_to) for i in interior]
    return float(np.mean(d)) / np.sqrt(n_atom)


def string_distance(s1: np.ndarray, s2: np.ndarray, n_atom: int) -> float:
    """Symmetric curve-to-curve distance between two strings, each (n_node, n_atom * 3)."""
    return 0.5 * (_curve_to_curve(s2, s1, n_atom) + _curve_to_curve(s1, s2, n_atom))


def block_means(strings: np.ndarray, block: int) -> np.ndarray:
    """(n_iter, n_node, D) -> (n_block, n_node, D) non-overlapping block means."""
    nb = strings.shape[0] // block
    return strings[: nb * block].reshape(nb, block, strings.shape[1],
                                         strings.shape[2]).mean(axis=1)


def drift_from_first_block(strings: np.ndarray, block: int, n_atom: int):
    """Block centers and D(k), the distance of block-mean string k from block-mean string 0."""
    sb = block_means(strings, block)
    x = np.array([k * block + block / 2 for k in range(len(sb))], float)
    y = np.array([string_distance(sb[0], sb[k], n_atom) for k in range(len(sb))])
    return x, y


# --------------------------------------------------------------------- convergence onset
def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Slope of the ordinary least-squares line through (x, y)."""
    A = np.column_stack([x, np.ones(len(x))])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(beta[0])


def settling_onset(x: np.ndarray, y: np.ndarray, flat_slope_per_iter: float, min_blocks: int):
    """Earliest x[i] from which every fit over [x[j], end], j >= i, is flat (None if none).

    Returns (onset, fits) with fits = [(tau, slope per iteration, flat), ...].
    """
    fits = []
    for i in range(len(x) - min_blocks + 1):
        s = ols_slope(x[i:], y[i:])
        fits.append((float(x[i]), s, abs(s) <= flat_slope_per_iter))
    onset = next((f[0] for i, f in enumerate(fits) if all(g[2] for g in fits[i:])), None)
    return onset, fits


def _num(v: float):
    """int if integer-valued, else float."""
    return int(v) if float(v).is_integer() else float(v)


def analyze(strings: np.ndarray, max_iter: int, block: int, flat_slope: float,
            min_blocks: int, post_onset: int) -> dict:
    """Convergence onset of one (n_iter, n_node, n_atom, 3) Calpha string series."""
    n_iter, n_node, n_atom = strings.shape[:3]
    flat = strings.reshape(n_iter, n_node, n_atom * 3)
    n_used = min(max_iter, n_iter)
    x, y = drift_from_first_block(flat[:n_used], block, n_atom)
    onset, fits = settling_onset(x, y, flat_slope / 100.0, min_blocks)
    onset = None if onset is None else _num(onset)
    return {
        "n_iter": int(n_iter), "n_node": int(n_node), "n_atom": int(n_atom),
        "n_used": int(n_used),
        "block_centre": [_num(v) for v in x], "D": [round(float(v), 6) for v in y],
        "fits": [[_num(t), round(sl * 100, 6), bool(ok)] for t, sl, ok in fits],
        "onset": onset,
        "window_fits_in_run": bool(onset is not None and onset + post_onset <= n_iter),
    }


# --------------------------------------------------------------------------------- input
def _root_label(root: str) -> str:
    parts = Path(root).parts
    system = next((p for p in parts if p in ("apo", "holo")), "")
    return f"{system}_{parts[-1]}" if system else parts[-1]


def load_array(path: Path) -> np.ndarray:
    """(n_iter, n_node, n_atom, 3) Calpha strings from a 3-D or 4-D .npy array."""
    arr = np.load(path)
    if arr.ndim == 3:
        if arr.shape[2] % 3:
            raise ValueError(f"{path}: last axis {arr.shape[2]} is not n_atom * 3")
        arr = arr.reshape(arr.shape[0], arr.shape[1], arr.shape[2] // 3, 3)
    elif arr.ndim != 4 or arr.shape[3] != 3:
        raise ValueError(f"{path}: expected (n_iter, n_node, n_atom, 3) or "
                         f"(n_iter, n_node, n_atom * 3), got {arr.shape}")
    return arr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=[], metavar="ROOT",
                        help="SMwST run roots (repo-relative or absolute)")
    parser.add_argument("--arrays", nargs="+", default=[], metavar="FILE",
                        help=".npy arrays of per-iteration Calpha strings, shaped "
                             "(n_iter, n_node, n_atom, 3) or (n_iter, n_node, n_atom * 3)")
    parser.add_argument("--superpose", action="append", default=[], metavar="INPUT",
                        help="superpose INPUT (one of --roots or --arrays) on the CORE Calpha "
                             "atoms of node 0 at the first iteration before the analysis "
                             "(repeatable; needs --core-json). Inputs not named here are "
                             "used as read")
    parser.add_argument("--core-json", type=Path, default=None,
                        help="CORE residue JSON ('core_residues' list of [start, end] spans, "
                             "1-based, inclusive), repo-relative or absolute. Needed for "
                             "--superpose and when the Calpha array of a root has to be built")
    parser.add_argument("--first-resid", type=int, default=1,
                        help="residue ID of the first Calpha atom of an --arrays input, used "
                             "to locate the CORE residues in it (default: 1). Roots take the "
                             "residue IDs from node_00_ion.psf")
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER,
                        help="number of iterations analyzed "
                             f"(default {DEFAULT_MAX_ITER})")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE,
                        help="iterations per block mean (default: "
                             f"{DEFAULT_BLOCK_SIZE})")
    parser.add_argument("--flat-slope", type=float, default=DEFAULT_FLAT_SLOPE,
                        help="a fit is flat when |slope| <= this value, in Angstrom per 100 "
                             f"iterations (default: {DEFAULT_FLAT_SLOPE})")
    parser.add_argument("--min-blocks", type=int, default=DEFAULT_MIN_BLOCKS,
                        help="smallest number of blocks in a fit (default: "
                             f"{DEFAULT_MIN_BLOCKS})")
    parser.add_argument("--post-onset-iters", type=int, default=DEFAULT_POST_ONSET,
                        help="iterations after the onset that must lie within the run "
                             f"(default {DEFAULT_POST_ONSET})")
    parser.add_argument("--out-json", type=Path, default=None,
                        help="write the settings, onsets and per-input fits to this JSON file")
    args = parser.parse_args(argv)
    if not args.roots and not args.arrays:
        parser.error("give at least one of --roots or --arrays")
    if args.block_size < 1 or args.max_iter < 1 or args.min_blocks < 1:
        parser.error("--block-size, --max-iter and --min-blocks must be positive")

    core_json = cio.resolve_root(args.core_json) if args.core_json is not None else None
    if core_json is not None and not core_json.is_file():
        parser.error(f"--core-json not found: {core_json}")

    inputs = []                                   # (label, kind, given, key)
    for r in args.roots:
        inputs.append((_root_label(r), "root", r, str(cio.resolve_root(r))))
    for a in args.arrays:
        inputs.append((Path(a).stem, "array", a, str(Path(a).resolve())))
    labels = [i[0] for i in inputs]
    dup = sorted({lab for lab in labels if labels.count(lab) > 1})
    if dup:
        parser.error(f"inputs share a label: {dup}")

    known = {key: kind for _, kind, _, key in inputs}
    superpose = set()
    for s in args.superpose:
        cands = {str(cio.resolve_root(s)), str(Path(s).resolve())}
        hit = [k for k in cands if k in known]
        if not hit:
            parser.error(f"--superpose {s!r} is not one of the --roots or --arrays")
        superpose.update(hit)
    if superpose and core_json is None:
        parser.error("--superpose needs --core-json")
    core_resids = cio.load_core_resids(core_json) if superpose else None

    res = {"rule": {"max_iter": args.max_iter, "block_size_iter": args.block_size,
                    "flat_if_abs_slope_le_A_per_100_iter": args.flat_slope,
                    "min_blocks_per_fit": args.min_blocks,
                    "post_onset_iter": args.post_onset_iters,
                    "observable": "curve-to-curve distance of each block-mean Calpha string "
                                  "from block 0, interior nodes, per atom (Angstrom)"},
           "onsets": {}, "inputs": {}}
    for label, kind, given, key in inputs:
        if kind == "root":
            try:
                ca = cio.load_ca_cache_root(given, core_json=core_json)
            except cio.CoreJsonRequired as exc:
                raise SystemExit(f"ERROR: {given}: {exc}") from exc
        else:
            ca = load_array(Path(given))
        sup = key in superpose
        if sup:
            resids = (root_ca_resids(given) if kind == "root"
                      else np.arange(ca.shape[2]) + args.first_resid)
            ca = core_superpose(ca, core_indices_from_resids(core_resids, resids))
        r = analyze(ca, args.max_iter, args.block_size, args.flat_slope, args.min_blocks,
                    args.post_onset_iters)
        r = {"source": key, "kind": kind, "core_superposed": sup, **r}
        res["onsets"][label] = r["onset"]
        res["inputs"][label] = r
        on = r["onset"]
        print(f"{label:<14} n_iter={r['n_iter']:>4} used={r['n_used']:>4} onset={on} "
              f"onset+{args.post_onset_iters} in run: {r['window_fits_in_run']}", flush=True)

    if args.out_json is not None:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
