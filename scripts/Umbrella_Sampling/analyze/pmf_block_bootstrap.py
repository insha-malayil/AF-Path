#!/usr/bin/env python3
"""pmf_block_bootstrap.py: PMF along the path with a moving-block bootstrap error band.

Reads one umbrella-sampling (US) case written by setup_us.py (the same inputs as
run_mbar.py), computes the MBAR PMF G(alpha) of the windows, and estimates its
uncertainty with a moving-block bootstrap of the whole profile.

Frames. Frames up to --max-ns of every window are used (default: all frames), and
the leading --burnin-ns of those are discarded (default: the MANIFEST equil_ns).
For example, --burnin-ns 5 discards the first 5 ns of every window. The frame
time is the pipeline's DCD output interval (af_path.umbrella.us_merge.
FRAMES_PER_NS_DEFAULT, the dcdfreq and timestep of us_production.namd), as in
run_mbar.py.

Estimator.
  * Restraint coordinate: for every kept frame, the Cα RMSD (Kabsch fit) to the
    spline image of EVERY window. The Cα set is the one the pipeline restrains:
    "protein and name CA and resid 1-<system.n_residues>" from the config
    (default: residues 1..number of Cα atoms in the spline images; --ca-selection
    overrides it).
  * Bias: U = 1/2 k RMSD^2 with k = the MANIFEST force constant (params.k_prod), at
    the config temperature md.temperature_K (else 300 K; --temperature overrides).
  * MBAR: pymbar MBAR(u_kn, N_k, solver_protocol="robust"); G in kcal/mol, referenced
    to window 0 (G[0] = 0). alpha = window / (N - 1).

Moving-block bootstrap. Each replica resamples every window's kept series with
contiguous blocks of L frames (uniform random starts; ceil(n / L) blocks, cut to n
frames; a window of n <= L frames is resampled frame by frame), solves MBAR again and
keeps the whole G vector. sigma(alpha) = SD over the replicas of the window-0
referenced G. The random numbers of all replicas are drawn one after another, in
window order, from numpy.random.default_rng(--seed) before any MBAR solve, so
--workers (parallel MBAR solves) does not change the replicas. A replica whose MBAR
solve fails is skipped and reported.

Block length. L should be at least the largest statistical inefficiency g_max of the
windows (pymbar.timeseries.statistical_inefficiency of each window's kept series of
an orthogonal coordinate). The default orthogonal coordinate is the RMSD to the
window's own spline image. With --orth-ref the coordinate is the RMSD to a reference
node instead: window k uses node MANIFEST images[k].nearest_node of the given
(n_nodes, n_ca, 3) array (for example the converged string). With --ref-string-root
the reference nodes are built from the Cα cache of an SMwST run (see below), and window k
uses node MANIFEST images[k].nearest_node of them. --orth-ref and --ref-string-root are
mutually exclusive. Without --block-length, L = ceil(max g). The script stops if
L < g_max = round(max g). The orthogonal coordinate sets only g (the default L and this
check); it does not change G or sigma.

Reference string from an SMwST run (--ref-string-root <run root>). The per-iteration Cα
array <run root>/SMwST/analysis/string_convergence/ca_cache.npy (n_iter, n_nodes, n_ca, 3),
read with af_path.smwst.convergence_io.load_ca_cache_root, must exist and match the
completed iterations of the run (string_convergence.py writes it); this script does not
write it. The reference is built in three steps:
  1. With --ref-core-json, every node of the iterations used is first superposed on node 0
     of the first cached iteration, fitted on the CORE Cα atoms only (the "core_residues"
     spans of the JSON; residue r is Cα index r - 1 of the cache), with the MDAnalysis QCP
     rotation of af_path.smwst.convergence_io.core_align. Without it the cached
     coordinates are used as they are.
  2. The nodes are averaged over the SMwST iterations --ref-first-iter to --ref-last-iter
     (both included; iteration numbers of the run).
  3. Every averaged node is superposed (Kabsch, af_path.utils.kabsch.kabsch_align, all Cα
     atoms) on the middle node, n_nodes // 2.

Usage:
    python pmf_block_bootstrap.py \\
        --path-root <run_dir> \\
        --config    configs/<protein>/<variant>/<path>.yaml \\
        --case-name <case> \\
        [--out-dir <dir>] [--max-ns <ns>] [--burnin-ns <ns>] \\
        [--block-length <frames>] [--n-boot <n>] [--seed <int>] [--workers <n>] \\
        [--orth-ref <nodes.npy> | \\
         --ref-string-root <run_dir> --ref-first-iter <N> --ref-last-iter <M> \\
         [--ref-core-json <core.json>]] \\
        [--ca-selection <sel>] [--temperature <K>]

Output (in out-dir, default `<case>/analysis/`):
    pmf_block_bootstrap.npz  G_ref, sigma_band, boot (replicas x windows, float32),
                             dG (= G_ref[-1]), sigma_dG, block_L, g_max, g (per window),
                             alpha, N_full, burn-in and frame settings, kT, seed, n_boot,
                             orthogonal reference settings (orth_ref, ref_string_root,
                             ref_iters [first, last], ref_core_json; "" or empty if unused)
    pmf_block_bootstrap.csv  window, alpha, G_kcal_per_mol, sigma_kcal_per_mol

Printed: dG(window 0 -> last window) +/- sigma, and dG(window 0 -> PMF minimum) +/-
the SD of the bootstrap replicas at that window.

Run time: most of it is the bootstrap MBAR solves; for about 100 windows of 500 kept
frames and 100-300 replicas, expect about an hour with 16 workers. Run it on a
compute node.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import sys
import time
import warnings
from pathlib import Path, PurePosixPath

import numpy as np

from af_path.smwst.convergence_io import (
    CoreJsonRequired,
    core_align,
    list_complete_iters,
    load_ca_cache_root,
    load_core_resids,
    smwst_results_root,
)
from af_path.utils.config import load_config
from af_path.utils.kabsch import kabsch_align
from af_path.utils.md_protocol import md_temperature_K
from af_path.umbrella.mbar_analysis import (
    R_GAS_KCAL_PER_MOL_K,
    build_reduced_potentials,
    frame_window,
    load_us_manifest,
)
from af_path.umbrella.us_merge import FRAMES_PER_NS_DEFAULT

SOLVER_PROTOCOL = "robust"
DEFAULT_SEED = 20260710
NPZ_NAME = "pmf_block_bootstrap.npz"
CSV_NAME = "pmf_block_bootstrap.csv"


@contextlib.contextmanager
def _quiet():
    """Silence warnings inside the pymbar calls only."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ------------------------------------------------------------------ file locations
def _resolve(recorded: str, path_root: Path, case_dir: Path) -> Path:
    """Locate a file path recorded in the MANIFEST on this machine.

    The MANIFEST stores absolute paths of the machine (and case folder) that wrote it.
    A path below ``Free_Energy/Umbrella_Sampling/<case>/`` is taken from the case folder
    given on the command line; a path below ``SMwST/`` from ``--path-root``. The recorded
    path itself is used only when no such re-rooted file exists."""
    parts = PurePosixPath(str(recorded)).parts
    candidates = []
    for i in range(len(parts) - 2):
        if parts[i:i + 2] == ("Free_Energy", "Umbrella_Sampling") and len(parts) > i + 3:
            candidates.append(case_dir.joinpath(*parts[i + 3:]))
            break
    else:
        for i in range(len(parts) - 1):
            if parts[i] == "SMwST":
                candidates.append(path_root.joinpath(*parts[i:]))
                break
    candidates.append(Path(recorded))
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"MANIFEST file not found: {recorded} (also tried {candidates[:-1]})")


def _default_workers() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))


# ------------------------------------------------------------------ RMSD
def kabsch_batch(F: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Superpose every frame of F (nf, n, 3) onto ref (n, 3) (Kabsch, reflection-corrected)."""
    Fc = F - F.mean(1, keepdims=True)
    rc = ref - ref.mean(0)
    H = np.einsum("fai,aj->fij", Fc, rc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", U, Vt)))
    D = np.repeat(np.eye(3)[None], len(F), 0)
    D[:, 2, 2] = d
    R = np.einsum("fij,fjk,fkl->fil", Vt.transpose(0, 2, 1), D, U.transpose(0, 2, 1))
    return np.einsum("fai,fji->faj", Fc, R) + ref.mean(0)


def rmsd_to(F: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-frame Cα RMSD (Å) of frames F (nf, n, 3) to ref (n, 3) after superposition."""
    Fal = kabsch_batch(F, ref)
    return np.sqrt(((Fal - ref) ** 2).sum(-1).mean(-1))


def rmsd_matrix(CA: np.ndarray, spline_ca: np.ndarray) -> np.ndarray:
    """(frames, n_windows) Cα RMSD of each frame to each window's spline image."""
    out = np.empty((CA.shape[0], spline_ca.shape[0]), float)
    for l in range(spline_ca.shape[0]):
        out[:, l] = rmsd_to(CA, spline_ca[l])
    return out


# ------------------------------------------------------------------ inputs
def load_spline_images(paths, selection: str) -> np.ndarray:
    """(n_windows, n_ca, 3) float64 Cα coordinates of the spline images."""
    import MDAnalysis as mda
    return np.asarray([mda.Universe(str(p)).select_atoms(selection).positions.astype(float)
                       for p in paths], float)


def window_ca(psf: Path, dcd: Path, selection: str, n_ca: int) -> np.ndarray:
    """(frames, n_ca, 3) float64 Cα coordinates of one window, all frames."""
    import MDAnalysis as mda
    u = mda.Universe(str(psf), str(dcd))
    ca = u.select_atoms(selection)
    if len(ca) != n_ca:
        raise ValueError(f"{dcd.name}: selection {selection!r} gives {len(ca)} atoms, "
                         f"the spline images have {n_ca}")
    F = u.trajectory.timeseries(asel=ca, order="fac").astype(float)
    u.trajectory.close()
    return F


def statistical_inefficiency_of(series: np.ndarray) -> float:
    """g of a kept series (>= 1; a series shorter than 10 frames: g = its length)."""
    from pymbar.timeseries import statistical_inefficiency
    with _quiet():
        g = float(statistical_inefficiency(series)) if len(series) >= 10 else float(max(len(series), 1))
    return max(g, 1.0)


# ------------------------------------------------------------------ reference string
def reference_string(ca: np.ndarray, rows, core_idx=None) -> np.ndarray:
    """(n_nodes, n_ca, 3) reference nodes from a per-iteration Cα array.

    `ca` is (n_iter, n_nodes, n_ca, 3); `rows` are the iteration rows of `ca` to average.
    With `core_idx` (0-based Cα indices), every node of those rows is first superposed on
    ca[0, 0] with af_path.smwst.convergence_io.core_align fitted on `core_idx`. The rows are
    then averaged, and every averaged node is superposed (af_path.utils.kabsch.kabsch_align)
    on the middle node n_nodes // 2."""
    ca = np.asarray(ca)
    if ca.ndim != 4 or ca.shape[-1] != 3:
        raise ValueError(f"Cα array shape {ca.shape}, expected (n_iter, n_nodes, n_ca, 3)")
    rows = np.asarray(rows, int)
    if rows.size == 0:
        raise ValueError("no iterations to average")
    sel = ca[rows]
    if core_idx is not None:
        ref = ca[0, 0]
        fitted = np.empty_like(sel)
        for t in range(sel.shape[0]):
            for n in range(sel.shape[1]):
                fitted[t, n] = core_align(sel[t, n], ref, core_idx)
        sel = fitted
    n_iter, n_nodes, n_ca, _ = sel.shape
    mean = sel.reshape(n_iter, n_nodes, n_ca * 3).mean(0).reshape(n_nodes, n_ca, 3)
    mid = n_nodes // 2
    return np.array([kabsch_align(mean[i], mean[mid]) for i in range(n_nodes)])


def load_reference_string(run_root: Path, first_iter: int, last_iter: int,
                          core_json: Path | None = None) -> np.ndarray:
    """Reference nodes of :func:`reference_string` from the Cα cache of an SMwST run.

    Averages SMwST iterations first_iter..last_iter (both included) of
    <run_root>/SMwST/analysis/string_convergence/ca_cache.npy. With `core_json`, the CORE
    fit uses its "core_residues" spans (residue r -> Cα index r - 1). The cache must exist
    and be up to date; a missing or stale cache raises FileNotFoundError."""
    if last_iter < first_iter:
        raise ValueError(f"--ref-last-iter {last_iter} < --ref-first-iter {first_iter}")
    run_root = Path(run_root).resolve()
    try:
        ca = load_ca_cache_root(run_root, core_json=None)
    except (CoreJsonRequired, FileNotFoundError) as e:
        raise FileNotFoundError(
            f"no up-to-date Cα cache under {run_root}/SMwST/analysis/string_convergence/ "
            f"(run string_convergence.py on this run first): {e}") from None
    iters = list_complete_iters(smwst_results_root(run_root))
    row_of = {it: i for i, it in enumerate(iters)}
    missing = [it for it in range(first_iter, last_iter + 1) if it not in row_of]
    if missing:
        raise ValueError(f"iterations not in the Cα cache of {run_root}: {missing} "
                         f"(completed: {iters[0]}..{iters[-1]})")
    rows = [row_of[it] for it in range(first_iter, last_iter + 1)]
    core_idx = None
    if core_json is not None:
        core_idx = np.asarray(load_core_resids(Path(core_json).resolve()), int) - 1
        if core_idx.min() < 0 or core_idx.max() >= ca.shape[2]:
            raise ValueError(f"{core_json}: CORE residues outside 1..{ca.shape[2]}")
    return reference_string(ca, rows, core_idx)


# ------------------------------------------------------------------ MBAR
def solve(rmsd_all: np.ndarray, N_k: np.ndarray, k_prod: float, temperature: float) -> np.ndarray:
    """MBAR on stacked samples -> G (kcal/mol), not re-referenced."""
    from pymbar import MBAR
    u_kn = build_reduced_potentials(rmsd_all, N_k, k_prod, temperature)
    with _quiet():
        mbar = MBAR(u_kn, N_k, solver_protocol=SOLVER_PROTOCOL)
        res = mbar.compute_free_energy_differences(return_theta=True)
    f_k = np.asarray(res["Delta_f"])[0, :]
    return f_k * (R_GAS_KCAL_PER_MOL_K * temperature)


# ------------------------------------------------------------------ bootstrap
def draw_block_indices(lengths, L: int, rng) -> list:
    """Frame indices of one moving-block replica for windows of the given lengths.

    A window of n > L frames gets ceil(n / L) blocks of L consecutive frames with uniform
    random starts, cut to n frames; a window of n <= L frames is resampled frame by frame.
    The random numbers are drawn in window order from `rng`."""
    ar = np.arange(L)
    idx = []
    for n in lengths:
        if n < 1:
            idx.append(None)
            continue
        if n <= L:
            idx.append(rng.integers(0, n, size=n))
            continue
        nblk = int(np.ceil(n / L))
        starts = rng.integers(0, n - L + 1, size=nblk)
        idx.append((starts[:, None] + ar).ravel()[:n])
    return idx


_SHARED = None          # (tails, k_prod, temperature), set in the parent before forking workers


def _solve_replica(idx):
    tails, k_prod, temperature = _SHARED
    try:
        parts = [c[i] for c, i in zip(tails, idx) if i is not None]
        Nk = np.asarray([len(i) for i in idx if i is not None], int)
        return solve(np.vstack(parts), Nk, k_prod, temperature)
    except Exception:
        return None


def moving_block_bootstrap(tails, L: int, n_boot: int, seed: int, k_prod: float,
                           temperature: float, workers: int = 1):
    """`n_boot` moving-block replicas drawn one after another from default_rng(seed).
    Returns (list of full G vectors in replica order, number of failed solves)."""
    global _SHARED
    rng = np.random.default_rng(seed)
    lengths = [c.shape[0] for c in tails]
    draws = [draw_block_indices(lengths, L, rng) for _ in range(n_boot)]
    _SHARED = (tails, k_prod, temperature)
    try:
        if workers <= 1:
            res = [_solve_replica(idx) for idx in draws]
        else:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(workers) as pool:
                res = pool.map(_solve_replica, draws, chunksize=1)
    finally:
        _SHARED = None
    kept = [G for G in res if G is not None]
    return kept, n_boot - len(kept)


# ------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    """Command-line parser of the script."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path-root", type=Path, required=True,
                        help="Path run folder (holds SMwST/ and Free_Energy/).")
    parser.add_argument("--config", type=Path, required=True,
                        help="Path config YAML (system.n_residues, md.temperature_K).")
    parser.add_argument("--case-name", type=str, required=True,
                        help="US case under <path-root>/Free_Energy/Umbrella_Sampling/.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output folder. Default: <case>/analysis/")
    parser.add_argument("--burnin-ns", type=float, default=None,
                        help="Burn-in discarded from the start of every window (ns); "
                             "default: the MANIFEST equil_ns.")
    parser.add_argument("--max-ns", type=float, default=None,
                        help="Use frames up to N ns of every window; default: all "
                             "frames. Every window must have at least N ns.")
    parser.add_argument("--block-length", type=int, default=None,
                        help="Bootstrap block length L in frames. Default: ceil(max "
                             "statistical inefficiency over the windows). Must be >= g_max.")
    parser.add_argument("--n-boot", type=int, default=200,
                        help="Bootstrap replicas (default 200).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Seed of numpy default_rng for the replicas (default {DEFAULT_SEED}).")
    parser.add_argument("--workers", type=int, default=_default_workers(),
                        help="Parallel bootstrap MBAR solves (default $SLURM_CPUS_PER_TASK, else 1). "
                             "Does not change the result.")
    ref = parser.add_mutually_exclusive_group()
    ref.add_argument("--orth-ref", type=Path, default=None,
                     help="Optional .npy (n_nodes, n_ca, 3) of reference nodes for the "
                          "statistical inefficiency: window k uses the RMSD to node "
                          "MANIFEST nearest_node[k]. Default: the RMSD to the window's "
                          "own spline image. Not with --ref-string-root.")
    ref.add_argument("--ref-string-root", type=Path, default=None,
                     help="SMwST run root whose Cα cache "
                          "(SMwST/analysis/string_convergence/ca_cache.npy) gives the "
                          "reference nodes for the statistical inefficiency: the nodes "
                          "averaged over --ref-first-iter..--ref-last-iter, each superposed "
                          "on the middle node; window k uses node MANIFEST nearest_node[k]. "
                          "Not with --orth-ref.")
    parser.add_argument("--ref-first-iter", type=int, default=None,
                        help="First SMwST iteration averaged for --ref-string-root (included).")
    parser.add_argument("--ref-last-iter", type=int, default=None,
                        help="Last SMwST iteration averaged for --ref-string-root (included).")
    parser.add_argument("--ref-core-json", type=Path, default=None,
                        help="Optional JSON with 'core_residues' spans for --ref-string-root: "
                             "before averaging, every node is superposed on node 0 of the "
                             "first cached iteration, fitted on the CORE Cα atoms (QCP). "
                             "Default: no CORE fit.")
    parser.add_argument("--ca-selection", type=str, default=None,
                        help="MDAnalysis Cα selection for the trajectories. Default: "
                             "'protein and name CA and resid 1-<system.n_residues>' "
                             "(else 1..number of Cα atoms in the spline images).")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Temperature (K) of the reduced potential. Default: config "
                             "md.temperature_K, else 300.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing output files in out-dir.")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    """Parse and check the command line (the --ref-* options go together)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ref_string_root is not None:
        if args.ref_first_iter is None or args.ref_last_iter is None:
            parser.error("--ref-string-root needs --ref-first-iter and --ref-last-iter")
        if args.ref_last_iter < args.ref_first_iter:
            parser.error("--ref-last-iter must be >= --ref-first-iter")
    elif (args.ref_first_iter is not None or args.ref_last_iter is not None
          or args.ref_core_json is not None):
        parser.error("--ref-first-iter, --ref-last-iter and --ref-core-json need --ref-string-root")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    t_start = time.time()
    config = load_config(str(args.config))
    temperature = md_temperature_K(config) if args.temperature is None else float(args.temperature)
    kT = R_GAS_KCAL_PER_MOL_K * temperature

    path_root = args.path_root.resolve()
    case_dir = path_root / "Free_Energy" / "Umbrella_Sampling" / args.case_name
    us_dir = case_dir / "us_production"
    try:
        manifest = load_us_manifest(case_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    k_prod = float(manifest["params"]["k_prod"])
    equil_ns = float(manifest["params"].get("equil_ns", 0))
    images = {int(k): v for k, v in manifest["images"].items()}
    windows = sorted(images)
    if windows != list(range(len(windows))):
        print(f"ERROR: MANIFEST windows are not 0..N-1: {windows}", file=sys.stderr)
        return 1
    n_win = len(windows)
    if n_win < 2:
        print("ERROR: need at least two windows", file=sys.stderr)
        return 1

    out_dir = (args.out_dir if args.out_dir else case_dir / "analysis").resolve()
    out_npz, out_csv = out_dir / NPZ_NAME, out_dir / CSV_NAME
    if not args.overwrite and (out_npz.exists() or out_csv.exists()):
        print(f"ERROR: {out_npz} or {out_csv} exists; pass --overwrite to replace it",
              file=sys.stderr)
        return 1

    try:
        burn, max_frames = frame_window(equil_ns, FRAMES_PER_NS_DEFAULT,
                                        burnin_ns=args.burnin_ns, max_ns=args.max_ns)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    ns_per_frame = 1.0 / FRAMES_PER_NS_DEFAULT

    # spline images (restraint targets); taken from this case folder (see _resolve)
    spline_paths = [_resolve(images[k]["spline_image_pdb"], path_root, case_dir) for k in windows]
    spline_ca = load_spline_images(spline_paths, "name CA")
    n_ca = spline_ca.shape[1]
    if args.ca_selection:
        ca_sel = args.ca_selection
    else:
        n_res = (config.get("system") or {}).get("n_residues") or n_ca
        ca_sel = f"protein and name CA and resid 1-{int(n_res)}"
    orth_ref = None
    if args.orth_ref is not None:
        orth_ref = np.asarray(np.load(args.orth_ref), float)
        ref_name = "--orth-ref"
    elif args.ref_string_root is not None:
        try:
            orth_ref = np.asarray(load_reference_string(
                args.ref_string_root, args.ref_first_iter, args.ref_last_iter,
                args.ref_core_json), float)
        except (FileNotFoundError, ValueError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        ref_name = "--ref-string-root"
    if orth_ref is not None:
        if orth_ref.ndim != 3 or orth_ref.shape[1:] != (n_ca, 3):
            print(f"ERROR: {ref_name} shape {orth_ref.shape}, expected (n_nodes, {n_ca}, 3)",
                  file=sys.stderr)
            return 1
        nn = [int(images[k]["nearest_node"]) for k in windows]
        if min(nn) < 0 or max(nn) >= orth_ref.shape[0]:
            print(f"ERROR: MANIFEST nearest_node outside 0..{orth_ref.shape[0] - 1}",
                  file=sys.stderr)
            return 1

    print(f"Case {case_dir}: {n_win} windows, k = {k_prod} kcal/mol/A^2, T = {temperature} K")
    print(f"  frames per window: [{burn}, {max_frames if max_frames is not None else 'end'}) "
          f"({burn * ns_per_frame:g} ns burn-in"
          + (f", frames up to {args.max_ns:g} ns used)" if max_frames is not None else ", all frames)"))
    print(f"  Cα selection: {ca_sel!r} ({n_ca} atoms)", flush=True)
    if args.ref_string_root is not None:
        print(f"  orthogonal reference: {args.ref_string_root} iterations "
              f"{args.ref_first_iter}..{args.ref_last_iter}"
              + (f", CORE fit {args.ref_core_json}" if args.ref_core_json else ""), flush=True)

    tails, g_raw, nf_used = [], [], []
    for k in windows:
        psf = _resolve(images[k]["node_psf"], path_root, case_dir)
        dcd = us_dir / f"image_{k:03d}_us.dcd"
        if not dcd.exists():
            print(f"ERROR: missing DCD for window {k}: {dcd}", file=sys.stderr)
            return 1
        CA = window_ca(psf, dcd, ca_sel, n_ca)
        if max_frames is not None:
            if CA.shape[0] < max_frames:
                print(f"ERROR: window {k} has {CA.shape[0]} frames < {max_frames} "
                      f"({args.max_ns:g} ns)", file=sys.stderr)
                return 1
            CA = CA[:max_frames]
        if burn >= CA.shape[0]:
            print(f"ERROR: window {k}: burn-in {burn} frames >= {CA.shape[0]} frames",
                  file=sys.stderr)
            return 1
        ref = spline_ca[k] if orth_ref is None else orth_ref[int(images[k]["nearest_node"])]
        orth = rmsd_to(CA, ref)
        g_raw.append(statistical_inefficiency_of(orth[burn:]))
        nf_used.append(int(CA.shape[0]))
        tails.append(rmsd_matrix(CA[burn:], spline_ca))
        if k % 25 == 0 or k == windows[-1]:
            print(f"  window {k:03d}: frames {CA.shape[0]}, kept {CA.shape[0] - burn}", flush=True)

    g_raw = np.asarray(g_raw, float)
    g_max = int(round(g_raw.max()))
    L = int(math.ceil(g_raw.max())) if args.block_length is None else int(args.block_length)
    if L < g_max:
        print(f"ERROR: block length L = {L} < g_max = {g_max}; the band would undershoot "
              f"the autocorrelation", file=sys.stderr)
        return 1
    n_eff = [(nf - burn) / g for nf, g in zip(nf_used, g_raw)]

    # point estimate on the kept frames -> window-0 referenced curve
    Nk = np.asarray([c.shape[0] for c in tails], int)
    G_full = solve(np.vstack(tails), Nk, k_prod, temperature)
    G_ref = G_full - G_full[0]

    print(f"Bootstrap: L = {L} frames (g_max = {g_max}), {args.n_boot} replicas, "
          f"seed {args.seed}, {args.workers} workers", flush=True)
    reps, n_failed = moving_block_bootstrap(tails, L, args.n_boot, args.seed, k_prod,
                                            temperature, args.workers)
    if n_failed:
        print(f"WARNING: {n_failed} of {args.n_boot} bootstrap MBAR solves failed and were "
              f"skipped ({len(reps)}/{args.n_boot} kept)", flush=True)
    if len(reps) < 2:
        print("ERROR: fewer than two bootstrap replicas solved", file=sys.stderr)
        return 1
    boot = np.asarray([G - G[0] for G in reps])
    sigma_band = boot.std(axis=0, ddof=1)
    dG = float(G_ref[-1])
    sigma_dG = float(boot[:, -1].std(ddof=1))
    alpha = np.arange(n_win) / (n_win - 1)
    i_min = int(np.argmin(G_ref))
    sigma_min = float(boot[:, i_min].std(ddof=1))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        case_dir=str(case_dir), n_windows=n_win, k_prod=k_prod, temperature_K=temperature,
        burnin_frames=burn, cap_frames=-1 if max_frames is None else max_frames,
        ns_per_frame=ns_per_frame, ca_selection=ca_sel,
        orth_ref=str(args.orth_ref) if args.orth_ref is not None else "",
        ref_string_root=str(args.ref_string_root) if args.ref_string_root is not None else "",
        ref_iters=np.asarray([] if args.ref_string_root is None
                             else [args.ref_first_iter, args.ref_last_iter], int),
        ref_core_json=str(args.ref_core_json) if args.ref_core_json is not None else "",
        block_L=L, g=g_raw, g_max=g_max, g_median=float(np.median(g_raw)),
        alpha=alpha, G_ref=G_ref, sigma_band=sigma_band,
        boot=boot.astype(np.float32), N_full=Nk,
        t0_median_ns=float(burn * ns_per_frame),
        n_eff_lt100=int((np.asarray(n_eff) < 100).sum()),
        dG=dG, sigma_dG=sigma_dG, i_min=i_min, dG_min=float(G_ref[i_min]), sigma_dG_min=sigma_min,
        n_boot=boot.shape[0], n_failed=n_failed, kT=kT, seed=args.seed,
        solver_protocol=SOLVER_PROTOCOL,
    )
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["window", "alpha", "G_kcal_per_mol", "sigma_kcal_per_mol"])
        for i in range(n_win):
            w.writerow([i, f"{alpha[i]:.6f}", f"{G_ref[i]:.6f}", f"{sigma_band[i]:.6f}"])

    print()
    print("=" * 60)
    print(f"  {n_win} windows, L = {L} (g_max = {g_max}), {boot.shape[0]} replicas")
    print(f"  dG(window 0 -> {n_win - 1}):        {dG:+.3f} +/- {sigma_dG:.3f} kcal/mol")
    print(f"  dG(window 0 -> min, window {i_min}): {G_ref[i_min]:+.3f} +/- {sigma_min:.3f} kcal/mol")
    print(f"  written: {out_npz}")
    print(f"           {out_csv}")
    print(f"  run time: {time.time() - t_start:.0f} s")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
