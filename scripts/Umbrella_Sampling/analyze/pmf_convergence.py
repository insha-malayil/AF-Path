#!/usr/bin/env python3
"""pmf_convergence.py: forward+reverse cumulative block-MBAR convergence
diagnostic for per-image umbrella sampling along the converged string.

Reads the per-window DCDs produced by setup_us.py, runs MBAR on
n_blocks forward + n_blocks reverse cumulative time blocks, and writes:
    convergence.csv               long-format per-block PMF values
    convergence_summary.yaml      per-block ΔG ± dΔG, drift, cross-direction
    convergence.png               2-panel: ΔG vs. fraction (top), PMF overlay (bottom)
    pmf_residuals.png             PMF_block − PMF_full along the path, per block
    window_cv_histograms.png      per-window distribution of rmsd to own image
    pmf_shape_stability.png       late-fraction PMF overlay + per-α range
    mbar_overlap_matrix.npz/.png  MBAR overlap matrix on full data
    rmsd_cache.npz                cached rmsd matrix (numerical only)
    rmsd_cache.meta.json          cache metadata sidecar

Usage:
    python pmf_convergence.py \\
        --path-root   <run_dir> \\
        --config      configs/<protein>/<variant>/<path>.yaml \\
        --case-name   <case> \\
        [--n-blocks 5] \\
        [--out-dir    <case>/analysis/convergence] \\
        [--temperature <K>] \\
        [--solver-protocol robust] \\
        [--no-cache] [--burnin-ns <ns>] [--max-ns <ns>]

The first equil_ns of each window (from the MANIFEST) is discarded as burn-in;
--burnin-ns overrides that length and --max-ns uses frames up to N ns of every
window (default: all frames).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from af_path.utils.config import load_config
from af_path.utils.md_protocol import md_temperature_K
from af_path.umbrella.mbar_analysis import (
    compute_full_rmsd_matrix,
    dcd_frame_counts,
    frame_window,
    load_arc_lengths,
    load_spline_ca,
    load_us_manifest,
)
from af_path.umbrella.us_merge import FRAMES_PER_NS_DEFAULT
from af_path.umbrella.convergence import (
    BlockResult,
    block_frame_slices,
    compute_overlap_matrix,
    load_rmsd_cache,
    plot_convergence,
    plot_overlap_matrix,
    plot_pmf_residuals,
    plot_pmf_shape_stability,
    plot_window_cv_histograms,
    run_block_mbar,
    save_rmsd_cache,
    write_convergence_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case-name", type=str, required=True)
    parser.add_argument("--n-blocks", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--temperature", type=float, default=None,
                        help="Temperature (K) for β. Default: config md.temperature_K, else 300.")
    parser.add_argument("--solver-protocol", type=str, default="robust")
    parser.add_argument("--no-cache", action="store_true",
                        help="Force rmsd matrix recomputation; ignore any "
                             "existing rmsd_cache.npz.")
    parser.add_argument("--burnin-ns", type=float, default=None,
                        help="Burn-in discarded from every window (ns); default: the "
                             "MANIFEST equil_ns.")
    parser.add_argument("--max-ns", type=float, default=None,
                        help="Use frames up to N ns of every window; default: all "
                             "frames.")
    args = parser.parse_args()

    t0 = time.time()
    _config = load_config(str(args.config))  # fail early on a missing/invalid config
    if args.temperature is None:  # default: the simulation temperature (config md.temperature_K, else 300 K)
        args.temperature = md_temperature_K(_config)
    case_dir = args.path_root / "Free_Energy" / "Umbrella_Sampling" / args.case_name
    us_dir = case_dir / "us_production"
    spline_dir = case_dir / "inputs" / "images_spline"

    try:
        manifest = load_us_manifest(case_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    k_prod = float(manifest["params"]["k_prod"])
    equil_ns = float(manifest["params"].get("equil_ns", 0))
    n_images = int(manifest.get("n_images", len(manifest["images"])))
    try:
        burn_in_frames, max_frames = frame_window(
            equil_ns, FRAMES_PER_NS_DEFAULT, burnin_ns=args.burnin_ns, max_ns=args.max_ns)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    out_dir = args.out_dir if args.out_dir else case_dir / "analysis" / "convergence"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "rmsd_cache.npz"

    print(f"Loading {n_images} spline image Cα refs from {spline_dir} …")
    spline_ca = load_spline_ca(spline_dir, n_images)

    expected_meta = {
        "burn_in_frames": burn_in_frames,
        "n_windows": n_images,
        "n_images": n_images,
        "subsample": False,
        # The cache is reused only while every window's DCD has the same frame
        # count, so extending windows forces a recompute.
        "dcd_frames_per_window": dcd_frame_counts(
            us_dir, sorted(int(i) for i in manifest["images"].keys())
        ),
        "max_frames": max_frames,   # None = every frame; a --max-ns cache is not reused without it
    }
    cached = None if args.no_cache else load_rmsd_cache(cache_path,
                                                        expected_metadata=expected_meta)
    if cached is not None:
        rmsd_all = cached["rmsd_all"]
        N_k = cached["N_k"]
        states_used = cached["states_used"]
        print(f"  cache: hit (rmsd_all shape={rmsd_all.shape})")
    else:
        if cache_path.exists() and not args.no_cache:
            print("  cache: stale (metadata mismatch); recomputing")
        print(f"Computing per-frame rmsd for {n_images} windows × {n_images} images "
              f"(skipping first {burn_in_frames} frames per window"
              + (f", using the first {max_frames}" if max_frames is not None else "") + ") …")
        rmsd_all, N_k, states_used = compute_full_rmsd_matrix(
            manifest=manifest, us_dir=us_dir, spline_ca=spline_ca,
            burn_in_frames=burn_in_frames, subsample=False, max_frames=max_frames,
        )
        save_rmsd_cache(cache_path, rmsd_all=rmsd_all, N_k=N_k,
                        states_used=states_used, metadata=expected_meta)
        print(f"  cache: saved to {cache_path.name} (+sidecar)")

    print(f"  total samples post-burn-in: {rmsd_all.shape[0]:,} "
          f"across {len(states_used)} windows")

    forward_results: list[BlockResult] = []
    reverse_results: list[BlockResult] = []
    for direction, target in (("forward", forward_results),
                              ("reverse", reverse_results)):
        blocks = block_frame_slices(N_k, n_blocks=args.n_blocks, direction=direction)
        print(f"  running {direction} block MBAR (n_blocks={args.n_blocks}) …")
        for b, slices in enumerate(blocks, start=1):
            try:
                f_k, df_k, su = run_block_mbar(
                    rmsd_all=rmsd_all, N_k=N_k, states_used=states_used,
                    k_prod=k_prod, slices=slices,
                    temperature=args.temperature,
                    solver_protocol=args.solver_protocol,
                )
                n_block = int(sum(s.stop - s.start for s in slices))
                print(f"    block {b}/{args.n_blocks} (frac={b/args.n_blocks:.2f}): "
                      f"ΔG={float(f_k[-1] - f_k[0]):.4f} reduced, n={n_block}")
                target.append(BlockResult(
                    fraction=b / args.n_blocks, direction=direction,
                    f_k=f_k, df_k=df_k, states_used=su, n_samples_total=n_block,
                ))
            except Exception as e:
                if b == args.n_blocks:
                    print(f"    block {b}/{args.n_blocks} ({direction}): "
                          f"MBAR failed on full data: {e}", file=sys.stderr)
                    raise
                print(f"    block {b}/{args.n_blocks} ({direction}): "
                      f"MBAR failed: {e}; recording empty BlockResult")
                target.append(BlockResult(
                    fraction=b / args.n_blocks, direction=direction,
                    f_k=None, df_k=None, states_used=list(states_used),
                    n_samples_total=0,
                ))

    fwd_full = forward_results[-1]
    rev_full = reverse_results[-1]
    if fwd_full.f_k is not None and rev_full.f_k is not None:
        diff = float(np.max(np.abs(fwd_full.f_k - rev_full.f_k)))
        if diff > 1e-10:
            raise AssertionError(
                f"forward b={args.n_blocks} and reverse b={args.n_blocks} "
                f"disagree by {diff} (must be ≤ 1e-10); slicing logic broken"
            )

    arc_csv = spline_dir / "arc_length.csv"
    arc_lengths = load_arc_lengths(spline_dir)
    if arc_lengths is None:
        arc_lengths = np.arange(n_images, dtype=float)
        print(f"  WARN: {arc_csv} missing; using image index as arc length")

    summary = write_convergence_csv(
        out_dir, arc_lengths=arc_lengths,
        forward_results=forward_results, reverse_results=reverse_results,
        temperature=args.temperature,
    )
    title_suffix = f"{manifest.get('path_name', '?')} {args.case_name}"
    plot_path = plot_convergence(
        out_dir, arc_lengths=arc_lengths,
        forward_results=forward_results, reverse_results=reverse_results,
        temperature=args.temperature,
        title=title_suffix,
    )
    plot_residuals_path = plot_pmf_residuals(
        out_dir, arc_lengths=arc_lengths,
        forward_results=forward_results, reverse_results=reverse_results,
        temperature=args.temperature, title=title_suffix,
    )
    plot_hist_path = plot_window_cv_histograms(
        out_dir, rmsd_all=rmsd_all, N_k=N_k,
        arc_lengths=arc_lengths, title=title_suffix,
    )
    plot_shape_path, shape_summary = plot_pmf_shape_stability(
        out_dir, arc_lengths=arc_lengths,
        forward_results=forward_results, temperature=args.temperature,
        title=title_suffix,
    )

    # MBAR overlap (separate MBAR run on full data).
    print("  computing MBAR overlap matrix on full data …")
    overlap = compute_overlap_matrix(
        rmsd_all=rmsd_all, N_k=N_k, k_prod=k_prod,
        temperature=args.temperature, solver_protocol=args.solver_protocol,
    )
    plot_overlap_path = plot_overlap_matrix(
        out_dir, overlap=overlap, arc_lengths=arc_lengths, title=title_suffix,
    )
    np.savez_compressed(out_dir / "mbar_overlap_matrix.npz", overlap=overlap)

    # Diagonal-1 (immediate-neighbor) overlap statistic: quick numeric summary.
    if overlap.shape[0] > 1:
        diag1 = np.diagonal(overlap, offset=1)
        overlap_summary = {
            "diag1_min": float(diag1.min()),
            "diag1_mean": float(diag1.mean()),
            "diag1_median": float(np.median(diag1)),
            "n_pairs_below_0p03": int((diag1 < 0.03).sum()),
        }
    else:
        overlap_summary = {}

    print()
    print("=" * 60)
    print(f"  Outputs written to: {out_dir}")
    print(f"  drift (forward full − forward smallest): "
          f"{summary.get('drift_kcal_per_mol')!r} kcal/mol")
    print(f"  cross-direction (forward − reverse, full data): "
          f"{summary.get('cross_direction_kcal_per_mol')!r} kcal/mol")
    print(f"  shape stability ({tuple(round(f,2) for f in shape_summary.get('fractions_used', []))}):  "
          f"{shape_summary.get('verdict','?')} (max range = "
          f"{shape_summary.get('max_range_kcal_per_mol')!r} kcal/mol "
          f"@ α={shape_summary.get('max_range_alpha_A')!r} Å)")
    if overlap_summary:
        print(f"  MBAR neighbor overlap: min={overlap_summary['diag1_min']:.3f}, "
              f"median={overlap_summary['diag1_median']:.3f}, "
              f"pairs<0.03 = {overlap_summary['n_pairs_below_0p03']}/{overlap.shape[0]-1}")
    for label, p in (
        ("convergence.png", plot_path),
        ("pmf_residuals.png", plot_residuals_path),
        ("window_cv_histograms.png", plot_hist_path),
        ("pmf_shape_stability.png", plot_shape_path),
        ("mbar_overlap_matrix.png", plot_overlap_path),
    ):
        if p is None:
            print(f"  WARNING: {label} not produced")
    print(f"  total runtime: {time.time() - t0:.1f} s")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
