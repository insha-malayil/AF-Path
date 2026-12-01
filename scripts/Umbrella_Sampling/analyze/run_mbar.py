#!/usr/bin/env python3
"""run_mbar.py: compute the PMF along the path with MBAR from the US windows.

Reads the per-window DCD trajectories and the production MANIFEST written by
setup_us.py, computes for every frame the Cα RMSD to every spline image,
builds the reduced-potential matrix of the harmonic biases, solves it with
pymbar.MBAR, and writes the PMF and a summary. The first equil_ns of each
window (from the MANIFEST) is discarded as burn-in; --burnin-ns overrides that
length and --max-ns uses frames up to N ns of every window (default: all
frames).

Usage:
    python run_mbar.py \\
        --path-root   <run_dir> \\
        --config      configs/<protein>/<variant>/<path>.yaml \\
        --case-name   <case> \\
        [--out-dir <dir>] [--temperature <K>] [--subsample] \\
        [--burnin-ns <ns>] [--max-ns <ns>]

Output (in out-dir, default `<case>/analysis/`):
    pmf.csv              : (image, arc_length, f_k, df_k, pmf_kcal, dpmf_kcal) per state
    pmf.png              : PMF plot with error bars
    mbar_results.yaml    : ΔG, barrier height, uncertainty, metadata
"""

from __future__ import annotations

import argparse
import sys
import time
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np

from af_path.utils.config import load_config
from af_path.utils.md_protocol import md_temperature_K
from af_path.umbrella.mbar_analysis import (
    load_us_manifest,
    load_spline_ca,
    load_arc_lengths,
    compute_full_rmsd_matrix,
    build_reduced_potentials,
    frame_window,
    run_mbar,
    write_pmf,
)
from af_path.umbrella.us_merge import FRAMES_PER_NS_DEFAULT, TIMESTEP_FS_DEFAULT

# pymbar MBAR solver protocol (recorded in mbar_results.yaml).
SOLVER_PROTOCOL = "robust"


def measure_actual_window_ns(
    us_dir: Path, n_images: int, timestep_fs: float = TIMESTEP_FS_DEFAULT,
) -> dict[int, float]:
    """Actual production length (ns) per window, read from the trajectories.

    The MANIFEST's ``params.simulation_ns`` is only the *prep-time target* and
    is NOT updated when windows are extended with ``setup_us.py --restart``.
    The ground truth is the final step recorded in each window's
    ``image_NNN_us.colvars.traj`` (first column = step). Returns
    ``{image_idx: ns}`` for every window whose traj is present (windows may
    differ in length).
    """
    ns_per_window: dict[int, float] = {}
    for k in range(n_images):
        traj = us_dir / f"image_{k:03d}_us.colvars.traj"
        if not traj.exists():
            continue
        last_step = None
        with open(traj) as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                tok = s.split()[0]
                try:
                    last_step = int(tok)
                except ValueError:
                    continue
        if last_step is not None:
            ns_per_window[k] = last_step * timestep_fs / 1.0e6  # fs -> ns
    return ns_per_window


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case-name", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Default: <case>/analysis/")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Temperature (K) used for β in the reduced potential. "
                             "Default: config md.temperature_K, else 300.")
    parser.add_argument("--subsample", action="store_true",
                        help="Decorrelate samples per window via pymbar's "
                             "statistical_inefficiency + subsample_correlated_data. "
                             "Recommended for publication-quality uncertainty bars.")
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

    # Spline image PDB paths come from the production MANIFEST written by setup_us.py (af_path.umbrella.us_prep).
    spline_pdb_paths = [manifest["images"][i]["spline_image_pdb"] for i in range(n_images)]

    try:
        burn_in_frames, max_frames = frame_window(
            equil_ns, FRAMES_PER_NS_DEFAULT, burnin_ns=args.burnin_ns, max_ns=args.max_ns)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    burnin_ns = burn_in_frames / FRAMES_PER_NS_DEFAULT

    # Load spline image Cα coords (N_images × n_ca × 3)
    print(f"Loading {n_images} spline image Cα references via MANIFEST …")
    spline_ca = load_spline_ca(spline_dir, n_images, pdb_paths=spline_pdb_paths)
    print(f"  loaded shape = {spline_ca.shape}")

    # Compute rmsd matrix across all windows
    print(f"Computing per-frame rmsd to all {n_images} images for {n_images} windows …")
    print(f"  skipping first {burn_in_frames} frames per window ({burnin_ns:.1f} ns burn-in)")
    if max_frames is not None:
        print(f"  using frames up to {max_frames} per window ({args.max_ns:g} ns)")
    if args.subsample:
        print("  --subsample ON: decorrelating each window via pymbar statistical_inefficiency")
    rmsd_all, N_k, states_used = compute_full_rmsd_matrix(
        manifest=manifest,
        us_dir=us_dir,
        spline_ca=spline_ca,
        burn_in_frames=burn_in_frames,
        subsample=args.subsample,
        max_frames=max_frames,
    )
    n_samples_total = rmsd_all.shape[0]
    print(f"  total samples post burn-in: {n_samples_total:,} "
          f"(mean {n_samples_total / len(states_used):.0f} per window across "
          f"{len(states_used)} windows)")

    # Build reduced potentials
    u_kn = build_reduced_potentials(
        rmsd_all=rmsd_all, N_k=N_k, k_prod=k_prod,
        temperature=args.temperature,
    )
    print(f"  u_kn shape = {u_kn.shape}; k_prod = {k_prod} kcal/mol/A²")

    # MBAR
    print("Running pymbar MBAR …")
    f_k, df_k = run_mbar(u_kn, N_k, solver_protocol=SOLVER_PROTOCOL)
    print(f"  MBAR converged. f_0 = {f_k[0]:.4f}, f_(-1) = {f_k[-1]:.4f} (reduced)")

    # Read arc lengths (aligned to spline image indices)
    arc_csv = spline_dir / "arc_length.csv"
    arc_lengths = load_arc_lengths(spline_dir)
    if arc_lengths is None:
        arc_lengths = np.arange(n_images, dtype=float)
        print(f"  WARN: {arc_csv} missing; using image index as arc length")

    out_dir = args.out_dir if args.out_dir else case_dir / "analysis"
    out_dir = out_dir.resolve()

    # Actual per-window production length, read from the trajectories: the
    # MANIFEST target ('simulation_ns') is not updated by --restart extensions.
    nominal_ns = float(manifest["params"]["simulation_ns"])
    actual_ns = measure_actual_window_ns(us_dir, n_images)
    extra_meta = {
        "case_name": args.case_name,
        "path_name": manifest.get("path_name", "?"),
        "k_prod_kcal_per_mol_A2": k_prod,
        "equil_ns_per_window": equil_ns,
        "burnin_ns_per_window": burnin_ns,
        "max_ns_per_window": args.max_ns,
        "n_samples_total_post_burnin": int(n_samples_total),
        "burn_in_frames": burn_in_frames,
        "subsample": bool(args.subsample),
        "solver_protocol": SOLVER_PROTOCOL,
        "pymbar_version": package_version("pymbar"),
        "runtime_seconds": time.time() - t0,
    }
    if actual_ns:
        vals = sorted(set(round(v, 3) for v in actual_ns.values()))
        ns_min = min(actual_ns.values())
        ns_max = max(actual_ns.values())
        ns_mean = sum(actual_ns.values()) / len(actual_ns)
        # Scalar when every window ran the same length; otherwise leave the
        # scalar null and report the spread (e.g. a partially-extended set).
        extra_meta["simulation_ns_per_window"] = (
            round(ns_min, 3) if len(vals) == 1 else None
        )
        extra_meta["simulation_ns_per_window_uniform"] = len(vals) == 1
        extra_meta["simulation_ns_per_window_actual_min"] = round(ns_min, 3)
        extra_meta["simulation_ns_per_window_actual_max"] = round(ns_max, 3)
        extra_meta["simulation_ns_per_window_actual_mean"] = round(ns_mean, 3)
        extra_meta["n_windows_with_traj"] = len(actual_ns)
        if len(vals) > 1:
            # Histogram of distinct window lengths (ns) -> number of windows.
            from collections import Counter
            hist = Counter(round(v, 3) for v in actual_ns.values())
            extra_meta["simulation_ns_per_window_histogram"] = dict(sorted(hist.items()))
        print(f"  actual production length: {ns_min:g}-{ns_max:g} ns/window "
              f"(mean {ns_mean:.2f}; nominal target was {nominal_ns:g})")
    else:
        # No trajectories readable: fall back to the prep target, flagged.
        extra_meta["simulation_ns_per_window"] = nominal_ns
        extra_meta["simulation_ns_per_window_source"] = "manifest_nominal_fallback"
    extra_meta["simulation_ns_per_window_nominal"] = nominal_ns
    summary = write_pmf(
        arc_lengths=arc_lengths, f_k=f_k, df_k=df_k,
        out_dir=out_dir,
        temperature=args.temperature,
        extra_meta=extra_meta,
    )

    print()
    print("=" * 60)
    print(f"  PMF written to: {out_dir}")
    print(f"  ΔG (image 0 -> image {n_images-1}):")
    print(f"    reduced:   {summary['deltaG_reduced']:.4f}")
    print(f"    kcal/mol:  {summary['deltaG_kcal_per_mol']:.3f} ± "
          f"{summary['deltaG_uncertainty_kcal_per_mol']:.3f}")
    print(f"  Max barrier: {summary['barrier_height_kcal_per_mol']:.3f} kcal/mol "
          f"at image {summary['barrier_image_idx']}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
