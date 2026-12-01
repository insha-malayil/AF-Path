#!/usr/bin/env python3
"""setup_us.py: prepare per-window US production inputs and submit the SLURM array.

Run after equil_images.py (and a passing validate_equil.py) for the same case.
Reads the equilibrated image_<i>_eq.{coor,vel,xsc} files as starting states
and writes, per window, a production colvars config with a single harmonic
bias on the Cα RMSD to that window's spline image (force constant k_prod,
center 0), plus a SLURM array sbatch. Each array task runs the case's
`simulation_ns` of NPT MD. The PMF is computed afterwards with
scripts/Umbrella_Sampling/analyze/run_mbar.py.

Usage:
    python setup_us.py \\
        --path-root   <run_dir> \\
        --config      configs/<protein>/<variant>/<path>.yaml \\
        --case-name   <case> \\
        [--image-index all]     # or a single index, or a comma list i,j,k
        [--no-submit]           # write inputs only

Output:
    <path-root>/Free_Energy/Umbrella_Sampling/<case>/us_production/ with the
    per-window colvars configs, MANIFEST, logs/ and validation/. Unless
    --no-submit is given, submits us_array.sbatch and a dependent
    us_validate.sbatch.

Restart / extension mode:
    --restart resumes windows from their NAMD checkpoints
    (image_<i>_us.restart.{coor,vel,xsc,colvars.state}), e.g. after windows
    hit the wall-time limit or to extend sampling. --target-ns sets the total
    length each window should reach (default: the case's simulation_ns). The
    continuation is written as image_<i>_us_part2.*; the dependent
    us_restart_validate.sbatch checks that every window finished and then runs
    analyze/merge_us_parts.py to append part2 onto the main trajectory.

        python setup_us.py --path-root <run_dir> \\
            --config configs/<protein>/<variant>/<path>.yaml --case-name <case> \\
            --image-index <i,j,k> --restart [--target-ns <ns>]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from af_path.umbrella.image_index import parse_image_index
from af_path.umbrella.submit_marker import write_submit_marker
from af_path.umbrella.us_prep import prepare_us_production, prepare_us_restart
from af_path.utils.site import sbatch_flags


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case-name", type=str, required=True)
    parser.add_argument("--image-index", type=str, default="all",
                        help="single index (e.g. 37), comma-list (37,38), or 'all'")
    parser.add_argument("--no-submit", action="store_true",
                        help="Write all inputs but do not sbatch")
    parser.add_argument("--restart", action="store_true",
                        help="Resume windows from their NAMD checkpoints instead "
                             "of starting fresh from equilibrated states. "
                             "Requires image_<i>_us.restart.{coor,vel,xsc,colvars.state} "
                             "files to exist for each requested image.")
    parser.add_argument("--target-ns", type=float, default=None,
                        help="Total ns each window should reach (only valid with "
                             "--restart). Defaults to the case's YAML simulation_ns. "
                             "Pass a value greater than the current simulation_ns "
                             "to extend sampling.")
    args = parser.parse_args()

    if args.target_ns is not None and not args.restart:
        parser.error("--target-ns requires --restart")

    if args.restart:
        # Restart mode: consume existing us_production/ outputs, not equil.
        us_dir = (args.path_root / "Free_Energy" / "Umbrella_Sampling"
                  / args.case_name / "us_production")
        if not us_dir.exists():
            print(f"ERROR: us_production dir not found: {us_dir}", file=sys.stderr)
            print("       Run setup_us.py (without --restart) first.", file=sys.stderr)
            return 1
        # --image-index all -> indices 0..N-1, N = number of .restart.xsc checkpoints
        n_total = len(list(us_dir.glob("image_*_us.restart.xsc")))
        if n_total == 0:
            print(f"ERROR: no image_*_us.restart.xsc files in {us_dir}", file=sys.stderr)
            return 1
        image_indices = parse_image_index(args.image_index, n_total)

        result = prepare_us_restart(
            path_root=str(args.path_root),
            config_path=str(args.config),
            case_name=args.case_name,
            image_indices=image_indices,
            target_ns=args.target_ns,
        )

        print(f"Prepared {result['n_windows_prepared']} US restart windows")
        print(f"  target: {result['target_ns']} ns ({result['target_steps']:,} steps)")
        print("  Per-image last step:")
        for i, step in result["per_image_last_step"].items():
            remaining = result["target_steps"] - step
            print(f"    image {i:03d}: at step {step:,}  -> +{remaining:,} steps remaining")
        print(f"  Array sbatch:    {result['us_restart_array_sbatch']}")
        print(f"  Validate sbatch: {result['us_restart_validate_sbatch']}")

        # A non-null slurm.account goes on the command line so that it beats
        # SBATCH_ACCOUNT (which overrides the script's own #SBATCH --account line).
        acct = sbatch_flags(None, None, result.get("sbatch_account"))
        # Written before the array is submitted (also with --no-submit, ahead of a manual
        # submission): the afterany validator fails any listed window whose outputs are
        # not newer than this file, so outputs of an earlier attempt cannot pass.
        write_submit_marker(result["submit_marker"], image_indices)
        if args.no_submit:
            print("\n--no-submit: SLURM jobs NOT submitted.")
            print("Submit manually with: sbatch "
                  f"{' '.join(acct + [result['us_restart_array_sbatch']])}")
            return 0

        out = subprocess.run(
            ["sbatch", "--parsable", *acct, result["us_restart_array_sbatch"]],
            capture_output=True, text=True, check=True,
        )
        array_job_id = out.stdout.strip().split(";")[0]
        print(f"\nSubmitted restart array job: {array_job_id}")

        # The validate job runs after the array ends and decides from the output
        # files and logs.
        out2 = subprocess.run(
            ["sbatch", "--parsable", *acct, f"--dependency=afterany:{array_job_id}",
             result["us_restart_validate_sbatch"]],
            capture_output=True, text=True, check=True,
        )
        validate_job_id = out2.stdout.strip().split(";")[0]
        print(f"Submitted restart validate+merge job (dependent): {validate_job_id}")
        return 0

    # From-scratch mode
    equil_dir = (args.path_root / "Free_Energy" / "Umbrella_Sampling"
                 / args.case_name / "inputs" / "images_equilibrated")
    if not equil_dir.exists():
        print(f"ERROR: equilibration dir not found: {equil_dir}", file=sys.stderr)
        print("       Run equil_images.py for this case first.", file=sys.stderr)
        return 1
    n_total = len(list(equil_dir.glob("image_*_eq.coor")))
    if n_total == 0:
        print(f"ERROR: no image_*_eq.coor files in {equil_dir}", file=sys.stderr)
        print("       Run equil_images.py for this case first.", file=sys.stderr)
        return 1
    image_indices = parse_image_index(args.image_index, n_total)

    result = prepare_us_production(
        path_root=str(args.path_root),
        config_path=str(args.config),
        case_name=args.case_name,
        image_indices=image_indices,
    )

    print(f"Prepared {result['n_windows_prepared']} US windows")
    print(f"  simulation per window: {result['total_simulation_ns_per_window']} ns "
          f"({result['total_steps_per_window']:,} steps at 2 fs)")
    print(f"  MANIFEST:        {result['manifest']}")
    print(f"  Array sbatch:    {result['us_array_sbatch']}")
    print(f"  Validate sbatch: {result['us_validate_sbatch']}")

    # A non-null slurm.account goes on the command line so that it beats SBATCH_ACCOUNT
    # (an exported SBATCH_ACCOUNT overrides the script's own #SBATCH --account line).
    acct = sbatch_flags(None, None, result.get("sbatch_account"))
    # Written before the array is submitted (also with --no-submit, ahead of a manual
    # submission): the afterany validator fails any listed window whose outputs are
    # not newer than this file, so outputs of an earlier attempt cannot pass.
    write_submit_marker(result["submit_marker"], image_indices)

    if args.no_submit:
        print("\n--no-submit: SLURM jobs NOT submitted.")
        print(f"Submit manually with: sbatch {' '.join(acct + [result['us_array_sbatch']])}")
        return 0

    out = subprocess.run(
        ["sbatch", "--parsable", *acct, result["us_array_sbatch"]],
        capture_output=True, text=True, check=True,
    )
    array_job_id = out.stdout.strip().split(";")[0]
    print(f"\nSubmitted array job: {array_job_id}")

    # The validate job runs after the array ends and decides from the output
    # files and logs.
    out2 = subprocess.run(
        ["sbatch", "--parsable", *acct, f"--dependency=afterany:{array_job_id}",
         result["us_validate_sbatch"]],
        capture_output=True, text=True, check=True,
    )
    validate_job_id = out2.stdout.strip().split(";")[0]
    print(f"Submitted validate job (dependent): {validate_job_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
