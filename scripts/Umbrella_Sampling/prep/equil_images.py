#!/usr/bin/env python3
"""equil_images.py: build and equilibrate one starting state per US window.

Run after spline_images.py for the same case. Reads the spline images in
<path-root>/Free_Energy/Umbrella_Sampling/<case>/inputs/images_spline/ and the
SMwST node structures, and for each image writes a starting structure, its
colvars config and a SLURM array sbatch (namd/equil_image.namd). Stages 1-2
per image: minimize with Cα restrained to the spline image, then a short
thermalization. Stage 3 (MD biased on both the path CVs and the RMSD to the
spline image) runs only when the case sets cv_equil_ps > 0.
Requires scripts/SMwST/extract_principal_curve.py to have been run for this path.

Usage:
    python equil_images.py \\
        --path-root   <run_dir> \\
        --config      configs/<protein>/<variant>/<path>.yaml \\
        --case-name   <case> \\
        [--image-index all]     # or a single index, or a comma list i,j,k
        [--no-submit]           # write inputs only

Output:
    Per-image starting states, colvars and SLURM scripts in
    <path-root>/Free_Energy/Umbrella_Sampling/<case>/inputs/images_equilibrated/.
    Unless --no-submit is given, submits equil_array.sbatch and a dependent
    equil_validate.sbatch, which runs analyze/validate_equil.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from af_path.umbrella.image_index import parse_image_index
from af_path.umbrella.image_prep import prepare_case
from af_path.umbrella.submit_marker import write_submit_marker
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
    args = parser.parse_args()

    # Resolve N from the spline images on disk
    spline_dir = args.path_root / "Free_Energy" / "Umbrella_Sampling" / args.case_name / "inputs" / "images_spline"
    if not spline_dir.exists():
        print(f"ERROR: spline images dir not found: {spline_dir}", file=sys.stderr)
        return 1
    n_total = len(sorted(spline_dir.glob("image_*_ca.pdb")))
    image_indices = parse_image_index(args.image_index, n_total)

    result = prepare_case(
        path_root=str(args.path_root),
        config_path=str(args.config),
        case_name=args.case_name,
        image_indices=image_indices,
    )

    print(f"Prepared {result['n_images_prepared']} images")
    print(f"  MANIFEST:        {result['manifest']}")
    print(f"  Array sbatch:    {result['array_sbatch']}")
    print(f"  Validate sbatch: {result['validate_sbatch']}")

    # A non-null slurm.account goes on the command line so that it beats SBATCH_ACCOUNT
    # (an exported SBATCH_ACCOUNT overrides the script's own #SBATCH --account line).
    acct = sbatch_flags(None, None, result.get("sbatch_account"))
    # Written before the array is submitted (also with --no-submit, ahead of a manual
    # submission): the afterany validator fails any listed window whose outputs are
    # not newer than this file, so outputs of an earlier attempt cannot pass.
    write_submit_marker(result["submit_marker"], image_indices)

    if args.no_submit:
        print("\n--no-submit: SLURM jobs NOT submitted.")
        print(f"Submit manually with: sbatch {' '.join(acct + [result['array_sbatch']])}")
        return 0

    # Submit array, capture job id, then submit validate with --dependency=afterany.
    # The validator decides from the output files and logs.
    out = subprocess.run(
        ["sbatch", "--parsable", *acct, result["array_sbatch"]],
        capture_output=True, text=True, check=True,
    )
    array_job_id = out.stdout.strip().split(";")[0]
    print(f"\nSubmitted array job: {array_job_id}")

    out2 = subprocess.run(
        ["sbatch", "--parsable", *acct, f"--dependency=afterany:{array_job_id}",
         result["validate_sbatch"]],
        capture_output=True, text=True, check=True,
    )
    validate_job_id = out2.stdout.strip().split(";")[0]
    print(f"Submitted validate job (dependent): {validate_job_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
