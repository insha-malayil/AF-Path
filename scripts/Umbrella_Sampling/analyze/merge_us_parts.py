#!/usr/bin/env python3
"""merge_us_parts.py: join restarted US windows back into one trajectory each.

A window resumed with ``setup_us.py --restart`` writes its continuation to
image_<i>_us_part2.* next to the first segment image_<i>_us.* in
<path-root>/Free_Energy/Umbrella_Sampling/<case>/us_production/. For each
requested image this script appends the part2 DCD and colvars.traj onto
image_<i>_us.*, promotes the part2 end-of-run state to image_<i>_us.restart.*,
and deletes the part2 files, so run_mbar.py and pmf_convergence.py see one
continuous trajectory per window.

It runs automatically in us_restart_validate.sbatch (submitted by
``setup_us.py --restart``) once every restarted window has finished. It can
also be re-run by hand; it is idempotent (images without _part2 files are
skipped).

Usage:
    python merge_us_parts.py \\
        --path-root   <run_dir> \\
        --case-name   <case> \\
        --image-index <i,j,k> \\
        --target-step <total_steps>

Exit code 0 on success, 2 on any failure (traceback on stderr). The merge
stops at the first failing image; images before it stay merged. See
af_path.umbrella.us_merge.merge_case_images for what a failure leaves on disk.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from af_path.umbrella.image_index import parse_image_index
from af_path.umbrella.us_merge import merge_case_images


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-root", type=Path, required=True)
    parser.add_argument("--case-name", type=str, required=True)
    parser.add_argument("--image-index", type=str, required=True,
                        help="Comma-separated image indices to merge "
                             "(e.g. 3,7,12)")
    parser.add_argument("--target-step", type=int, required=True,
                        help="NAMD step count the restart was configured to "
                             "reach. Merge refuses if any window's _part2 "
                             "last colvars step is below this.")
    args = parser.parse_args()

    image_indices = parse_image_index(args.image_index)
    try:
        merge_case_images(
            path_root=args.path_root,
            case_name=args.case_name,
            image_indices=image_indices,
            target_step=args.target_step,
        )
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
