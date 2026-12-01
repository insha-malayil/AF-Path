#!/usr/bin/env python3
"""validate_equil.py - check the per-image equilibration from equil_images.py.

Reads each image's image_<i>_eq.coor and MANIFEST.yaml from
<path-root>/Free_Energy/Umbrella_Sampling/<case>/inputs/images_equilibrated/
and the spline images, and measures the final CV values and the Cα RMSD to
the image's spline structure. An image passes when its NAMD run finished
(image_<i>_eq.{coor,vel,xsc} present; logs/image_<i>_eq.log has no
"FATAL ERROR" and reaches "End of program", or the last-stage marker followed
by the final velocity write, which is a run that segfaulted after a clean
shutdown; outputs newer than the SUBMITTED_equil_array marker when there is
one; the sbatch runs afterany, so exit codes are not trusted; see
namd_output_problems) and its RMSD to the spline image is within
--rmsd-spline-max; the set passes when the mean and maximum
Cα RMSD between neighboring images are within --inter-image-mean-max and
--inter-image-max (a proxy for MBAR overlap). CV deltas are reported only as
a diagnostic (they measure the gap between the Cartesian spline and the
smoothed converged string in CV space). Writes per_image.csv, inter_image_spacing.csv
and summary.txt to images_equilibrated/validation/; exits 0 on PASS, 1 on
FAIL. Normally run by equil_validate.sbatch. The default thresholds are
system-dependent; pass looser values when the images are more widely spaced.

Usage:
    python validate_equil.py \\
        --path-root   <run_dir> \\
        --config      configs/<protein>/<variant>/<path>.yaml \\
        --case-name   <case> \\
        [--image-index all] \\
        [--rmsd-spline-max 1.5] [--inter-image-mean-max 0.4] [--inter-image-max 0.6]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from af_path.smwst.colvars import require_n_residues
from af_path.umbrella.image_index import parse_image_index
from af_path.umbrella.submit_marker import EQUIL_SUBMIT_MARKER, read_submit_marker
from af_path.utils.config import load_config
from af_path.umbrella.image_validation import (
    evaluate_image,
    compute_inter_image_spacing,
    measure_final_ca_and_cvs,
)


# NAMD's last line before its own "End of program" banner. NAMD 3.0.2 can
# segfault after a clean shutdown, right after this line.
FINAL_VEL_WRITE = "WRITING VELOCITIES TO OUTPUT FILE AT STEP"


def namd_output_problems(cv_equil_dir: Path, i: int,
                         submitted: tuple[int, set[int]] | None = None) -> str:
    """Return why image i's NAMD run is incomplete ("" when complete).

    The validate job runs with --dependency=afterany, and completion is decided
    from files. NAMD writes image_<i>_eq.coor after every minimize/run block,
    so the .coor alone does not prove that the last stage finished. The run counts as finished when
    the log has no "FATAL ERROR" and either reaches "End of program", or
    prints the last-stage marker of equil_image.namd ("=== CV equilibration
    complete for image_NNN ===", or "=== Minimize + thermalize complete for
    image_NNN ===" when stage 3 is skipped) followed by NAMD's final
    "WRITING VELOCITIES TO OUTPUT FILE AT STEP" line. The second form is a run
    that segfaulted after a clean shutdown (NAMD 3.0.2) and is accepted.

    ``submitted`` is read_submit_marker(<cv_equil_dir>/SUBMITTED_equil_array).
    When it lists image i, the outputs and the log must all be newer than the
    marker, so files left by an earlier attempt do not pass.
    """
    stem = cv_equil_dir / f"image_{i:03d}_eq"
    log = cv_equil_dir / "logs" / f"image_{i:03d}_eq.log"
    outputs = [stem.with_name(stem.name + ext) for ext in (".coor", ".vel", ".xsc")]
    reasons = []
    if not outputs[0].is_file() or outputs[0].stat().st_size == 0:
        reasons.append("missing/empty:.coor")
    for path in outputs[1:]:
        if not path.is_file():
            reasons.append(f"missing:{path.suffix}")
    if log.is_file():
        text = log.read_text(errors="replace")
        if "FATAL ERROR" in text:
            reasons.append("FATAL-in-log")
        if "End of program" not in text:
            marker = re.search(rf"=== (CV equilibration|Minimize \+ thermalize) "
                               rf"complete for image_{i:03d} ===", text)
            if marker is None or FINAL_VEL_WRITE not in text[marker.end():]:
                reasons.append("run-not-finished")
    else:
        reasons.append("missing-log")
    if submitted is not None and i in submitted[1]:
        for path in outputs + [log]:
            if path.is_file() and path.stat().st_mtime_ns <= submitted[0]:
                reasons.append(f"stale:{path.name}")
    return " ".join(reasons)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case-name", type=str, required=True)
    parser.add_argument("--image-index", type=str, default="all")
    # Pass criteria:
    #   - rmsd_spline ≤ rmsd_spline_max: equilibrated Cα is close to spline
    #     image (starting-state sanity).
    #   - inter-image CA RMSD: mean and max spacing bounds (MBAR overlap).
    # CV deltas (final vs the CV target on the smoothed converged string) are
    # reported as diagnostic only. They measure the intrinsic geometric gap
    # between the Cartesian spline and the smoothed converged string in CV
    # space, not a simulation failure. Production US biases on rmsd-to-spline,
    # so CV proximity to the smoothed converged string is not gate-able.
    parser.add_argument("--rmsd-spline-max", type=float, default=1.5)
    parser.add_argument("--inter-image-mean-max", type=float, default=0.4)
    parser.add_argument("--inter-image-max", type=float, default=0.6)
    args = parser.parse_args()

    config = load_config(str(args.config))
    ca_selection = f"protein and name CA and resid 1-{require_n_residues(config)}"
    case_dir = args.path_root / "Free_Energy" / "Umbrella_Sampling" / args.case_name
    cv_equil_dir = case_dir / "inputs" / "images_equilibrated"
    manifest = yaml.safe_load((cv_equil_dir / "MANIFEST.yaml").read_text())
    spline_dir = case_dir / "inputs" / "images_spline"
    validation_dir = cv_equil_dir / "validation"
    validation_dir.mkdir(exist_ok=True)

    n_total = len(sorted(spline_dir.glob("image_*_ca.pdb")))
    image_indices = parse_image_index(args.image_index, n_total)
    submitted = read_submit_marker(cv_equil_dir / EQUIL_SUBMIT_MARKER)
    if submitted is None:
        print(f"NOTE: no {EQUIL_SUBMIT_MARKER} marker in {cv_equil_dir}; outputs from an "
              "earlier attempt are not told apart from this one")

    per_image_rows = []
    final_ca_by_idx: dict[int, np.ndarray] = {}
    for i in image_indices:
        img_info = manifest["images"].get(i)
        if img_info is None:
            per_image_rows.append({
                "image_idx": i, "pass": False, "reason": "not in MANIFEST",
                "target_cvs": [], "final_cvs": [], "cv_deltas": [],
                "rmsd_spline": float("nan"),
            })
            continue

        coor = cv_equil_dir / f"image_{i:03d}_eq.coor"
        problems = namd_output_problems(cv_equil_dir, i, submitted)
        if problems:
            print(f"FAIL image {i}: incomplete NAMD output ({problems})", file=sys.stderr)
            per_image_rows.append({
                "image_idx": i, "pass": False,
                "reason": f"incomplete NAMD output: {problems}",
                "target_cvs": img_info["cv_targets"], "final_cvs": [],
                "cv_deltas": [], "rmsd_spline": float("nan"),
            })
            continue

        psf = img_info["node_psf"]
        # NAMD 3 writes no .pdb output, so the node's ion.pdb supplies the
        # topology; measure_final_ca_and_cvs then loads positions from the .coor.
        pdb = str(Path(psf).with_suffix(".pdb"))
        spline_pdb = spline_dir / f"image_{i:03d}_ca.pdb"

        final_cvs, final_ca, rmsd_spline = measure_final_ca_and_cvs(
            coor_path=str(coor), psf_path=str(psf), pdb_path=str(pdb),
            config=config, spline_image_pdb=str(spline_pdb),
            ca_selection=ca_selection,
        )
        final_ca_by_idx[i] = final_ca

        row = evaluate_image(
            image_idx=i,
            target_cvs=img_info["cv_targets"],
            final_cvs=final_cvs,
            rmsd_spline=rmsd_spline,
            rmsd_spline_max=args.rmsd_spline_max,
        )
        per_image_rows.append(row)

    # Write per-image CSV
    with open(validation_dir / "per_image.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "pass", "target_cvs", "final_cvs",
                         "cv_deltas", "rmsd_spline", "reason"])
        for r in per_image_rows:
            writer.writerow([
                r["image_idx"],
                r["pass"],
                "|".join(f"{x:.4f}" for x in r.get("target_cvs", [])),
                "|".join(f"{x:.4f}" for x in r.get("final_cvs", [])),
                "|".join(f"{x:.4f}" for x in r.get("cv_deltas", [])),
                r["rmsd_spline"],
                r.get("reason", ""),
            ])

    # Inter-image spacing
    inter_image = None
    if len(final_ca_by_idx) > 1:
        sorted_idx = sorted(final_ca_by_idx.keys())
        ca_stack = np.array([final_ca_by_idx[i] for i in sorted_idx])
        spacings = compute_inter_image_spacing(ca_stack)
        with open(validation_dir / "inter_image_spacing.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair_i", "pair_j", "ca_rmsd_angstrom"])
            for k, (i, j) in enumerate(zip(sorted_idx[:-1], sorted_idx[1:])):
                w.writerow([i, j, f"{spacings[k]:.4f}"])
        inter_image = spacings

    # Summary
    n_pass = sum(1 for r in per_image_rows if r["pass"])
    n_total_checked = len(per_image_rows)
    # CV-delta diagnostics (informational only, not pass/fail)
    cv_delta_stats = None
    if per_image_rows and per_image_rows[0].get("cv_deltas"):
        n_cvs = len(per_image_rows[0]["cv_deltas"])
        cv_delta_stats = []
        for k in range(n_cvs):
            vals = [r["cv_deltas"][k] for r in per_image_rows if r.get("cv_deltas")]
            cv_delta_stats.append({
                "median": sorted(vals)[len(vals) // 2] if vals else float("nan"),
                "max": max(vals) if vals else float("nan"),
            })
    cv_names = config["cv"]["names"]

    with open(validation_dir / "summary.txt", "w") as f:
        f.write("Equilibration validation summary\n")
        f.write("================================\n")
        f.write(f"Case: {args.case_name}\n\n")
        f.write("Pass criteria:\n")
        f.write(f"  rmsd_spline <= {args.rmsd_spline_max} A  (structure on spline)\n")
        f.write(f"  inter-image spacing: mean <= {args.inter_image_mean_max}, "
                f"max <= {args.inter_image_max} A  (MBAR overlap)\n\n")
        f.write(f"Per-image: {n_pass}/{n_total_checked} passed\n")
        for r in per_image_rows:
            if not r["pass"]:
                f.write(f"  FAIL image {r['image_idx']}: {r.get('reason', '')}\n")
        if inter_image is not None:
            f.write(f"\nInter-image CA RMSD: "
                    f"mean={inter_image.mean():.4f}, max={inter_image.max():.4f} A\n")
        if cv_delta_stats:
            f.write("\nCV delta (diagnostic only: geometric gap between spline and smoothed converged string):\n")
            for k, name in enumerate(cv_names):
                f.write(f"  {name}: median={cv_delta_stats[k]['median']:.3f}, "
                        f"max={cv_delta_stats[k]['max']:.3f}\n")

    # Zero images checked is a FAIL, never a vacuous PASS.
    overall_pass = n_total_checked > 0 and (n_pass == n_total_checked)
    if inter_image is not None:
        overall_pass = overall_pass and (inter_image.mean() <= args.inter_image_mean_max)
        overall_pass = overall_pass and (inter_image.max() <= args.inter_image_max)

    print(f"\nValidation: {n_pass}/{n_total_checked} per-image pass")
    if inter_image is not None:
        print(f"Inter-image: mean={inter_image.mean():.4f} max={inter_image.max():.4f}")
    print(f"Overall: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
