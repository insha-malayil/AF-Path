"""DCD + colvars.traj merge helpers for post-restart cleanup.

Used by scripts/Umbrella_Sampling/analyze/merge_us_parts.py (the CLI the
restart-validate sbatch invokes on success).

After a successful --restart run, each window has two trajectory files on
disk: image_<i>_us.dcd (the first segment, part1) and image_<i>_us_part2.dcd
(the restart tail). This module provides pure functions to concatenate them
into a single image_<i>_us.dcd, along with the safety wrapper merge_case_images
that handles atomic rename + verify + cleanup.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "merge_two_dcds",
    "merge_colvars_traj",
    "merge_case_images",
    "promote_part2_restart_state",
]


PART2_RESTART_SUFFIXES = ("coor", "vel", "xsc", "colvars.state")


def promote_part2_restart_state(us_dir, image_id: int) -> int:
    """Promote a window's end-of-run _part2 state files to the canonical
    .restart.* checkpoint files so the next --restart picks up at the end
    of this extension, not the original pre-extension checkpoint.

    Without this, the canonical image_<i>_us.restart.{coor,vel,xsc} files
    keep pointing at whatever step they held before the most recent extension
    (NAMD never rewrites them; the new checkpoints live in _part2.restart.*).
    Every subsequent --restart would then resume from that stale step and
    redundantly re-run all extensions in between.

    Promotes the end-of-run files (image_<i>_us_part2.{coor,vel,xsc,colvars.state}),
    not the periodic checkpoint variants (_part2.restart.*), because the
    end-of-run files are guaranteed to be at the final step on a clean
    shutdown.

    Returns the number of files actually promoted (0 if none of the _part2
    end-of-run files exist).
    """
    us_dir_p = Path(us_dir)
    n_promoted = 0
    for suffix in PART2_RESTART_SUFFIXES:
        src = us_dir_p / f"image_{image_id:03d}_us_part2.{suffix}"
        dst = us_dir_p / f"image_{image_id:03d}_us.restart.{suffix}"
        if src.exists():
            src.replace(dst)
            n_promoted += 1
    return n_promoted


def merge_two_dcds(part1_path, part2_path, out_path, n_atoms: int) -> int:
    """Stream frames from part1 then part2 into a new DCD at out_path.
    Returns the total frame count written.

    n_atoms is required because DCDs don't self-describe with a topology;
    caller passes the known atom count from the original system's PSF.
    """
    import MDAnalysis as mda
    frames_written = 0
    with mda.Writer(str(out_path), n_atoms=n_atoms) as w:
        u = mda.Universe.empty(n_atoms=n_atoms, trajectory=True)
        for src in (part1_path, part2_path):
            u.load_new(str(src), format="DCD")
            for _ts in u.trajectory:
                w.write(u.atoms)
                frames_written += 1
    return frames_written


def merge_colvars_traj(part1_path, part2_path, out_path) -> None:
    """Concatenate colvars.traj files. All of part1 is preserved verbatim
    (including any interior `#` header lines NAMD may have emitted).
    From part2, only the first line is skipped if it starts with `#`
    (the header NAMD writes at the start of every colvars run).

    Returns nothing; each line is a frame, so the caller can cross-check
    the line count against the DCD frame count.

    Does not check that part2 holds any data: a zero-byte part2 gives a
    merged file equal to part1. `merge_case_images` guards this through
    `_last_colvars_step(part2_traj)`, which raises on empty input.
    """
    part1_text = Path(part1_path).read_text()
    part2_lines = Path(part2_path).read_text().splitlines(keepends=True)
    if part2_lines and part2_lines[0].startswith("#"):
        part2_tail = "".join(part2_lines[1:])
    else:
        part2_tail = "".join(part2_lines)
    if part1_text and not part1_text.endswith("\n"):
        part1_text += "\n"
    Path(out_path).write_text(part1_text + part2_tail)


def _count_dcd_frames(dcd_path, n_atoms: int) -> int:
    import MDAnalysis as mda
    u = mda.Universe.empty(n_atoms=n_atoms, trajectory=True)
    u.load_new(str(dcd_path), format="DCD")
    return len(u.trajectory)


def _read_first_timestep_from_namd_log(log_path) -> int:
    """Parse 'Info: FIRST TIMESTEP <N>' from a NAMD log. Used to recover the
    LAST_STEP value (where the restart resumed from) at merge time. Raises
    ValueError if the line is absent.
    """
    for line in Path(log_path).read_text().splitlines():
        if "FIRST TIMESTEP" in line:
            tokens = line.split()
            # Format: "Info: FIRST TIMESTEP <N>"
            return int(tokens[-1])
    raise ValueError(f"FIRST TIMESTEP line not found in NAMD log: {log_path}")


DCDFREQ_DEFAULT = 5000  # dcdfreq in scripts/Umbrella_Sampling/namd/us_production.namd
TIMESTEP_FS_DEFAULT = 2.0  # timestep in the same NAMD script
FRAMES_PER_NS_DEFAULT = int(1.0e6 / (DCDFREQ_DEFAULT * TIMESTEP_FS_DEFAULT))  # 100: a frame every 10 ps


def _truncate_dcd_to_step_inplace(dcd_path, n_atoms: int, max_step: int,
                                   dcdfreq: int = DCDFREQ_DEFAULT) -> int:
    """Rewrite `dcd_path` to keep only frames at step ≤ max_step.

    DCD frame i (1-indexed) is at step i*dcdfreq (NAMD writes the first
    frame at firsttimestep+dcdfreq=dcdfreq for a from-scratch run that
    started at step 0, so frame 1 = step dcdfreq, frame 2 = step 2*dcdfreq, ...).

    Returns the number of frames kept.
    """
    import MDAnalysis as mda
    n_keep = max_step // dcdfreq
    if n_keep <= 0:
        raise ValueError(f"max_step {max_step} < dcdfreq {dcdfreq}; nothing to keep")

    # Read existing trajectory, write back only the first n_keep frames
    tmp_out = Path(str(dcd_path) + ".trunc_tmp")
    u = mda.Universe.empty(n_atoms=n_atoms, trajectory=True)
    u.load_new(str(dcd_path), format="DCD")
    n_total = len(u.trajectory)
    if n_keep >= n_total:
        # Nothing to truncate; leave the file alone
        return n_total
    with mda.Writer(str(tmp_out), n_atoms=n_atoms, format="DCD") as w:
        for idx, _ts in enumerate(u.trajectory):
            if idx >= n_keep:
                break
            w.write(u.atoms)
    # Replace the original
    Path(dcd_path).unlink()
    tmp_out.rename(dcd_path)
    return n_keep


def _truncate_colvars_traj_to_step_inplace(traj_path, max_step: int) -> int:
    """Rewrite `traj_path` to keep only header lines + data lines at step
    ≤ max_step. colvars.traj is sorted by step within a single NAMD run, so
    scanning stops once a data line exceeds max_step.

    Returns the number of data lines kept.
    """
    keep_lines = []
    n_data_kept = 0
    for line in Path(traj_path).read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            keep_lines.append(line)
            continue
        if stripped.startswith("#"):
            keep_lines.append(line)
            continue
        try:
            step = int(stripped.split()[0])
        except (ValueError, IndexError):
            # Not a normal data line; preserve verbatim
            keep_lines.append(line)
            continue
        if step <= max_step:
            keep_lines.append(line)
            n_data_kept += 1
        else:
            break  # part1 colvars.traj is monotonic; everything past here is overlap
    Path(traj_path).write_text("\n".join(keep_lines) + "\n")
    return n_data_kept


def _last_colvars_step(colvars_traj_path: Path) -> int:
    """Return the step number of the last non-comment line of a colvars.traj."""
    last_data_line = None
    for line in Path(colvars_traj_path).read_text().splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            last_data_line = stripped
    if last_data_line is None:
        raise ValueError(f"no data lines in {colvars_traj_path}")
    return int(last_data_line.split()[0])


def _infer_n_atoms(case_dir: Path, image_id: int) -> int:
    """The DCD file needs an atom count; read it from the existing part1 DCD
    using MDAnalysis's trajectory reader metadata. Uses a context manager
    so the file descriptor is released even if .n_atoms raises (e.g. on a
    truncated DCD).
    """
    import MDAnalysis as mda
    part1 = case_dir / "us_production" / f"image_{image_id:03d}_us.dcd"
    with mda.coordinates.DCD.DCDReader(str(part1)) as reader:
        return int(reader.n_atoms)


def merge_case_images(path_root, case_name: str, image_indices: list[int],
                      target_step: int) -> int:
    """Safety-wrapped merge for a set of images in a given case.

    For each image:
      1. If image_<i>_us_part2.dcd is absent: skip (idempotent).
      2. If _part2's last colvars step < target_step: refuse (restart didn't
         complete; leaving everything intact).
      3. Truncate part1 (DCD + colvars.traj, in place) to LAST_STEP, the step
         part2 resumed from.
      4. Rename image_<i>_us.dcd to image_<i>_us.dcd.part1bak.
      5. Merge part1bak + _part2.dcd into image_<i>_us.dcd and verify that the
         merged frame count equals part1 + part2.
      6. Merge colvars.traj parts (part1 is first renamed to .part1bak).
      7. Delete .part1bak, promote part2's end-of-run state to the canonical
         .restart.* files, and delete the remaining image_<i>_us_part2.* files.

    Returns the number of images actually merged (zero if all already merged).
    On a failure, raises with a message pointing at the offending image and
    stops there (earlier images stay merged). A failure in steps 4-6 restores
    part1 from its backup and keeps the part2 files; part1 stays truncated
    (step 3 already ran).
    """
    path_root_p = Path(path_root).resolve()
    case_dir = path_root_p / "Free_Energy" / "Umbrella_Sampling" / case_name
    us_dir = case_dir / "us_production"
    if not us_dir.exists():
        raise FileNotFoundError(f"us_production dir missing: {us_dir}")

    n_merged = 0
    for i in image_indices:
        part1_dcd = us_dir / f"image_{i:03d}_us.dcd"
        part2_dcd = us_dir / f"image_{i:03d}_us_part2.dcd"
        part1_traj = us_dir / f"image_{i:03d}_us.colvars.traj"
        part2_traj = us_dir / f"image_{i:03d}_us_part2.colvars.traj"

        if not part2_dcd.exists():
            print(f"image_{i:03d}: no _part2.dcd; already merged or never restarted")
            continue
        if not part1_dcd.exists():
            raise FileNotFoundError(
                f"image_{i:03d}: _part2.dcd exists but image_{i:03d}_us.dcd is missing. "
                f"Refusing to merge (original state unrecoverable without part1). "
                f"Check {us_dir}"
            )
        if not part2_traj.exists():
            raise FileNotFoundError(
                f"image_{i:03d}: _part2.dcd exists but _part2.colvars.traj is missing: {part2_traj}"
            )

        # Sanity: part2 actually reached the target step
        part2_last = _last_colvars_step(part2_traj)
        if part2_last < target_step:
            raise RuntimeError(
                f"image_{i:03d}: _part2 last colvars step {part2_last} < target {target_step} "
                f"(short of target). Refusing to merge; leaving all files intact so you can "
                f"resubmit --restart to extend further or delete _part2.* and retry."
            )

        # Determine LAST_STEP (the step part2 resumed from) from part2's own NAMD
        # log ("FIRST TIMESTEP"), the value NAMD actually used.
        part2_log = us_dir / "logs" / f"image_{i:03d}_us_part2.log"
        if not part2_log.exists():
            raise FileNotFoundError(
                f"image_{i:03d}: part2 NAMD log missing: {part2_log}. "
                f"Cannot determine LAST_STEP for boundary truncation."
            )
        last_step = _read_first_timestep_from_namd_log(part2_log)

        # Truncate part1 to keep only frames/lines at step ≤ last_step: frames
        # NAMD wrote after the restart checkpoint overlap part2's start, so
        # part2's frames (the continuation) take over.
        n_atoms = _infer_n_atoms(case_dir, i)
        kept_dcd = _truncate_dcd_to_step_inplace(part1_dcd, n_atoms, last_step)
        kept_traj = _truncate_colvars_traj_to_step_inplace(part1_traj, last_step)
        print(
            f"image_{i:03d}: truncated part1 to LAST_STEP={last_step:,} "
            f"(kept {kept_dcd} DCD frames, {kept_traj} colvars lines)"
        )

        part1_frames = _count_dcd_frames(part1_dcd, n_atoms)
        part2_frames = _count_dcd_frames(part2_dcd, n_atoms)

        # Track the moves made so far, so a failure mid-way can undo them.
        part1bak = part1_dcd.with_suffix(part1_dcd.suffix + ".part1bak")
        part1_traj_bak = part1_traj.with_suffix(part1_traj.suffix + ".part1bak")
        renamed_dcd = False
        renamed_traj = False

        try:
            part1_dcd.rename(part1bak)
            renamed_dcd = True

            merged_frames = merge_two_dcds(part1bak, part2_dcd, part1_dcd, n_atoms=n_atoms)
            if merged_frames != part1_frames + part2_frames:
                raise RuntimeError(
                    f"image_{i:03d}: merged DCD has {merged_frames} frames, expected "
                    f"{part1_frames + part2_frames}"
                )

            part1_traj.rename(part1_traj_bak)
            renamed_traj = True

            merge_colvars_traj(part1_traj_bak, part2_traj, part1_traj)
        except Exception:
            # Recovery: undo the renames so the original on-disk state is kept
            # for inspection. Only failures before the merge is complete land
            # here; cleanup failures below are handled separately.
            if renamed_dcd:
                part1_dcd.unlink(missing_ok=True)
                if part1bak.exists():
                    part1bak.rename(part1_dcd)
            if renamed_traj:
                part1_traj.unlink(missing_ok=True)
                if part1_traj_bak.exists():
                    part1_traj_bak.rename(part1_traj)
            raise

        # The merged dcd + traj are written and verified. A cleanup failure
        # leaves stale .part1bak / _part2.* files but the merged data stays
        # correct, so it must not reach the recovery handler above.
        try:
            part1bak.unlink()
            part1_traj_bak.unlink()
            # Promote part2's end-of-run state to the canonical .restart.* so the
            # next extension resumes at the end of this run (see
            # promote_part2_restart_state).
            n_promoted = promote_part2_restart_state(us_dir, i)
            print(f"image_{i:03d}: promoted {n_promoted}/{len(PART2_RESTART_SUFFIXES)} _part2 end-of-run files to canonical restart")
            for p in us_dir.glob(f"image_{i:03d}_us_part2.*"):
                p.unlink()
        except OSError as cleanup_err:
            print(
                f"image_{i:03d}: WARNING: cleanup failed ({cleanup_err}); "
                f"merged files are correct. Remove stale .part1bak/_part2.* "
                f"manually with: rm {us_dir}/image_{i:03d}_us.dcd.part1bak "
                f"{us_dir}/image_{i:03d}_us.colvars.traj.part1bak "
                f"{us_dir}/image_{i:03d}_us_part2.*"
            )
        print(f"image_{i:03d}: merged {part1_frames}+{part2_frames}={merged_frames} frames")
        n_merged += 1

    print(f"\nmerged {n_merged}/{len(image_indices)} images")
    return n_merged
