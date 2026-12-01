"""Submission markers for the afterany validators.

A marker is a one-line file of submitted image indices that equil_images.py
(SUBMITTED_equil_array) and setup_us.py (SUBMITTED_us_array,
SUBMITTED_us_restart_array) write just before submitting an array; its
modification time is the submission time. validate_equil.py
(namd_output_problems) and the US production and restart validation sbatch
scripts read it and require every checked output and log of a listed index to
be newer than the marker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

__all__ = [
    "EQUIL_SUBMIT_MARKER",
    "US_SUBMIT_MARKER",
    "US_RESTART_SUBMIT_MARKER",
    "write_submit_marker",
    "read_submit_marker",
]

EQUIL_SUBMIT_MARKER = "SUBMITTED_equil_array"         # in inputs/images_equilibrated/
US_SUBMIT_MARKER = "SUBMITTED_us_array"               # in us_production/
US_RESTART_SUBMIT_MARKER = "SUBMITTED_us_restart_array"  # in us_production/


def write_submit_marker(path, image_indices: Iterable[int]) -> None:
    """Write (or refresh) the marker: one line of space-separated image indices."""
    Path(path).write_text(" ".join(str(int(i)) for i in image_indices) + "\n")


def read_submit_marker(path) -> tuple[int, set[int]] | None:
    """Return (mtime in ns, submitted indices), or None when there is no marker."""
    p = Path(path)
    if not p.is_file():
        return None
    return p.stat().st_mtime_ns, {int(t) for t in p.read_text().split()}
