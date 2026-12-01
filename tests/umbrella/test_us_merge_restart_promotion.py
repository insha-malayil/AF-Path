"""Tests for the _part2 -> canonical .restart.* promotion in us_merge.

What this guards: after merging trajectory files, us_merge must also move the
canonical .restart.{coor,vel,xsc,colvars.state} to the step reached by the most
recent extension. If they kept the step from before that extension, a second
extension would resume from the stale baseline step and redundantly re-run all
intervening segments.
"""

from pathlib import Path

from af_path.umbrella.us_merge import (
    PART2_RESTART_SUFFIXES,
    promote_part2_restart_state,
)


def _write(p: Path, content: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)


def test_promotes_all_four_part2_state_files(tmp_path):
    us_dir = tmp_path / "us_production"
    i = 7

    # Pre-existing canonical .restart.*: should be OVERWRITTEN by the promote.
    for suffix in PART2_RESTART_SUFFIXES:
        _write(us_dir / f"image_{i:03d}_us.restart.{suffix}", b"STALE_RESTART_AT_5NS")

    # _part2 end-of-run state with distinct sentinel content per suffix.
    for suffix in PART2_RESTART_SUFFIXES:
        _write(
            us_dir / f"image_{i:03d}_us_part2.{suffix}",
            f"FRESH_PART2_AT_8NS_{suffix}".encode(),
        )

    n = promote_part2_restart_state(us_dir, i)

    assert n == len(PART2_RESTART_SUFFIXES)
    for suffix in PART2_RESTART_SUFFIXES:
        canonical = us_dir / f"image_{i:03d}_us.restart.{suffix}"
        assert canonical.exists()
        assert canonical.read_bytes() == f"FRESH_PART2_AT_8NS_{suffix}".encode()
        # The _part2 source must be moved (gone), not copied.
        assert not (us_dir / f"image_{i:03d}_us_part2.{suffix}").exists()


def test_returns_zero_when_no_part2_files_exist(tmp_path):
    us_dir = tmp_path / "us_production"
    us_dir.mkdir()
    # No _part2.* files anywhere.
    assert promote_part2_restart_state(us_dir, 0) == 0


def test_partial_promotion_when_some_part2_files_missing(tmp_path):
    us_dir = tmp_path / "us_production"
    i = 3
    # Only coor and xsc exist; vel and colvars.state are missing (e.g., NAMD
    # crash before writing vel). Should promote what's there and report 2/4.
    _write(us_dir / f"image_{i:03d}_us_part2.coor", b"P2_COOR")
    _write(us_dir / f"image_{i:03d}_us_part2.xsc", b"P2_XSC")

    n = promote_part2_restart_state(us_dir, i)

    assert n == 2
    assert (us_dir / f"image_{i:03d}_us.restart.coor").read_bytes() == b"P2_COOR"
    assert (us_dir / f"image_{i:03d}_us.restart.xsc").read_bytes() == b"P2_XSC"
    assert not (us_dir / f"image_{i:03d}_us.restart.vel").exists()
    assert not (us_dir / f"image_{i:03d}_us.restart.colvars.state").exists()


def test_other_images_not_touched(tmp_path):
    """Promotion for image 5 must not affect image 6's files."""
    us_dir = tmp_path / "us_production"
    _write(us_dir / "image_005_us_part2.coor", b"IMG5_PART2")
    _write(us_dir / "image_006_us_part2.coor", b"IMG6_PART2")
    _write(us_dir / "image_006_us.restart.coor", b"IMG6_STALE")

    promote_part2_restart_state(us_dir, 5)

    assert (us_dir / "image_005_us.restart.coor").read_bytes() == b"IMG5_PART2"
    # image 6's part2 and stale restart are unchanged.
    assert (us_dir / "image_006_us_part2.coor").read_bytes() == b"IMG6_PART2"
    assert (us_dir / "image_006_us.restart.coor").read_bytes() == b"IMG6_STALE"
