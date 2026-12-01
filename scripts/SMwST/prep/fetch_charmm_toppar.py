#!/usr/bin/env python3
"""Fetch the CHARMM36(m) topology/parameter files that the AF-Path NAMD/psfgen steps read.

AF-Path does not redistribute the CHARMM force-field files. This script downloads the
official toppar archives from the MacKerell lab (https://mackerell.umaryland.edu/charmm_ff.shtml),
takes ONLY the six files the pipeline reads, and checks every file against
charmm_toppar.sha256 (next to this script). It stops with an error if any checksum differs.

Files written to the target directory (default: <repo>/reference/toppar/, which is where
01_run_build_all.sh and 00_create_refs.py copy them from):

    top_all36_prot.rtf                     toppar_c36_jul22.tgz  (unchanged)
    par_all36m_prot.prm                    toppar_c36_jul22.tgz  (unchanged)
    par_all36_na.prm                       toppar_c36_jul22.tgz  (unchanged)
    toppar_all36_na_nad_ppi.str            toppar_c36_jul22.tgz  (unchanged, from stream/na/)
    top_all36_na.rtf                       toppar_c36_aug14.tgz  (unchanged)
    toppar_water_ions_namd_compatible.str  toppar_c36_jul16.tgz  toppar_water_ions.str, edited
                                           for NAMD by make_namd_water_ions() below

The files come from three different toppar releases because those are the exact versions
the AF-Path simulations used; each file is byte-identical to its release copy (except the
water/ions file, whose edit is shown below and reproduces the pipeline's copy exactly).

Usage:
    python3 scripts/SMwST/prep/fetch_charmm_toppar.py                 # into reference/toppar/
    python3 scripts/SMwST/prep/fetch_charmm_toppar.py --dest some/dir
    python3 scripts/SMwST/prep/fetch_charmm_toppar.py --tarball-dir dir_with_tgz   # offline
    python3 scripts/SMwST/prep/fetch_charmm_toppar.py --force         # replace differing files

Nothing is unpacked to disk: only the named members are read from each archive in memory.
Existing files are never replaced unless --force is given (a file that already matches its
checksum is left alone; --force also allows --keep-tarballs to download over an archive of the
same name). Downloads must stay on HTTPS, including redirects. Each file is written under a
temporary name and renamed, so an interrupted run leaves no half-written file (files written
before the interruption are complete and verified). Standard library only.
"""

import argparse
import hashlib
import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

DOWNLOAD_URL = "https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/{name}"

# Official archives and the sha256 they had when charmm_toppar.sha256 was made. The lab may
# repackage an archive; a different archive checksum is reported as a warning and the
# per-file checksums (charmm_toppar.sha256) remain the hard check.
TARBALLS = {
    "toppar_c36_jul22.tgz": "dcb5c266bc35b1b17829a48b1fb8e058822262916b6d28bde603c2067b1b38c4",
    "toppar_c36_aug14.tgz": "58005a767345305e73d0b26b97abebbc949282ccd35babeefd6b9e76a37a149e",
    "toppar_c36_jul16.tgz": "27fd57b5614c0f9273a87260d971d8dbd130b5952c3dcd42c8b60880ba251f37",
}

# output file name -> (archive, member path inside the archive, transform or None)
SOURCES = {
    "top_all36_prot.rtf": ("toppar_c36_jul22.tgz", "toppar/top_all36_prot.rtf", None),
    "par_all36m_prot.prm": ("toppar_c36_jul22.tgz", "toppar/par_all36m_prot.prm", None),
    "par_all36_na.prm": ("toppar_c36_jul22.tgz", "toppar/par_all36_na.prm", None),
    "toppar_all36_na_nad_ppi.str": ("toppar_c36_jul22.tgz", "toppar/stream/na/toppar_all36_na_nad_ppi.str", None),
    "top_all36_na.rtf": ("toppar_c36_aug14.tgz", "toppar/top_all36_na.rtf", None),
    "toppar_water_ions_namd_compatible.str": ("toppar_c36_jul16.tgz", "toppar/toppar_water_ions.str", "namd_water_ions"),
}


def make_namd_water_ions(text: str) -> str:
    """Turn the official toppar_water_ions.str (c36 jul16/jul17) into the NAMD copy AF-Path uses.

    Two edits:
      1. Comment out the CHARMM scripting lines NAMD cannot read: every line whose first word is
         set, if, WRNLEV or BOMLEV gets a leading '!'.
      2. In the "NBFix between carboxylate and sodium" block keep only the protein pair
         (SOD-OC, SOD-OS): the lines from '!! NA' up to the blank line before END (the NA,
         lipid, carbohydrate and CGenFF atom types) are removed.
    """
    lines = text.split("\n")
    out = []
    n_commented = 0
    for line in lines:
        words = line.split()
        if words and words[0].lower() in ("set", "if", "wrnlev", "bomlev"):
            out.append("!" + line)
            n_commented += 1
        else:
            out.append(line)
    if n_commented != 12:
        raise SystemExit(f"ERROR: expected 12 CHARMM command lines in toppar_water_ions.str, found {n_commented}")

    try:
        i_prot = out.index("! prot")
        i_na = out.index("!! NA", i_prot)
    except ValueError:
        raise SystemExit("ERROR: '! prot' / '!! NA' markers not found in toppar_water_ions.str")
    i_end = out.index("END", i_na)
    if out[i_end - 1] != "":
        raise SystemExit("ERROR: unexpected layout before END in the sodium-carboxylate NBFIX block")
    removed = out[i_na:i_end - 1]
    if len(removed) != 14 or not removed[-1].startswith("SOD    OG2P1"):
        raise SystemExit(f"ERROR: unexpected sodium-carboxylate NBFIX block ({len(removed)} lines)")
    del out[i_na:i_end - 1]
    return "\n".join(out)


TRANSFORMS = {"namd_water_ions": make_namd_water_ions}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_checksums(path: Path) -> dict:
    sums = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        sums[name.lstrip("*")] = digest
    if set(sums) != set(SOURCES):
        raise SystemExit(f"ERROR: {path} lists {sorted(sums)}, expected {sorted(SOURCES)}")
    return sums


def get_tarball(name: str, tarball_dir: Path, workdir: Path, force: bool = False) -> Path:
    if tarball_dir is not None:
        path = tarball_dir / name
        if not path.is_file():
            raise SystemExit(f"ERROR: {path} not found (--tarball-dir)")
    else:
        path = workdir / name
        if path.exists() and not force:
            raise SystemExit(f"ERROR: {path} already exists (--keep-tarballs); reuse it with "
                             "--tarball-dir, or pass --force to download over it")
        url = DOWNLOAD_URL.format(name=name)
        print(f"Downloading {url}")
        with urllib.request.urlopen(url, timeout=300) as resp, open(path, "wb") as fh:
            # urllib follows redirects; refuse one that leaves HTTPS.
            if not resp.geturl().startswith("https://"):
                raise SystemExit(f"ERROR: {url} redirected to non-HTTPS {resp.geturl()}")
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
    digest = sha256(path.read_bytes())
    if digest != TARBALLS[name]:
        print(f"WARNING: {name} sha256 is {digest}, recorded {TARBALLS[name]} "
              f"(archive repackaged?). Per-file checksums still decide.", file=sys.stderr)
    return path


def read_member(tgz: Path, member: str) -> bytes:
    with tarfile.open(tgz, "r:gz") as tf:
        try:
            info = tf.getmember(member)
        except KeyError:
            raise SystemExit(f"ERROR: {member} not found in {tgz.name}")
        if not info.isfile():
            raise SystemExit(f"ERROR: {member} in {tgz.name} is not a regular file")
        return tf.extractfile(info).read()


def main(dest: str = str(REPO_ROOT / "reference" / "toppar"),
         checksums: str = str(SCRIPT_DIR / "charmm_toppar.sha256")) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", default=dest, help=f"target directory (default: {dest})")
    ap.add_argument("--checksums", default=checksums, help=f"checksum list (default: {checksums})")
    ap.add_argument("--tarball-dir", default=None,
                    help="use already-downloaded toppar_c36_*.tgz files from this directory")
    ap.add_argument("--keep-tarballs", default=None,
                    help="save the downloaded archives into this directory")
    ap.add_argument("--force", action="store_true", help="replace existing files that differ")
    args = ap.parse_args()

    expected = read_checksums(Path(args.checksums))
    dest_dir = Path(args.dest)
    tarball_dir = Path(args.tarball_dir) if args.tarball_dir else None

    with tempfile.TemporaryDirectory(prefix="charmm_toppar_") as tmp:
        workdir = Path(args.keep_tarballs) if args.keep_tarballs else Path(tmp)
        workdir.mkdir(parents=True, exist_ok=True)
        tarballs = {name: get_tarball(name, tarball_dir, workdir, args.force)
                    for name in sorted({src[0] for src in SOURCES.values()})}

        built = {}
        for out_name, (tgz, member, transform) in SOURCES.items():
            data = read_member(tarballs[tgz], member)
            if transform:
                data = TRANSFORMS[transform](data.decode("utf-8")).encode("utf-8")
            built[out_name] = data

    bad = [n for n, d in built.items() if sha256(d) != expected[n]]
    for n in bad:
        print(f"ERROR: {n}: sha256 {sha256(built[n])} != expected {expected[n]}", file=sys.stderr)
    if bad:
        raise SystemExit("ERROR: checksum mismatch; nothing was written.")

    blocked = []
    for n, d in built.items():
        target = dest_dir / n
        if target.exists() and sha256(target.read_bytes()) != expected[n] and not args.force:
            blocked.append(str(target))
    if blocked:
        raise SystemExit("ERROR: these files exist and differ from the expected version "
                         "(use --force to replace them):\n  " + "\n  ".join(blocked))

    dest_dir.mkdir(parents=True, exist_ok=True)
    for n, d in built.items():
        target = dest_dir / n
        if target.exists() and sha256(target.read_bytes()) == expected[n]:
            print(f"ok (already present)  {target}")
            continue
        # Write to a temporary name, then rename: an interrupted run never leaves a
        # half-written file under the real name.
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(d)
        os.replace(partial, target)
        print(f"written + verified    {target}")
    print(f"All {len(built)} CHARMM files match {args.checksums}.")


if __name__ == "__main__":
    main()
