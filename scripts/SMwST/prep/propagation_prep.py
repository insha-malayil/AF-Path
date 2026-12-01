#!/usr/bin/env python3
"""Serial propagation prep of holo SMwST nodes (ligand carried from node to node).

Walks the path from the last node to node 0 (node N-1 -> node 0, N = smwst.num_images).
For each node i = N-2..0, in strict serial order (node i must PASS before node i-1
starts):

    graft (from node i+1's relaxed complex) -> build (VMD) -> minimize (NAMD, ligand
    restrained) -> equilibrate (NAMD, heat+NPT, ligand free) -> cv_equil hold (NAMD,
    CV-restrained, ligand free) -> basin_check -> [extend hold if not flat] -> gate.

Node N-1 is the seed: it keeps the reference-ligand graft written by
00_stage_nodes.py --graft-ligand and the build from 01_run_build_all.sh
(node_<N-1>_ion.psf, node_<N-1>_constraints.pdb). --start N-1 runs it first through
the same stages without the graft and build steps (minimize -> equilibrate ->
cv_equil hold -> basin_check -> gate), then continues with N-2..0. With the default
--start N-2 the seed's relaxed hold must already exist and is reused as-is.

This driver runs every stage in one allocation and gates each node on its output
files and the basin-check exit code.

Inputs: the protein-only node structures in <PATH_ROOT>/Node_Selection/selected_nodes/
structures/ (endpoint_A_start.pdb, node_NN.pdb, endpoint_B_end.pdb; copied there by
00_stage_nodes.py --graft-ligand) and the global box from 01_run_build_all.sh
(SMwST/inputs/nodes/box_dimensions.dat). Writes grafted
PDBs to SMwST/inputs/structures/, prepared nodes to SMwST/inputs/nodes/ and logs plus
per-node basin JSONs to SMwST/logs/prep_propagation/. The basin check reads its ligand
groups, pocket selections and thresholds from the config's ligand.basin_check section.

Usage (on a GPU node, one allocation; submit_propagation.sh wraps this):
    python scripts/SMwST/prep/propagation_prep.py --path-root <PATH_ROOT> \\
        --config configs/<protein>/<variant>/<path>.yaml [--start N] [--stop 0] [--dry-run]
    --start N-1 prepares the seed node first (see above); the default is N-2.

--dry-run prints every external command + env without executing (validates the
orchestration/paths/restart logic without NAMD/VMD). Re-running without --dry-run
resumes: a node whose relaxed coordinates exist and whose basin JSON says PASS is
skipped.
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import MDAnalysis as mda

from af_path.utils.config import load_config, resolve_project_root
from af_path.smwst.grafting import graft_ligand_from_complex

# --- site-specific executables: set AFPATH_PYTHON / AFPATH_VMD / AFPATH_NAMD --------
# (see configs/site.example.sh); otherwise this Python, and vmd / namd3 on PATH.
PYTHON = os.environ.get("AFPATH_PYTHON") or sys.executable
VMD = os.environ.get("AFPATH_VMD") or "vmd"
NAMD = os.environ.get("AFPATH_NAMD") or "namd3"

# --- default step counts (overridable via config prep.propagation) ----------
DEFAULTS = dict(
    min_steps=(5000, 5000, 2000),                  # 03: minimization steps per stage (~12 k total)
    eq_steps=(75000, 12500, 37500, 37500, 37500),  # 04 (2 fs): heat 150 ps, NVT 25 ps, NPT 3 x 75 ps
    cveq_steps=500000,                             # 05 (2 fs): 1 ns hold, extended below while
                                                   # the basin check reports an unsettled pose
    extend_steps=250000,                           # +500 ps per extension
    # Up to 2 chained extensions: 1 ns base -> 1.5 ns -> 2 ns, then the node is left for review.
    # 05_cv_equil_extend.namd chains via RESTART_IN (ext2 resumes from ext1's
    # restart, not the base hold's), so each extension continues the previous one.
    max_extensions=2,
    window_ps=500.0,
    ps_per_frame=10.0,                             # dcdfreq 5000 @ 2 fs
    lig_min_k=5.0,                                 # ligand restraint during minimize (kcal/mol/A^2)
    min_stage1_k=50.0,                             # 03 stage-1 constraintScaling (backbone)
    ncpus=4,
)


def sh(cmd, env=None, log=None, dry=False):
    """Run a command (optionally tee to a log). In dry mode, print and skip."""
    pretty = " ".join(str(c) for c in cmd)
    if dry:
        print(f"   [dry] {pretty}" + (f"   > {log}" if log else ""))
        return 0
    print(f"   $ {pretty}" + (f"   > {log}" if log else ""))
    full_env = {**os.environ, **(env or {})}
    if log:
        with open(log, "w") as fh:
            r = subprocess.run(cmd, env=full_env, stdout=fh, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, env=full_env)
    return r.returncode


def his_patch_resids(config: dict) -> list[int]:
    """Return prep.his_patch_resids; exit with a clear message when it is missing or null.

    HIS protonation has no default: the config must list the residue IDs to patch
    as HSE, or [] to keep every HIS as HSD.
    """
    resids = (config.get("prep") or {}).get("his_patch_resids")
    if resids is None:
        sys.exit("ERROR: prep.his_patch_resids is missing or null in the config. List the HIS "
                 "residue IDs to patch as HSE (neutral epsilon), or [] to keep every HIS as "
                 "HSD. HIS protonation has no default.")
    if not isinstance(resids, list) or not all(isinstance(r, int) for r in resids):
        sys.exit(f"ERROR: prep.his_patch_resids must be a list of residue IDs, got {resids!r}")
    return resids


class Driver:
    def __init__(self, path_root: Path, config: dict, cfg_path: Path, dry: bool):
        self.proj = resolve_project_root()
        self.path_root = (self.proj / path_root).resolve()
        self.config = config
        self.his_resids = his_patch_resids(config)
        self.cfg_path = (self.proj / cfg_path).resolve()
        self.dry = dry
        self.smwst = self.path_root / "SMwST"
        self.struct_dir = self.smwst / "inputs" / "nodes"          # build products + cveq output
        self.graft_dir = self.smwst / "inputs" / "structures"      # grafted node PDBs (build input)
        self.toppar = self.smwst / "inputs" / "toppar"
        self.apo_structs = self.path_root / "Node_Selection" / "selected_nodes" / "structures"
        self.script_dir = self.proj / "scripts" / "SMwST" / "prep"
        self.log_dir = self.smwst / "logs" / "prep_propagation"
        self.num_nodes = int(config["smwst"]["num_images"])
        p = config.get("prep", {}).get("propagation", {})
        self.S = {**DEFAULTS, **p}
        if not dry:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        # ligand
        lig = config["ligand"]
        self.lig_resname = lig["resname"]
        self.lig_topology = (self.proj / lig["topology"]).resolve()

    # ---- path helpers ------------------------------------------------------
    def label(self, i):
        return f"node_{i:02d}"

    def apo_pdb(self, i):
        """Apo protein-only structure for node i (endpoints have special names)."""
        if i == 0:
            return self.apo_structs / "endpoint_A_start.pdb"
        if i == self.num_nodes - 1:
            return self.apo_structs / "endpoint_B_end.pdb"
        return self.apo_structs / f"node_{i:02d}.pdb"

    def relaxed_coor(self, i):
        """Final hold coordinates of node i (prefer an extended hold if present)."""
        ext = self.struct_dir / f"{self.label(i)}_cveq_ext.coor"
        base = self.struct_dir / f"{self.label(i)}_cveq.coor"
        return ext if ext.exists() else base

    def node_psf(self, i):
        return self.struct_dir / f"{self.label(i)}_ion.psf"

    def is_seed(self, i):
        return i == self.num_nodes - 1

    # ---- shared env --------------------------------------------------------
    def base_env(self, i):
        return {
            "TOPPAR_DIR": str(self.toppar),
            "STRUCT_DIR": str(self.struct_dir),
            "NODE_IDX": str(i),
            "LIGAND_ENABLED": "true",
            "LIGAND_TOPOLOGY": str(self.lig_topology),
            "LIGAND_TOPPAR": str(self.lig_topology),
        }

    # ---- per-node stages ---------------------------------------------------
    def graft(self, i):
        """Graft node i's ligand from node i+1's relaxed complex."""
        out = self.graft_dir / f"{self.label(i)}.pdb"
        src_psf = self.node_psf(i + 1)
        src_coor = self.relaxed_coor(i + 1)
        print(f"   graft: {self.apo_pdb(i).name}  <- ligand from {src_coor.name}")
        if self.dry:
            print(f"   [dry] graft_ligand_from_complex -> {out}")
            return
        self.graft_dir.mkdir(parents=True, exist_ok=True)
        qc = graft_ligand_from_complex(self.apo_pdb(i), src_psf, src_coor, out, self.config)
        print(f"   graft QC: CORE-align RMSD {qc['core_align_rmsd']:.2f} A, "
              f"{qc['n_ligand_atoms']} ligand atoms")

    def require_seed_build(self, i):
        """The seed is not grafted or rebuilt here: check that 01_run_build_all.sh built it."""
        names = [f"{self.label(i)}_ion.psf", f"{self.label(i)}_ion.pdb",
                 f"{self.label(i)}_constraints.pdb"]
        print(f"   seed: no graft, no build (keeps {self.label(i)}.pdb from 00_stage_nodes.py "
              f"--graft-ligand and the 01_run_build_all.sh build)")
        if self.dry:
            return
        missing = [n for n in names if not (self.struct_dir / n).exists()]
        if missing:
            sys.exit(f"ERROR: seed {self.label(i)} build products missing in {self.struct_dir}: "
                     f"{', '.join(missing)}. Run 01_run_build_all.sh first.")

    def build(self, i):
        """VMD psfgen + solvate + ionize for node i (reuses existing global box)."""
        box = self.struct_dir / "box_dimensions.dat"
        if not box.exists() and not self.dry:
            sys.exit(f"ERROR: {box} missing. Propagation reuses the global box from "
                     "01_run_build_all.sh; run that first.")
        env = {
            "NODE_DIR": str(self.graft_dir),
            "OUTPUT_DIR": str(self.struct_dir),
            "TOPPAR_DIR": str(self.toppar),
            "NUM_NODES": str(self.num_nodes),
            "PAD": str(self.config.get("prep", {}).get("solvate_padding", 15.0)),
            "ION_CONC": str(self.config.get("prep", {}).get("ion_concentration", 0.15)),
            "HIS_RESIDS": " ".join(str(r) for r in self.his_resids),
            "LIGAND_ENABLED": "true",
            "LIGAND_TOPOLOGY": str(self.lig_topology),
        }
        log = self.log_dir / f"{self.label(i)}_build.log"
        rc = sh([VMD, "-dispdev", "text", "-e", str(self.script_dir / "01_build_psf_solvate.tcl"),
                 "-args", str(i)], env=env, log=log, dry=self.dry)
        if rc != 0 or (not self.dry and not self.node_psf(i).exists()):
            sys.exit(f"ERROR: build failed for {self.label(i)} (see {log})")

    def make_min_constraints(self, i):
        """Combined backbone+ligand constraints PDB for the minimize step.

        The build's node_NN_constraints.pdb already has backbone B=1.0 (others 0)
        and the same atom order as node_NN_ion.pdb (03's consRef). Only the
        B-factor column of the ligand heavy-atom lines is edited in place (text), so the atom
        count/order/format is byte-identical to consRef (NAMD assigns constraint
        springs by atom index).
        Ligand B = lig_min_k/min_stage1_k, so at stage-1 constraintScaling the
        ligand feels ~lig_min_k kcal/mol/A^2 (light), ramping down with the backbone.
        """
        out = self.struct_dir / f"{self.label(i)}_min_constraints.pdb"
        lig_b = self.S["lig_min_k"] / self.S["min_stage1_k"]
        if self.dry:
            print(f"   [dry] write combined min-constraints -> {out} (ligand B={lig_b:.3f})")
            return out
        backbone = self.struct_dir / f"{self.label(i)}_constraints.pdb"
        # MDAnalysis only to identify ligand-heavy atom indices (in file order);
        # the actual write is text-preserving.
        u = mda.Universe(str(backbone))
        lig_idx = {int(a.index) for a in
                   u.select_atoms(f"resname {self.lig_resname} and not name H*")}
        if not lig_idx:
            sys.exit(f"ERROR: no ligand ({self.lig_resname}) heavy atoms in {backbone}; "
                     "cannot build min-constraints.")
        bstr = f"{lig_b:6.2f}"  # PDB tempFactor field, cols 61-66
        atom_i = -1
        with open(out, "w") as fh:
            for ln in backbone.read_text().splitlines(keepends=True):
                if ln.startswith(("ATOM", "HETATM")):
                    atom_i += 1
                    if atom_i in lig_idx:
                        ln = ln[:60] + bstr + ln[66:]
                fh.write(ln)
        return out

    def _lig_colvars_env(self):
        """Zero-force monitor ligand colvars, if present (read by 05 / 05_ext)."""
        f = self.smwst / "inputs" / "colvars_ligand_restraint.conf"
        return {"LIGAND_COLVARS_CONF": str(f)} if f.exists() else {}

    def minimize(self, i, min_conskfile):
        env = {**self.base_env(i),
               "MIN_STEPS1": str(self.S["min_steps"][0]),
               "MIN_STEPS2": str(self.S["min_steps"][1]),
               "MIN_STEPS3": str(self.S["min_steps"][2]),
               "MIN_CONSKFILE": str(min_conskfile)}
        self._namd(i, "03_minimize.namd", env, "minimize")
        self._require(i, "minimize", [f"{self.label(i)}_min.coor"])

    def equilibrate(self, i):
        # EQUIL_CV_RESTRAIN holds the path CVs throughout the backbone release, so the
        # node enters 05 already on target.
        env = {**self.base_env(i), "EQUIL_CV_RESTRAIN": "true"}
        for k, v in zip(("EQ_STEPS1", "EQ_STEPS2", "EQ_STEPS3", "EQ_STEPS4", "EQ_STEPS5"),
                        self.S["eq_steps"]):
            env[k] = str(v)
        self._namd(i, "04_equilibrate.namd", env, "equilibrate")
        # 05 reads node_NN_eq.{coor,vel,xsc}; require all three.
        self._require(i, "equilibrate",
                      [f"{self.label(i)}_eq.coor", f"{self.label(i)}_eq.vel",
                       f"{self.label(i)}_eq.xsc"])

    def cv_equil_hold(self, i):
        # Free ligand: do NOT emit node_NN_ligand_constraints.pdb, so 05 runs unrestrained.
        env = {**self.base_env(i), "CVEQ_STEPS": str(self.S["cveq_steps"]),
               **self._lig_colvars_env()}
        self._namd(i, "05_cv_equil.namd", env, "cv_equil")
        self._require(i, "cv_equil",
                      [f"{self.label(i)}_cveq.coor", f"{self.label(i)}_cveq.dcd"])

    def extend_hold(self, i, n_ext):
        # n_ext-th +extend_steps continuation. ext1 resumes from the 1 ns hold
        # (RESTART_IN=cveq, FIRST_STEP=cveq_steps); ext2+ CHAIN from the previous
        # extension (RESTART_IN=cveq_ext, FIRST_STEP advanced by each prior
        # extension). All write node_NN_cveq_ext.* (the latest extension's output).
        first_step = self.S["cveq_steps"] + (n_ext - 1) * self.S["extend_steps"]
        restart_in = "cveq" if n_ext == 1 else "cveq_ext"
        env = {**self.base_env(i), "CVEQ_STEPS": str(self.S["extend_steps"]),
               "FIRST_STEP": str(first_step), "RESTART_IN": restart_in,
               **self._lig_colvars_env()}
        self._namd(i, "05_cv_equil_extend.namd", env, "cv_equil_extend")
        self._require(i, "cv_equil_extend",
                      [f"{self.label(i)}_cveq_ext.coor", f"{self.label(i)}_cveq_ext.dcd"])

    def _require(self, i, stage, names):
        """Verify expected output files exist after a stage. This check, not the
        NAMD return code, decides whether the stage passed."""
        if self.dry:
            return
        for n in names:
            p = self.struct_dir / n
            if not p.exists():
                sys.exit(f"ERROR: {stage} for {self.label(i)} produced no {n} "
                         f"(check {self.log_dir / f'{self.label(i)}_{stage}.log'}).")

    def _namd(self, i, namd_file, env, tag):
        log = self.log_dir / f"{self.label(i)}_{tag}.log"
        rc = sh([NAMD, f"+p{self.S['ncpus']}", "+setcpuaffinity", "+devices", "0",
                 str(self.script_dir / namd_file)], env=env, log=log, dry=self.dry)
        if rc != 0 and not self.dry:
            # A nonzero return code is only noted; the _require() check after each
            # stage is the gate.
            print(f"   (note: {tag} returned {rc}; verifying output files)")

    def basin_check(self, i, include_ext=False, window_ps=None):
        # include_ext=False on the initial check so a stale _cveq_ext.dcd from a
        # prior partial run can't pollute the window; True only after extend_hold.
        dcds = [self.struct_dir / f"{self.label(i)}_cveq.dcd"]
        ext = self.struct_dir / f"{self.label(i)}_cveq_ext.dcd"
        if include_ext and (ext.exists() or self.dry):
            dcds.append(ext)
        cmd = [PYTHON, str(self.script_dir / "basin_check.py"),
               "--psf", str(self.node_psf(i)), "--config", str(self.cfg_path)]
        for d in dcds:
            cmd += ["--dcd", str(d)]
        cmd += ["--node-index", str(i), "--num-nodes", str(self.num_nodes),
                "--window-ps", str(window_ps or self.S["window_ps"]),
                "--ps-per-frame", str(self.S["ps_per_frame"]),
                "--json", str(self.log_dir / f"{self.label(i)}_basin.json")]
        if self.dry:
            print(f"   [dry] {' '.join(str(c) for c in cmd)}")
            return "PASS"
        rc = subprocess.run(cmd).returncode
        if rc == 2:
            raise RuntimeError(f"basin_check.py could not run for {self.label(i)} (exit 2: "
                               "bad arguments or ligand.basin_check config); see the message above")
        return "PASS" if rc == 0 else "FAIL"

    # ---- node orchestration ------------------------------------------------
    def already_done(self, i):
        """Skip a node only if it genuinely PASSED before (relaxed coor on disk AND
        basin JSON verdict PASS). A prior FAIL JSON must NOT count as done."""
        coor = self.relaxed_coor(i)
        jpath = self.log_dir / f"{self.label(i)}_basin.json"
        if not coor.exists() or not jpath.exists():
            return False
        try:
            return json.loads(jpath.read_text()).get("VERDICT") == "PASS"
        except Exception:
            return False

    def process_node(self, i):
        print(f"\n===== node {i:02d} =====")
        if self.already_done(i):
            print("   already complete (relaxed coor + basin PASS on disk) -- skipping")
            return True
        if self.is_seed(i):
            self.require_seed_build(i)
        else:
            self.graft(i)
            self.build(i)
        mck = self.make_min_constraints(i)
        self.minimize(i, mck)
        self.equilibrate(i)
        self.cv_equil_hold(i)
        verdict = self.basin_check(i, include_ext=False)
        n_ext = 0
        while verdict == "FAIL" and n_ext < self.S["max_extensions"]:
            # A failed trap-site check (C4) stops the chain. A failed settling check (C1)
            # or anchor check (C3) extends the hold.
            j = json.loads((self.log_dir / f"{self.label(i)}_basin.json").read_text()) if not self.dry else {}
            wrong_basin = (not self.dry) and not j.get("C4_trap_site", {}).get("pass", True)
            if wrong_basin:
                print(f"   pose check (C4, trap-site contact) failed at node {i:02d}: the ligand "
                      "pose is not stable -- stopping the chain. Check this node's pose before continuing.")
                return False
            n_ext += 1
            print(f"   not-settled (extendable): extending hold (+{self.S['extend_steps']} steps), "
                  f"attempt {n_ext}/{self.S['max_extensions']}")
            self.extend_hold(i, n_ext)
            verdict = self.basin_check(i, include_ext=True)
        if verdict != "PASS":
            print(f"   node {i:02d} did not settle after {n_ext} extensions -- stopping for review.")
            return False
        print(f"   node {i:02d} PASS")
        return True

    def run(self, start, stop):
        seed = self.num_nodes - 1
        if not 0 <= stop <= start <= seed:
            sys.exit(f"ERROR: need 0 <= stop <= start <= {seed} (got start={start}, stop={stop}).")
        if start == seed:
            print(f"seed: node {seed:02d} (seed) prepared first, without graft and build")
        else:
            # seed sanity: the last node (the seed) is reused as-is
            print(f"seed: node {seed:02d} (seed) reused from existing cv_equil "
                  f"({self.relaxed_coor(seed).name})")
            if not self.dry and not self.relaxed_coor(seed).exists():
                sys.exit(f"ERROR: seed relaxed coords {self.relaxed_coor(seed)} not found "
                         f"(prepare it with --start {seed}).")
        for i in range(start, stop - 1, -1):
            if not self.process_node(i):
                sys.exit(f"Stopped at node {i:02d}. Resolve before resuming.")
        print(f"\nAll requested nodes complete. {self.num_nodes} seeds ready for free-ligand SMwST.")


def main():
    ap = argparse.ArgumentParser(description="Serial propagation prep driver (holo SMwST)")
    ap.add_argument("--path-root", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--start", type=int, default=None,
                    help="first node (default: num_images-2; num_images-1 prepares the seed "
                         "first, without graft and build)")
    ap.add_argument("--stop", type=int, default=0, help="last node (default 0)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config = load_config(args.config)
    drv = Driver(args.path_root, config, args.config, args.dry_run)
    start = args.start if args.start is not None else drv.num_nodes - 2
    drv.run(start, args.stop)


if __name__ == "__main__":
    main()
