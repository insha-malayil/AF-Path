#!/usr/bin/env python3
"""Per-node pose check for the holo propagation prep: is the ligand pose settled
and stable?

Called by propagation_prep.py after each node's CV-restrained hold (05) to decide
whether the node passes, needs a longer hold, or must stop the chain.

The check requires the pose to have stopped moving and to be in the expected place.
Each node seeds the next one in the serial propagation chain, so the chain stops if
the ligand pose is not stable.

What the gate needs to know about the system (the ``ligand.basin_check`` block of the
path config, read with --config; every key is required):

  core_selection       protein Cα set every frame is aligned on
  ligand_heavy         ligand heavy atoms (pose RMSD and whole-ligand COM)
  ligand_groups
    anchor             ligand atoms that must stay held by >=1 anchor site
    trap               ligand atoms checked for persistent contact with the trap
                       site (C4)
    pocket             ligand atoms whose COM distance to the pocket COM is the
                       openness readout
  pocket_selection     protein atoms whose COM defines the pocket
  trap_site_selection  protein atoms of the trap site (C4)
  anchor_sites         label -> protein selection; the labels are the keys of
                       C3 site_bound_frac / best_site in the JSON
  thresholds           distance cuts, drift / trend tolerances, occupancy fractions
  openness_band        node-dependent band for the pocket distance (C4, C5)

Criteria, evaluated over the hold window (default: last 500 ps of the cv_equil
trajectory), protein-aligned on the core Cα:

  C1  ligand-pose plateau   [HARD]  the whole-ligand COM has stopped migrating
                                    (shift between window halves within
                                    max(floor, K * its own fluctuation)) AND the
                                    anchor group is settled: already bound, no longer
                                    trending, or tethered and not moving outward.
  C3  anchor                [HARD]  the anchor group is held by >=1 anchor site for
                                    >= a bound-fraction threshold. Two tiers: a tight
                                    contact (<salt_cut_A) at any node, OR a loose
                                    first-shell "tether" (<tether_cut_A, not trending
                                    outward) for nodes where the sites have receded
                                    out of contact range. A genuine bulk release FAILs.
  C4  trap-site contact     [HARD]  FAIL only if the trap group is persistently on
                                    the trap site (occupancy > trap_frac) AND the
                                    pocket group sits beyond the openness band. A
                                    transient contact does not fail.
  C5  openness              [ADVISORY] the pocket-group..pocket distance lies in the
                                    node-appropriate band. Warn, do not fail.

The labels are the keys of the JSON output; they are the same whatever the system.

Exit code 0 = PASS (all HARD criteria pass), 1 = FAIL, 2 = bad arguments or config.
Writes a JSON + prints a short verdict. Reads files only.

Usage:
  python scripts/SMwST/prep/basin_check.py --psf node_NN_ion.psf --dcd node_NN_cveq.dcd \\
      [--dcd node_NN_cveq_ext.dcd] --node-index NN --num-nodes <num_images> \\
      --config configs/<protein>/<variant>/<path>.yaml [--window-ps 500] [--json out.json]
"""
from __future__ import annotations
import argparse
import json
import sys
from numbers import Real
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align
from MDAnalysis.lib.distances import distance_array

from af_path.utils.config import load_config

# --- parameter set ----------------------------------------------------------
# Keys of the ligand.basin_check config block. Every one is required.
_THRESHOLD_KEYS = ("salt_cut_A", "tether_cut_A", "trap_cut_A", "com_drift_floor_A",
                   "com_drift_k", "anchor_trend_tol_A_per_ns", "anchor_bound_frac",
                   "trap_frac", "fallback_window_frac")
_GROUP_KEYS = ("anchor", "trap", "pocket")
_BAND_KEYS = ("node0_center_A", "last_node_center_A", "half_width_A")
_SECTION_KEYS = ("core_selection", "ligand_heavy", "ligand_groups", "pocket_selection",
                 "trap_site_selection", "anchor_sites", "thresholds", "openness_band")


def _exact_keys(block, keys: tuple, where: str) -> dict:
    """``block`` must be a mapping holding exactly ``keys``, none of them null."""
    if not isinstance(block, dict):
        raise ValueError(f"{where} must be a mapping with keys {list(keys)}, got {block!r}")
    missing = [k for k in keys if k not in block]
    unknown = [k for k in block if k not in keys]
    null = [k for k in keys if k in block and block[k] is None]
    if missing or unknown or null:
        raise ValueError(f"{where}: missing {missing}, unknown {unknown}, null {null} "
                         f"(REQUIRED when ligand.enabled is true; no defaults)")
    return block


def _selection(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty MDAnalysis selection string, got {value!r}")
    return value


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{where} must be a number, got {value!r}")
    return float(value)


def params_from_config(config: dict) -> dict:
    """Validate the ``ligand.basin_check`` block of a loaded path config.

    Every key is required and none may be null; unknown keys are rejected. Raises
    ValueError with the offending key.
    """
    lig = config.get("ligand") or {}
    if lig.get("enabled") is not True:
        raise ValueError("ligand.enabled is not true: the basin check is for holo (ligand) runs only")
    sec = _exact_keys(lig.get("basin_check"), _SECTION_KEYS, "ligand.basin_check")
    where = "ligand.basin_check"
    groups = _exact_keys(sec["ligand_groups"], _GROUP_KEYS, f"{where}.ligand_groups")
    thr = _exact_keys(sec["thresholds"], _THRESHOLD_KEYS, f"{where}.thresholds")
    band = _exact_keys(sec["openness_band"], _BAND_KEYS, f"{where}.openness_band")
    sites = sec["anchor_sites"]
    if not isinstance(sites, dict) or not sites:
        raise ValueError(f"{where}.anchor_sites must be a non-empty mapping label -> selection, got {sites!r}")
    return {
        "core_selection": _selection(sec["core_selection"], f"{where}.core_selection"),
        "ligand_heavy": _selection(sec["ligand_heavy"], f"{where}.ligand_heavy"),
        "ligand_groups": {k: _selection(groups[k], f"{where}.ligand_groups.{k}") for k in _GROUP_KEYS},
        "pocket_selection": _selection(sec["pocket_selection"], f"{where}.pocket_selection"),
        "trap_site_selection": _selection(sec["trap_site_selection"], f"{where}.trap_site_selection"),
        "anchor_sites": {str(k): _selection(v, f"{where}.anchor_sites.{k}") for k, v in sites.items()},
        "thresholds": {k: _number(thr[k], f"{where}.thresholds.{k}") for k in _THRESHOLD_KEYS},
        "openness_band": {k: _number(band[k], f"{where}.openness_band.{k}") for k in _BAND_KEYS},
    }


def load_params(config_path) -> dict:
    """Load a path config with af_path's loader and return its basin-check parameters."""
    return params_from_config(load_config(config_path))


def check_selections(u: mda.Universe, p: dict) -> None:
    """Every configured selection must match at least one atom."""
    sels = {"core_selection": p["core_selection"], "ligand_heavy": p["ligand_heavy"],
            "pocket_selection": p["pocket_selection"],
            "trap_site_selection": p["trap_site_selection"]}
    sels.update({f"ligand_groups.{k}": v for k, v in p["ligand_groups"].items()})
    sels.update({f"anchor_sites.{k}": v for k, v in p["anchor_sites"].items()})
    empty = [f"{k} ({v!r})" for k, v in sels.items() if u.select_atoms(v).n_atoms == 0]
    if empty:
        raise ValueError("ligand.basin_check selections match no atoms: " + "; ".join(empty))


def load(psf: Path, dcds: list[Path]) -> mda.Universe:
    return mda.Universe(str(psf), [str(d) for d in dcds])


def window_slice(u: mda.Universe, window_ps: float, ps_per_frame: float,
                 p: dict) -> slice:
    frac = p["thresholds"]["fallback_window_frac"]
    nfr = len(u.trajectory)
    nwin = int(round(window_ps / ps_per_frame)) if window_ps else 0
    if nwin <= 0 or nwin > nfr:
        nwin = max(1, int(nfr * frac))
    return slice(nfr - nwin, nfr)


def collect(u: mda.Universe, sl: slice, p: dict):
    """Per-frame metrics over the window, core-aligned to the window's first frame."""
    salt_cut = p["thresholds"]["salt_cut_A"]
    trap_cut = p["thresholds"]["trap_cut_A"]
    anchor_sites = p["anchor_sites"]
    # align in place; build a reference at the window start
    u.trajectory[sl.start]
    ref_u = mda.Merge(u.atoms)
    ref_u.atoms.positions = u.atoms.positions.copy()
    align.AlignTraj(u, ref_u, select=p["core_selection"], in_memory=True).run()

    lig = u.select_atoms(p["ligand_heavy"])
    pocket_grp = u.select_atoms(p["ligand_groups"]["pocket"])
    trap_grp = u.select_atoms(p["ligand_groups"]["trap"])
    anchor_grp = u.select_atoms(p["ligand_groups"]["anchor"])
    pocket = u.select_atoms(p["pocket_selection"])
    trap_site = u.select_atoms(p["trap_site_selection"])
    sites = {k: u.select_atoms(v) for k, v in anchor_sites.items()}

    lig0 = None
    rmsd, com, anchor_dist, anchored_cnt = [], [], [], []
    site_bound = {k: [] for k in anchor_sites}
    trap_contact, pocket_dist = [], []
    for i, ts in enumerate(u.trajectory[sl]):
        if lig0 is None:
            lig0 = lig.positions.copy()
        rmsd.append(np.sqrt(((lig.positions - lig0) ** 2).sum(1).mean()))
        com.append(lig.center_of_mass())
        nb = 0
        dmins = []
        for k, sel in sites.items():
            d = (distance_array(anchor_grp.positions, sel.positions).min()
                 if sel.n_atoms else np.inf)
            site_bound[k].append(bool(d < salt_cut))
            nb += int(d < salt_cut)
            dmins.append(d)
        anchored_cnt.append(nb)
        # nearest anchor-group atom <-> any anchor-site atom distance (over ALL anchor
        # sites): the re-anchoring signal for C1's anchor end. A negative trend = the
        # anchor group is still settling onto a site (equilibrating); a contact
        # re-orientation that the group COM hides.
        anchor_dist.append(float(min(dmins)))
        if trap_site.n_atoms and trap_grp.n_atoms:
            trap_contact.append(distance_array(trap_grp.positions, trap_site.positions).min() < trap_cut)
        else:
            trap_contact.append(False)
        pocket_dist.append(np.linalg.norm(pocket_grp.center_of_mass() - pocket.center_of_mass()))
    return {
        "rmsd": np.array(rmsd),
        "com": np.array(com),
        "anchor_dist": np.array(anchor_dist),
        "anchored_cnt": np.array(anchored_cnt, float),
        "site_bound_frac": {k: float(np.mean(site_bound[k])) for k in anchor_sites},
        "trap_site_frac": float(np.mean(trap_contact)),
        "pocket": np.array(pocket_dist),
    }


def openness_expectation(node_index: int, num_nodes: int,
                         band: dict) -> tuple[float, float]:
    """Linear node-appropriate pocket-group..pocket distance band (loose/advisory).
    The band center goes linearly from ``node0_center_A`` at node 0 to
    ``last_node_center_A`` at the last node, with a +-``half_width_A`` tolerance."""
    c0, c1, hw = band["node0_center_A"], band["last_node_center_A"], band["half_width_A"]
    frac = node_index / max(1, num_nodes - 1)        # 0 at node 0, 1 at the last node
    expected = c0 + (c1 - c0) * frac
    return expected - hw, expected + hw              # +-half-width tolerance band


def evaluate(m: dict, node_index: int, num_nodes: int, window_ps: float,
             ps_per_frame: float, p: dict) -> dict:
    thr = p["thresholds"]
    salt_cut, tether_cut = thr["salt_cut_A"], thr["tether_cut_A"]
    trend_tol, bound_frac = thr["anchor_trend_tol_A_per_ns"], thr["anchor_bound_frac"]
    rmsd = m["rmsd"]
    t = np.arange(len(rmsd)) * ps_per_frame / 1000.0  # ns
    # C1 plateau: drift of the mean pose compared with its equilibrium fluctuation.
    #   shift = displacement of the ligand COM mean between the window's two halves
    #   fluct = RMS fluctuation of that COM about its mean over the window
    # stationary iff shift <= max(floor, K*fluct). The anchor end is tested
    # separately (below). C1 passes only if both are settled; if the anchor end is
    # still drifting, propagation_prep.py extends the hold.
    def drift_test(comarr):
        n = len(comarr); h = max(1, n // 2)
        shift = float(np.linalg.norm(comarr[:h].mean(0) - comarr[h:].mean(0)))
        fluct = float(np.sqrt(((comarr - comarr.mean(0)) ** 2).sum(1).mean()))
        thr_a = max(thr["com_drift_floor_A"], thr["com_drift_k"] * fluct)
        return shift, fluct, thr_a, bool(shift < thr_a)

    w_shift, w_fluct, w_thr, w_ok = drift_test(m["com"])        # whole-ligand COM
    # Anchor end: uses the TREND of the nearest anchor-group..anchor-site distance.
    # The end is "settled" iff that distance is no longer trending (|slope| small)
    # OR is already in contact. A still-closing distance = not settled ->
    # propagation_prep.py extends the hold.
    adist = m["anchor_dist"]
    anchor_slope = float(np.polyfit(t, adist, 1)[0]) if len(adist) > 2 else 0.0  # A/ns
    recent = float(adist[-max(1, len(adist) // 5):].mean())
    bound_now = bool(recent < salt_cut)
    escaping = bool(anchor_slope > trend_tol)          # trending outward, toward bulk
    tether_now = bool(recent < tether_cut)             # loosely held (first shell)
    # Anchor end "settled" if in contact, no longer trending, OR loosely tethered to a
    # site and not trending outward (sites just past the contact cut). An anchor
    # group still traveling toward a site it has not reached, or drifting outward,
    # stays unsettled.
    p_ok = bool(bound_now or abs(anchor_slope) < trend_tol
                or (tether_now and not escaping))
    c1 = w_ok and p_ok
    slope = float(np.polyfit(t, rmsd, 1)[0]) if len(rmsd) > 2 else 0.0
    c1_note = None if c1 else (
        "anchor-end-still-settling" if not p_ok else "whole-ligand-still-drifting")
    # C3 anchor: the anchor group held by ANY one of the anchor sites.
    best_site_name = max(m["site_bound_frac"], key=m["site_bound_frac"].get)
    best_site = m["site_bound_frac"][best_site_name]
    c3_strict = bool(best_site >= bound_frac)                 # tight contact (<salt_cut)
    tether_frac = float(np.mean(adist < tether_cut))          # held within first shell
    c3_tethered = bool(tether_frac >= bound_frac and not escaping)
    c3 = bool(c3_strict or c3_tethered)
    c3_tier = ("contact" if c3_strict
               else ("tethered" if c3_tethered else "released"))
    # C4 trap-site contact: fails if the trap group stays on the trap site AND the
    # pocket group is out of its pocket
    lo, hi = openness_expectation(node_index, num_nodes, p["openness_band"])
    pocket_mean = float(m["pocket"].mean())
    trapped = (m["trap_site_frac"] > thr["trap_frac"]) and (pocket_mean > hi)
    c4 = not trapped
    # C5 openness (advisory)
    c5 = lo <= pocket_mean <= hi
    hard_pass = bool(c1 and c3 and c4)
    return {
        "node_index": node_index,
        "window_ps": window_ps,
        "n_frames": int(len(rmsd)),
        "C1_pose_plateau": {"pass": bool(c1), "note": c1_note,
                            "whole_ligand": {"pass": w_ok, "mean_shift_A": round(w_shift, 3),
                                             "fluct_A": round(w_fluct, 3),
                                             "threshold_A": round(w_thr, 3)},
                            "anchor_end": {"pass": p_ok,
                                           "anchor_slope_A_per_ns": round(anchor_slope, 2),
                                           "anchor_dist_final_A": round(float(adist[-1]), 2),
                                           "bound_now": bound_now,
                                           "tether_now": tether_now,
                                           "escaping": escaping},
                            "slope_A_per_ns_info": round(slope, 3),
                            "final_rmsd_A": round(float(rmsd[-1]), 2)},
        "C3_anchor": {"pass": bool(c3),
                      "tier": c3_tier,
                      "site_bound_frac": {k: round(v, 2) for k, v in m["site_bound_frac"].items()},
                      "best_site": best_site_name,
                      "best_site_frac": round(best_site, 2),
                      "tether_frac": round(tether_frac, 2),
                      "tether_cut_A": tether_cut,
                      "escaping": escaping,
                      "mean_anchored_count": round(float(m["anchored_cnt"].mean()), 2)},
        "C4_trap_site": {"pass": bool(c4), "trapped": bool(trapped),
                         "trap_site_occupancy": round(m["trap_site_frac"], 2),
                         "pocket_mean_A": round(pocket_mean, 1)},
        "C5_openness_advisory": {"pass": bool(c5),
                                 "pocket_mean_A": round(pocket_mean, 1),
                                 "expected_band_A": [round(lo, 1), round(hi, 1)]},
        "VERDICT": "PASS" if hard_pass else "FAIL",
    }


def main():
    ap = argparse.ArgumentParser(description="Ligand pose check for holo propagation prep")
    ap.add_argument("--psf", type=Path, required=True)
    ap.add_argument("--dcd", type=Path, action="append", required=True,
                    help="cv_equil DCD(s); pass --dcd repeatedly to stitch (e.g. cveq + cveq_ext)")
    ap.add_argument("--node-index", type=int, required=True)
    ap.add_argument("--num-nodes", type=int, required=True)
    ap.add_argument("--config", type=Path, required=True,
                    help="path config; selections and thresholds are read from its "
                         "ligand.basin_check block")
    ap.add_argument("--window-ps", type=float, default=500.0,
                    help="length of the hold window judged, from the end of the trajectory (ps)")
    ap.add_argument("--ps-per-frame", type=float, default=10.0,
                    help="DCD output interval of the hold (ps per frame)")
    ap.add_argument("--json", type=Path, default=None,
                    help="write the per-criterion results to this JSON file")
    args = ap.parse_args()

    import yaml
    try:
        p = load_params(args.config)
    except (ValueError, FileNotFoundError, yaml.YAMLError) as exc:
        print(f"ERROR: {args.config}: {exc}", file=sys.stderr)
        sys.exit(2)

    u = load(args.psf, args.dcd)
    try:
        check_selections(u, p)
    except ValueError as exc:
        print(f"ERROR: {args.config}: {exc}", file=sys.stderr)
        sys.exit(2)
    sl = window_slice(u, args.window_ps, args.ps_per_frame, p)
    m = collect(u, sl, p)
    res = evaluate(m, args.node_index, args.num_nodes, args.window_ps, args.ps_per_frame, p)

    print(f"=== basin_check node_{args.node_index:02d}  "
          f"({res['n_frames']} frames, last {args.window_ps:g} ps) ===")
    for key in ("C1_pose_plateau", "C3_anchor", "C4_trap_site", "C5_openness_advisory"):
        tag = "PASS" if res[key]["pass"] else ("warn" if key.endswith("advisory") else "FAIL")
        print(f"  [{tag:4s}] {key}: {res[key]}")
    print(f"  VERDICT (hard criteria): {res['VERDICT']}")

    if args.json:
        args.json.write_text(json.dumps(res, indent=2))
        print(f"  [written] {args.json}")
    sys.exit(0 if res["VERDICT"] == "PASS" else 1)


if __name__ == "__main__":
    main()
