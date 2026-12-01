#!/usr/bin/env python
"""Convergence analysis for an SMwST string run.

Reads the string history and swarm CVs from one or more run directories and writes
convergence figures and a summary table (string displacement, orthogonal swarm drift,
and the iteration at which the string stops moving). The metrics do not depend on how
long the run is:

  1. string-displacement decay   d(n) = RMS‖M_W(n) - M_W(n-Δ)‖   (native CV units)
  2. orthogonal swarm drift       ‖v⊥(n)‖ from swarm_cvs.dat, with the swarm noise floor σ₀
  3. flatness onset t*            directedness ratio (reported onset) + sign-flip test (check)
  4. residual band at t*          stationary wander, vs σ₀ and ½ node spacing (quality only)
  + an optional Cartesian CORE-Cα check, which sets the onset when the CVs are degenerate.

The onset is re-detected on truncated copies of the run (the invariance table) to show
that it does not move with run length. A distance-to-final-string curve is also drawn
for reference; it depends on run length and never feeds the onset.

Per run it writes string_convergence_<label>.yaml and node_cv_status_<label>.csv; for
all runs together it writes cross_path_table.yaml and the figures.

Usage:
  python scripts/SMwST/string_convergence.py --roots <run_dir> [<run_dir> ...] \\
      --out-dir <out_dir> [--max-iter <run_dir>=N] [--core-json <core_residues.json>] \\
      [--cartesian <run_dir>] [--degenerate-cv <run_dir>]

Cartesian CORE-Calpha check: --cartesian ROOT (repeatable) turns it on for ROOT. It reads
the node coordinates and topologies under ROOT/SMwST and caches the aligned Calpha array
in ROOT/SMwST/analysis/string_convergence/ca_cache.npy. --degenerate-cv ROOT (repeatable)
marks ROOT's CVs as degenerate (e.g. two nearly collinear RMSD-to-endpoint CVs): the
Cartesian check is then run and its onset is reported. Roots named by neither flag use
CV space only.

--core-json (the CORE residue spans for the Cartesian CORE-Calpha alignment) is needed
when a Calpha cache has to be (re)built; for a degenerate-CV root, whose onset comes from
the Cartesian check, the run stops with an error without it.
Relative --roots, --out-dir, --core-json, --cartesian and --degenerate-cv resolve against
the repo root.
"""
from __future__ import annotations
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

from af_path.smwst import convergence as cv
from af_path.smwst import convergence_io as cio

COMMON_LENGTH = 100   # standardize the run-length-DEPENDENT companion curve to this many iters


def _system_and_name(root: str) -> tuple[str, str]:
    """("apo" | "holo" | "", last path component) of a run root."""
    parts = Path(root).parts
    return next((p for p in parts if p in ("apo", "holo")), ""), parts[-1]


def _label(root: str) -> str:
    system, name = _system_and_name(root)
    return f"{system}_{name}" if system else name


def _record_onset(series: np.ndarray, window: int, onset_W: int):
    """Directedness onset (the reported onset) on a CV series (standard k/√W cut)."""
    X = cv.interior_state(series, window=window)
    return cv.onset_directedness(X, W=onset_W)


def _onsets_on_truncations(series: np.ndarray, window: int, onset_W: int,
                           truncs: list[int]) -> dict:
    """Re-detect the reported onset on truncated runs (run-length invariance check)."""
    out = {}
    for T in truncs:
        if T < 45 or T > series.shape[0]:
            continue
        out[T] = {"directedness": _record_onset(series[:T], window, onset_W)}
    return out


def analyze_root(root: str, window: int = 10, lag: int = 5, onset_W: int = 20,
                 max_iter: int | None = None, core_json: str | Path | None = None,
                 cartesian: bool = False, degenerate_cv: bool = False) -> dict:
    """The run-length-invariant convergence metrics for one run root (native CV units).

      (1) string-displacement decay        d(n) = RMS‖M_W(n) − M_W(n−lag)‖
      (2) orthogonal swarm drift           ‖v⊥(n)‖ (swarm mean − launch point), σ₀ floor
      (3) onset t*                         directedness ratio (reported) + sign-flip (check)
      (+) Cartesian CORE-Cα check if `cartesian` (it sets the onset if `degenerate_cv`);
          distance-to-final reference curve.

    `max_iter` truncates every loaded time series -- and the swarm floor σ₀ and
    total_iters_run -- to the first `max_iter` iterations, e.g. to compare paths over a
    common number of iterations (None = full run). Because the onset is run-length
    invariant, t* is unchanged by capping; only run-length-dependent tail quantities
    (strict_all_node_onset, residual_band) reflect the shorter horizon.

    `core_json` is the CORE residue JSON for the Cartesian check; it is read only when
    the Calpha cache must be (re)built. Without it, a missing/stale cache makes the
    Cartesian check unavailable, which is an error for a degenerate-CV root.

    `cartesian` runs the Cartesian CORE-Cα check on this root; `degenerate_cv` marks its
    CVs as degenerate, so the Cartesian check is run and its onset is reported.
    """
    cartesian = bool(cartesian or degenerate_cv)

    cv_series, cv_names = cio.load_string_targets(root)        # (n_iter, n_node, n_cv)
    cv_series = cv_series[:max_iter]
    n_iter = cv_series.shape[0]
    total_iters = cio.total_iters_run(root)
    if max_iter is not None:
        total_iters = min(total_iters, max_iter)

    # (1) string-displacement decay
    disp = cv.string_displacement_series(cv_series, window=window, lag=lag)

    # (2) orthogonal swarm drift. Drift = swarm mean − launch point (prev-iter post-update
    # string; initial string for iter 0) = the true SMwST update vector. σ₀ = swarm floor.
    try:
        swarm_means = cio.load_swarm_means(root, n_node=cv_series.shape[1])[:max_iter]
        launch = cio.load_launch_strings(root)[:max_iter]
        drift = cv.orthogonal_drift_series(launch, swarm_means, window=window)
    except Exception as exc:
        drift = np.full(n_iter, np.nan)
        warnings.warn(f"{root}: orthogonal drift unavailable ({exc})")
    try:
        swarm_std = cio.load_swarm_std_root(root, n_node=cv_series.shape[1], max_iter=max_iter)
        sigma0 = cv.swarm_floor_prediction(swarm_std, n_eff_swarm=cv.N_EFF_SWARM_DEFAULT)
    except Exception:
        sigma0 = float("nan")

    # Run-length-dependent reference curve: perp drift vs the final-iteration string, over
    # the first COMMON_LENGTH iterations (so all paths' curves are comparable). Shown for
    # reference only; it is not used for the onset.
    comp_L = min(COMMON_LENGTH, n_iter)
    dist_to_final = cv.perp_drift_series(cv_series[:comp_L], window=window)

    # (3) objective flatness onset t*: directedness ratio (reported); sign-flip alongside.
    X = cv.interior_state(cv_series, window=window)
    onset_record = cv.onset_directedness(X, W=onset_W)                # standard k/√W cut
    onset_sf = cv.onset_signflip(X, W=onset_W)
    truncs = [n_iter - 20, n_iter - 10, n_iter]
    invariance = _onsets_on_truncations(cv_series, window, onset_W, truncs)

    # (4) residual band at t* (physical wander; quality only)
    band = cv.residual_band(cv_series, onset_record if onset_record is not None else 0, window=window)

    # (5) PER-(node, CV) classification, the granular detail: each interior node's each CV is
    # "converged" (clean onset), "in_floor" (no clean onset but jittering at the noise floor),
    # or "drifting" (genuinely still directed; a flag). strict = last converged node-CV.
    nc_onsets, nc_status = cv.node_cv_status(cv_series, window=window, onset_W=onset_W)
    conv = nc_onsets[1:-1][nc_onsets[1:-1] >= 0]
    strict_onset = int(conv.max()) if conv.size else None
    int_status = nc_status[1:-1].ravel()
    status_counts = {s: int(np.sum(int_status == s)) for s in ("converged", "in_floor", "drifting")}

    result = {
        "label": _label(root), "root": root, "cv_names": cv_names,
        "n_iter_analyzed": int(n_iter), "total_iters_run": int(total_iters),
        "onset_directedness": onset_record,
        "onset_signflip": onset_sf,
        "onset_of_record": onset_record,
        "strict_all_node_onset": strict_onset,
        "node_status_counts": status_counts,
        "node_cv_onsets": nc_onsets.tolist(),
        "node_cv_status": nc_status.tolist(),
        "invariance_table": {str(k): v for k, v in invariance.items()},
        "sigma0_floor": float(sigma0),
        "residual_band": band,
        "disp_series": disp.tolist(),
        "drift_series": drift.tolist(),
        "companion_dist_to_final": dist_to_final.tolist(),
        "companion_length": int(comp_L),
    }

    # Cartesian CORE-Cα check (reads the Cα cache under this root).
    cart = {"available": False}
    if cartesian:
        try:
            ca = cio.load_ca_cache_root(root, core_json=core_json,
                                        n_node=cv_series.shape[1])[:max_iter]  # (n_iter, n_node, n_ca, 3)
            ca_flat = ca.reshape(ca.shape[0], ca.shape[1], -1)
            cart_disp = cv.string_displacement_series(ca_flat, window=window, lag=lag)
            onset_cart = _record_onset(ca_flat, window, onset_W)
            cart = {
                "available": True,
                "is_arbiter": bool(degenerate_cv),
                "onset_directedness": onset_cart,
                "onset_signflip": cv.onset_signflip(cv.interior_state(ca_flat, window=window),
                                                    W=onset_W),
                "disp_series_angstrom": cart_disp.tolist(),
            }
        except cio.CoreJsonRequired as exc:
            if degenerate_cv:
                # this root's onset comes from the Cartesian check, so a missing core JSON is an error
                raise SystemExit(f"ERROR: {root}: {exc}") from exc
            cart = {"available": False, "error": str(exc)}
        except Exception as exc:
            cart = {"available": False, "error": str(exc)}
    result["cartesian"] = cart

    # Reported onset (onset_of_record) + US averaging window. For a degenerate-CV root,
    # the Cartesian onset is used.
    governing = onset_record
    if cart.get("is_arbiter") and cart.get("onset_directedness") is not None:
        governing = cart["onset_directedness"]
        result["onset_of_record"] = governing
        result["onset_source"] = "cartesian (degenerate CV)"
    else:
        result["onset_source"] = "cv-directedness"
    margin = 10
    if governing is not None:
        result["us_averaging_window"] = [int(min(governing + margin, n_iter - 1)), int(n_iter - 1)]
    else:
        result["us_averaging_window"] = None
    return result


def _write_node_cv_csv(r: dict, out_dir: Path) -> None:
    """Per-path node×CV table: per CV its onset iteration and status
    (converged / in_floor / drifting / endpoint). onset = -1 unless converged."""
    cvn = r["cv_names"]
    onsets, status = r["node_cv_onsets"], r["node_cv_status"]
    cols = []
    for c in cvn:
        cols += [f"{c}_onset", f"{c}_status"]
    lines = ["node," + ",".join(cols)]
    for i, (orow, srow) in enumerate(zip(onsets, status)):
        cells = []
        for o, s in zip(orow, srow):
            cells += [str(int(o)), str(s)]
        lines.append(f"{i}," + ",".join(cells))
    (Path(out_dir) / f"node_cv_status_{r['label']}.csv").write_text("\n".join(lines) + "\n")


def write_summary(results: list[dict], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        slim = {k: v for k, v in r.items()
                if k not in ("disp_series", "drift_series", "companion_dist_to_final",
                             "node_cv_onsets", "node_cv_status")}
        if "cartesian" in slim and isinstance(slim["cartesian"], dict):
            slim["cartesian"] = {k: v for k, v in slim["cartesian"].items()
                                 if k != "disp_series_angstrom"}
        (out_dir / f"string_convergence_{r['label']}.yaml").write_text(
            yaml.safe_dump(slim, sort_keys=False))
        _write_node_cv_csv(r, out_dir)
    table = [{
        "label": r["label"],
        "onset_of_record": r["onset_of_record"],
        "onset_source": r.get("onset_source"),
        "onset_directedness_cv": r["onset_directedness"],
        "onset_signflip_cv": r["onset_signflip"],
        "strict_all_node_onset": r["strict_all_node_onset"],
        "node_status_counts": r["node_status_counts"],
        "total_iters_run": r["total_iters_run"],
        "us_averaging_window": r["us_averaging_window"],
        "invariance_table": r["invariance_table"],
    } for r in results]
    (out_dir / "cross_path_table.yaml").write_text(yaml.safe_dump(table, sort_keys=False))


def _parse_root_flags(values: list[str], roots: list[str], flag: str) -> set:
    """Repeatable ROOT options -> {resolved root path}; each ROOT must be an analyzed root."""
    known = {cio.resolve_root(r) for r in roots}
    out = set()
    for value in values:
        key = cio.resolve_root(value)
        if key not in known:
            raise ValueError(f"{flag} root {value!r} is not one of the analyzed --roots")
        out.add(key)
    return out


def _parse_max_iter(values: list[str], roots: list[str]) -> dict:
    """`--max-iter ROOT=N` entries -> {resolved root path: N}; each ROOT must be an analyzed root."""
    known = {cio.resolve_root(r) for r in roots}
    caps = {}
    for value in values:
        root, sep, n = value.rpartition("=")
        if not sep or not root or not n.isdigit() or int(n) < 1:
            raise ValueError(f"--max-iter expects ROOT=N with N a positive integer, got {value!r}")
        key = cio.resolve_root(root)
        if key not in known:
            raise ValueError(f"--max-iter root {root!r} is not one of the analyzed --roots")
        caps[key] = int(n)
    return caps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", required=True,
                        help="run roots (repo-relative or absolute)")
    parser.add_argument("--window", type=int, default=10, help="trailing running-mean window")
    parser.add_argument("--lag", type=int, default=5, help="string-displacement lag Δ")
    parser.add_argument("--onset-window", type=int, default=20, help="local onset-detector window W")
    parser.add_argument("--max-iter", action="append", default=[], metavar="ROOT=N",
                        help="number of iterations of ROOT analyzed (repeatable; default: all)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="output directory (repo-relative or absolute)")
    parser.add_argument("--core-json", type=Path, default=None,
                        help="CORE residue JSON ('core_residues' spans) for the Cartesian "
                             "CORE-Calpha check (repo-relative or absolute); needed when a Calpha "
                             "cache must be built, e.g. examples/adk/inputs/cv_definitions/"
                             "core_domain_residues.json")
    parser.add_argument("--cartesian", action="append", default=[], metavar="ROOT",
                        help="run the Cartesian CORE-Calpha check on ROOT, one of --roots "
                             "(repeatable). Roots named neither here nor in --degenerate-cv "
                             "are analyzed in CV space only")
    parser.add_argument("--degenerate-cv", action="append", default=[], metavar="ROOT",
                        help="ROOT's CVs are degenerate: run the Cartesian check on it and "
                             "report the Cartesian onset (repeatable; needs --core-json "
                             "unless the Calpha cache exists)")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")
    try:
        caps = _parse_max_iter(args.max_iter, args.roots)
        cart_roots = _parse_root_flags(args.cartesian, args.roots, "--cartesian")
        degen_roots = _parse_root_flags(args.degenerate_cv, args.roots, "--degenerate-cv")
    except ValueError as exc:
        parser.error(str(exc))

    out_dir = cio.resolve_root(args.out_dir)
    core_json = cio.resolve_root(args.core_json) if args.core_json is not None else None
    if core_json is not None and not core_json.is_file():
        parser.error(f"--core-json not found: {core_json}")
    results = []
    for r in args.roots:
        key = cio.resolve_root(r)
        results.append(analyze_root(
            r, args.window, args.lag, args.onset_window, max_iter=caps.get(key),
            core_json=core_json,
            cartesian=key in cart_roots or key in degen_roots,
            degenerate_cv=key in degen_roots))
    write_summary(results, out_dir)
    if not args.no_figures:
        from af_path.smwst import convergence_figs
        convergence_figs.make_all(results, out_dir)
    for r in results:
        inv = r["invariance_table"]
        inv_dr = "/".join(str((v or {}).get("directedness")) for v in inv.values())
        sc = r["node_status_counts"]
        print(f"{r['label']}: t*={r['onset_of_record']} ({r.get('onset_source')})  "
              f"[directedness {r['onset_directedness']}, sign-flip {r['onset_signflip']}; "
              f"invariance {inv_dr}]  strict-all-node t*={r['strict_all_node_onset']}  "
              f"nodes: {sc['converged']} converged / {sc['in_floor']} in-floor / "
              f"{sc['drifting']} drifting  iters={r['total_iters_run']}  US={r['us_averaging_window']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
