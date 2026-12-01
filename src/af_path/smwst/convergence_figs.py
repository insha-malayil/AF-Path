"""Figures for the run-length-invariant SMwST convergence metric (headless Agg).

Per path: three stacked panels:
  (1) string-displacement d(n) vs iteration (native CV units), with the onset marked;
  (2) orthogonal swarm drift ‖v⊥(n)‖ vs iteration, with the σ₀ reference band;
  (3) the run-length-dependent distance-to-final companion curve.
Cross path: the onset t* per path with its truncation-invariance spread (the bars
are the min-to-max onset across truncations; flat bars = run-length invariant).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _invariance_spread(r: dict):
    """(min, max) directedness onset across the truncation table."""
    vals = [(_v or {}).get("directedness") for _v in r.get("invariance_table", {}).values()]
    vals = [v for v in vals if v is not None]
    return (min(vals), max(vals)) if vals else (None, None)


def _per_path(r: dict, out: Path) -> None:
    """Write the three-panel convergence figure for one path result ``r`` into ``out``."""
    disp = np.asarray(r.get("disp_series", []), float)
    drift = np.asarray(r.get("drift_series", []), float)
    comp = np.asarray(r.get("companion_dist_to_final", []), float)
    sig = r.get("sigma0_floor")
    onset = r.get("onset_of_record")
    cvn = r.get("cv_names", ["CV1", "CV2"])

    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(7, 8.4), sharex=False)

    # (1) invariant per-step string displacement (native CV units): flat bounded wander
    ax0.plot(disp, color="C0", label="string displacement, per-step (run-length invariant)")
    if onset is not None:
        ax0.axvline(onset, color="C3", label=f"onset t*={onset}")
    cv_label = "/".join(cvn)
    ax0.set_ylabel(f"d(n)  ({cv_label} units)")
    ax0.set_title(f"{r['label']}  ({cv_label})  t*={onset}, {r.get('onset_source','')}, "
                  f"{r.get('total_iters_run')} iters")
    ax0.legend(fontsize=7)

    # (2) orthogonal swarm drift + σ₀ floor band
    if np.any(np.isfinite(drift)):
        ax1.plot(drift, color="C1", label="orthogonal swarm drift ‖v⊥‖ (run-length invariant)")
    if sig and np.isfinite(sig):
        ax1.axhline(sig, ls="--", color="grey", label="σ₀ swarm floor")
        ax1.axhline(2 * sig, ls=":", color="grey", label="2σ₀")
    if onset is not None:
        ax1.axvline(onset, color="C3")
    ax1.set_ylabel("‖v⊥‖ (CV units)")
    ax1.legend(fontsize=7)

    # (3) run-length-dependent companion: distance-to-final over the first
    # r["companion_length"] iterations
    if np.any(np.isfinite(comp)):
        ax2.plot(comp, color="C4",
                 label=f"distance-to-final (run-length dependent; first {r.get('companion_length')} iters)")
    if onset is not None:
        ax2.axvline(onset, color="C3")
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("‖perp‖ to final (CV units)")
    ax2.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out / f"convergence_{r['label']}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _cross_path(results: list[dict], out: Path) -> None:
    """Write the cross-path onset summary (onset t* with truncation spread) into ``out``."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names, onsets, los, his = [], [], [], []
    for r in results:
        o = r.get("onset_of_record")
        names.append(r["label"])
        if o is None:
            onsets.append(np.nan); los.append(0.0); his.append(0.0)
            continue
        onsets.append(o)
        lo, hi = _invariance_spread(r)
        los.append(0.0 if lo is None else max(0.0, o - lo))
        his.append(0.0 if hi is None else max(0.0, hi - o))
    ax.errorbar(names, onsets, yerr=[los, his], fmt="o", capsize=4, color="C0")
    ax.set_ylabel("onset of record t*")
    ax.set_title("Cross-path onset (bars = truncation-invariance spread)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "cross_path_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_all(results: list[dict], out: Path) -> None:
    """Write one per-path figure for each result plus the cross-path summary into ``out``."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for r in results:
        _per_path(r, out)
    _cross_path(results, out)
