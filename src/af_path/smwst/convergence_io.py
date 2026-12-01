"""Data loading for the SMwST convergence metric.

Reads string targets, swarm endpoints and node coordinates from SMwST run directories.
The Cα-coordinate loader caches its array as an ``.npy`` file under
``<run>/SMwST/analysis/string_convergence/`` (revalidated against the iteration count).
Loaders take a ``path_root`` (any run root, relative to the repo root or absolute).
"""
from __future__ import annotations
import csv
import functools
import json
import re
from pathlib import Path

import numpy as np

from af_path.smwst.io import parse_swarm_cvs
from af_path.utils.config import resolve_project_root


class CoreJsonRequired(ValueError):
    """Raised when the CORE residue JSON is needed but was not given."""


CORE_JSON_HELP = (
    "the CORE residue set is needed (Cartesian CORE-Calpha alignment) but no core_json was "
    "given: pass the JSON with the 'core_residues' spans, e.g. string_convergence.py "
    "--core-json <file> (the AdK example provides "
    "examples/adk/inputs/cv_definitions/core_domain_residues.json)"
)


@functools.lru_cache(maxsize=None)
def project_root() -> Path:
    """Repo root (directory holding pyproject.toml), looked up on first use.

    Lazy so that importing this module does not require a repo checkout.
    """
    return resolve_project_root()


def _repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


def load_core_resids(core_json: str | Path | None = None) -> list[int]:
    """Return the sorted CORE residue IDs from ``core_json`` (1-based, inclusive spans).

    ``core_json`` is a JSON file with a ``core_residues`` list of [start, end] spans;
    a relative path is resolved against the repo root. There is no default: None
    raises :class:`CoreJsonRequired`.
    """
    if core_json is None:
        raise CoreJsonRequired(CORE_JSON_HELP)
    cfg = json.loads(_repo_path(core_json).read_text())
    resids: list[int] = []
    for a, b in cfg["core_residues"]:
        resids.extend(range(a, b + 1))
    return sorted(resids)


# --- iteration list + checkpoint ---

def list_complete_iters(results: Path) -> list[int]:
    """Completed iteration indices: 0..last_completed_iter, each with node_00/equil.coor."""
    ckpt = json.loads((results / "checkpoint.json").read_text())
    last = int(ckpt["last_completed_iter"])
    out = []
    for it in range(last + 1):
        if (results / f"iter_{it:03d}" / "node_00" / "equil.coor").exists():
            out.append(it)
    return out


# --- Cartesian Ca cache + CORE-Kabsch alignment ---

def core_align(mobile_ca: np.ndarray, ref_ca: np.ndarray, core_idx: np.ndarray) -> np.ndarray:
    """Kabsch-superpose mobile onto ref using only CORE indices; apply to all CA."""
    from MDAnalysis.analysis.align import rotation_matrix
    m_core = mobile_ca[core_idx]
    r_core = ref_ca[core_idx]
    m_com = m_core.mean(axis=0)
    r_com = r_core.mean(axis=0)
    R, _ = rotation_matrix(m_core - m_com, r_core - r_com)
    return (mobile_ca - m_com) @ R.T + r_com


def _core_indices(ref_resids: np.ndarray, core_resids: np.ndarray) -> np.ndarray:
    """Indices into the CA array for each CORE resid; clear error if any are absent."""
    ref_resids = np.asarray(ref_resids)
    missing = sorted(set(np.asarray(core_resids).tolist()) - set(ref_resids.tolist()))
    if missing:
        raise ValueError(f"CORE resids absent from PSF CA selection: {missing}")
    return np.array([np.where(ref_resids == r)[0][0] for r in core_resids])


CA_SELECTION = "protein and name CA"
_NODE_PSF = re.compile(r"node_(\d+)_ion\.psf")


def _count_node_psfs(nodes: Path) -> int:
    """Number of node_MM_ion.psf topologies in a node directory."""
    return sum(1 for f in Path(nodes).glob("node_*_ion.psf") if _NODE_PSF.fullmatch(f.name))


def _load_ca_cache(res: Path, nodes_fn, rebuild: bool, core_json, n_node: int | None,
                   ca_selection: str) -> np.ndarray:
    """Body of load_ca_cache_root.

    ``res`` is the SMwST results dir; ``nodes_fn()`` returns the node-topology dir and is
    called only when the cache has to be built.
    """
    import MDAnalysis as _mda
    cache = res.parent.parent / "analysis" / "string_convergence" / "ca_cache.npy"
    iters = list_complete_iters(res)
    if cache.exists() and not rebuild:
        arr = np.load(cache)
        if arr.shape[0] == len(iters) and (n_node is None or arr.shape[1] == n_node):
            return arr
        # stale cache (run grew since it was written): fall through to rebuild
    core_resids = np.array(load_core_resids(core_json))
    nodes = Path(nodes_fn())
    if n_node is None:
        n_node = _count_node_psfs(nodes)
        if n_node == 0:
            raise FileNotFoundError(f"no node_MM_ion.psf under {nodes}")
    ref_u = _mda.Universe(str(nodes / "node_00_ion.psf"))
    ref_u.load_new(str(res / f"iter_{iters[0]:03d}/node_00/equil.coor"), format="NAMDBIN")
    ref_ca_ag = ref_u.select_atoms(ca_selection)
    ref_resids = ref_ca_ag.resids
    ref_ca = ref_ca_ag.positions.copy()
    core_idx = _core_indices(ref_resids, core_resids)
    n_ca = ref_ca.shape[0]
    arr = np.empty((len(iters), n_node, n_ca, 3), dtype=np.float32)
    universes = [_mda.Universe(str(nodes / f"node_{n:02d}_ion.psf")) for n in range(n_node)]
    for ti, it in enumerate(iters):
        for n in range(n_node):
            coor = res / f"iter_{it:03d}/node_{n:02d}/equil.coor"
            universes[n].load_new(str(coor), format="NAMDBIN")
            ca = universes[n].select_atoms(ca_selection).positions
            arr[ti, n] = core_align(ca, ref_ca, core_idx)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    return arr


def load_ca_cache_root(path_root, rebuild: bool = False, core_json: str | Path | None = None,
                       n_node: int | None = None, ca_selection: str = CA_SELECTION) -> np.ndarray:
    """Return (n_iter, n_node, n_ca, 3) CORE-aligned CA coordinates for any run root.

    Reads <root>/SMwST/results/smwst (iter_NNN/node_MM/equil.coor) and the node
    topologies <root>/SMwST/inputs/nodes/node_MM_ion.psf. Reference CA frame = node_00
    at the first completed iter. Cached under
    <root>/SMwST/analysis/string_convergence/ca_cache.npy, revalidated against the
    completed-iteration count (and against ``n_node`` when it is given). ``n_node``
    defaults to the number of node_MM_ion.psf files; ``ca_selection`` is the
    MDAnalysis selection of the aligned atoms. ``core_json`` names the CORE residue set
    used for the alignment (relative paths resolve against the repo root); it is needed
    only when the cache is missing or stale and has to be (re)built, and
    :class:`CoreJsonRequired` is raised if it is then None.
    """
    return _load_ca_cache(smwst_results_root(path_root), lambda: smwst_nodes_root(path_root),
                          rebuild, core_json, n_node, ca_selection)


# --- path-root loaders for the run-length-invariant metric ---
# These read the per-iteration string targets (iter_NNN/string_NNN.csv), which every SMwST
# run writes whatever its CVs or ligand state, plus the swarm endpoints. They need no
# CV recomputation from coordinates. They take a `path_root`
# (e.g. "results/<system>/<state>/<path>", relative to the repo root or absolute).

def resolve_root(path_root) -> Path:
    """Absolute path to a run root; accepts repo-relative or absolute input."""
    return _repo_path(path_root)


def smwst_results_root(path_root) -> Path:
    """SMwST results directory (iter_NNN/, checkpoint.json) under a run root."""
    return resolve_root(path_root) / "SMwST/results/smwst"


def smwst_nodes_root(path_root) -> Path:
    """SMwST node-topology directory (node_MM_ion.psf) under a run root."""
    return resolve_root(path_root) / "SMwST/inputs/nodes"


def list_iter_indices(path_root) -> list[int]:
    """Sorted iteration indices that have a string_*.csv, from the run root."""
    root = smwst_results_root(path_root)
    files = root.glob("iter_*/string_*.csv")
    its = sorted({int(f.parent.name.split("_")[1]) for f in files})
    if not its:
        raise FileNotFoundError(f"no iter_*/string_*.csv under {root}")
    return its


def total_iters_run(path_root) -> int:
    """Total completed iterations the run reached (checkpoint last_completed_iter + 1),
    falling back to the number of string files if no checkpoint is present."""
    ckpt = smwst_results_root(path_root) / "checkpoint.json"
    if ckpt.exists():
        try:
            return int(json.loads(ckpt.read_text())["last_completed_iter"]) + 1
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    return len(list_iter_indices(path_root))


def detect_cv_columns(csv_path: Path) -> list[str]:
    """The CV column names of a string_*.csv (every column except 'node'), in file order."""
    header = Path(csv_path).read_text().splitlines()[0]
    cols = [c.strip() for c in header.split(",") if c.strip() and c.strip() != "node"]
    if not cols:
        raise ValueError(f"{csv_path}: no CV columns found in header {header!r}")
    return cols


def load_string_targets(path_root):
    """Return ((n_iter, n_node, n_cv) string-target series, [CV names]).

    Reads iter_NNN/string_NNN.csv (the reparametrized image positions) for every completed
    iteration, ordered by iteration index, with the CV columns auto-detected from the
    header. Works for any CV set (e.g. angles, PCA components, RMSD-to-reference), apo or holo.
    """
    root = smwst_results_root(path_root)
    its = list_iter_indices(path_root)
    first = sorted((root / f"iter_{its[0]:03d}").glob("string_*.csv"))[0]
    cols = detect_cv_columns(first)
    series = []
    for it in its:
        f = sorted((root / f"iter_{it:03d}").glob("string_*.csv"))[0]
        rows = {}
        for r in csv.DictReader(f.open()):
            rows[int(r["node"])] = tuple(float(r[c]) for c in cols)
        series.append([rows[n] for n in sorted(rows)])
    return np.asarray(series, float), cols


def load_launch_strings(path_root):
    """(n_iter, n_node, n_cv) swarm LAUNCH-point string per iteration.

    The driver writes iter_N/string_N.csv after the string update (smoothing +
    reparametrization), so the swarm at
    iteration N was launched from the string produced at iteration N-1. Hence the launch
    point for iter N is the post-update string of iter N-1; for iter 0 it is the initial
    string (SMwST/inputs/initial_string_*_nodes.csv). Aligned with load_string_targets /
    load_swarm_means iteration order. Used by orthogonal_drift_series so the drift
    v = swarm_mean - launch_point is the true SMwST update vector, NOT the post-update
    smoothing/reparametrization residual (≈0) that subtracting the same-iter string gives.
    """
    targets, cols = load_string_targets(path_root)
    launch = np.empty_like(targets)
    launch[1:] = targets[:-1]
    init = sorted((resolve_root(path_root) / "SMwST/inputs").glob("initial_string_*_nodes.csv"))
    if init:
        rows = {}
        for r in csv.DictReader(init[0].open()):
            rows[int(r["node"])] = tuple(float(r[c]) for c in cols)
        launch[0] = np.asarray([rows[n] for n in sorted(rows)], float)
    else:
        launch[0] = targets[0]          # no initial file: drift[0] is small (one point)
    return launch


def string_node_count(path_root) -> int:
    """Number of nodes in the run's string: distinct 'node' values of the first string_*.csv."""
    root = smwst_results_root(path_root)
    its = list_iter_indices(path_root)
    first = sorted((root / f"iter_{its[0]:03d}").glob("string_*.csv"))[0]
    with first.open() as fh:
        n = len({int(r["node"]) for r in csv.DictReader(fh)})
    if n == 0:
        raise ValueError(f"{first}: no node rows")
    return n


def load_swarm_means(path_root, n_node: int | None = None):
    """(n_iter, n_node, n_cv) mean swarm CV endpoint per node per iteration.

    ``n_node`` defaults to the number of nodes in the run's string
    (:func:`string_node_count`).
    Endpoints (0, n_node-1) and any node whose swarm_cvs.dat is absent are left as nan
    (the orthogonal-drift metric ignores them via nan-aware aggregation). Iteration order
    and the number of CVs match load_string_targets.
    """
    root = smwst_results_root(path_root)
    its = list_iter_indices(path_root)
    first = sorted((root / f"iter_{its[0]:03d}").glob("string_*.csv"))[0]
    n_cv = len(detect_cv_columns(first))
    if n_node is None:
        n_node = string_node_count(path_root)
    means = np.full((len(its), n_node, n_cv), np.nan)
    for ti, it in enumerate(its):
        for n in range(n_node):
            f = root / f"iter_{it:03d}/node_{n:02d}/swarm_cvs.dat"
            if f.exists():
                arr = parse_swarm_cvs(f)
                if arr.size:
                    means[ti, n] = arr.mean(axis=0)
    return means


def load_swarm_std_root(path_root, n_node: int | None = None,
                        max_iter: int | None = None) -> np.ndarray:
    """Typical interior-node swarm std per CV (median over interior nodes & iters), by root.

    ``max_iter`` restricts it to the first ``max_iter`` iterations (None = all).
    ``n_node`` defaults to the number of nodes in the run's string
    (:func:`string_node_count`).
    """
    root = smwst_results_root(path_root)
    its = list_iter_indices(path_root)[:max_iter]
    if n_node is None:
        n_node = string_node_count(path_root)
    stds = []
    for it in its:
        for n in range(1, n_node - 1):
            f = root / f"iter_{it:03d}/node_{n:02d}/swarm_cvs.dat"
            if f.exists():
                arr = parse_swarm_cvs(f)
                if arr.size:
                    stds.append(arr.std(axis=0))
    if not stds:
        raise RuntimeError(f"No swarm_cvs.dat under {root}; cannot compute swarm std")
    return np.median(np.asarray(stds), axis=0)
