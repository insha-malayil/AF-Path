"""MBAR analysis helpers for per-image umbrella sampling along the converged string.

Consumes the per-window production DCD outputs from setup_us.py (one run per
window with rmsd-to-spline-image harmonic bias at k_prod), computes per-state
reduced potentials, and invokes pymbar to get free-energy estimates with
analytical uncertainties.

Workflow:
    1. Read per-window DCD via MDAnalysis.
    2. For each frame x from window k, compute rmsd(x, image_l) for every
       spline image l. Stacking the frames of all windows gives the
       (N_total × n_images) "rmsd matrix".
    3. Reduced potential: u_kn[l, n] = β · (1/2) · k_prod · rmsd²(x_n, image_l).
    4. pymbar.MBAR gives f_k (per-state free energies) + analytical uncertainty.
    5. PMF(α) = f_k plotted against arc length α_k.

"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import MDAnalysis as mda
import yaml

from af_path.utils.kabsch import kabsch_align

__all__ = [
    "R_GAS_KCAL_PER_MOL_K",
    "load_us_manifest",
    "load_spline_ca",
    "load_arc_lengths",
    "dcd_frame_counts",
    "compute_rmsd_matrix_for_window",
    "compute_full_rmsd_matrix",
    "build_reduced_potentials",
    "run_mbar",
    "write_pmf",
]

# Gas constant in kcal/mol/K (for converting k_B T at temperature)
R_GAS_KCAL_PER_MOL_K = 0.00198720425864083


def load_us_manifest(case_dir: Path) -> dict:
    """Read <case_dir>/us_production/MANIFEST.yaml and return the manifest dict.

    Raises FileNotFoundError with a clear message pointing at setup_us.py if
    the manifest is missing.
    """
    us_dir = case_dir / "us_production"
    manifest_path = us_dir / "MANIFEST.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"US MANIFEST not found: {manifest_path}\n"
            f"Run setup_us.py for this case first."
        )
    return yaml.safe_load(manifest_path.read_text())


def load_spline_ca(
    spline_dir: Path,
    n_images: int,
    selection: str = "name CA",
    pdb_paths: list | None = None,
) -> np.ndarray:
    """Load all N spline image Cα positions into a single (N, n_ca, 3) array.

    Spline PDBs are written by spline_images.py: Cα-only (one atom per residue),
    all aligned to a common reference.

    If `pdb_paths` is provided, those exact paths are loaded (in order).
    Otherwise it loads `spline_dir / image_NNN_ca.pdb`.
    """
    ca_arrays = []
    for i in range(n_images):
        if pdb_paths is not None:
            pdb = pdb_paths[i]
        else:
            pdb = spline_dir / f"image_{i:03d}_ca.pdb"
        u = mda.Universe(str(pdb))
        ca_arrays.append(u.select_atoms(selection).positions.copy())
    return np.array(ca_arrays)


def dcd_frame_counts(us_dir: Path, window_indices: Sequence[int]) -> list[int]:
    """Frame count of each window's `image_NNN_us.dcd`, in `window_indices` order.

    Used as part of the rmsd-cache key, so a cached rmsd matrix is invalidated
    when a window gains frames.
    """
    from MDAnalysis.lib.formats.libdcd import DCDFile

    counts = []
    for k in window_indices:
        dcd = Path(us_dir) / f"image_{k:03d}_us.dcd"
        if not dcd.exists():
            raise FileNotFoundError(f"missing DCD for window {k}: {dcd}")
        with DCDFile(str(dcd)) as f:
            counts.append(int(f.n_frames))
    return counts


def load_arc_lengths(spline_dir: Path) -> np.ndarray | None:
    """Read `spline_dir / arc_length.csv` (column `arc_length_angstrom`, one row
    per spline image). Returns None if the file is missing."""
    import csv

    arc_csv = Path(spline_dir) / "arc_length.csv"
    if not arc_csv.exists():
        return None
    with open(arc_csv) as fh:
        return np.array([float(r["arc_length_angstrom"]) for r in csv.DictReader(fh)])


def frame_window(equil_ns: float, frames_per_ns: int, burnin_ns: float | None = None,
                 max_ns: float | None = None) -> tuple[int, int | None]:
    """(burn_in_frames, max_frames) of every window: the first ``burnin_ns`` (default
    ``equil_ns``, the MANIFEST equilibration time) are discarded and frames up to
    ``max_ns`` of each window are used (None = all frames)."""
    burn_in_frames = int((equil_ns if burnin_ns is None else burnin_ns) * frames_per_ns)
    max_frames = None if max_ns is None else int(max_ns * frames_per_ns)
    if max_frames is not None and max_frames <= burn_in_frames:
        raise ValueError(f"max_ns ({max_ns}) leaves no frames after the "
                         f"{burn_in_frames / frames_per_ns:g} ns burn-in")
    return burn_in_frames, max_frames


def compute_rmsd_matrix_for_window(
    dcd_path: str,
    psf_path: str,
    spline_ca: np.ndarray,
    burn_in_frames: int,
    ca_selection: str | None = None,
    max_frames: int | None = None,
) -> np.ndarray:
    """For a single window's DCD, compute the rmsd of each kept frame's Cα
    to every spline image.

    `ca_selection` defaults to residues 1..n_ca, where n_ca is the number of
    Cα atoms in each spline image (one per residue). Frames after `max_frames`
    (counted from the start of the window) are not read; None = all frames.

    Returns
    -------
    rmsd_kl : np.ndarray, shape (n_frames_kept, n_spline_images)
        rmsd_kl[n, l] = Kabsch-aligned Cα RMSD of frame n to spline image l.
    """
    if ca_selection is None:
        ca_selection = f"protein and name CA and resid 1-{spline_ca.shape[1]}"
    u = mda.Universe(psf_path, dcd_path)
    ca = u.select_atoms(ca_selection)
    if len(ca) != spline_ca.shape[1]:
        raise ValueError(
            f"CA count mismatch: universe has {len(ca)} CA, "
            f"spline images have {spline_ca.shape[1]}"
        )

    n_frames_total = len(u.trajectory)
    if max_frames is not None:
        n_frames_total = min(n_frames_total, max_frames)
    if burn_in_frames >= n_frames_total:
        raise ValueError(
            f"burn_in_frames ({burn_in_frames}) >= total frames ({n_frames_total})"
        )
    n_images = spline_ca.shape[0]
    rmsd_kl = np.zeros((n_frames_total - burn_in_frames, n_images))

    for n_kept, ts in enumerate(u.trajectory[burn_in_frames:n_frames_total]):
        x = ca.positions
        for l in range(n_images):
            aligned = kabsch_align(x, spline_ca[l])
            diff = aligned - spline_ca[l]
            rmsd_kl[n_kept, l] = float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))
    return rmsd_kl


def compute_full_rmsd_matrix(
    manifest: dict,
    us_dir: Path,
    spline_ca: np.ndarray,
    burn_in_frames: int,
    ca_selection: str | None = None,
    subsample: bool = False,
    max_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Compute rmsd matrix across windows and build an `N_k` that's tightly
    aligned with the stacked sample order for MBAR. Windows are the manifest
    images in ascending index order.

    Parameters
    ----------
    ca_selection : Cα selection for the trajectories; None = residues 1..n_ca
        (see compute_rmsd_matrix_for_window).
    subsample : if True, use pymbar's statistical-inefficiency detection on
        the biased coord (rmsd to own image) of each window to keep only
        decorrelated samples. Correct uncertainty reporting requires this.
        Default False so the runtime cost is explicit.
    max_frames : use only the first `max_frames` of every window (None = all).

    Returns
    -------
    rmsd_all : np.ndarray, shape (n_samples_total, n_images_sampled)
        stacked (possibly subsampled) rmsd values, windows concatenated in
        ascending window order.
    N_k : np.ndarray, shape (n_windows,)
        samples per window, order-matched to rmsd_all blocks. Use alongside
        `states_used` below when passing to pymbar.
    states_used : list of int
        the window indices that contributed samples, in the same order as
        N_k blocks. The pymbar u_kn passed to MBAR should index states by
        THIS list, not by the raw manifest key.
    """
    images = manifest["images"]

    rmsd_chunks: list[np.ndarray] = []
    N_k_list: list[int] = []
    states_used: list[int] = []

    for k in sorted(int(i) for i in images.keys()):
        img_info = images[k]
        dcd = us_dir / f"image_{k:03d}_us.dcd"
        if not dcd.exists():
            raise FileNotFoundError(f"missing DCD for window {k}: {dcd}")
        rmsd_kl = compute_rmsd_matrix_for_window(
            dcd_path=str(dcd),
            psf_path=img_info["node_psf"],
            spline_ca=spline_ca,
            burn_in_frames=burn_in_frames,
            ca_selection=ca_selection,
            max_frames=max_frames,
        )

        if subsample:
            from pymbar.timeseries import statistical_inefficiency, subsample_correlated_data
            # Use rmsd to own image as the decorrelation-timescale proxy
            col_for_k = min(k, rmsd_kl.shape[1] - 1)
            g = statistical_inefficiency(rmsd_kl[:, col_for_k])
            keep = subsample_correlated_data(rmsd_kl[:, col_for_k], g=g)
            rmsd_kl = rmsd_kl[keep, :]

        rmsd_chunks.append(rmsd_kl)
        N_k_list.append(rmsd_kl.shape[0])
        states_used.append(k)

    rmsd_all = np.vstack(rmsd_chunks)
    N_k = np.asarray(N_k_list, dtype=int)
    assert np.all(N_k > 0), f"states without samples: {np.where(N_k == 0)[0].tolist()}"
    return rmsd_all, N_k, states_used


def build_reduced_potentials(
    rmsd_all: np.ndarray,
    N_k: np.ndarray,
    k_prod: float,
    temperature: float = 300.0,
) -> np.ndarray:
    """Build the K × N_total reduced-potential matrix for MBAR.

    u_kn[l, n] = β · (1/2) · k_prod · rmsd²(x_n, image_l)

    where x_n is sample n (stacked across all windows in the order of
    rmsd_all) and image_l is spline image l. pymbar's MBAR takes this
    2D form with an accompanying N_k array giving the count of samples
    per source state.
    """
    kT = R_GAS_KCAL_PER_MOL_K * temperature  # kcal/mol
    beta = 1.0 / kT
    # rmsd_all is (n_samples, n_images); u_kn is (n_images, n_samples)
    # reduced potential is (1/2) k r²
    u_kn = 0.5 * k_prod * rmsd_all.T ** 2 * beta
    return u_kn


def run_mbar(
    u_kn: np.ndarray,
    N_k: np.ndarray,
    solver_protocol: str = "robust",
) -> tuple[np.ndarray, np.ndarray]:
    """Call pymbar MBAR and return (f_k, df_k).

    f_k[k] is the reduced free energy of state k (up to additive constant);
    df_k[k] is the analytical uncertainty. Both arrays length K = n_states.
    """
    from pymbar import MBAR

    mbar = MBAR(u_kn, N_k, solver_protocol=solver_protocol)
    # compute_free_energy_differences returns a dict-like result in pymbar 4.x
    result = mbar.compute_free_energy_differences()
    # Free energies relative to state 0:
    # Delta_f[i, j] = f_j - f_i, so f_k = Delta_f[0, k]
    f_k = result["Delta_f"][0, :]
    df_k = result["dDelta_f"][0, :]
    return f_k, df_k


def write_pmf(
    arc_lengths: np.ndarray,
    f_k: np.ndarray,
    df_k: np.ndarray,
    out_dir: Path,
    temperature: float = 300.0,
    extra_meta: dict | None = None,
) -> dict:
    """Write PMF outputs: pmf.csv, mbar_results.yaml, pmf.png.

    Converts pymbar's reduced (β·ΔF) to physical kcal/mol by multiplying by kT.
    Returns dict summary suitable for stdout + logs.
    """
    import csv

    kT = R_GAS_KCAL_PER_MOL_K * temperature
    pmf_kcal = f_k * kT
    dpmf_kcal = df_k * kT

    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    with open(out_dir / "pmf.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "arc_length_A", "f_k_reduced", "df_k_reduced",
                    "pmf_kcal_per_mol", "dpmf_kcal_per_mol"])
        for i, (alpha, fk, dfk, pk, dpk) in enumerate(zip(arc_lengths, f_k, df_k, pmf_kcal, dpmf_kcal)):
            w.writerow([i, f"{alpha:.6f}", f"{fk:.6f}", f"{dfk:.6f}",
                        f"{pk:.6f}", f"{dpk:.6f}"])

    # YAML summary. df_k[0] is 0 by pymbar convention (f_k is Delta_f[0, :]),
    # so df_k[-1] already IS the propagated uncertainty of f_{N-1} - f_0.
    # No additional quadrature needed.
    dG_reduced = float(f_k[-1] - f_k[0])
    dG_kcal = float(pmf_kcal[-1] - pmf_kcal[0])
    dG_err_kcal = float(dpmf_kcal[-1])
    barrier_idx = int(np.argmax(pmf_kcal))
    barrier_height = float(pmf_kcal[barrier_idx] - pmf_kcal[0])
    summary = {
        "n_states": int(len(f_k)),
        "temperature_K": float(temperature),
        "kT_kcal_per_mol": float(kT),
        "deltaG_reduced": dG_reduced,
        "deltaG_kcal_per_mol": dG_kcal,
        "deltaG_uncertainty_kcal_per_mol": dG_err_kcal,
        "barrier_image_idx": barrier_idx,
        "barrier_height_kcal_per_mol": barrier_height,
    }
    if extra_meta:
        summary.update(extra_meta)

    # Plot (a plot failure is recorded in the summary, so it must come before the YAML)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        # Plot against progress coordinate ∈ [0, 1] = arc_length / arc_length[-1].
        progress = np.asarray(arc_lengths, dtype=float)
        progress = progress / max(progress[-1], 1e-12)
        ax.errorbar(progress, pmf_kcal, yerr=dpmf_kcal, fmt="o-", capsize=2,
                    color="tab:blue", markersize=3)
        ax.set_xlabel(r"progress coordinate $\alpha$  (0 = endpoint A, 1 = endpoint B)")
        ax.set_ylabel("PMF (kcal/mol)")
        ax.set_title(f"PMF along the path (MBAR): ΔG = {dG_kcal:.2f} ± {dG_err_kcal:.2f} kcal/mol")
        fig.tight_layout()
        fig.savefig(out_dir / "pmf.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        summary["plot_error"] = str(e)

    with open(out_dir / "mbar_results.yaml", "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False)

    return summary
