"""CV (collective variable) provider abstraction.

Defines a CVProvider interface and two implementations:
- StructureMetricsCVProvider: StructureAnalyzer metrics defined in a CV-definition
  JSON (distance, angle, dihedral, RMSD, composites)
- PCACVProvider: PCA on superimposed CA coordinates (PC1, PC2, ...)

The pipeline uses the CVProvider interface and remains CV-agnostic.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .kabsch import kabsch_align
from .logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class CVProvider(ABC):
    """Interface for computing collective variables from PDB structures."""

    @property
    @abstractmethod
    def cv_names(self) -> List[str]:
        """Ordered CV column names; the first two define the 2-D selection plane and plot axes."""
        ...

    @property
    @abstractmethod
    def residue_range(self) -> tuple[int, int]:
        """(residue_start, residue_end) for RMSD calculations in node voting."""
        ...

    @abstractmethod
    def compute_single(self, pdb_path: str) -> Dict[str, float]:
        """Compute CVs for a single PDB. Returns {cv_name: value, ...}."""
        ...

    @abstractmethod
    def compute_batch(self, pdb_files: List[str]) -> pd.DataFrame:
        """Compute CVs for a batch of PDBs. Returns DataFrame with PDB + CV columns."""
        ...

    def fit(self, pdb_files: List[str]) -> None:
        """Fit the CV model on a corpus (no-op for structure_metrics)."""

    @abstractmethod
    def axis_label(self, cv_name: str) -> str:
        """Human-readable axis label for plotting."""
        ...


# ---------------------------------------------------------------------------
# StructureMetricsCVProvider
# ---------------------------------------------------------------------------

class StructureMetricsCVProvider(CVProvider):
    """CV provider backed by af_path.utils.structure_analysis.StructureAnalyzer.

    Computes every metric defined in the structure_metrics_config JSON
    (filter_criteria + composite_metrics).
    """

    def __init__(self, structure_metrics_config: str) -> None:
        from .structure_analysis import load_filter_modes
        from .metrics import load_cv_names

        self._config_path = structure_metrics_config
        self._metrics_config = load_filter_modes(structure_metrics_config)
        self._cv_names = load_cv_names(structure_metrics_config)
        self._filter_criteria = self._metrics_config["filter_criteria"]
        self._basics = self._metrics_config["basics"]
        self._composite_metrics = self._metrics_config.get(
            "composite_metrics", None
        )

        full_index = self._basics.get("full_index", {})
        if "start" not in full_index or "end" not in full_index:
            raise ValueError(
                f"'basics.full_index.start/end' not found in "
                f"{structure_metrics_config}. Required for RMSD calculations."
            )
        self._residue_start = full_index["start"]
        self._residue_end = full_index["end"]

        logger.info(
            "StructureMetricsCVProvider: config=%s, CVs=%s",
            structure_metrics_config, self._cv_names,
        )

    @property
    def cv_names(self) -> List[str]:
        return self._cv_names

    @property
    def residue_range(self) -> tuple[int, int]:
        return (self._residue_start, self._residue_end)

    def compute_single(self, pdb_path: str) -> Dict[str, float]:
        from .metrics import compute_cv_values
        return compute_cv_values(pdb_path, self._config_path)

    def compute_batch(self, pdb_files: List[str]) -> pd.DataFrame:
        from .structure_analysis import StructureAnalyzer

        analyzer = StructureAnalyzer()
        results = analyzer.process_pdbs_parallel(
            pdb_files,
            self._filter_criteria,
            self._basics,
            plddt_threshold=0,
            composite_metrics=self._composite_metrics,
        )
        if not results:
            return pd.DataFrame()

        # Every StructureAnalyzer result already carries its "PDB" key
        return pd.DataFrame(list(results.values()))

    # Unit per geometric CV type, for plot axes. A CV whose type is absent or
    # unrecognized (composites, for instance) gets no unit.
    _AXIS_UNITS = {
        "distance": "Å", "rmsd": "Å", "all_atom_rmsd": "Å",
        "angle": "°", "dihedral": "°", "phi_angle": "°",
    }

    def axis_label(self, cv_name: str) -> str:
        cv_type = next(
            (c.get("type") for c in self._filter_criteria if c.get("name") == cv_name),
            None,
        )
        unit = self._AXIS_UNITS.get(cv_type)
        return f"{cv_name} ({unit})" if unit else cv_name


# ---------------------------------------------------------------------------
# Ca-coordinate helpers (module-level for joblib pickling)
# ---------------------------------------------------------------------------

def select_chain(model):
    """Chain "A" if the model has one, otherwise its first chain (None if empty)."""
    first = None
    for c in model:
        if c.id == "A":
            return c
        if first is None:
            first = c
    return first


def _read_chain_ca(pdb_path: str) -> Optional[Tuple[np.ndarray, List[float]]]:
    """CA coordinates and CA B-factors of chain A (or the first chain), in file order.

    Returns None if the file cannot be parsed or has no chain.
    """
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("s", pdb_path)
    except Exception:
        return None

    if len(structure) == 0:  # no MODEL / no atoms
        return None
    chain = select_chain(structure[0])
    if chain is None:
        return None

    ca_atoms = []
    bfactors = []
    for residue in chain:
        if "CA" in residue:
            ca_atoms.append(residue["CA"].get_vector().get_array())
            bfactors.append(residue["CA"].get_bfactor())
    return np.array(ca_atoms, dtype=np.float64), bfactors


def get_ca_coords(
    pdb_path: str, n_ca: Optional[int]
) -> Optional[np.ndarray]:
    """Extract (n_ca, 3) CA coordinates from chain A (or first chain).

    Returns None if the file cannot be parsed, has no chain, or (when n_ca is
    given) does not hold exactly n_ca CA atoms. n_ca=None accepts any count.
    """
    read = _read_chain_ca(pdb_path)
    if read is None:
        return None
    coords, _ = read
    if n_ca is not None and len(coords) != n_ca:
        return None
    return coords


def align_one_pdb(
    pdb_path: str, ref_coords: np.ndarray, n_ca: int
) -> Optional[np.ndarray]:
    """Load PDB, extract CA, superimpose, return flattened (n_ca*3,) vector."""
    coords = get_ca_coords(pdb_path, n_ca)
    if coords is None:
        return None
    aligned = kabsch_align(coords, ref_coords)
    return aligned.ravel()


def _align_with_plddt(
    pdb_path: str, ref_coords: np.ndarray, n_ca: int
) -> Optional[Tuple[np.ndarray, Optional[float]]]:
    """One parse: the superimposed flattened (n_ca*3,) CA vector and the mean CA
    B-factor (pLDDT). None if the PDB does not hold exactly n_ca CA atoms."""
    read = _read_chain_ca(pdb_path)
    if read is None:
        return None
    coords, bfactors = read
    if len(coords) != n_ca:
        return None
    plddt = float(np.mean(bfactors)) if bfactors else None
    return kabsch_align(coords, ref_coords).ravel(), plddt


# ---------------------------------------------------------------------------
# PCACVProvider
# ---------------------------------------------------------------------------

class PCACVProvider(CVProvider):
    """CV provider using PCA on superimposed CA coordinates.

    Requires a fitting step on a corpus of structures before projection.
    The PCA model is cached to disk for resume support; a cached model fitted
    against a different reference structure is rejected.
    """

    def __init__(
        self,
        reference_pdb: str,
        n_components: int = 2,
        n_ca: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self._reference_pdb = reference_pdb
        self._n_components = n_components
        self._cache_dir = cache_dir
        self._pca = None
        self._fitted = False

        # Reference CA coords; n_ca (if given) must match the reference's CA count
        ref_coords = get_ca_coords(reference_pdb, None)
        if ref_coords is None or len(ref_coords) == 0:
            raise ValueError(f"Could not read CA coordinates from reference_pdb {reference_pdb}")
        if n_ca and n_ca > 0 and ref_coords.shape[0] != n_ca:
            raise ValueError(
                f"pca n_ca={n_ca}, but reference_pdb {reference_pdb} has "
                f"{ref_coords.shape[0]} CA atoms"
            )
        self._ref_coords = ref_coords
        self._n_ca = ref_coords.shape[0]

        logger.info(
            "PCACVProvider: reference=%s, n_ca=%d, n_components=%d",
            reference_pdb, self._n_ca, self._n_components,
        )

        if cache_dir and self._try_load_cache():
            logger.info("Loaded cached PCA model from %s", cache_dir)

    @property
    def cv_names(self) -> List[str]:
        return [f"PC{i+1}" for i in range(self._n_components)]

    @property
    def residue_range(self) -> tuple[int, int]:
        return (1, self._n_ca)

    def _projection(self, vec: np.ndarray, plddt: Optional[float]) -> Dict[str, float]:
        """PC values for one aligned CA vector, plus pLDDT when available."""
        projected = self._pca.transform(vec.reshape(1, -1))[0]
        result = {f"PC{i+1}": float(projected[i]) for i in range(self._n_components)}
        if plddt is not None:
            result["plddt"] = plddt
        return result

    def compute_single(self, pdb_path: str) -> Dict[str, float]:
        if not self._fitted:
            raise RuntimeError(
                "PCA model not fitted. Call fit() or ensure cache exists."
            )
        aligned = _align_with_plddt(pdb_path, self._ref_coords, self._n_ca)
        if aligned is None:
            raise ValueError(
                f"Could not extract {self._n_ca} CA coords from {pdb_path}"
            )
        return self._projection(*aligned)

    def compute_batch(self, pdb_files: List[str]) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError(
                "PCA model not fitted. Call fit() or ensure cache exists."
            )
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=-1, verbose=0)(
            delayed(_align_with_plddt)(p, self._ref_coords, self._n_ca)
            for p in pdb_files
        )

        rows = [
            {"PDB": pdb_path, **self._projection(*aligned)}
            for pdb_path, aligned in zip(pdb_files, results)
            if aligned is not None
        ]
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def fit(self, pdb_files: List[str]) -> None:
        if self._fitted:
            logger.info("PCA model already fitted, skipping")
            return

        from sklearn.decomposition import PCA
        from joblib import Parallel, delayed

        logger.info("Fitting PCA on %d structures...", len(pdb_files))

        results = Parallel(n_jobs=-1, verbose=5)(
            delayed(align_one_pdb)(p, self._ref_coords, self._n_ca)
            for p in pdb_files
        )

        coord_matrix = [v for v in results if v is not None]
        logger.info(
            "PCA: processed %d / %d structures",
            len(coord_matrix), len(pdb_files),
        )

        if len(coord_matrix) < self._n_components:
            raise ValueError(
                f"Only {len(coord_matrix)} structures, "
                f"need >= {self._n_components} for PCA"
            )

        X = np.array(coord_matrix)
        self._pca = PCA(n_components=self._n_components)
        self._pca.fit(X)
        self._fitted = True

        logger.info(
            "PCA fitted: %s",
            ", ".join(
                f"PC{i+1}={v*100:.1f}%"
                for i, v in enumerate(self._pca.explained_variance_ratio_)
            ),
        )

        if self._cache_dir:
            self._save_cache()

    def axis_label(self, cv_name: str) -> str:
        """``PCn (x% variance)`` for a fitted component; any other name is returned as is."""
        match = re.fullmatch(r"PC(\d+)", cv_name)
        if self._pca is None or match is None:
            return cv_name
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(self._pca.explained_variance_ratio_):
            pct = self._pca.explained_variance_ratio_[idx] * 100
            return f"{cv_name} ({pct:.1f}% variance)"
        return cv_name

    # --- Cache management ---

    def _cache_path(self) -> str:
        return os.path.join(self._cache_dir, "pca_model.npz")

    def _save_cache(self) -> None:
        os.makedirs(self._cache_dir, exist_ok=True)
        np.savez(
            self._cache_path(),
            components=self._pca.components_,
            mean=self._pca.mean_,
            explained_variance=self._pca.explained_variance_,
            explained_variance_ratio=self._pca.explained_variance_ratio_,
            singular_values=self._pca.singular_values_,
            n_samples=np.array([self._pca.n_samples_]),
            n_components=np.array([self._n_components]),
            ref_coords=self._ref_coords,
        )
        logger.info("PCA model cached: %s", self._cache_path())

    def _try_load_cache(self) -> bool:
        path = self._cache_path()
        if not os.path.isfile(path):
            return False

        from sklearn.decomposition import PCA

        with np.load(path) as data:
            if int(data["n_components"][0]) != self._n_components:
                logger.warning("Cached PCA n_components mismatch, refitting")
                return False

            cached_ref = data["ref_coords"]
            if (cached_ref.shape != self._ref_coords.shape
                    or not np.allclose(cached_ref, self._ref_coords, rtol=0.0, atol=1e-6)):
                raise ValueError(
                    f"{path} was fitted against a different reference structure than "
                    f"{self._reference_pdb} (cached {cached_ref.shape[0]} CA atoms, "
                    f"now {self._ref_coords.shape[0]}). Move that output_dir aside to refit."
                )

            self._pca = PCA(n_components=self._n_components)
            self._pca.components_ = data["components"]
            self._pca.mean_ = data["mean"]
            self._pca.explained_variance_ = data["explained_variance"]
            self._pca.explained_variance_ratio_ = data["explained_variance_ratio"]
            self._pca.singular_values_ = data["singular_values"]
            self._pca.n_samples_ = int(data["n_samples"][0])
            self._pca.n_features_in_ = len(data["mean"])
        self._fitted = True
        return True


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_cv_provider(
    cv_source: str,
    structure_metrics_config: Optional[str] = None,
    pca_config: Optional[dict] = None,
    cache_dir: Optional[str] = None,
) -> CVProvider:
    """Create a CVProvider based on cv_source type.

    Args:
        cv_source: "structure_metrics" or "pca".
        structure_metrics_config: JSON config path (for structure_metrics).
        pca_config: Dict with reference_pdb, n_components (for pca).
        cache_dir: Base directory for PCA model caching.
    """
    if cv_source == "structure_metrics":
        if not structure_metrics_config:
            raise ValueError(
                "structure_metrics_config required for cv_source='structure_metrics'"
            )
        return StructureMetricsCVProvider(structure_metrics_config)

    elif cv_source == "pca":
        if not pca_config:
            raise ValueError(
                "pca config section required for cv_source='pca'"
            )
        pca_cache = (
            os.path.join(cache_dir, "pca_cache") if cache_dir else None
        )
        return PCACVProvider(
            reference_pdb=pca_config["reference_pdb"],
            n_components=pca_config.get("n_components", 2),
            n_ca=pca_config.get("n_ca", 0) or None,
            cache_dir=pca_cache,
        )

    else:
        raise ValueError(
            f"Unknown cv_source: {cv_source!r}. "
            f"Use 'structure_metrics' or 'pca'."
        )
