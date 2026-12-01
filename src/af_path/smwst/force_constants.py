"""Force constant management for SMwST: fixed and adaptive modes.

Fixed mode: reads smwst.force_constant_overrides from config (default_force_constant for unlisted CVs).
Adaptive mode: computes k_i = kBT/var(CV_i) from swarm data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np


def get_force_constants(
    config: dict,
    cv_names: List[str],
    swarm_data: Optional[Dict[int, np.ndarray]] = None,
    temperature: float = 300.0,
) -> Dict[str, float]:
    """Get force constants based on config mode.

    Parameters
    ----------
    config     : parsed config.yaml
    cv_names   : list of CV names
    swarm_data : {img_idx: (num_swarms, N_CVS)}; required for adaptive mode
    temperature : temperature in Kelvin (for adaptive mode)

    Returns
    -------
    dict mapping CV name to force constant
    """
    mode = config["smwst"]["force_constants"]
    default_k = config["smwst"]["default_force_constant"]

    if mode == "fixed":
        overrides = config["smwst"].get("force_constant_overrides", {})
        return {cv: overrides.get(cv, default_k) for cv in cv_names}

    elif mode == "adaptive":
        if swarm_data is None:
            return {cv: default_k for cv in cv_names}
        return compute_adaptive_force_constants(
            swarm_data, cv_names, temperature
        )

    else:
        raise ValueError(f"Unknown force_constants mode: {mode!r}")


def compute_adaptive_force_constants(
    swarm_data: Dict[int, np.ndarray],
    cv_names: List[str],
    temperature: float = 300.0,
) -> Dict[str, float]:
    """Compute adaptive force constants from swarm variance.

    k_i = kBT / mean_var(CV_i)

    Parameters
    ----------
    swarm_data  : {img_idx: (num_swarms, N_CVS)} for interior images
    cv_names    : list of CV names
    temperature : temperature in Kelvin

    Returns
    -------
    dict mapping CV name to force constant (kcal/mol per unit^2)
    """
    kBT = 0.001987204 * temperature

    all_vars = []
    for img_idx, swarm_cvs in swarm_data.items():
        all_vars.append(np.var(swarm_cvs, axis=0, ddof=1))

    mean_var = np.mean(all_vars, axis=0)

    force_constants = {}
    for i, cv_name in enumerate(cv_names):
        if mean_var[i] > 1e-12:
            force_constants[cv_name] = float(kBT / mean_var[i])
        else:
            force_constants[cv_name] = 1.0
    return force_constants


def load_force_constants(filepath: Union[str, Path]) -> Dict[str, float]:
    """Load force constants from JSON file."""
    with open(filepath) as f:
        return json.load(f)


def save_force_constants(
    force_constants: Dict[str, float], filepath: Union[str, Path]
) -> None:
    """Save force constants to JSON file."""
    with open(filepath, "w") as f:
        json.dump(force_constants, f, indent=2)
