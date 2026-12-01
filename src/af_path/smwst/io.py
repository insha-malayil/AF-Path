"""Generic I/O for SMwST string data (CV-agnostic)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Union

import numpy as np


def parse_swarm_cvs(filepath: Union[str, Path]) -> np.ndarray:
    """Read a swarm CV text file. First column is swarm index, rest are CV values.
    Returns (num_swarms, N_CVS) array."""
    data = []
    with open(filepath, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cv_values = [float(v) for v in parts[1:]]
            data.append(cv_values)
    return np.array(data)


def write_string_csv(
    string: np.ndarray,
    filepath: Union[str, Path],
    cv_names: List[str],
) -> None:
    """Write string to CSV with columns [node, cv1, cv2, ...]."""
    N = string.shape[0]
    with open(filepath, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["node"] + cv_names)
        for i in range(N):
            row = [i] + [f"{v:.10f}" for v in string[i]]
            writer.writerow(row)


def load_initial_string(
    cv_csv_path: Union[str, Path],
    cv_names: List[str],
) -> np.ndarray:
    """Load initial string from CSV by extracting columns matching cv_names.
    Returns (N, D) array."""
    data = []
    with open(cv_csv_path, "r") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames
        for row in reader:
            values = []
            for cv_name in cv_names:
                if cv_name in fieldnames:
                    values.append(float(row[cv_name]))
                else:
                    raise ValueError(
                        f"Column '{cv_name}' not found in {cv_csv_path}. "
                        f"Available columns: {fieldnames}"
                    )
            data.append(values)
    return np.array(data)
