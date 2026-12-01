"""Loading of path/stage YAML configs (node selection and sampling enrichment have their own loaders)."""

import json
import os
import re
from pathlib import Path
from typing import Union

import yaml

_PROJECT_NAME = re.compile(r'^\s*name\s*=\s*["\']af_path["\']', re.MULTILINE)


def _is_project_root(path: Path) -> bool:
    """True if ``path`` holds the AF-Path pyproject.toml."""
    try:
        return bool(_PROJECT_NAME.search((path / "pyproject.toml").read_text()))
    except OSError:
        return False


def resolve_project_root() -> Path:
    """Return the AF-Path repository root (the folder with pyproject.toml, configs/, scripts/).

    Searched in order:
      1. upward from this module's source file (a checkout, or ``pip install -e .``);
      2. the ``AFPATH_ROOT`` environment variable (needed after a non-editable install);
      3. upward from the current working directory.
    """
    for parent in Path(__file__).resolve().parents:
        if _is_project_root(parent):
            return parent
    env = os.environ.get("AFPATH_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if _is_project_root(root):
            return root
        raise RuntimeError(f"AFPATH_ROOT={env} is not an AF-Path checkout "
                           "(no pyproject.toml with name = \"af_path\" there)")
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if _is_project_root(parent):
            return parent
    raise RuntimeError("Cannot find the AF-Path repository root. Run from inside the "
                       "repository, install it with `pip install -e .`, or set AFPATH_ROOT "
                       "to the repository path.")


def _resolve_cv_definitions(config: dict, base_dir: Path) -> None:
    """Resolve definition_files paths to loaded definitions in-place.

    A definition JSON may hold one criterion, used for its CV whatever the criterion's
    name, or several, in which case the criterion whose ``name`` equals the CV name is
    used. Per-group atom choices (``<group>_atom``, e.g. ``set1_atom``) are carried over.

    Parameters
    ----------
    config : parsed YAML config dict
    base_dir : directory to resolve relative paths against
    """
    cv = config.get("cv", {})
    if "definition_files" in cv and "definitions" not in cv:
        definitions = {}
        for cv_name, rel_path in cv["definition_files"].items():
            json_path = (base_dir / rel_path).resolve()
            with open(json_path) as f:
                data = json.load(f)
            all_criteria = data["filter_criteria"]
            if len(all_criteria) == 1:
                criteria = all_criteria[0]
            else:
                matches = [c for c in all_criteria if c.get("name") == cv_name]
                if len(matches) != 1:
                    raise ValueError(
                        f"{json_path} holds {len(all_criteria)} criteria and {len(matches)} named "
                        f"{cv_name!r}; name the CV after exactly one criterion or point it at a "
                        f"single-criterion file"
                    )
                criteria = matches[0]
            defn = {"type": criteria["type"]}
            if "indices" in criteria:
                defn.update(criteria["indices"])
            for key, value in criteria.items():
                if key.endswith("_atom"):
                    defn[key] = value
            if "ref_pdb" in criteria:
                defn["ref_pdb"] = criteria["ref_pdb"]
            definitions[cv_name] = defn
        cv["definitions"] = definitions


def load_config(config_path: Union[str, Path]) -> dict:
    """Load config from an explicit file path.

    A relative ``config_path`` is taken from the project root. ``cv.definition_files``
    entries are resolved relative to the project root and loaded into
    ``cv.definitions``; other paths in the config are returned as written.

    Parameters
    ----------
    config_path : path to the YAML config file
                  (e.g., "configs/<protein>/<variant>/path_a.yaml")

    Returns
    -------
    dict: parsed YAML config with CV definitions resolved
    """
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = resolve_project_root() / config_path
    config_path = config_path.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text())
    _resolve_cv_definitions(config, resolve_project_root())
    return config
