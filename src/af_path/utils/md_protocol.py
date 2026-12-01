"""MD protocol settings read from the optional ``md`` section of a path config.

Only the simulation temperature is configurable::

    md:
      temperature_K: 300

The NAMD templates (string method and umbrella sampling) read it from the ``SIM_TEMP``
environment variable and fall back to 300 K when it is unset, so a config without an ``md``
section runs at 300 K. A key that is present but null raises ValueError.
"""

from __future__ import annotations

DEFAULT_TEMPERATURE_K = 300.0

__all__ = ["DEFAULT_TEMPERATURE_K", "md_protocol_env", "md_export_block", "md_temperature_K"]


def md_protocol_env(config: dict) -> dict[str, str]:
    """Environment overrides for NAMD from the ``md`` section: ``{"SIM_TEMP": "<K>"}`` or ``{}``."""
    md = config.get("md") or {}
    if "temperature_K" not in md:
        return {}
    if md["temperature_K"] is None:
        raise ValueError("config md.temperature_K is null; set it before running")
    return {"SIM_TEMP": str(float(md["temperature_K"]))}


def md_export_block(config: dict) -> str:
    """Shell lines exporting :func:`md_protocol_env` for a generated sbatch.

    Empty string when the config has no ``md`` section, so generated scripts are unchanged;
    otherwise starts with a newline so it can follow another block on the same template line.
    """
    env = md_protocol_env(config)
    if not env:
        return ""
    lines = ["", "# MD temperature from the config `md` section (read by the NAMD template)"]
    lines += [f'export {k}="{v}"' for k, v in env.items()]
    return "\n".join(lines)


def md_temperature_K(config: dict) -> float:
    """Simulation temperature in K: ``md.temperature_K`` if set, else the 300 K template default."""
    env = md_protocol_env(config)
    return float(env["SIM_TEMP"]) if env else DEFAULT_TEMPERATURE_K
