"""The --image-index argument shared by the umbrella-sampling scripts."""

from __future__ import annotations

__all__ = ["parse_image_index"]


def parse_image_index(arg: str, n_total: int | None = None) -> list[int]:
    """Resolve an --image-index argument to a list of indices.

    ``arg`` is a single index ("37"), a comma list ("37,38") or "all" (every index
    below ``n_total``, which must then be given).
    """
    if arg == "all":
        if n_total is None:
            raise ValueError("--image-index all needs the number of images")
        return list(range(n_total))
    if "," in arg:
        return [int(x) for x in arg.split(",")]
    return [int(arg)]
