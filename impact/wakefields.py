"""Per-element settings for converting short-range wakefields to the IMPACT codes."""

from __future__ import annotations

from collections.abc import Mapping


def wakefield_dz_for(
    wakefield_dz: float | Mapping[str, float] | None, name: str
) -> float | None:
    """Look up the target wake table spacing for an element by name."""
    if isinstance(wakefield_dz, Mapping):
        return wakefield_dz.get(name)
    return wakefield_dz


def check_wakefield_dz_names(
    wakefield_dz: float | Mapping[str, float] | None, names: set[str]
) -> None:
    """Raise if a per-element `wakefield_dz` names an unknown element."""
    if isinstance(wakefield_dz, Mapping):
        unknown = sorted(set(wakefield_dz) - names)
        if unknown:
            raise ValueError(f"wakefield_dz names unknown elements: {unknown}")
