"""Per-element settings for converting short-range wakefields to the IMPACT codes."""

from __future__ import annotations

import typing
from collections.abc import Mapping

import numpy as np

if typing.TYPE_CHECKING:
    from pytao import Tao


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


def generate_tao_bunch(tao: Tao, ix_ele: int, which: str = "model") -> bool:
    """
    Make sure Tao holds a bunch at an element, without tracking past it.

    If Tao has not tracked a bunch to `ix_ele`, one is generated from its
    `beam_init` settings by tracking only to `ix_ele`, normally the element
    where tracking starts. Tao's `track_end` and `track_type` are restored.

    Returns
    -------
    bool
        Whether Tao holds live particles at `ix_ele`.
    """
    from pytao import TaoCommandError

    if tao.bunch_params(ix_ele, which=which)["n_particle_live"]:
        return True
    track_end = tao.beam(0)["track_end"]
    track_type = tao.tao_global()["track_type"]
    try:
        tao.cmds(
            [f"set beam_init track_end = {ix_ele}", "set global track_type = beam"]
        )
    except TaoCommandError:
        return False
    finally:
        tao.cmds(
            [
                f"set global track_type = {track_type}",
                f"set beam_init track_end = {track_end}",
            ]
        )
    return bool(tao.bunch_params(ix_ele, which=which)["n_particle_live"])


class TaoBunchLength:
    """
    Full longitudinal extent of the Tao bunch through a lattice.

    The IMPACT codes bin the bunch over its full extent, so a bin-averaged wake
    table has to be rebinned to a mesh width that follows from it. The extent
    is taken from the bunch Tao has tracked, if any. Otherwise the bunch at
    `ix_start` is transported to each element with the linear transfer matrix,
    which is fast and follows linear compression. If Tao has no bunch at
    `ix_start` yet, one is generated there with `generate_tao_bunch`.

    Parameters
    ----------
    tao : Tao
    ix_start : int
        Index of the element at which the bunch starts.
    which : {"model", "base", "design"}, optional
        Which Tao lattice to use, by default "model".
    """

    def __init__(self, tao: Tao, ix_start: int, which: str = "model") -> None:
        self._tao = tao
        self._ix_start = int(ix_start)
        self._which = which
        self._coordinates: np.ndarray | None = None
        self._z_rows: dict[int, np.ndarray] = {}

    def _tracked_length(self, ix_ele: int) -> float:
        params = self._tao.bunch_params(ix_ele, which=self._which)
        return float(params["rel_max_5"] - params["rel_min_5"])

    def _initial_coordinates(self) -> np.ndarray | None:
        tao, ix = self._tao, self._ix_start
        if not generate_tao_bunch(tao, ix, which=self._which):
            return None
        coords = [
            np.asarray(tao.bunch1(ix, coordinate, which=self._which))
            for coordinate in ("x", "px", "y", "py", "z", "pz", "state")
        ]
        alive = coords[-1] == 1
        return np.column_stack(coords[:-1])[alive]

    def __call__(self, ix_ele: int) -> float | None:
        """
        Mean of the bunch's full extent at the entrance and exit of an element
        (m), or None if Tao has no bunch to estimate it from.
        """
        ix_ele = int(ix_ele)
        ix_entrance = max(ix_ele - 1, self._ix_start)
        if self._tao.bunch_params(ix_ele, which=self._which)["n_particle_live"]:
            return 0.5 * (
                self._tracked_length(ix_entrance) + self._tracked_length(ix_ele)
            )

        if self._coordinates is None:
            coords = self._initial_coordinates()
            if coords is None or len(coords) < 2:
                return None
            self._coordinates = coords
        lengths = [
            np.ptp(self._coordinates @ self._z_row(ix)) for ix in (ix_entrance, ix_ele)
        ]
        return float(np.mean(lengths))

    def _z_row(self, ix: int) -> np.ndarray:
        """Row of the linear map from `ix_start` to the exit of `ix` giving z."""
        if ix not in self._z_rows:
            self._z_rows[ix] = self._tao.matrix(self._ix_start, ix)["mat6"][4]
        return self._z_rows[ix]
