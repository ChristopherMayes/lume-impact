from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pytest
from beamphysics.particles import c_light
from beamphysics.wakefields import (
    BinnedWakefield,
    ResistiveWallPseudomode,
    TabularWakefield,
)
from pytao import SubprocessTao as Tao
from pytao.model import BeamInit

from ...wakefields import TaoBunchLength
from ...z.interfaces.bmad import POINT_WAKE_LENGTH, WAKE_TABLE_MARGIN
from ...z import ImpactZ, ImpactZInput
from ...z.input import Dipole, Drift, RfcavityStructureWakefield, ToggleSpaceCharge

WAKE = ResistiveWallPseudomode.from_material("copper-slac-pub-10707", radius=0.0045)

HEADER = """
no_digested
beginning[beta_a] = 1
beginning[beta_b] = 1
parameter[geometry] = open
parameter[e_tot] = 100e6
parameter[particle] = electron
"""

# Two pipes with the same wake per meter, a plain drift, and a pipe carrying the
# same wake lumped (scale_with_length = F), so all three can share one table.
LATTICE = f"""{HEADER}
p1: pipe, L = 1, sr_wake = {WAKE.to_bmad()}
d1: drift, L = 0.5
p2: p1
p3: pipe, L = 2, sr_wake = {WAKE.to_bmad(scale_with_length=False)}
lat: line = (p1, d1, p2, p3)
use, lat
"""

# The same wake as a z_long table at 0.5 um spacing, per meter and lumped.
ZLONG = TabularWakefield.from_wakefield(WAKE, zmax=2e-4, n=401)
ZLONG_BMAD = ZLONG.to_bmad()
ZLONG_LATTICE = f"""{HEADER}
p1: pipe, L = 1, sr_wake = {ZLONG_BMAD}
d1: drift, L = 0.5
p3: pipe, L = 2, sr_wake = {ZLONG.to_bmad(scale_with_length=False)}
lat: line = (p1, d1, p3)
use, lat
"""


def make_tao(tmp_path: pathlib.Path, contents: str) -> Tao:
    lattice = tmp_path / "lat.bmad"
    lattice.write_text(contents)
    return Tao(lattice_file=str(lattice), noplot=True)


def set_beam(
    tao: Tao, n_particle: int = 5000, sig_z: float = 10e-6, track: bool = True
) -> None:
    # Tao seeds from the clock by default; a fixed seed keeps the tests repeatable.
    tao.cmd("set global random_seed = 1")
    BeamInit(
        bunch_charge=1e-9,
        n_particle=n_particle,
        a_norm_emit=1e-9,
        b_norm_emit=1e-9,
        sig_z=sig_z,
        sig_pz=1e-6,
    ).set(tao)
    # The conversion uses only a bunch that Tao has tracked.
    if track:
        tao.track_beam()


@pytest.fixture
def wake_input(tmp_path: pathlib.Path) -> ImpactZInput:
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao)
        return ImpactZInput.from_tao(tao)


def wake_switches(lattice, name: str):
    """Indices of the wake on/off switches and the element they bracket."""
    names = [ele.name for ele in lattice]
    return (
        names.index(f"{name}_WAKE_ON"),
        names.index(name),
        names.index(f"{name}_WAKE_OFF"),
    )


def test_wake_elements_bracket_each_wake(wake_input: ImpactZInput) -> None:
    lattice = wake_input.lattice
    for name in ("P1", "P2", "P3"):
        on, ele, off = wake_switches(lattice, name)
        assert on < ele < off
        assert lattice[on].enable_wakefield > 0
        assert lattice[off].enable_wakefield < 0
        assert not any(
            isinstance(e, RfcavityStructureWakefield) for e in lattice[on + 1 : off]
        )

    assert not any(ele.name.startswith("D1_WAKE") for ele in lattice)


def test_identical_wakes_share_a_table(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao)
        # At one mesh width; the tracked bunch lengthens slightly along the pipes.
        input = ImpactZInput.from_tao(tao, wakefield_dz=1.2e-6)
    switches = [
        ele for ele in input.lattice if isinstance(ele, RfcavityStructureWakefield)
    ]
    assert len(switches) == 6
    assert {ele.file_id for ele in switches} == {500.0}
    assert list(input.file_data) == ["500"]


def test_lumped_wake_is_spread_over_the_element(wake_input: ImpactZInput) -> None:
    scale = {
        ele.name: ele.scale
        for ele in wake_input.lattice
        if isinstance(ele, RfcavityStructureWakefield)
    }
    assert scale["P1_WAKE_ON"] == 1.0
    assert scale["P3_WAKE_ON"] == pytest.approx(0.5)


def test_table_is_binned_at_the_mesh_width(wake_input: ImpactZInput) -> None:
    s, Wz = wake_input.file_data["500"][:, :2].T
    dz = s[1] - s[0]
    P = wake_input.initial_particles
    assert P is not None
    # IMPACT-Z bins the bunch over nz - 3 cells, and reads up to nz - 1 of them.
    bunch_length = np.ptp(P.t) * c_light * P["mean_beta"]
    assert dz == pytest.approx(bunch_length / (wake_input.nz - 3), rel=5e-3)
    assert s[-1] == pytest.approx(WAKE_TABLE_MARGIN * wake_input.nz * dz, abs=dz)
    # The pseudo-mode wake is integrated into the bins.
    bins = BinnedWakefield.from_wakefield(WAKE, zmax=s[-1], n=len(s))
    # Tao reports the mode parameters to about nine significant digits.
    np.testing.assert_allclose(Wz, bins.W_data[::-1], atol=1e-6 * np.abs(Wz).max())


@pytest.mark.parametrize("factor", [0.1, 3.0])
def test_wakefield_zmax_only_extends_the_table(
    tmp_path: pathlib.Path, factor: float
) -> None:
    zmax = factor * WAKE.default_zmax
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao)
        I = ImpactZInput.from_tao(tao, wakefield_zmax=zmax)
    s = I.file_data["500"][:, 0]
    covered = WAKE_TABLE_MARGIN * I.nz * (s[1] - s[0])
    assert s[-1] >= zmax
    assert s[-1] == pytest.approx(max(zmax, covered), rel=1e-2)


def test_wakes_keep_the_current_with_space_charge_off(
    wake_input: ImpactZInput,
) -> None:
    assert wake_input.bunch_charge == pytest.approx(1e-9)
    assert isinstance(wake_input.lattice[0], ToggleSpaceCharge)
    assert not wake_input.lattice[0].enable

    wake_input.space_charge_off()
    assert wake_input.bunch_charge == pytest.approx(1e-9)
    assert all(
        not ele.enable
        for ele in wake_input.lattice
        if isinstance(ele, ToggleSpaceCharge)
    )


def test_space_charge_on_undoes_space_charge_off(wake_input: ImpactZInput) -> None:
    toggle = ToggleSpaceCharge(enable=True)
    wake_input.lattice.insert(2, toggle)

    wake_input.space_charge_off()
    assert not toggle.enable
    wake_input.space_charge_on(bunch_charge=2e-9)
    assert toggle.enable
    assert wake_input.bunch_charge == pytest.approx(2e-9)
    # The ToggleSpaceCharge that from_tao added, with Bmad's space charge off.
    toggles = [ele for ele in wake_input.lattice if isinstance(ele, ToggleSpaceCharge)]
    assert toggles == [toggle]


def test_space_charge_off_keeps_the_current_for_csr() -> None:
    input = ImpactZInput(
        lattice=[Dipole(length=1.0, angle=0.05, input_switch=201.0), Drift(length=1.0)],
        reference_frequency=1.3e9,
    )
    input.bunch_charge = 1e-9

    input.space_charge_off()
    assert input.bunch_charge == pytest.approx(1e-9)
    assert isinstance(input.lattice[0], ToggleSpaceCharge)
    assert not input.lattice[0].enable

    input.space_charge_on(bunch_charge=1e-9)
    assert not any(isinstance(ele, ToggleSpaceCharge) for ele in input.lattice)


def test_space_charge_off_without_wakes_zeroes_the_current() -> None:
    input = ImpactZInput(lattice=[Drift(length=1.0)])
    input.bunch_charge = 1e-9
    input.space_charge_off()
    assert input.average_current == 0.0


@pytest.mark.parametrize(
    "sr_wake, match",
    [
        pytest.param(
            ZLONG_BMAD.replace("z_long = {", "z_long = {smoothing_sigma = 1e-6, "),
            "smoothing_sigma",
            id="smoothing",
        ),
        pytest.param(
            ZLONG_BMAD.replace(
                "z_long = {", "z_long = {position_dependence = x_leading, "
            ),
            "position_dependence",
            id="position-dependence",
        ),
        pytest.param(
            ZLONG_BMAD.replace("z_long = {", "z_long = {time_based = T, "),
            "Time-based",
            id="time-based",
        ),
        pytest.param(
            ZLONG_BMAD.replace(
                "z_long = {",
                "longitudinal = {1e15, 26e3, 1.4e5, 0.25, none}, z_long = {",
            ),
            "both",
            id="table-and-modes",
        ),
        pytest.param(
            "{transverse = {1e14, 26e3, 1.4e5, 0.25, none, leading}}",
            "transverse",
            id="transverse",
        ),
    ],
)
def test_unsupported_wakes_raise(
    tmp_path: pathlib.Path, sr_wake: str, match: str
) -> None:
    contents = f"""{HEADER}
p1: pipe, L = 1, sr_wake = {sr_wake}
lat: line = (p1)
use, lat
"""
    with make_tao(tmp_path, contents) as tao:
        set_beam(tao, track=False)
        with pytest.raises(NotImplementedError, match=match):
            ImpactZInput.from_tao(tao)


# Bin averages of the singular wake w(s) = A / sqrt(s) at 1.5 um spacing.
_A, _DELTA, _N = 1e13, 1.5e-6, 1000
_K = np.diff(2 * _A * np.sqrt((np.arange(_N) + 0.5) * _DELTA), prepend=0.0) / _DELTA
_K[0] *= 2
SINGULAR_LATTICE = f"""{HEADER}
p1: pipe, L = 1, sr_wake = {BinnedWakefield(_DELTA, _K).to_bmad()}
lat: line = (p1)
use, lat
"""


# A wake on a pipe split by a superimposed quadrupole, which Bmad keeps on the
# super lord, and a lumped wake on a marker.
SPLIT_LATTICE = f"""{HEADER}
p1: pipe, L = 2, sr_wake = {WAKE.to_bmad()}
q1: quad, L = 0.2, k1 = 0.1, superimpose, ref = p1
d1: drift, L = 0.5
lat: line = (p1, d1)
use, lat
"""
POINT_LATTICE = f"""{HEADER}
d1: drift, L = 0.5
m1: marker, sr_wake = {WAKE.to_bmad(scale_with_length=False)}
d2: drift, L = 0.5
lat: line = (d1, m1, d2)
use, lat
"""


def test_long_range_wake_warns(tmp_path: pathlib.Path) -> None:
    lattice = f"""{HEADER}
p1: pipe, L = 1, sr_wake = {WAKE.to_bmad()},
    lr_wake = {{mode = {{1.3e9, 100, 1e5, 0, 0, unpolarized}}}}
lat: line = (p1)
use, lat
"""
    with make_tao(tmp_path, lattice) as tao:
        set_beam(tao, track=False)
        with pytest.warns(UserWarning, match="long-range"):
            input = ImpactZInput.from_tao(tao)
    # The short-range wake is still converted.
    assert list(input.file_data) == ["500"]


def test_super_lord_wake_spans_its_slices(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, SPLIT_LATTICE) as tao:
        set_beam(tao)
        input = ImpactZInput.from_tao(tao)

    names = [ele.name for ele in input.lattice]
    on, off = names.index("P1_WAKE_ON"), names.index("P1_WAKE_OFF")
    assert names.count("P1_WAKE_ON") == names.count("P1_WAKE_OFF") == 1
    # The quadrupole and both pipe slices lie between the switches.
    assert on < names.index("P1\\Q1") < off
    assert sum(name.startswith("P1#") for name in names[on:off]) == 2
    assert not any(name.startswith("P1#") for name in names[:on] + names[off:])


def test_partly_converted_super_lord_gets_its_whole_wake(
    tmp_path: pathlib.Path,
) -> None:
    with make_tao(tmp_path, SPLIT_LATTICE) as tao:
        set_beam(tao, track=False)
        ix_quad = int(tao.lat_list("P1\\Q1", "ele.ix_ele")[0])
        # From the slice holding the pipe's center, where Bmad applies its wake.
        input = ImpactZInput.from_tao(tao, track_start=str(ix_quad))

    names = [ele.name for ele in input.lattice]
    on, off = names.index("P1_WAKE_ON"), names.index("P1_WAKE_OFF")
    applied = sum(ele.length for ele in input.lattice[on:off])
    assert applied == pytest.approx(1.1)
    # The 2 m of per-meter wake, spread over the converted 1.1 m.
    assert input.lattice[on].scale * applied == pytest.approx(2.0)


def test_wakefield_dz_names_a_super_lord(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, SPLIT_LATTICE) as tao:
        set_beam(tao)
        input = ImpactZInput.from_tao(tao, wakefield_dz={"P1": 2e-6})
    s = input.file_data["500"][:, 0]
    assert s[1] - s[0] == pytest.approx(2e-6)


def test_super_lord_with_no_length_converted_is_skipped(tmp_path: pathlib.Path) -> None:
    lattice = f"""{HEADER}
p1: pipe, L = 2, sr_wake = {WAKE.to_bmad()}
mid: marker, superimpose, ref = p1
lat: line = (p1)
use, lat
"""
    with make_tao(tmp_path, lattice) as tao:
        with pytest.warns(UserWarning, match="only zero-length parts"):
            input = ImpactZInput.from_tao(tao, track_start="MID", track_end="MID")
    assert not any(isinstance(e, RfcavityStructureWakefield) for e in input.lattice)


def test_point_wake_is_carried_by_a_short_drift(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, POINT_LATTICE) as tao:
        set_beam(tao)
        input = ImpactZInput.from_tao(tao)

    names = [ele.name for ele in input.lattice]
    on, off = names.index("M1_WAKE_ON"), names.index("M1_WAKE_OFF")
    (drift,) = input.lattice[on + 1 : off]
    assert isinstance(drift, Drift)
    assert drift.length == POINT_WAKE_LENGTH
    assert input.lattice[on].scale == pytest.approx(1 / POINT_WAKE_LENGTH)


@pytest.mark.parametrize(
    "lattice, sig_z",
    [
        pytest.param(LATTICE, 10e-6, id="pseudomode"),
        pytest.param(SPLIT_LATTICE, 10e-6, id="super-lord"),
        pytest.param(POINT_LATTICE, 10e-6, id="point"),
        pytest.param(ZLONG_LATTICE, 10e-6, id="z_long"),
        pytest.param(SINGULAR_LATTICE, 0.2e-3, id="singular"),
    ],
)
def test_particle_energy_changes_match_bmad(
    tmp_path: pathlib.Path, lattice: str, sig_z: float
) -> None:
    with make_tao(tmp_path, lattice) as tao:
        set_beam(tao, n_particle=10_000, sig_z=sig_z)
        P0 = tao.particles("BEGINNING")
        P1 = tao.particles("END")
        # The singular table is rebinned to the mesh width of the tracked bunch.
        I = ImpactZ.from_tao(tao, nz=64)

    I.run()
    P2 = I.output.particles["final_particles"]

    # IMPACT-Z keeps the particle ids, so the particles can be matched.
    P0, P1, P2 = (P[np.argsort(P.id)] for P in (P0, P1, P2))
    np.testing.assert_array_equal(P2.id, P1.id)
    dE_bmad = P1.energy - P0.energy
    dE_impact = P2.energy - P0.energy
    assert dE_impact.mean() == pytest.approx(dE_bmad.mean(), rel=0.01)
    # IMPACT-Z binning noise is about 3% at this particle count.
    assert np.std(dE_impact - dE_bmad) < 0.05 * np.std(dE_bmad)


COMPRESSOR_LATTICE = f"""{HEADER}
cav: lcavity, L = 1, rf_frequency = 1.3e9, voltage = 30e6, phi0 = -0.15
d0: drift, L = 0.5
b1: sbend, L = 0.3, angle = 0.12, e2 = 0.12
b2: sbend, L = 0.3, angle = -0.12, e1 = -0.12
b3: sbend, L = 0.3, angle = -0.12, e2 = -0.12
b4: sbend, L = 0.3, angle = 0.12, e1 = 0.12
dc: drift, L = 1.5
lat: line = (cav, d0, b1, dc, b2, d0, b3, dc, b4)
use, lat
"""


def test_bunch_length_follows_linear_compression(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, COMPRESSOR_LATTICE) as tao:
        set_beam(tao, n_particle=2000, sig_z=0.2e-3, track=False)
        # With a bunch only at the start, the linear map carries it further.
        tao.track_beam(track_end="BEGINNING")
        ix_end = int(tao.lat_list("B4", "ele.ix_ele")[0])
        linear = TaoBunchLength(tao, 0)(ix_end)
        initial = TaoBunchLength(tao, 0)(0)

        # Track the same bunch, which Tao would otherwise regenerate.
        tao.particles("BEGINNING").write(tmp_path / "bunch.h5")
        tao.cmd(f"set beam_init position_file = {tmp_path / 'bunch.h5'}")
        tao.track_beam(track_end="END")
        tracked = TaoBunchLength(tao, 0)(ix_end)

    assert linear < 0.8 * initial
    # The linear map misses second-order effects such as the RF curvature.
    assert linear == pytest.approx(tracked, rel=1e-2)


def test_tabulated_wake_without_tao_bunch_warns(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, ZLONG_LATTICE) as tao:
        with pytest.warns(UserWarning, match="no Tao bunch"):
            input = ImpactZInput.from_tao(tao)
    assert len(input.file_data["500"]) == 401


def test_from_tao_does_not_track(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao, track=False)
        input = ImpactZInput.from_tao(tao)
        assert tao.bunch_params(0)["n_particle_live"] == 0
    assert input.initial_particles is None


def test_use_tao_beam_false_ignores_the_tracked_bunch(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, ZLONG_LATTICE) as tao:
        set_beam(tao)
        with pytest.warns(UserWarning, match="no Tao bunch"):
            input = ImpactZInput.from_tao(tao, use_tao_beam=False)
    assert input.initial_particles is None
    assert len(input.file_data["500"]) == 401


def test_start_bunch_tracked_but_not_saved(tmp_path: pathlib.Path) -> None:
    lattice = f"""{HEADER}
d0: drift, L = 0.5
m1: marker
d1: drift, L = 0.5
m2: marker
p1: pipe, L = 1, sr_wake = {WAKE.to_bmad()}
lat: line = (d0, m1, d1, m2, p1)
use, lat
"""
    with make_tao(tmp_path, lattice) as tao:
        set_beam(tao, n_particle=500, track=False)
        # Tao tracks through M1, but saves the bunch only at the ends.
        tao.track_beam(track_end="M2")
        assert tao.bunch_params("M1")["n_particle_live"] > 0
        input = ImpactZInput.from_tao(tao, track_start="M1")
    assert input.initial_particles is None
    assert list(input.file_data) == ["500"]


def test_short_table_warns_at_run_time(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao, n_particle=1000)
        # A table at a spacing this fine covers far less than the bunch.
        I = ImpactZ.from_tao(tao, wakefield_dz=1e-8)

    with pytest.warns(UserWarning, match="longer than a wakefield table"):
        I.run()


def test_table_covers_a_bunch_longer_than_estimated(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao, n_particle=1000)
        P = tao.particles("BEGINNING")
        nz = 64
        # A mesh width for a bunch 5% shorter than the one IMPACT-Z will see.
        dz = 0.95 * np.ptp(P.t) * c_light * P["mean_beta"] / (nz - 3)
        I = ImpactZ.from_tao(tao, nz=nz, wakefield_dz=dz)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        I.run()
    assert not any("wakefield table" in str(w.message) for w in caught)


def test_long_table_does_not_warn(tmp_path: pathlib.Path) -> None:
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao, n_particle=1000)
        I = ImpactZ.from_tao(tao)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        I.run()
    assert not any("wakefield table" in str(w.message) for w in caught)
    assert np.all(np.isfinite(I.output.particles["final_particles"]["energy"]))


def zlong_input(tmp_path: pathlib.Path, **kwargs) -> ImpactZInput:
    with make_tao(tmp_path, ZLONG_LATTICE) as tao:
        set_beam(tao)
        return ImpactZInput.from_tao(tao, **kwargs)


def wake_tables(input: ImpactZInput) -> dict[str, np.ndarray]:
    """The wake table of each element, by element name."""
    return {
        ele.name.removesuffix("_WAKE_ON"): input.file_data[str(int(ele.file_id))]
        for ele in input.lattice
        if isinstance(ele, RfcavityStructureWakefield) and ele.enable_wakefield > 0
    }


def test_zlong_table_keeps_its_rows(tmp_path: pathlib.Path) -> None:
    input = zlong_input(tmp_path, wakefield_dz=2e-4 / 400)
    assert list(input.file_data) == ["500"]
    table = input.file_data["500"]
    # Tao reports the table to about nine significant digits.
    np.testing.assert_allclose(table[:, 0], -ZLONG.z_data[::-1], rtol=1e-6, atol=1e-15)
    np.testing.assert_allclose(table[:, 1], ZLONG.W_data[::-1], rtol=1e-6)

    scale = {
        ele.name: ele.scale
        for ele in input.lattice
        if isinstance(ele, RfcavityStructureWakefield)
    }
    assert scale["P1_WAKE_ON"] == 1.0
    assert scale["P3_WAKE_ON"] == pytest.approx(0.5)


def test_zlong_table_is_rebinned(tmp_path: pathlib.Path) -> None:
    table = zlong_input(tmp_path, wakefield_dz=2e-6).file_data["500"]
    expected = BinnedWakefield(2e-4 / 400, ZLONG.W_data[::-1]).rebin(2e-6)
    np.testing.assert_allclose(np.diff(table[:, 0]), 2e-6, rtol=1e-9)
    np.testing.assert_allclose(table[:, 1], expected.W_data[::-1], rtol=1e-6)


def test_wakefield_dz_per_element(tmp_path: pathlib.Path) -> None:
    input = zlong_input(tmp_path, wakefield_dz={"P1": 2e-6})
    tables = wake_tables(input)
    assert np.diff(tables["P1"][:2, 0]) == pytest.approx(2e-6)

    # P3 gets the mesh width of the tracked bunch, whose length a drift keeps.
    # IMPACT-Z pads it by a cell at each end.
    P = input.initial_particles
    assert P is not None
    bunch_length = np.ptp(P.t) * c_light * P["mean_beta"]
    assert np.diff(tables["P3"][:2, 0]) == pytest.approx(
        bunch_length / (input.nz - 3), rel=5e-3
    )

    with pytest.raises(ValueError, match="P9"):
        zlong_input(tmp_path, wakefield_dz={"P9": 2e-6})


def test_bunch_charge_from_particle_file(tmp_path: pathlib.Path) -> None:
    # A bunch read from a particle file leaves beam_init bunch_charge at zero.
    with make_tao(tmp_path, LATTICE) as tao:
        set_beam(tao)
        P = tao.particles("BEGINNING")
    P.write(tmp_path / "bunch.h5")

    with make_tao(tmp_path, LATTICE) as tao:
        tao.cmds(
            [
                f"set beam_init position_file = {tmp_path / 'bunch.h5'}",
                f"set beam_init n_particle = {len(P)}",
            ]
        )
        assert tao.beam_init(0)["bunch_charge"] == 0.0
        tao.track_beam()
        input = ImpactZInput.from_tao(tao)

    assert input.bunch_charge == pytest.approx(P.charge)
