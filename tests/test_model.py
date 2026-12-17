"""Physical limits and independent quadrature checks for the visibility model."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from nearfield import Track, simulate_array, simulate_rows
from nearfield.model import C, OMEGA

ORIGIN = np.array([6378137.0, 0, 0])
Z = 550_000.0


def test_curvature_and_reversed_rows():
    # A plane wave would give zero phase on this east-west baseline at zenith.
    d = 3010
    antennas = ORIGIN + [[0, 0, 0], [0, d, 0]]
    source = Track("overhead", [0], [ORIGIN + [Z, 0, 0]], 4)
    freq = np.array([140e6, 1.4e9])
    vis = simulate_rows(
        antennas,
        [source],
        time_s=[0, 0, 0],
        antenna1=[0, 1, 1],
        antenna2=[1, 0, 1],
        uvw_m=[[-d, 0, 0], [d, 0, 0], [0, 0, 0]],
        frequency_hz=freq,
        light_time=False,
    )
    delay = d**2 / (np.hypot(Z, d) + Z) / C
    assert_allclose(vis[0], 4 * np.exp(2j * np.pi * freq * delay), atol=1e-8)
    assert_allclose(vis[1], vis[0].conj())
    assert_allclose(vis[2], 4)


def test_phase_tracking_nonzero_w_and_uvw_conventions():
    # 75 m displacement along the line of sight. The source is in front of p.
    xyz = ORIGIN + [[75, 0, 0], [0, 0, 0]]
    source = Track("s", [0], [ORIGIN + [Z, 0, 0]])
    params = dict(
        time_s=[0], antenna1=[0], antenna2=[1], frequency_hz=1e9, light_time=False
    )
    a = simulate_rows(xyz, [source], uvw_m=[[0, 0, 75]], **params)
    b = simulate_rows(
        xyz, [source], uvw_m=[[0, 0, -75]], uvw_convention="ant2-ant1", **params
    )
    assert_allclose(a, 1)
    assert_allclose(a, b)


def test_flux_spreading_and_elevation_selection():
    xyz = ORIGIN + [[-1, 0, 0], [1, 0, 0]]
    up = Track("above", [0], [ORIGIN + [10, 0, 0]], 3)
    down = Track("below", [0], [ORIGIN - [10, 0, 0]], 5)
    params = dict(
        time_s=[0],
        antenna1=[0],
        antenna2=[1],
        frequency_hz=C,
        light_time=False,
        uvw_m=[[0, 0, -2]],
    )
    assert_allclose(simulate_rows(xyz, [up, down], **params), 8)
    vis = simulate_rows(
        xyz, [up, down], reference_distance_m=20, min_elevation_deg=0, **params
    )
    assert_allclose(vis, 3 * 20**2 / (11 * 9))


def test_channel_null_and_negative_sidelobe():
    # Differential path is +300 m. First channel spans one phase cycle.
    xyz = ORIGIN + [[300, 0, 0], [0, 0, 0]]
    source = Track("s", [0], [ORIGIN + [Z, 0, 0]])
    vis = simulate_rows(
        xyz,
        [source],
        time_s=[0],
        antenna1=[0],
        antenna2=[1],
        uvw_m=[[0, 300, 0]],
        frequency_hz=[C, 2 * C],
        channel_width_hz=[C / 300, -1.5 * C / 300],
        light_time=False,
    )
    assert_allclose(vis[0], [0, -2 / (3 * np.pi)], atol=2e-12)


def test_fast_fringe_null():
    # At transit the source crosses exactly one cycle in a linearized exposure.
    xyz = ORIGIN + [[0, -500, 0], [0, 500, 0]]
    speed = 7500
    source = Track("moving", [0], [ORIGIN + [Z, 0, 0]], velocity_m_s=[[0, speed, 0]])
    rate = -speed * 1000 / np.hypot(Z, 500)
    w_rate = OMEGA * 1000
    freq = 1.4e9
    vis = simulate_rows(
        xyz,
        [source],
        time_s=[0],
        antenna1=[0],
        antenna2=[1],
        uvw_m=[[-1000, 0, 0]],
        frequency_hz=freq,
        exposure_s=C / (freq * abs(rate - w_rate)),
        declination_rad=0,
        light_time=False,
    )
    assert_allclose(vis, 0, atol=1e-12)


def test_time_steps_against_dense_integration():
    # Approaching source, nonzero tracking rate and a curved fringe. Compare
    # against direct averaging of the phase over one whole second.
    xyz = ORIGIN + [[0, 0, 0], [0, 3000, 0]]
    v = np.array([-5000, 300, 0])
    x0 = ORIGIN + [Z, 30_000, 0]
    source = Track("moving", [-1, 1], [x0 - v, x0 + v])
    frequency = 1e9
    width = 1e6
    args = dict(
        time_s=[0],
        antenna1=[0],
        antenna2=[1],
        uvw_m=[[-3000, 0, 0]],
        frequency_hz=frequency,
        channel_width_hz=width,
        exposure_s=1,
        declination_rad=0,
        light_time=False,
    )
    t = (np.arange(100000) + 0.5) / 100000 - 0.5
    source_xyz = x0 + t[:, None] * v
    paths = [np.linalg.norm(source_xyz - r, axis=1) for r in xyz]
    w = 3000 * np.sin(OMEGA * t)
    delay = (paths[1] - paths[0] - w) / C
    expected = np.mean(np.exp(2j * np.pi * frequency * delay) * np.sinc(width * delay))
    result = simulate_rows(xyz, [source], **args, time_steps=100)
    assert_allclose(result, expected, atol=3e-6)
    assert abs(simulate_rows(xyz, [source], **args)[0, 0] - expected) > 1e-4


def test_light_time_against_inertial_solution():
    # Solve the emission event by rotating the receiver forward from the
    # emission frame instead of rotating the source back from reception.
    from scipy.optimize import brentq

    xyz = ORIGIN + [[0, 0, 0], [0, 4100, 0]]
    origin = ORIGIN + [Z, 1e5, 100]
    velocity = np.array([120, 7500, 900])
    source = Track("s", [0], [origin], velocity_m_s=[velocity])

    def delay_at(station):
        def equation(tau):
            angle = OMEGA * tau
            c, s = np.cos(angle), np.sin(angle)
            rotated = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ station
            return np.linalg.norm(origin - tau * velocity - rotated) - tau * C

        return brentq(equation, 0, 0.1, xtol=1e-17)

    delay = delay_at(xyz[1]) - delay_at(xyz[0])
    vis = simulate_rows(
        xyz,
        [source],
        time_s=[0],
        antenna1=[0],
        antenna2=[1],
        uvw_m=[[-4100, 0, 0]],
        frequency_hz=1.4e9,
    )
    assert_allclose(vis, np.exp(2j * np.pi * 1.4e9 * delay), rtol=0, atol=1e-7)


def test_array_baselines_and_closure():
    mjd = 60_000 + np.arange(2) / 86400
    track = Track("overhead", mjd * 86400, [ORIGIN + [Z, 0, 0]] * 2)
    xyz = ORIGIN + [[0, 0, 0], [0, 500, 0], [0, 0, 600]]
    result = simulate_array(
        xyz,
        [track],
        mjd=mjd,
        phase_centre_deg=(30, -34),
        frequency_hz=[100e6, 200e6, 300e6],
    )
    assert_array_equal(result["antenna1"], [0, 0, 1])
    assert_array_equal(result["antenna2"], [1, 2, 2])
    vis = result["vis_jy"]
    assert vis.shape == (2, 3, 3)
    assert_allclose(vis[:, 0] * vis[:, 2], vis[:, 1], atol=1e-10)
    length = np.linalg.norm(result["uvw_m"][0], axis=-1)
    assert_allclose(length, [500, 600, np.hypot(500, 600)])


@pytest.mark.parametrize(
    "extra",
    [
        {"antenna1": [-1]},
        {"frequency_hz": 0},
        {"uvw_m": [[0, np.nan, 0]]},
        {"time_steps": 0},
        {"exposure_s": 1},
        {"reference_distance_m": 0},
    ],
)
def test_reject_bad_metadata(extra):
    params = dict(
        time_s=[0], antenna1=[0], antenna2=[1], uvw_m=[[0, 0, 0]], frequency_hz=1e9
    )
    with pytest.raises(ValueError):
        simulate_rows(
            ORIGIN + [[0, 0, 0], [1, 0, 0]],
            [Track("s", [0], [ORIGIN + [Z, 0, 0]])],
            **(params | extra),
        )


def test_emission_band_preserves_in_band_visibilities_and_channel_order():
    xyz = ORIGIN + [[0, 0, 0], [0, 1200, 0]]
    track = Track("pass", [0], [ORIGIN + [Z, 0, 0]], 7)
    options = dict(
        time_s=[0],
        antenna1=[0],
        antenna2=[1],
        uvw_m=[[-1200, 0, 0]],
        frequency_hz=[969e6, 968.5e6, 943e6, 918.5e6, 917e6],
        channel_width_hz=[1e6, 1e6, 2e6, 1e6, 1e6],
    )
    full = simulate_rows(xyz, [track], **options)
    narrow = simulate_rows(xyz, [track], emission_band_hz=(918.5e6, 968.5e6), **options)
    np.testing.assert_array_equal(narrow[:, [0, 1, 4]], 0)
    assert_allclose(narrow[:, 2:4], full[:, 2:4])
    assert_array_equal(
        simulate_rows(xyz, [track], emission_band_hz=(1, 2), **options), 0
    )
    with pytest.raises(ValueError, match="band edges"):
        simulate_rows(xyz, [track], emission_band_hz=(2, 1), **options)
