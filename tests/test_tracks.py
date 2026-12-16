import numpy as np
import pytest
from numpy.testing import assert_allclose

from nearfield.tracks import Track, load_tracks


def test_track_interpolates_position_velocity_and_flux():
    t0 = 60000 * 86400
    x = np.arange(4.0)
    positions = np.column_stack((x**3, x, -(x**2)))
    track = Track("a", t0 + x, positions, [1, 3, 2, 4])
    pos, vel, flux = track.at(t0 + np.array([2.5, 0.5]))
    assert_allclose(pos, [[15.625, 2.5, -6.25], [0.125, 0.5, -0.25]])
    assert_allclose(vel, [[18.75, 1, -5], [0.75, 1, -1]])
    assert_allclose(flux, [3, 2])


def test_hermite_uses_velocities_and_never_extrapolates():
    track = Track(
        "a", [10, 12], [[0, 0, 0], [8, 2, 0]], velocity_m_s=[[0, 1, 0], [12, 1, 0]]
    )
    pos, vel, flux = track.at([10 - 1e-6, 11, 12 + 1e-6])
    assert_allclose(pos, [[0, 0, 0], [1, 1, 0], [8, 2, 0]])
    assert_allclose(vel, [[0, 1, 0], [3, 1, 0], [12, 1, 0]])
    assert_allclose(flux, 1)
    for t in (9.999, 12.001):
        with pytest.raises(ValueError, match="coverage"):
            track.at([t])


def test_single_epoch():
    track = Track("b", [10], [[0, 1, 2]])
    pos, vel, flux = track.at([10, 10])
    assert_allclose(pos, [[0, 1, 2]] * 2)
    assert_allclose(vel, np.zeros((2, 3)))
    assert_allclose(flux, [1, 1])
    with pytest.raises(ValueError, match="coverage"):
        track.at([11])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_s": [1.0, 1.0]},
        {"time_s": [1.0, 0.0]},
        {"time_s": [1.0, np.nan]},
        {"itrf_m": [[1, 2, 3], [4, 5, np.inf]]},
        {"itrf_m": np.zeros((3, 2))},
        {"flux_jy": -1},
        {"flux_jy": [1, 2, 3]},
        {"velocity_m_s": [1, 2, 3]},
    ],
)
def test_invalid_track(kwargs):
    args = dict(name="a", time_s=[0, 1], itrf_m=np.zeros((2, 3)))
    with pytest.raises(ValueError):
        Track(**(args | kwargs))


def test_cartesian_csv(tmp_path):
    path = tmp_path / "demo.csv"
    path.write_text(
        "mjd,x_m,y_m,z_m,source,flux_jy\n60000,1,2,3,a,8\n60000,4,5,6,b,2\n60001,7,8,9,a,0\n"
    )
    a, b = load_tracks(path, flux_jy=100)
    assert (a.name, b.name) == ("a", "b")
    pos, _, flux = a.at([60000.5 * 86400])
    assert_allclose(pos, [[4, 5, 6]])
    assert_allclose(flux, [4])
    assert_allclose(b.flux_jy, [2])


def test_scepter_csv_cardinal_directions(tmp_path):
    path = tmp_path / "scepter.csv"
    path.write_text(
        "time_index,mjd,tle_file,norad,sat_name,sat_az,sat_el,sat_range_km\n"
        "0,60000,file.npz,123,a,0,0,10\n"
        "0,60000,file.npz,456,b,90,0,12\n"
        "1,60001,file.npz,123,a,15,90,3\n"
    )
    with pytest.raises(ValueError, match="observer"):
        load_tracks(path)
    # At longitude 90 east on the equator, north = +Z, east = -X, up = +Y.
    a, b = load_tracks(path, observer=(90, 0, 0.1), flux_jy=4.5, scepter_frame="wgs84")
    assert (a.name, b.name) == ("123", "456")
    assert_allclose(a.itrf_m, [[0, 6378237, 10000], [0, 6381237, 0]], atol=1e-8)
    assert_allclose(b.itrf_m, [[-12000, 6378237, 0]], atol=1e-8)
    assert_allclose(a.flux_jy, [4.5, 4.5])


def test_scepter_cpu_matches_independently_propagated_cartesian_states(tmp_path):
    # SCEPTer propagate_constellation, CPU backend, ISS at MJD 54729.
    # Reference from the same TLE's cysgp4 TEME states transformed to ITRS.
    path = tmp_path / "scepter.csv"
    path.write_text(
        "mjd,norad,sat_az,sat_el,sat_range_km\n"
        "54729.0,25544,65.35289530460471,-82.37118307504223,12988.937492801877\n"
        "54729.00001157408,25544,65.13564892663662,-82.38643538384534,12989.351563851353\n"
    )
    (track,) = load_tracks(path, observer=(116.67, -26.70, 0.377))
    expected = [
        [1057562.70869, -5596725.30290, 3578207.73639],
        [1062180.31578, -5593002.06738, 3582635.63501],
    ]
    assert_allclose(track.itrf_m, expected, rtol=0, atol=0.03)
    with pytest.raises(ValueError, match="scepter_frame"):
        load_tracks(path, observer=(116.67, -26.70, 0.377), scepter_frame="unknown")


def test_teme_npz_velocity_in_rotating_frame(tmp_path):
    path = tmp_path / "states.npz"
    t = np.array([-1, 0, 1])
    mjd = 60000.0 + t / 86400
    vel = np.zeros((3, 2, 3))
    vel[:, :, 1] = 7.5
    pos = np.array([[7000, 0, 0], [7100, 0, 0]]) + t[:, None, None] * vel
    np.savez(path, mjd=mjd, eci_pos=pos, eci_vel=vel, norad=[123, 456], flux_jy=[3, 7])
    a, b = load_tracks(path)
    assert (a.name, b.name) == ("123", "456")
    assert_allclose(a.flux_jy, [3, 3, 3])
    assert_allclose(b.flux_jy, [7, 7, 7])
    assert_allclose(np.linalg.norm(a.itrf_m[1]), 7e6)
    finite_diff = (a.itrf_m[-1] - a.itrf_m[0]) / 2
    assert_allclose(a.velocity_m_s[1], finite_diff, atol=0.002)
    assert np.linalg.norm(a.velocity_m_s[1]) == pytest.approx(6990, abs=1)


def test_teme_npz_single_source_without_velocity(tmp_path):
    path = tmp_path / "states.npz"
    np.savez(path, mjd=[60000], eci_pos=[[0, 0, 7000]], source="test")
    (track,) = load_tracks(path, flux_jy=8)
    assert track.name == "test"
    assert track.velocity_m_s is None
    assert_allclose(track.itrf_m[0, 2], 7e6)
    assert_allclose(track.flux_jy, [8])


def test_missing_epochs_in_legacy_npz(tmp_path):
    path = tmp_path / "satellite_info.npz"
    np.savez(path, obs_dist=[123])
    with pytest.raises(ValueError, match="mjd"):
        load_tracks(path)


def test_scepter_npz_observer_axis_and_precision(tmp_path):
    path = tmp_path / "states.npz"
    pos = np.array([[[[0, 0, 7000], [0, 0, 7100]]]], dtype=np.float32)
    np.savez(path, mjd=[60000], eci_pos=pos, eci_vel=np.zeros_like(pos, dtype=float))
    with pytest.warns(UserWarning, match="precision"):
        a, b = load_tracks(path)
    assert_allclose(np.linalg.norm(a.itrf_m[0]), 7e6)
    assert_allclose(np.linalg.norm(b.itrf_m[0]), 7.1e6)
    assert b.velocity_m_s.shape == (1, 3)
