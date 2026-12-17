"""Recovery of position, slant range and coherent S/N from a biased track."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from nearfield import Track, fit_nearfield, simulate_rows
from nearfield.model import C


@pytest.fixture
def observation():
    origin = np.array([6378137.0, 0, 0])
    xyz = origin + np.array(
        [
            [0, 0, 0],
            [0, -1200, 80],
            [0, 1400, 750],
            [0, 250, -1300],
            [0, -450, -350],
            [0, 50, 750],
            [0, -50, -800],
        ]
    )
    p, q = np.triu_indices(len(xyz), 1)
    epochs = np.array([0.1, -0.1, 0.0])
    p, q = np.tile(p, 3), np.tile(q, 3)
    grid = {
        "time_s": np.repeat(epochs, len(p) // 3),
        "antenna1": p,
        "antenna2": q,
        "uvw_m": (xyz[q] - xyz[p])[:, [1, 2, 0]],
        "uvw_convention": "ant2-ant1",
        "frequency_hz": np.linspace(800e6, 1.3e9, 9),
    }
    times = np.array([-1, 1])
    pos = xyz.mean(axis=0) + [400000, 0, 0] + times[:, None] * [200, 5000, 2500]
    return xyz, Track("prediction", times, pos), grid


def test_wrapped_phase_and_range(observation):
    xyz, predicted, grid = observation
    shift = np.array([7200, 64, -42])
    # Construct independent spherical-wave data, multiple fringes from the seed.
    pos = predicted.at(grid["time_s"])[0] + shift
    rp = np.linalg.norm(pos - xyz[grid["antenna1"]], axis=1)
    rq = np.linalg.norm(pos - xyz[grid["antenna2"]], axis=1)
    phase = (rq - rp)[:, None] * (2 * np.pi / C) * grid["frequency_hz"]
    vis = 4.5 * np.exp(1j * phase)
    fit = fit_nearfield(
        xyz,
        predicted,
        vis,
        **grid,
        light_time=False,
        search_half_width_m=(80, 60, 12000),
    )
    assert not fit.at_bound
    assert_allclose(fit.offset_m, shift, atol=1e-3)
    assert_allclose(fit.time_s, [-0.1, 0, 0.1])
    actual = predicted.at(fit.time_s)[0] + shift
    assert_allclose(fit.position_m, actual, rtol=0, atol=1e-3)
    assert_allclose(
        fit.distance_m,
        np.linalg.norm(actual - xyz.mean(axis=0), axis=1),
        rtol=0,
        atol=1e-3,
    )
    assert_allclose(vis * np.exp(-1j * fit.phase_rad), 4.5, atol=1e-6)
    assert_allclose(fit.snr, 4.5 * np.sqrt(vis.size))
    assert_allclose(fit.flux_scale, 4.5)
    assert fit.snr > fit.initial_snr


def test_weighted_noisy_averages(observation):
    xyz, predicted, grid = observation
    grid.update(
        exposure_s=0.014, declination_rad=0.3, time_steps=2, channel_width_hz=1e6
    )
    shift = np.array([-3250, 7.0, -11.0])
    truth = Track("truth", predicted.time_s, predicted.itrf_m + shift, 6)
    vis = simulate_rows(xyz, [truth], **grid)
    rng = np.random.default_rng(45)
    sigma = rng.uniform(0.2, 0.6, vis.shape)
    vis += sigma * (rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape))
    flags = rng.random(vis.shape) < 0.2
    weights = sigma**-2
    weights[:, 1] = 0
    vis[:, 1] = 1e8
    vis[flags] = np.nan
    fit = fit_nearfield(
        xyz,
        predicted,
        vis,
        weights=weights,
        flags=flags,
        **grid,
        search_half_width_m=(20, 20, 6000),
    )
    assert abs(fit.offset_m[0] - shift[0]) < 200
    assert_allclose(fit.offset_m[1:], shift[1:], atol=0.5)
    assert_allclose(fit.flux_scale, 6, atol=0.1)
    assert fit.snr > fit.initial_snr
    model = simulate_rows(xyz, [fit.track], **grid)
    use = ~flags & (weights > 0)
    norm = np.sqrt(np.sum(weights[use] * abs(model[use]) ** 2))
    coherent = np.sum(weights[use] * vis[use] * model[use].conj())
    assert_allclose(fit.snr, coherent.real / norm)
    assert_allclose(fit.phase_rad, np.angle(model))


def test_reports_clipped_search(observation):
    xyz, predicted, grid = observation
    truth = Track("outside", predicted.time_s, predicted.itrf_m + [0, 4, 0])
    vis = simulate_rows(xyz, [truth], **grid)
    fit = fit_nearfield(xyz, predicted, vis, **grid, search_half_width_m=(2, 3, 5000))
    assert fit.at_bound
    assert_allclose(fit.offset_m[1], 2)


@pytest.mark.parametrize(
    "extra",
    [
        {"weights": -1},
        {"flags": True},
        {"weights": 0},
        {"grid_shape": (2, 3, 3)},
        {"search_half_width_m": (1, 0, 3)},
    ],
)
def test_bad_fit_inputs(observation, extra):
    xyz, track, grid = observation
    vis = simulate_rows(xyz, [track], **grid)
    grid.update(search_half_width_m=10)
    with pytest.raises(ValueError):
        fit_nearfield(xyz, track, vis, **(grid | extra))


def test_degenerate_baselines(observation):
    xyz, track, grid = observation
    vis = simulate_rows(xyz, [track], **grid)
    flags = np.ones(vis.shape, bool)
    flags[:2] = False
    with pytest.raises(ValueError, match="3D position"):
        fit_nearfield(xyz, track, vis, **grid, search_half_width_m=20, flags=flags)


def test_excludes_autocorrelations_and_preserves_prediction(observation):
    xyz, predicted, grid = observation
    grid["antenna2"][0] = grid["antenna1"][0]
    grid["uvw_m"][0] = 0
    vis = simulate_rows(xyz, [predicted], **grid)
    vis[0] = np.nan
    fit = fit_nearfield(
        xyz, predicted, vis, **grid, search_half_width_m=1, grid_shape=(1, 1, 1)
    )
    assert_allclose(fit.offset_m, 0)
    assert_allclose(fit.snr, np.sqrt(vis[1:].size))
    assert_allclose(fit.initial_snr, fit.snr)


def test_no_source_on_selected_rows(observation):
    xyz, predicted, grid = observation
    vis = simulate_rows(xyz, [predicted], **grid)
    dark = Track("dark", predicted.time_s, predicted.itrf_m, 0)
    with pytest.raises(ValueError, match="nonzero model"):
        fit_nearfield(xyz, dark, vis, **grid, search_half_width_m=1)
