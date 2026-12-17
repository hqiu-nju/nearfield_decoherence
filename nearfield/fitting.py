"""Coherently refine a predicted point-source trajectory from visibility rows."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np
from scipy.optimize import least_squares

from .model import C, simulate_rows
from .tracks import Track


@dataclass
class NearFieldFit:
    """Fitted geometry at unique UTC epochs and model phase in input row order."""

    track: Track
    offset_m: np.ndarray
    time_s: np.ndarray
    position_m: np.ndarray
    distance_m: np.ndarray
    phase_rad: np.ndarray
    initial_snr: float
    snr: float
    flux_scale: float
    at_bound: bool


def _basis(ray):
    """Orthonormal columns along increasing longitude, latitude and range."""
    length = np.linalg.norm(ray)
    if not length:
        raise ValueError("Predicted source is at the array centre")
    radial = ray / length
    east = np.cross([0, 0, 1], radial)
    if not east.any():
        east = np.array([0, 1, 0])
    east /= np.linalg.norm(east)
    return np.column_stack((east, np.cross(radial, east), radial))


def _path_gradient(xyz, positions, p, q):
    """First-order change in Rq - Rp per metre of source translation."""

    def direction(indices):
        ray = positions - xyz[indices]
        return ray / np.linalg.norm(ray, axis=1, keepdims=True)

    return direction(q) - direction(p)


def _grid(gradient, frequency, half_width, grid_shape):
    if grid_shape is None:
        # Sample approximately four times per fastest predicted fringe.
        cycles = np.max(abs(gradient), axis=0) * half_width * frequency / C
        grid_shape = tuple(2 * int(n) + 1 for n in np.ceil(4 * cycles - 0.5))
        if prod(grid_shape) > 10_000:
            raise ValueError(
                f"Automatic grid {grid_shape} exceeds 10,000 trials. "
                "Narrow search_half_width_m or set grid_shape explicitly"
            )
    shape = np.asarray(grid_shape)
    if (
        shape.shape != (3,)
        or shape.dtype.kind not in "iu"
        or np.any(shape % 2 != 1)
        or np.any(shape < 1)
    ):
        raise ValueError("grid_shape must contain three positive odd integers")
    # Centres of equal cells, always including the original prediction.
    return product(*(np.arange(1 - int(n), int(n), 2) / n for n in shape))


def fit_nearfield(
    itrf_m,
    track: Track,
    vis_jy,
    *,
    time_s,
    antenna1,
    antenna2,
    uvw_m,
    frequency_hz,
    search_half_width_m,
    weights=None,
    flags=None,
    grid_shape=None,
    emission_band_hz=None,
    channel_width_hz=0.0,
    exposure_s=0.0,
    declination_rad=None,
    uvw_convention="casa",
    time_steps=1,
    light_time=True,
    reference_distance_m=None,
):
    """Fit one constant ITRF translation over a short arc of calibrated data.

    Pass (row, channel) Stokes I visibilities and the same row metadata and
    averaging settings as simulate_rows. Weights are inverse variances per
    real or imaginary component (default one). Flags, zero weights and
    autocorrelations exclude samples. Subtract other sources beforehand.

    search_half_width_m is a scalar or three positive bounds along increasing
    ITRF longitude, latitude and range about the predicted array-centred ray
    halfway through the observation. grid_shape overrides the estimated
    coarse sampling with three odd counts. (1, 1, 1) gives a local fit.

    Maximize the real weighted correlation with the unit-norm template. The
    track supplies the relative light curve. flux_scale multiplies its flux.
    The returned track changes only position. distance_m is slant range from
    the mean of all supplied antennas. Multiply vis_jy by exp(-1j*phase_rad)
    to focus, including any phase reversals from averaging.
    """
    xyz = np.asarray(itrf_m, float)
    times = np.asarray(time_s, float)
    freq = np.atleast_1d(np.asarray(frequency_hz, float))
    p, q = np.asarray(antenna1), np.asarray(antenna2)
    vis = np.asarray(vis_jy, complex)
    if vis.shape != (times.size, freq.size):
        raise ValueError("Expected vis_jy with shape (row, channel)")
    half = np.broadcast_to(np.asarray(search_half_width_m, float), (3,))
    if not np.all(np.isfinite(half) & (half > 0)):
        raise ValueError("search_half_width_m must be finite and positive")

    def simulate(source):
        return simulate_rows(
            xyz,
            [source],
            time_s=times,
            antenna1=p,
            antenna2=q,
            uvw_m=uvw_m,
            frequency_hz=freq,
            emission_band_hz=emission_band_hz,
            channel_width_hz=channel_width_hz,
            exposure_s=exposure_s,
            declination_rad=declination_rad,
            uvw_convention=uvw_convention,
            time_steps=time_steps,
            light_time=light_time,
            reference_distance_m=reference_distance_m,
        )

    prediction = simulate(track)
    weight = np.broadcast_to(
        1.0 if weights is None else np.asarray(weights, float), vis.shape
    )
    use = np.broadcast_to((p != q)[:, None], vis.shape).copy()
    if flags is not None:
        use &= ~np.broadcast_to(np.asarray(flags, bool), vis.shape)
    if np.any(use & (~np.isfinite(weight) | (weight < 0))):
        raise ValueError("Unflagged weights must be finite and nonnegative")
    use &= weight > 0
    sqrt_weight = np.sqrt(weight[use])
    data = sqrt_weight * vis[use]
    data_norm = np.linalg.norm(data)
    if not np.isfinite(data_norm) or data_norm == 0:
        raise ValueError("Need finite, nonzero data on usable cross-correlations")

    epochs, index = np.unique(times, return_inverse=True)
    centre = xyz.mean(axis=0)
    midpoint = (epochs[0] + epochs[-1]) / 2
    axes = _basis(track.at([midpoint])[0][0] - centre)
    positions = track.at(epochs)[0]
    rows = (use & (prediction != 0)).any(axis=1)
    if not rows.any():
        raise ValueError("No nonzero model on usable samples")
    gradient = _path_gradient(xyz, positions[index[rows]], p[rows], q[rows])
    if np.linalg.matrix_rank(gradient) < 3:
        raise ValueError("Selected baselines and times do not constrain a 3D position")

    transform = axes * half

    def translated(x):
        return Track(
            track.name,
            track.time_s,
            track.itrf_m + transform @ x,
            track.flux_jy,
            track.velocity_m_s,
        )

    def normalize(model):
        weighted = sqrt_weight * model[use]
        norm = np.linalg.norm(weighted)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("No finite, nonzero model on usable samples")
        return weighted / norm, norm

    def template(x):
        model = simulate(translated(x)) if np.any(x) else prediction
        return normalize(model)[0]

    def score(x):
        return float(np.vdot(template(x), data).real)

    initial = score(np.zeros(3))
    grid = _grid(gradient @ axes, freq[use.any(axis=0)].max(), half, grid_shape)
    seed = np.asarray(max(grid, key=score))

    # Both vectors have unit norm, so minimizing their squared separation
    # maximizes the same S/N as the grid search. Never unwrap noisy phases.
    unit_data = data / data_norm

    def residual(x):
        return (template(x) - unit_data).view(float)

    # A physical step avoids roundoff from differencing Earth-sized positions.
    step = np.maximum(1e-4, 1e-3 / half)

    def jacobian(x):
        return np.column_stack(
            [
                (residual(x + delta) - residual(x - delta)) / (2 * h)
                for delta, h in zip(np.diag(step), step)
            ]
        )

    result = least_squares(residual, seed, jac=jacobian, bounds=(-1, 1), x_scale="jac")
    if not result.success:
        raise RuntimeError(f"Near-field fit failed: {result.message}")
    fitted = translated(result.x)
    model = simulate(fitted)
    unit_model, norm = normalize(model)
    snr = float(np.vdot(unit_model, data).real)
    position = fitted.at(epochs)[0]
    return NearFieldFit(
        track=fitted,
        offset_m=transform @ result.x,
        time_s=epochs,
        position_m=position,
        distance_m=np.linalg.norm(position - centre, axis=1),
        phase_rad=np.angle(model),
        initial_snr=initial,
        snr=snr,
        flux_scale=snr / norm,
        at_bound=bool(np.any(result.active_mask)),
    )
