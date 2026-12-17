"""Near-field point-source measurement equation in SI units and Jy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from astropy.coordinates import EarthLocation

from .tracks import Track

C = 299_792_458.0  # m/s
OMEGA = 7.292115e-5  # rad/s


def _band_mask(frequency_hz, band_hz):
    """Select whole channels by centre frequency in the interval [low, high)."""
    edges = np.asarray(band_hz, float)
    if (
        edges.shape != (2,)
        or not np.isfinite(edges).all()
        or not 0 <= edges[0] < edges[1]
    ):
        raise ValueError("Expected finite band edges with 0 <= low < high in Hz")
    return (frequency_hz >= edges[0]) & (frequency_hz < edges[1])


def _rotate_back(xyz, angle):
    """Express emission-frame vectors in the terrestrial frame at reception."""
    x, y, z = xyz.T
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack((c * x + s * y, c * y - s * x, z))


def _range_rate(station, position, velocity, light_time):
    """Per-row path length and derivative at a common reception time.

    During propagation assume constant Earth-fixed velocity and spin. With
    q = R(-omega*tau) (position - velocity*tau), solve c*tau = |q-station|.
    The derivative includes the implicit dependence of q on tau.
    """
    line = position - station
    distance = np.linalg.norm(line, axis=1)
    if light_time:
        for _ in range(3):
            tau = distance / C
            q = _rotate_back(position - velocity * tau[:, None], OMEGA * tau)
            line = q - station
            distance = np.linalg.norm(line, axis=1)
        velocity = _rotate_back(velocity, OMEGA * tau)
    if np.any(distance == 0):
        raise ValueError("Source coincides with a receiving antenna")
    direction = line / distance[:, None]
    rate = np.sum(direction * velocity, axis=1)
    if light_time:
        spin = OMEGA * (q[:, 0] * direction[:, 1] - q[:, 1] * direction[:, 0])
        rate /= 1 + (rate + spin) / C
    return distance, rate


def _tracking(uvw_m, dec, offset_s):
    """Rotate a fixed equatorial pointing from the row centroid by offset_s."""
    u, v, w = uvw_m.T
    h = OMEGA * offset_s
    cd = np.cos(dec)
    x = w * cd - v * np.sin(dec)
    # x and u are the baseline projections in the equatorial plane.
    w_t = w + cd * ((np.cos(h) - 1) * x - np.sin(h) * u)
    w_rate = -OMEGA * cd * (u * np.cos(h) + x * np.sin(h))
    return w_t, w_rate


def _array_up(centre):
    location = EarthLocation.from_geocentric(*centre, unit="m")
    lon, lat = location.lon.rad, location.lat.rad
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def simulate_rows(
    itrf_m,
    tracks: Sequence[Track],
    *,
    time_s,
    antenna1,
    antenna2,
    uvw_m,
    frequency_hz,
    emission_band_hz=None,
    channel_width_hz=0.0,
    exposure_s=0.0,
    declination_rad=None,
    uvw_convention="casa",
    time_steps=1,
    light_time=True,
    min_elevation_deg=None,
    reference_distance_m=None,
):
    """Return complex128 Stokes I (row, channel) in Jy for one frequency grid.

    itrf_m is (antenna, 3). Times are UTC MJD seconds, UVW is (row, 3)
    at each exposure centroid. 'casa' uses antenna1 minus antenna2. For
    SCEPTer UVW use 'ant2-ant1'. Both give CASA-ordered visibilities.
    Exposure and declination may be scalars or one per row. Width may be
    scalar or per channel. Zero widths or exposures disable that average.
    emission_band_hz=(low, high) limits all tracks to whole channels with
    centres in [low, high). Other channels retain zero signal.

    A rectangular channel is integrated analytically at each sub-exposure
    midpoint. The time integral uses a local linear phase approximation and
    a constant envelope over each of time_steps equal sub-exposures.
    """
    xyz = np.asarray(itrf_m, dtype=float)
    t = np.asarray(time_s, dtype=float)
    p, q = np.asarray(antenna1), np.asarray(antenna2)
    uvw = np.asarray(uvw_m, dtype=float)
    freq = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    if not tracks:
        raise ValueError("Supply at least one source track")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("itrf_m must have shape (antenna, 3)")
    if t.ndim != 1 or not t.size or uvw.shape != (t.size, 3):
        raise ValueError("Expected time_s (row,) and uvw_m (row, 3)")
    for indices in (p, q):
        if (
            indices.shape != t.shape
            or indices.dtype.kind not in "iu"
            or indices.min() < 0
            or indices.max() >= len(xyz)
        ):
            raise ValueError("Invalid antenna indices for these rows")
    if freq.ndim != 1 or not freq.size or np.any(freq <= 0):
        raise ValueError("frequency_hz must contain positive channel frequencies")
    width = np.abs(np.broadcast_to(np.asarray(channel_width_hz, float), freq.shape))
    exposure = np.broadcast_to(np.asarray(exposure_s, float), t.shape)
    if (
        np.any(exposure < 0)
        or not isinstance(time_steps, (int, np.integer))
        or time_steps < 1
    ):
        raise ValueError("Require exposure_s >= 0 and a positive integer time_steps")
    if declination_rad is None:
        if exposure.any():
            raise ValueError("Time averaging requires declination_rad")
        declination_rad = 0.0
    dec = np.broadcast_to(np.asarray(declination_rad, float), t.shape)
    if np.any(np.abs(dec) > np.pi / 2):
        raise ValueError("declination_rad must be in [-pi/2, pi/2]")
    if not all(np.isfinite(x).all() for x in (xyz, t, uvw, freq, width, exposure, dec)):
        raise ValueError("Non-finite array or observation metadata")
    if uvw_convention == "ant2-ant1":
        uvw = -uvw
    elif uvw_convention != "casa":
        raise ValueError("Expected uvw_convention='casa' or 'ant2-ant1'")
    if reference_distance_m is not None:
        if not np.isfinite(reference_distance_m) or reference_distance_m <= 0:
            raise ValueError("reference_distance_m must be finite and positive")
    if min_elevation_deg is not None:
        if not -90 <= min_elevation_deg <= 90:
            raise ValueError("min_elevation_deg must be between -90 and 90")
        centre = xyz.mean(axis=0)
        up = _array_up(centre)
        threshold = np.sin(np.deg2rad(min_elevation_deg))

    band = (
        slice(None) if emission_band_hz is None else _band_mask(freq, emission_band_hz)
    )
    nchan = freq.size
    freq, width = freq[band], width[band]
    vis = np.zeros((t.size, freq.size), dtype=np.complex128)
    station_p, station_q = xyz[p], xyz[q]
    duration = exposure / time_steps
    for step in range(time_steps):
        offset = (step + 0.5 - time_steps / 2) * duration
        w, w_rate = _tracking(uvw, dec, offset)
        epochs, row = np.unique(t + offset, return_inverse=True)
        for track in tracks:
            pos, vel, flux = track.at(epochs)
            if min_elevation_deg is not None:
                ray = pos - centre
                flux = np.where(
                    ray @ up >= threshold * np.linalg.norm(ray, axis=1), flux, 0
                )
            if not flux.any():
                continue
            pos, vel = pos[row], vel[row]
            rp, vp = _range_rate(station_p, pos, vel, light_time)
            rq, vq = _range_rate(station_q, pos, vel, light_time)
            # For CASA W = (Pp - Pq).s0. In the plane-wave limit this
            # becomes the usual +2 pi i (ul + vm + w(n - 1))/lambda.
            delay = (rq - rp - w) / C
            delay_rate = (vq - vp - w_rate) / C
            amplitude = flux[row]
            if reference_distance_m is not None:
                amplitude *= reference_distance_m**2 / (rp * rq)
            signal = np.exp((2j * np.pi * delay[:, None]) * freq)
            if width.any():
                signal *= np.sinc(delay[:, None] * width)
            if duration.any():
                signal *= np.sinc((delay_rate * duration)[:, None] * freq)
            vis += amplitude[:, None] * signal
    vis /= time_steps
    if emission_band_hz is None:
        return vis
    result = np.zeros((t.size, nchan), dtype=np.complex128)
    result[:, band] = vis
    return result
