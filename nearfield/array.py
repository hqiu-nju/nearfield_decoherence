"""Build a regular time and baseline grid without a template MS."""

from __future__ import annotations

import numpy as np
from astropy.coordinates import ITRS, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from .model import simulate_rows


def simulate_array(
    itrf_m,
    tracks,
    *,
    mjd,
    phase_centre_deg,
    frequency_hz,
    emission_band_hz=None,
    channel_width_hz=0.0,
    exposure_s=0.0,
    time_steps=1,
    light_time=True,
    min_elevation_deg=None,
    reference_distance_m=None,
):
    """Simulate all cross-correlations for a fixed ICRS (RA, Dec) in degrees.

    Pass a SCEPTer ArrayLayout.itrf_m or any (antenna, 3) ITRF array in
    metres. Output is a dict suitable for np.savez. vis_jy is Stokes I
    (time, baseline, channel), uvw_m is (time, baseline, 3) in CASA order.
    """
    xyz = np.asarray(itrf_m, dtype=float)
    times = np.atleast_1d(np.asarray(mjd, dtype=float))
    freq = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    centre = np.asarray(phase_centre_deg, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
        raise ValueError("Provide at least two ITRF antenna positions")
    if times.ndim != 1 or not times.size or centre.shape != (2,):
        raise ValueError("Expected UTC mjd (time,) and phase_centre_deg (ra, dec)")
    width = np.broadcast_to(channel_width_hz, freq.shape)
    exposure = np.broadcast_to(exposure_s, times.shape)
    p, q = np.triu_indices(len(xyz), k=1)
    baseline = xyz[p] - xyz[q]
    source = SkyCoord(*centre, unit="deg", frame="icrs")
    with iers.conf.set_temp("auto_download", False):
        pointing = source.transform_to(
            ITRS(obstime=Time(times, format="mjd", scale="utc"))
        )
    lon, dec = pointing.spherical.lon.rad, pointing.spherical.lat.rad
    w = pointing.cartesian.xyz.value.T
    u = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
    axes = np.stack((u, np.cross(w, u), w), axis=-1)
    uvw = baseline @ axes

    vis = np.empty((len(times), len(p), len(freq)), dtype=np.complex128)
    for i, epoch in enumerate(times):
        vis[i] = simulate_rows(
            xyz,
            tracks,
            time_s=np.full(len(p), epoch * 86400),
            antenna1=p,
            antenna2=q,
            uvw_m=uvw[i],
            frequency_hz=freq,
            emission_band_hz=emission_band_hz,
            channel_width_hz=width,
            exposure_s=exposure[i],
            declination_rad=dec[i],
            time_steps=time_steps,
            light_time=light_time,
            min_elevation_deg=min_elevation_deg,
            reference_distance_m=reference_distance_m,
        )
    return dict(
        itrf_m=xyz,
        mjd=times,
        phase_centre_deg=centre,
        antenna1=p,
        antenna2=q,
        uvw_m=uvw,
        frequency_hz=freq,
        channel_width_hz=width,
        exposure_s=exposure,
        vis_jy=vis,
    )
