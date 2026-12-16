"""Read externally propagated source trajectories into an Earth-fixed frame."""

from __future__ import annotations

import csv
from pathlib import Path
import warnings

import erfa
import numpy as np
from astropy import units as u
from astropy.coordinates import (
    CartesianDifferential,
    CartesianRepresentation,
    EarthLocation,
    ITRS,
    TEME,
)
from astropy.time import Time
from astropy.utils import iers
from scipy.interpolate import CubicHermiteSpline, CubicSpline


def _finite(values, name):
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


class Track:
    """One source, sampled in ITRF metres at UTC MJD seconds.

    Positions use a cubic spline, or cubic Hermite interpolation if Earth-fixed
    velocities (m/s) are supplied. Flux densities (Jy) interpolate linearly.
    """

    def __init__(self, name, time_s, itrf_m, flux_jy=1.0, velocity_m_s=None):
        self.name = str(name).strip()
        if not self.name:
            raise ValueError("Source name cannot be empty")
        self.time_s = _finite(time_s, "time_s").copy()
        if (
            self.time_s.ndim != 1
            or not self.time_s.size
            or np.any(np.diff(self.time_s) <= 0)
        ):
            raise ValueError(
                f"{self.name} needs a nonempty, strictly increasing time vector"
            )
        n = self.time_s.size
        self.itrf_m = _finite(itrf_m, "itrf_m").copy()
        if self.itrf_m.shape != (n, 3):
            raise ValueError("itrf_m must have shape (time, 3)")
        flux = _finite(flux_jy, "flux_jy")
        if flux.shape not in ((), (n,)) or np.any(flux < 0):
            raise ValueError(
                "flux_jy must be nonnegative and scalar or one value per time"
            )
        self.flux_jy = np.broadcast_to(flux, (n,)).copy()
        self.velocity_m_s = None
        if velocity_m_s is not None:
            self.velocity_m_s = _finite(velocity_m_s, "velocity_m_s").copy()
            if self.velocity_m_s.shape != (n, 3):
                raise ValueError("velocity_m_s must have shape (time, 3)")

        self._spline = None
        if n > 1:
            if self.velocity_m_s is None:
                self._spline = CubicSpline(self.time_s, self.itrf_m, extrapolate=False)
            else:
                self._spline = CubicHermiteSpline(
                    self.time_s, self.itrf_m, self.velocity_m_s, extrapolate=False
                )

    def at(self, times_s):
        """Return positions, velocities and fluxes for a vector of MS times.

        Allow two microseconds of roundoff at the endpoints (MJD days ↔
        seconds). A single sample is valid only at its epoch and has zero
        velocity unless an explicit velocity was provided.
        """
        t = _finite(times_s, "times_s")
        if t.ndim != 1:
            raise ValueError("times_s must be one-dimensional")
        start, end = self.time_s[[0, -1]]
        if np.any(t < start - 2e-6) or np.any(t > end + 2e-6):
            raise ValueError(
                f"Requested times outside track {self.name!r} coverage "
                f"[{start:.6f}, {end:.6f}] MJD seconds"
            )
        t = t.clip(start, end)
        flux = np.interp(t, self.time_s, self.flux_jy)
        if self._spline is None:
            pos = np.broadcast_to(self.itrf_m, (len(t), 3))
            vel = (
                np.zeros_like(pos)
                if self.velocity_m_s is None
                else np.broadcast_to(self.velocity_m_s, pos.shape)
            )
            return pos, vel, flux
        return self._spline(t), self._spline(t, 1), flux


def _observer_frame(observer, scepter_frame):
    if observer is None:
        raise ValueError(
            "SCEPTer look angles require observer=(lon_deg, lat_deg, height_km)"
        )
    site = _finite(observer, "observer")
    if site.shape != (3,) or abs(site[1]) > 90:
        raise ValueError(
            "Expected observer=(lon_deg, lat_deg, height_km) with |latitude| <= 90"
        )
    lon, lat, height = site
    ellipsoid = "WGS72" if scepter_frame == "cysgp4" else "WGS84"
    location = EarthLocation.from_geodetic(
        lon * u.deg, lat * u.deg, height * u.km, ellipsoid=ellipsoid
    )
    origin = u.Quantity(location.geocentric).to_value(u.m)
    sl, sb = np.sin(np.deg2rad([lon, lat]))
    cl, cb = np.cos(np.deg2rad([lon, lat]))
    # Rows are the observer's geodetic east, north and up axes in ITRF.
    axes = np.array([[-sl, cl, 0], [-sb * cl, -sb * sl, cb], [cb * cl, cb * sl, sb]])
    return origin, axes


def _from_look_angles(angles, origin, axes):
    az, el, distance_km = angles.T
    if np.any(np.abs(el) > 90) or np.any(distance_km <= 0):
        raise ValueError(
            "SCEPTer elevation must be in [-90, 90] and range must be positive"
        )
    az, el = np.deg2rad([az, el])
    enu = np.column_stack(
        (np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el))
    )
    return origin + (1000 * distance_km[:, None]) * (enu @ axes)


def _teme_to_itrs(mjd, state):
    times = Time(mjd, format="mjd", scale="utc")
    if state.ndim == 2:  # Broadcast over a shared satellite axis.
        times = times[:, None]
    with iers.conf.set_temp("auto_download", False):
        return TEME(state, obstime=times).transform_to(ITRS(obstime=times)).cartesian


def _cysgp4_to_itrs(mjd, positions):
    # cysgp4 rotates TEME into a pseudo-Earth-fixed frame with GMST(UTC).
    # Undo this before applying UT1 and polar motion through Astropy.
    angle = erfa.gmst82(2400000.5, mjd)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = positions.T
    state = CartesianRepresentation(
        (c * x - s * y) * u.m, (s * x + c * y) * u.m, z * u.m
    )
    return _teme_to_itrs(mjd, state).get_xyz(xyz_axis=-1).to_value(u.m)


def _load_csv(path, observer, flux_jy, scepter_frame):
    xyz = ("x_m", "y_m", "z_m")
    look = ("sat_az", "sat_el", "sat_range_km")
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        fields = set(reader.fieldnames or ())
        cartesian = fields.issuperset(("mjd", *xyz))
        scepter = fields.issuperset(("mjd", "norad", *look))
        if cartesian == scepter or len(fields) != len(reader.fieldnames or ()):
            raise ValueError(
                "Expected CSV columns mjd,x_m,y_m,z_m or mjd,norad,sat_az,sat_el,sat_range_km"
            )
        if scepter:
            origin, axes = _observer_frame(observer, scepter_frame)
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("wrong column count")
                name = (
                    row["norad"] if scepter else row.get("source", "source")
                ).strip()
                values = [float(row[key]) for key in (look if scepter else xyz)]
                groups.setdefault(name, []).append(
                    (float(row["mjd"]), *values, float(row.get("flux_jy", flux_jy)))
                )
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    if not groups:
        raise ValueError(f"No source samples in {path}")
    tracks = []
    for name, rows in groups.items():
        data = _finite(rows, name)
        positions = data[:, 1:4]
        if scepter:
            positions = _from_look_angles(positions, origin, axes)
            if scepter_frame == "cysgp4":
                positions = _cysgp4_to_itrs(data[:, 0], positions)
        tracks.append(Track(name, data[:, 0] * 86400, positions, data[:, 4]))
    return tracks


def _state_array(values, name):
    if values.dtype.kind == "f" and values.dtype.itemsize < 8:
        warnings.warn(
            f"{name} has limited precision. Use float64 propagation for phase studies.",
            stacklevel=3,
        )
    state = _finite(values, name)
    if state.ndim == 2:
        state = state[:, None, :]
    elif state.ndim == 4 and state.shape[1] == 1:
        # A SCEPTer propagation result can retain its singleton observer axis.
        state = state[:, 0]
    return state


def _load_npz(path, flux_jy):
    with np.load(path, allow_pickle=False) as arrays:
        if "mjd" not in arrays or "eci_pos" not in arrays:
            raise ValueError("Expected NPZ keys mjd (UTC days) and eci_pos (TEME km)")
        mjd = _finite(arrays["mjd"], "mjd")
        pos = _state_array(arrays["eci_pos"], "eci_pos")
        if (
            mjd.ndim != 1
            or pos.ndim != 3
            or pos.shape[::2] != (mjd.size, 3)
            or not pos.size
        ):
            raise ValueError(
                "Expected mjd (T,) and eci_pos (T,S,3), (T,1,S,3) or (T,3)"
            )
        nt, ns, _ = pos.shape
        names = arrays.get("source", arrays.get("norad", np.arange(ns)))
        names = np.char.strip(np.atleast_1d(names).astype(str))
        if names.shape != (ns,) or np.unique(names).size != ns:
            raise ValueError(
                "Expected one unique source name or NORAD ID per satellite"
            )
        flux = _finite(arrays.get("flux_jy", flux_jy), "flux_jy")
        if ns == 1 and flux.shape == (nt,):
            flux = flux[:, None]
        if flux.shape not in ((), (ns,), (nt, ns)):
            raise ValueError("Expected flux_jy scalar, (S,) or (T,S)")
        flux = np.broadcast_to(flux, (nt, ns))
        state = CartesianRepresentation(pos * u.km, xyz_axis=-1)
        if "eci_vel" in arrays:
            vel = _state_array(arrays["eci_vel"], "eci_vel")
            if vel.shape != pos.shape:
                raise ValueError("eci_vel must match eci_pos")
            state = state.with_differentials(
                CartesianDifferential(vel * u.km / u.s, xyz_axis=-1)
            )

    itrs = _teme_to_itrs(mjd, state)
    positions = itrs.get_xyz(xyz_axis=-1).to_value(u.m)
    velocities = None
    if itrs.differentials:
        velocities = itrs.differentials["s"].get_d_xyz(xyz_axis=-1).to_value(u.m / u.s)
    return [
        Track(
            name,
            mjd * 86400,
            positions[:, j],
            flux[:, j],
            None if velocities is None else velocities[:, j],
        )
        for j, name in enumerate(names)
    ]


def load_tracks(
    path, *, observer=None, flux_jy=1.0, scepter_frame="cysgp4"
) -> list[Track]:
    """Read ITRF CSV, SCEPTer propagate_constellation CSV, or TEME NPZ.

    SCEPTer CSV requires the original (lon_deg, lat_deg, height_km). By default
    undo cysgp4's WGS72 and GMST(UTC) geometry before converting TEME to ITRS.
    Use scepter_frame="wgs84" to take the angles directly in a WGS84 tangent
    frame. The supplied flux applies only when the file omits flux_jy.
    """
    if scepter_frame not in ("cysgp4", "wgs84"):
        raise ValueError("scepter_frame must be 'cysgp4' or 'wgs84'")
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return _load_csv(path, observer, flux_jy, scepter_frame)
    if path.suffix.lower() == ".npz":
        return _load_npz(path, flux_jy)
    raise ValueError("Expected a .csv or .npz source trajectory file")
