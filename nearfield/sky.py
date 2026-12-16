"""Populate an observation's sampling grid with a synthetic far-field sky."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import C, OMEGA
from .ms import DELAY, MODEL, _copy_ms, _grid_chunks, _metadata


@dataclass(frozen=True)
class PointSource:
    """Unpolarized, flat-spectrum point at projected east/north SIN offsets."""

    east_arcmin: float
    north_arcmin: float
    flux_jy: float

    def direction(self):
        """Return (l, m, n-1) with stable evaluation near the phase centre."""
        east, north = np.deg2rad([self.east_arcmin, self.north_arcmin]) / 60
        r2 = east * east + north * north
        if not np.isfinite(r2) or r2 >= 1:
            raise ValueError("Point source must be inside the SIN projection")
        if not np.isfinite(self.flux_jy) or self.flux_jy < 0:
            raise ValueError("Point source flux must be finite and nonnegative")
        return np.array([east, north, -r2 / (1 + np.sqrt(1 - r2))])


def _sky_rows(sources, uvw, dec, freq, width, exposure):
    """CASA positive phase, rectangular channels and a linear fringe per dump."""
    u, v, w = uvw.T
    cd, sd = np.cos(dec), np.sin(dec)
    # Derivative of the stored UVW for a fixed equatorial phase centre.
    duvw = OMEGA * np.column_stack((w * cd - v * sd, u * sd, -u * cd))
    result = np.zeros((len(uvw), len(freq)), dtype=complex)
    for source in sources:
        direction = source.direction()
        delay = (uvw @ direction) / C
        cycles_per_hz = (duvw @ direction) * exposure / C
        signal = np.exp((2j * np.pi * delay[:, None]) * freq)
        signal *= np.sinc(delay[:, None] * width)
        signal *= np.sinc(cycles_per_hz[:, None] * freq)
        result += source.flux_jy * signal
    return result


def simulate_farfield_ms(template, output, sources, *, chunk_rows=1024):
    """Make a new noise-free MS with point-source visibilities in DATA (Jy).

    Use a single fixed field and CASA UVW in metres. Preserve the template's
    timestamps, baseline order, channels, correlations, flags and weights.
    Replace even flagged DATA cells and discard stale visibility models and
    corrections in the copy so no measured signal enters the simulation.
    """
    sources = tuple(sources)
    if not sources or not all(isinstance(s, PointSource) for s in sources):
        raise ValueError("Supply at least one PointSource")
    for source in sources:
        source.direction()
    with _copy_ms(template, output, chunk_rows) as ms:
        if not ms.nrows() or "DATA" not in ms.colnames():
            raise ValueError("Expected a nonempty Measurement Set with DATA")
        dtype = {"complex": np.complex64, "dcomplex": np.complex128}.get(
            ms.getcoldesc("DATA")["valueType"]
        )
        if dtype is None:
            raise ValueError("DATA must be a complex visibility column")
        _, declinations, grids = _metadata(ms, time_average=True)
        fields = np.unique(ms.getcol("FIELD_ID"))
        if len(fields) != 1 or not 0 <= fields[0] < len(declinations):
            raise ValueError("Select one valid field for the synthetic sky")
        dec = declinations[fields[0]]
        stale = {
            MODEL,
            DELAY,
            "MODEL_DATA",
            "CORRECTED_DATA",
            "FOCUSED_DATA",
            "FARFIELD_DATA",
            "FLOAT_DATA",
            "LAG_DATA",
        }
        remove = sorted(stale.intersection(ms.colnames()))
        if remove:
            ms.removecols(remove)
        ms.putcolkeyword("DATA", "QuantumUnits", ["Jy"])
        ms.putcolkeyword(
            "DATA",
            "FARFIELD_SKY",
            {
                "east_arcmin": np.array([s.east_arcmin for s in sources], float),
                "north_arcmin": np.array([s.north_arcmin for s in sources], float),
                "flux_jy": np.array([s.flux_jy for s in sources], float),
            },
        )
        for indices, ddid, freq, width, corr, response in _grid_chunks(
            ms, grids, chunk_rows
        ):
            if not np.isin(corr, np.arange(1, 13)).all():
                raise ValueError(f"Unsupported CORR_TYPE {corr}")
            with ms.selectrows(indices.tolist()) as rows:
                exposure = rows.getcol("EXPOSURE")
                if np.any(exposure < 0):
                    raise ValueError("Negative EXPOSURE")
                vis = _sky_rows(sources, rows.getcol("UVW"), dec, freq, width, exposure)
                values = (vis[:, :, None] * response).astype(dtype)
                if not np.isfinite(values).all():
                    raise ValueError("Non-finite far-field simulation")
                if values.shape != rows.getcol("FLAG").shape:
                    raise ValueError(f"FLAG shape disagrees with DATA_DESC_ID {ddid}")
                rows.putcol("DATA", values)
    return Path(output).absolute()
