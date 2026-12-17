"""Stream MSv2 observations to independent copies for simulation or rephasing."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np

from .model import C, _range_rate, simulate_rows

MODEL = "NEARFIELD_DATA"
DELAY = "NEARFIELD_DELAY"


def _tables():
    try:
        import casacore.tables as ct
    except ImportError as exc:
        raise ImportError(
            "Measurement Set I/O requires python-casacore. See README.md."
        ) from exc
    return ct


def _check_column(table, column, unit, frames=None):
    keywords = table.getcolkeywords(column)
    if any(u != unit for u in keywords.get("QuantumUnits", [])):
        raise ValueError(f"{column} must be in {unit}")
    if frames:
        info = keywords.get("MEASINFO", {})
        if "VarRefCol" in info or info.get("Ref") not in frames:
            raise ValueError(f"{column} needs a fixed frame in {frames}, got {info}")


def _metadata(ms, time_average):
    ct = _tables()
    _check_column(ms, "TIME_CENTROID", "s", ("UTC",))
    _check_column(ms, "UVW", "m")
    _check_column(ms, "EXPOSURE", "s")
    with ct.table(ms.getkeyword("ANTENNA"), ack=False) as antennas:
        _check_column(antennas, "POSITION", "m", ("ITRF",))
        positions = antennas.getcol("POSITION")

    declinations = None
    if time_average:
        with ct.table(ms.getkeyword("FIELD"), ack=False) as fields:
            _check_column(fields, "PHASE_DIR", "rad", ("J2000", "ICRS"))
            if np.any(fields.getcol("NUM_POLY") != 0) or (
                "EPHEMERIS_ID" in fields.colnames()
                and np.any(fields.getcol("EPHEMERIS_ID") >= 0)
            ):
                raise ValueError("Time averaging requires fixed phase centres")
            declinations = fields.getcol("PHASE_DIR")[:, 0, 1]

    with ct.table(ms.getkeyword("DATA_DESCRIPTION"), ack=False) as desc:
        spw = desc.getcol("SPECTRAL_WINDOW_ID")
        pol = desc.getcol("POLARIZATION_ID")

    grids = {}
    with (
        ct.table(ms.getkeyword("SPECTRAL_WINDOW"), ack=False) as windows,
        ct.table(ms.getkeyword("POLARIZATION"), ack=False) as polarizations,
    ):
        _check_column(windows, "CHAN_FREQ", "Hz")
        _check_column(windows, "CHAN_WIDTH", "Hz")
        for ddid, (s, p) in enumerate(zip(spw, pol)):
            if not 0 <= s < windows.nrows() or not 0 <= p < polarizations.nrows():
                raise ValueError(f"Invalid DATA_DESCRIPTION row {ddid}")
            freq = windows.getcell("CHAN_FREQ", int(s))
            width = windows.getcell("CHAN_WIDTH", int(s))
            frame = windows.getcell("MEAS_FREQ_REF", int(s))
            corr = polarizations.getcell("CORR_TYPE", int(p))
            # Unpolarized CASA normalization. I, RR, LL, XX and YY carry I.
            response = np.isin(corr, [1, 5, 8, 9, 12])
            grids[ddid] = (freq, width, frame, corr, response)
    return positions, declinations, grids


def ms_times_mjd(template):
    """Sorted unique UTC centroid times in MJD days for an external propagator."""
    ct = _tables()
    with ct.table(str(template), ack=False) as ms:
        _check_column(ms, "TIME_CENTROID", "s", ("UTC",))
        return np.unique(ms.getcol("TIME_CENTROID")) / 86400


def _grid_chunks(ms, grids, chunk_rows):
    """Group rows by data description so variable-shaped cells stay separate."""
    for start in range(0, ms.nrows(), chunk_rows):
        count = min(chunk_rows, ms.nrows() - start)
        ids = ms.getcol("DATA_DESC_ID", start, count)
        for ddid in np.unique(ids):
            if ddid not in grids:
                raise ValueError(f"Invalid DATA_DESC_ID {ddid}")
            freq, width, frame, corr, response = grids[ddid]
            if frame != 5 or not np.all(np.isfinite(freq) & (freq > 0)):
                raise ValueError(
                    f"DATA_DESC_ID {ddid} needs positive topocentric (TOPO) frequencies"
                )
            indices = start + np.flatnonzero(ids == ddid)
            yield indices, ddid, freq, width, corr, response


def _write_model(
    ms, tracks, add_to, chunk_rows, time_average, bandwidth_average, options
):
    ct = _tables()
    if not ms.nrows():
        raise ValueError("Empty Measurement Set")
    if MODEL in ms.colnames():
        raise ValueError(f"{MODEL} already exists in the template")
    if add_to is not None:
        if add_to not in ("DATA", "CORRECTED_DATA") or add_to not in ms.colnames():
            raise ValueError(
                "add_to must name an existing DATA or CORRECTED_DATA column"
            )
        if ms.getcoldesc(add_to)["valueType"] not in ("complex", "dcomplex"):
            raise ValueError(f"{add_to} must contain complex visibilities")
        units = ms.getcolkeywords(add_to).get("QuantumUnits", [])
        if not len(units):
            warnings.warn(
                f"{add_to} has no declared units. Assuming calibrated Jy.", stacklevel=2
            )
        elif any(unit.lower() != "jy" for unit in units):
            raise ValueError(f"Cannot add Jy to {add_to} in {units}")

    positions, dec, grids = _metadata(ms, time_average)
    description = ct.makearrcoldesc(
        MODEL,
        0j,
        ndim=2,
        valuetype="complex",
        comment="Simulated near-field visibility",
        keywords={"QuantumUnits": ["Jy"]},
    )
    ms.addcols(ct.maketabdesc(description))
    for indices, ddid, freq, width, corr, response in _grid_chunks(
        ms, grids, chunk_rows
    ):
        if not np.isin(corr, np.arange(1, 13)).all():
            raise ValueError(f"Unsupported CORR_TYPE {corr}")
        with ms.selectrows(indices.tolist()) as rows:
            row_dec = None
            if time_average:
                fields = rows.getcol("FIELD_ID")
                if fields.min() < 0 or fields.max() >= len(dec):
                    raise ValueError("Invalid FIELD_ID")
                row_dec = dec[fields]
            vis = simulate_rows(
                positions,
                tracks,
                time_s=rows.getcol("TIME_CENTROID"),
                antenna1=rows.getcol("ANTENNA1"),
                antenna2=rows.getcol("ANTENNA2"),
                uvw_m=rows.getcol("UVW"),
                frequency_hz=freq,
                channel_width_hz=width if bandwidth_average else 0,
                exposure_s=rows.getcol("EXPOSURE") if time_average else 0,
                declination_rad=row_dec,
                **options,
            )
            model = (vis[:, :, None] * response).astype(np.complex64)
            if not np.isfinite(model).all():
                raise ValueError("Simulated visibility exceeds complex64 range")
            flags = rows.getcol("FLAG")
            if flags.shape != model.shape:
                raise ValueError(f"FLAG shape disagrees with DATA_DESC_ID {ddid}")
            rows.putcol(MODEL, model)
            if add_to is not None:
                data = rows.getcol(add_to)
                if data.shape != model.shape:
                    raise ValueError(
                        f"{add_to} shape disagrees with DATA_DESC_ID {ddid}"
                    )
                flags |= rows.getcol("FLAG_ROW")[:, None, None]
                np.add(data, model, out=data, where=~flags)
                rows.putcol(add_to, data)


def simulate_ms(
    template,
    output,
    tracks,
    *,
    add_to=None,
    chunk_rows=1024,
    time_average=True,
    bandwidth_average=True,
    emission_band_hz=None,
    uvw_convention="casa",
    time_steps=1,
    light_time=True,
    min_elevation_deg=None,
    reference_distance_m=None,
):
    """Make an independent MS copy containing NEARFIELD_DATA.

    Optionally also add the model to unflagged samples in DATA or
    CORRECTED_DATA. Refuse existing destinations and publish only after
    all chunks succeed. Return the absolute path of the new MS.
    """
    options = dict(
        emission_band_hz=emission_band_hz,
        uvw_convention=uvw_convention,
        time_steps=time_steps,
        light_time=light_time,
        min_elevation_deg=min_elevation_deg,
        reference_distance_m=reference_distance_m,
    )
    with _copy_ms(template, output, chunk_rows) as dest:
        _write_model(
            dest, tracks, add_to, chunk_rows, time_average, bandwidth_average, options
        )
    return Path(output).absolute()


@contextmanager
def _copy_ms(template, output, chunk_rows):
    """Publish a deep copy only after all column writes have succeeded."""
    ct = _tables()
    template = Path(template).resolve(strict=True)
    output = Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"Output already exists: {output}")
    if template in output.resolve().parents:
        raise ValueError("Output must be outside the input Measurement Set")
    if not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".nearfield-") as scratch:
        staged = str(Path(scratch) / "staged.ms")
        with ct.table(str(template), readonly=True, ack=False) as src:
            src.copy(staged, deep=True).close()
        with ct.table(staged, readonly=False, ack=False) as dest:
            yield dest
            dest.flush()
            if os.path.lexists(output):
                raise FileExistsError(f"Output already exists: {output}")
            dest.rename(str(output))


def _track_delay(rows, positions, track, light_time, uvw_convention, time_offset_s):
    """Residual delay in seconds at the row centroid, independent of flux."""
    times = rows.getcol("TIME_CENTROID") + time_offset_s
    epochs, index = np.unique(times, return_inverse=True)
    pos, vel, _ = track.at(epochs)
    p, q = rows.getcol("ANTENNA1"), rows.getcol("ANTENNA2")
    for antennas in (p, q):
        if antennas.min() < 0 or antennas.max() >= len(positions):
            raise ValueError("Invalid antenna indices")
    rp, _ = _range_rate(positions[p], pos[index], vel[index], light_time)
    rq, _ = _range_rate(positions[q], pos[index], vel[index], light_time)
    w = rows.getcol("UVW")[:, 2]
    if uvw_convention == "ant2-ant1":
        w = -w
    return (rq - rp - w) / C


def rephase_ms(
    template,
    output,
    *,
    to,
    column=None,
    track=None,
    delay_column=None,
    light_time=True,
    uvw_convention="casa",
    time_offset_s=0.0,
    chunk_rows=1024,
):
    """Focus or undo a phase-only focus in a new MS, keeping original UVW.

    A single track generates NEARFIELD_DELAY = (Rq - Rp - W)/c. Alternatively
    use a scalar delay column in seconds with that sign. 'near' multiplies by
    exp(-2 pi i freq delay), 'far' by its conjugate. Skip flagged samples.
    """
    if to not in ("near", "far"):
        raise ValueError("to must be 'near' or 'far'")
    if uvw_convention not in ("casa", "ant2-ant1") or not np.isfinite(time_offset_s):
        raise ValueError("Invalid UVW convention or time offset")
    if track is not None and delay_column is not None:
        raise ValueError("Supply a track or a delay column, not both")
    if track is None:
        if not light_time or uvw_convention != "casa" or time_offset_s != 0:
            raise ValueError("Geometry options require a track")

    near = to == "near"
    column = column or ("DATA" if near else "FOCUSED_DATA")
    target = "FOCUSED_DATA" if near else "FARFIELD_DATA"
    ct = _tables()
    with _copy_ms(template, output, chunk_rows) as ms:
        if not ms.nrows():
            raise ValueError("Empty Measurement Set")
        if column not in ms.colnames() or ms.getcoldesc(column)["valueType"] not in (
            "complex",
            "dcomplex",
        ):
            raise ValueError(f"Expected a complex visibility column, got {column}")
        if target in ms.colnames():
            raise ValueError(f"{target} already exists")
        keywords = ms.getcolkeywords(column)
        if track is None:
            delay_column = delay_column or keywords.get("PHASE_DELAY", DELAY)
            if delay_column not in ms.colnames():
                raise ValueError(
                    f"Missing {delay_column}. Supply the original delay or track"
                )
            _check_column(ms, delay_column, "s")
            if ms.getcoldesc(delay_column)["valueType"] not in ("float", "double"):
                raise ValueError("Expected a real delay in seconds")
        else:
            if DELAY in ms.colnames():
                raise ValueError(
                    f"{DELAY} already exists. Use the saved delays instead"
                )
            delay_column = DELAY
            ms.addcols(
                ct.maketabdesc(
                    ct.makescacoldesc(
                        DELAY,
                        0.0,
                        valuetype="double",
                        comment="(Rq - Rp - W)/c",
                        keywords={
                            "QuantumUnits": ["s"],
                            "TRACK": track.name,
                            "LIGHT_TIME": light_time,
                            "UVW_CONVENTION": uvw_convention,
                            "TIME_OFFSET_S": float(time_offset_s),
                        },
                    )
                )
            )
        positions, _, grids = _metadata(ms, False)
        keywords.update(PHASE_FROM=column, PHASE_DELAY=delay_column, PHASE_TO=to)
        ms.addcols(
            ct.maketabdesc(
                ct.makearrcoldesc(
                    target,
                    0j,
                    ndim=2,
                    valuetype=ms.getcoldesc(column)["valueType"],
                    comment=f"Phase rotation of {column} to {to} field",
                    keywords=keywords,
                )
            )
        )
        for indices, ddid, freq, _, corr, _ in _grid_chunks(ms, grids, chunk_rows):
            with ms.selectrows(indices.tolist()) as rows:
                if track is None:
                    delay = rows.getcol(delay_column).astype(float)
                else:
                    delay = _track_delay(
                        rows,
                        positions,
                        track,
                        light_time,
                        uvw_convention,
                        time_offset_s,
                    )
                    rows.putcol(DELAY, delay)
                if delay.shape != (len(indices),) or not np.isfinite(delay).all():
                    raise ValueError("Expected one finite delay in seconds per row")
                data = rows.getcol(column)
                flags = rows.getcol("FLAG")
                if (
                    data.shape != (len(indices), len(freq), len(corr))
                    or flags.shape != data.shape
                ):
                    raise ValueError(
                        f"Visibility or FLAG shape disagrees with DATA_DESC_ID {ddid}"
                    )
                flags |= rows.getcol("FLAG_ROW")[:, None, None]
                sign = -1 if near else 1
                phase = np.exp(sign * 2j * np.pi * delay[:, None] * freq)
                np.multiply(data, phase[:, :, None], out=data, where=~flags)
                rows.putcol(target, data)
    return Path(output).absolute()
