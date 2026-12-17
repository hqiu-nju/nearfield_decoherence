"""Small-field continuum imaging for the simulator's positive CASA phase."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import fft, ndimage, signal
from scipy.special import i0

from .model import C, _band_mask
from .ms import _check_column, _tables


@dataclass
class CleanImage:
    """Maps indexed [north, east], with phase centre at [npix//2, npix//2]."""

    dirty: np.ndarray
    psf: np.ndarray
    model: np.ndarray
    residual: np.ndarray
    restored: np.ndarray
    cell_arcsec: float
    iterations: int
    threshold: float
    samples: int
    max_w_phase_rad: float
    # Major and minor FWHM in arcsec, position angle east of north in degrees.
    beam: tuple[float, float, float] | None
    unit: str = ""
    phase_centre_deg: tuple[float, float] | None = None
    frame: str = "ICRS"

    def write_fits(self, path, *, overwrite=False):
        """Write restored, dirty, PSF, components and residual as separate HDUs."""
        from astropy.io import fits

        header = fits.Header()
        centre = len(self.dirty) // 2 + 1
        header["CRPIX1"] = header["CRPIX2"] = centre
        header["CDELT1"] = header["CDELT2"] = self.cell_arcsec / 3600
        header["CUNIT1"] = header["CUNIT2"] = "deg"
        if self.phase_centre_deg is not None:
            ra, dec = self.phase_centre_deg
            header["CRVAL1"], header["CRVAL2"] = ra % 360, dec
            header["CTYPE1"], header["CTYPE2"] = "RA---SIN", "DEC--SIN"
            header["RADESYS"] = "ICRS" if self.frame == "ICRS" else "FK5"
            if self.frame == "J2000":
                header["EQUINOX"] = 2000.0
        else:
            header["CTYPE1"], header["CTYPE2"] = "L", "M"
            header["CRVAL1"] = header["CRVAL2"] = 0.0
        header["NITER"] = self.iterations
        header["THRESH"] = self.threshold
        header["NSAMPLE"] = self.samples
        header["WPHASE"] = (self.max_w_phase_rad, "Max omitted w phase at corner (rad)")
        hdus = fits.HDUList()
        for name in ("restored", "dirty", "psf", "model", "residual"):
            hdu = fits.ImageHDU if len(hdus) else fits.PrimaryHDU
            plane = hdu(getattr(self, name), header=header.copy())
            plane.header["EXTNAME"] = name.upper()
            if self.unit and name != "psf":
                plane.header["BUNIT"] = self.unit + (
                    "/pixel" if name == "model" else "/beam"
                )
            if self.beam and name == "restored":
                major, minor, pa = self.beam
                plane.header["BMAJ"], plane.header["BMIN"] = major / 3600, minor / 3600
                plane.header["BPA"] = pa
            hdus.append(plane)
        hdus.writeto(path, overwrite=overwrite)


def hogbom_clean(dirty, psf, *, gain=0.1, niter=500, threshold=0.0, mask=None):
    """Return (signed component map, residual, iterations) without edge wrapping.

    The PSF has unit central response. Supply (2N-1, 2N-1) for all possible
    pixel separations, or (N, N) to assume zero response outside the PSF.
    A true mask pixel is eligible for component selection.
    """
    residual = np.array(dirty, dtype=float, copy=True)
    psf = np.asarray(psf, dtype=float)
    if (
        residual.ndim != 2
        or not residual.size
        or residual.shape[0] != residual.shape[1]
    ):
        raise ValueError("dirty must be a nonempty square image")
    n = len(residual)
    if psf.shape == (n, n):
        psf = np.pad(psf, ((n - 1 - n // 2, n // 2),) * 2)
    if psf.shape != (2 * n - 1, 2 * n - 1) or not np.isclose(psf[n - 1, n - 1], 1):
        raise ValueError("Expected a centred, unit-peak PSF of size N or 2N-1")
    if not np.isfinite(residual).all() or not np.isfinite(psf).all():
        raise ValueError("dirty and psf must be finite")
    if not 0 < gain <= 1 or not isinstance(niter, (int, np.integer)) or niter < 0:
        raise ValueError("Use 0 < gain <= 1 and a nonnegative integer niter")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != residual.shape or not mask.any():
            raise ValueError("mask must select at least one pixel of the dirty image")
    model = np.zeros_like(residual)
    count = 0
    while count < niter:
        peaks = np.abs(residual)
        if mask is not None:
            peaks[~mask] = -np.inf
        y, x = divmod(int(peaks.argmax()), n)
        if peaks[y, x] <= threshold:
            break
        component = gain * residual[y, x]
        model[y, x] += component
        i, j = n - 1 - y, n - 1 - x
        residual -= component * psf[i : i + n, j : j + n]
        count += 1
    return model, residual, count


def _restore(model, residual, psf, cell, beam_arcsec):
    """Fit a Gaussian to the connected half-power lobe, or use a circular beam."""
    n = len(model)
    y, x = np.ogrid[1 - n : n, 1 - n : n]
    if beam_arcsec is None:
        labels, _ = ndimage.label(psf >= 0.5)
        iy, ix = np.nonzero(labels == labels[n - 1, n - 1])
        dx, dy = ix - (n - 1), iy - (n - 1)
        design = np.column_stack((dx**2, 2 * dx * dy, dy**2))
        (a, b, d), _, rank, _ = np.linalg.lstsq(
            design, -2 * np.log(psf[iy, ix]), rcond=None
        )
        if (
            rank < 3
            or a <= 0
            or a * d <= b**2
            or max(abs(dx).max(), abs(dy).max()) == n - 1
        ):
            raise ValueError(
                "Unresolved PSF lobe. Adjust image size/cell or set beam_arcsec"
            )
    else:
        if not np.isfinite(beam_arcsec) or beam_arcsec <= 0:
            raise ValueError("beam_arcsec must be finite and positive")
        a = d = 8 * np.log(2) * (cell / beam_arcsec) ** 2
        b = 0.0
    values, axes = np.linalg.eigh([[a, b], [b, d]])
    major, minor = cell * np.sqrt(8 * np.log(2) / values)
    pa = np.degrees(np.arctan2(axes[0, 0], axes[1, 0])) % 180
    beam = np.exp(-0.5 * (a * x * x + 2 * b * x * y + d * y * y))
    restored = signal.fftconvolve(model, beam, mode="same") + residual
    return restored, (float(major), float(minor), float(pa))


# Six-tap Kaiser-Bessel interpolation. The padded FFT has four times
# the image width so even the largest CLEAN shift uses only |k| < 1/4.
_BETA = 13.855


def _kernel(coord, size):
    start = np.floor(coord).astype(np.int64) - 2
    idx = start[None, :] + np.arange(6)[:, None]
    delta = (idx - coord) / 3
    taps = i0(_BETA * np.sqrt(np.maximum(0, 1 - delta**2)))
    # Keep the total contribution of every sample exactly equal to its weight.
    return idx % size, taps / taps.sum(axis=0)


def _transform(grid, radius):
    # Taking the real part adds the Hermitian partner with equal weight.
    # fft2 (negative sign) inverts V = I exp(+2 pi i (ul + vm)).
    offset = np.arange(-radius, radius + 1)
    size = len(grid)
    image = fft.fft2(grid).real[np.ix_(offset, offset)]
    # Divide out the separable transform of the gridding kernel.
    z = np.sqrt(_BETA**2 - (6 * np.pi * offset / size) ** 2)
    response = np.sinh(z) / z
    response /= response[radius]
    return image / response[:, None] / response[None, :]


def _grid(chunks, n, cell):
    size = 4 * n
    grid = np.zeros((size, size), complex)
    sampling = np.zeros((size, size))
    samples = 0
    max_w = 0.0
    for uvw, freq, vis, weight, flags in chunks:
        uvw = np.asarray(uvw, dtype=float)
        freq = np.asarray(freq, dtype=float)
        vis = np.asarray(vis)
        if (
            uvw.ndim != 2
            or uvw.shape[1] != 3
            or freq.ndim != 1
            or not freq.size
            or vis.shape != (len(uvw), len(freq))
        ):
            raise ValueError(
                "Expected UVW (rows, 3), frequencies (channels,) and vis (rows, channels)"
            )
        weight = np.broadcast_to(np.asarray(weight, dtype=float), vis.shape)
        flags = np.broadcast_to(np.asarray(flags, dtype=bool), vis.shape)
        if not np.all(np.isfinite(freq) & (freq > 0)):
            raise ValueError("Frequencies must be finite and positive")
        valid = ~flags & np.isfinite(vis) & np.isfinite(weight) & (weight > 0)
        valid &= np.isfinite(uvw).all(axis=1)[:, None]
        samples += np.count_nonzero(valid)
        # Some correlators hold UVW fixed for multiple integrations. Add
        # identical samples before interpolation, keeping the complex phase.
        uvw, group = np.unique(uvw, axis=0, return_inverse=True)
        group = group.ravel()
        weights = np.zeros((len(uvw), len(freq)))
        weighted = np.zeros_like(weights, dtype=complex)
        weight = np.where(valid, weight, 0)
        np.add.at(weights, group, weight)
        np.add.at(weighted, group, np.where(valid, vis, 0) * weight)
        row, channel = np.nonzero(weights)
        if not len(row):
            continue
        u, v, w = uvw[row].T * (freq[channel] / C)
        if max(abs(u).max(), abs(v).max()) * cell >= 0.5:
            raise ValueError("UV samples exceed Nyquist limit. Reduce cell_arcsec")
        max_w = max(max_w, abs(w).max())
        iu, ku = _kernel(u * cell * size, size)
        iv, kv = _kernel(v * cell * size, size)
        wt, data = weights[row, channel], weighted[row, channel]
        for y, ky in zip(iv, kv):
            for x, kx in zip(iu, ku):
                kernel = kx * ky
                np.add.at(grid, (y, x), data * kernel)
                np.add.at(sampling, (y, x), wt * kernel)
    if not samples:
        raise ValueError("No usable cross-correlation samples")
    psf = _transform(sampling, n - 1)
    norm = psf[n - 1, n - 1]
    dirty = _transform(grid, n // 2)[:n, :n] / norm
    return dirty, psf / norm, samples, max_w


def image_visibility_chunks(
    chunks,
    *,
    npix=256,
    cell_arcsec=2.0,
    gain=0.1,
    niter=500,
    threshold=None,
    mask=None,
    beam_arcsec=None,
):
    """Image one stream of (uvw_m, frequency_hz, vis, weights, flags) batches.

    Each batch contains (row, 3) UVW in metres, a channel frequency vector
    and (row, channel) complex visibilities. Weights and flags broadcast to
    the visibility shape. All rows must use the same phase centre. Combine
    the weighted UV grids before the Fourier transform and CLEAN.
    """
    if not isinstance(npix, (int, np.integer)) or npix < 3:
        raise ValueError("npix must be an integer >= 3")
    cell = np.deg2rad(cell_arcsec / 3600)
    r2 = 2 * (npix // 2 * cell) ** 2
    if not np.isfinite(cell) or cell <= 0 or r2 >= 1:
        raise ValueError("Invalid cell_arcsec or field of view")
    dirty, psf, samples, max_w = _grid(chunks, npix, cell)
    w_phase = 2 * np.pi * max_w * r2 / (1 + np.sqrt(1 - r2))
    if w_phase > 0.3:
        warnings.warn(
            f"Neglected w phase reaches {w_phase:.2f} rad at a corner. "
            "Consider a smaller field.",
            stacklevel=3,
        )
    if threshold is None:
        threshold = 3 * 1.4826 * np.median(abs(dirty - np.median(dirty)))
    model, residual, count = hogbom_clean(
        dirty, psf, gain=gain, niter=niter, threshold=threshold, mask=mask
    )
    restored, beam = (
        (residual.copy(), None)
        if niter == 0
        else _restore(model, residual, psf, cell_arcsec, beam_arcsec)
    )
    start = npix - 1 - npix // 2
    cropped = psf[start : start + npix, start : start + npix].copy()
    return CleanImage(
        dirty,
        cropped,
        model,
        residual,
        restored,
        cell_arcsec,
        count,
        float(threshold),
        int(samples),
        float(w_phase),
        beam,
    )


def image_visibilities(
    uvw_m, frequency_hz, vis, *, weights=1.0, flags=False, **options
):
    """Image complex cross-visibilities with natural weighting and Högbom CLEAN.

    uvw_m has shape (..., 3), vis has shape (..., channel), and frequency_hz
    is a scalar or channel vector. Weights and flags broadcast to vis.
    Options: npix=256, cell_arcsec=2, gain=0.1, niter=500, threshold=None
    (three robust dirty-image sigmas), mask=None, beam_arcsec=None (fit PSF).
    """
    uvw = np.asarray(uvw_m, dtype=float)
    freq = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    vis = np.asarray(vis)
    if uvw.shape[-1:] != (3,) or freq.ndim != 1 or not freq.size:
        raise ValueError("Expected (..., 3) uvw_m and a frequency vector")
    if len(freq) == 1 and vis.shape == uvw.shape[:-1]:
        vis = vis[..., None]
    if vis.shape != uvw.shape[:-1] + (len(freq),):
        raise ValueError("Expected vis with shape (..., channel) matching uvw_m")

    def broadcast(value, dtype):
        a = np.asarray(value, dtype=dtype)
        if len(freq) == 1 and a.shape == uvw.shape[:-1]:
            a = a[..., None]
        return np.broadcast_to(a, vis.shape)

    weights = broadcast(weights, float)
    flags = broadcast(flags, bool)
    uvw = uvw.reshape(-1, 3)
    vis, weights, flags = (a.reshape(-1, len(freq)) for a in (vis, weights, flags))
    step = max(1, 262144 // len(freq))
    chunks = (
        (
            uvw[i : i + step],
            freq,
            vis[i : i + step],
            weights[i : i + step],
            flags[i : i + step],
        )
        for i in range(0, len(uvw), step)
    )
    return image_visibility_chunks(chunks, **options)


def _ms_weights(rows, channels, corr):
    """A spectrum may be defined for only part of an MS."""
    if "WEIGHT_SPECTRUM" in rows.colnames():
        defined = np.fromiter(
            (rows.iscelldefined("WEIGHT_SPECTRUM", i) for i in range(rows.nrows())),
            dtype=bool,
        )
        if defined.all():
            return rows.getcol("WEIGHT_SPECTRUM")[:, channels, corr]
        if defined.any():
            # Only fetch row weights for cells without a spectrum.
            sample = rows.getcell("WEIGHT_SPECTRUM", int(defined.argmax()))
            weight = np.empty((rows.nrows(), len(sample[channels])))
            for i, available in enumerate(defined):
                if available:
                    weight[i] = rows.getcell("WEIGHT_SPECTRUM", i)[channels, corr]
                else:
                    weight[i] = rows.getcell("WEIGHT", i)[corr]
            return weight
    return rows.getcol("WEIGHT")[:, corr, None]


def _ms_chunks(ms, indices, column, freq, channels, corr, flag_band_hz):
    step = min(4096, max(1, 1_200_000 // len(freq)))
    exclude = None if flag_band_hz is None else _band_mask(freq[channels], flag_band_hz)
    for start in range(0, len(indices), step):
        with ms.selectrows(indices[start : start + step].tolist()) as rows:
            uvw = rows.getcol("UVW")
            vis = rows.getcol(column)[:, channels, corr]
            flags = rows.getcol("FLAG")[:, channels, corr]
            if exclude is not None:
                flags |= exclude
            weight = _ms_weights(rows, channels, corr)
            yield uvw, freq[channels], vis, weight.astype(float), flags


def image_ms(
    path,
    *,
    column="DATA",
    corr=0,
    field_id=None,
    ddid=None,
    channels=None,
    flag_band_hz=None,
    **options,
):
    """Image one MS field, data description and correlation, read-only.

    channels is an optional slice of channel indices. flag_band_hz=(low, high)
    also excludes channels centred in [low, high) for this image only.
    Pass imaging options
    as for image_visibilities. The result retains the column's declared units.
    """
    ct = _tables()
    with ct.table(str(path), readonly=True, ack=False) as ms:
        if column not in ms.colnames() or ms.getcoldesc(column)["valueType"] not in (
            "complex",
            "dcomplex",
        ):
            raise ValueError(f"Expected a complex visibility column, got {column}")
        _check_column(ms, "UVW", "m")
        keep = ~ms.getcol("FLAG_ROW") & (ms.getcol("ANTENNA1") != ms.getcol("ANTENNA2"))
        fields, descriptions = ms.getcol("FIELD_ID"), ms.getcol("DATA_DESC_ID")
        if field_id is not None:
            keep &= fields == field_id
        if ddid is not None:
            keep &= descriptions == ddid
        indices = np.flatnonzero(keep)
        if not len(indices):
            raise ValueError("No usable cross-correlation rows")
        field_id, ddid = int(fields[indices[0]]), int(descriptions[indices[0]])
        if np.any(fields[keep] != field_id) or np.any(descriptions[keep] != ddid):
            raise ValueError("Select a single field_id and ddid")
        with (
            ct.table(ms.getkeyword("FIELD"), ack=False) as field,
            ct.table(ms.getkeyword("DATA_DESCRIPTION"), ack=False) as desc,
            ct.table(ms.getkeyword("SPECTRAL_WINDOW"), ack=False) as spw,
            ct.table(ms.getkeyword("POLARIZATION"), ack=False) as pol,
        ):
            _check_column(field, "PHASE_DIR", "rad", ("J2000", "ICRS"))
            _check_column(spw, "CHAN_FREQ", "Hz")
            if field.getcell("NUM_POLY", field_id) or (
                "EPHEMERIS_ID" in field.colnames()
                and field.getcell("EPHEMERIS_ID", field_id) >= 0
            ):
                raise ValueError("Imaging requires a fixed phase centre")
            centre = field.getcell("PHASE_DIR", field_id)[0]
            frame = field.getcolkeyword("PHASE_DIR", "MEASINFO")["Ref"]
            window = desc.getcell("SPECTRAL_WINDOW_ID", ddid)
            freq = spw.getcell("CHAN_FREQ", window)
            correlations = pol.getcell(
                "CORR_TYPE", desc.getcell("POLARIZATION_ID", ddid)
            )
            if not 0 <= corr < len(correlations) or correlations[corr] not in (
                1,
                5,
                8,
                9,
                12,
            ):
                raise ValueError("Select a valid I or parallel-hand correlation index")
            if channels is None:
                channels = slice(None)
            if not isinstance(channels, slice) or not freq[channels].size:
                raise ValueError("channels must select a nonempty slice")
        result = image_visibility_chunks(
            _ms_chunks(ms, indices, column, freq, channels, corr, flag_band_hz),
            **options,
        )
        units = ms.getcolkeywords(column).get("QuantumUnits", [])
        result.unit = str(units[0]) if len(units) else ""
        result.phase_centre_deg = tuple(np.rad2deg(centre))
        result.frame = frame
        return result
