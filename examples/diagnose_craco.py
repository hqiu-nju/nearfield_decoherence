"""Read-only checks for the ASKAP demo and its original CRACO beam 32 cutout.

Run from the project root with the original candidate.uvfits as sole argument.
The interpretation of the counters is specific to this 4:1 time-scrunched scan.
No correction is applied to any data.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import ITRS, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from casacore.tables import table
from scipy.constants import c

from nearfield import load_tracks, simulate_rows

DEMO = Path("demo")
PAIR = (14, 21)  # Zero-based IDs for antenna names 15 and 22.


def projection(source, times):
    """Return three (time, xyz, uvw) projections at the same apparent direction."""
    frame = ITRS(obstime=times)
    w = source.transform_to(frame).cartesian.xyz.value.T
    east = np.cross([0, 0, 1], w)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    terrestrial = np.stack((east, np.cross(w, east), w), axis=-1)

    # Numerically differentiate the apparent delay direction with respect
    # to catalogue east and north. This includes the local angular scale.
    step = 1e-5
    neighbours = source.directional_offset_by(
        np.array([90, 270, 0, 180])[:, None] * u.deg, step * u.rad
    )
    e, west, n, south = (
        neighbours.transform_to(frame).cartesian.get_xyz(xyz_axis=-1).value
    )
    tangents = np.stack(((e - west) / (2 * step), (n - south) / (2 * step), w), axis=-1)
    unit = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
    return terrestrial, unit, tangents


def check_spectrum(ms, idx, xyz, dec):
    """Separate time and bandwidth effects with the original demo inputs."""
    with table(ms.getkeyword("SPECTRAL_WINDOW"), ack=False) as spw:
        freq = spw.getcell("CHAN_FREQ", 0)
        width = spw.getcell("CHAN_WIDTH", 0)
    with ms.selectrows(idx.tolist()) as rows:
        mask = rows.getcol("FLAG")[:, :, 0] | rows.getcol("FLAG_ROW")[:, None]
        data = rows.getcol("DATA")[:, :, 0]
        model = rows.getcol("NEARFIELD_DATA")[:, :, 0]
        common = dict(
            time_s=rows.getcol("TIME_CENTROID"),
            antenna1=rows.getcol("ANTENNA1"),
            antenna2=rows.getcol("ANTENNA2"),
            uvw_m=rows.getcol("UVW"),
            frequency_hz=freq,
            declination_rad=dec,
            time_steps=2,
        )
        exposure = rows.getcol("EXPOSURE")

    def spectrum(v):
        return np.ma.median(np.ma.array(np.abs(v), mask=mask), axis=0)

    tracks = load_tracks(DEMO / "askap-pass.csv", flux_jy=100)
    peak, dip = spectrum(data).argmax(), spectrum(model).argmin()
    print(
        f"Observed peak {freq[peak] / 1e6:.6f} MHz, {spectrum(data)[peak]:.3f} native units"
    )
    print(f"Model minimum {freq[dip] / 1e6:.6f} MHz. Median |V| there in Jy")
    for time, band in [(True, True), (False, True), (True, False), (False, False)]:
        val = simulate_rows(
            xyz,
            tracks,
            exposure_s=exposure if time else 0,
            channel_width_hz=width if band else 0,
            **common,
        )
        if time and band:
            np.testing.assert_allclose(val, model, rtol=1e-6, atol=1e-6)
        med = spectrum(val)
        print(
            f"Time {time!s:5}  channel {band!s:5}  {med[dip]:9.5f}  (band range {med.min():.5f}–{med.max():.5f})"
        )


def diagnose(path):
    with (
        fits.open(path, memmap=True) as hdus,
        table(str(DEMO / "askap-model.ms"), ack=False) as ms,
    ):
        header, groups = hdus[0].header, hdus[0].data
        # The file header preserves scan coordinates and the scrunch factor.
        history = "".join(header["HISTORY"])
        if header["BEAMID"] != 32 or "--vis-tscrunch 4 " not in history:
            raise ValueError(
                "Expected the demo's CRACO beam 32 cutout with --vis-tscrunch 4"
            )
        dt = round(float(groups["INTTIM"][0]), 9)
        nt = header["VISNT"]
        nblocks = header["IBLKEND"] - header["IBLKSTRT"] + 1
        assert header["SMPSTRT"] == nt * header["IBLKSTRT"]
        tstart = header["TSTART"]
        first_sample = header["SMPSTRT"] * dt
        raw = dt / 4
        block_time = nt * dt
        shift = first_sample + block_time / 2 - raw
        # A separate check of the scan time from the trigger counters.
        scan_lag = header["CNTOTALS"] * dt - (header["CNMJD"] - tstart) * 86400
        np.testing.assert_allclose(scan_lag, raw, atol=2e-5)
        p, q = ms.getcol("ANTENNA1"), ms.getcol("ANTENNA2")
        uvw = ms.getcol("UVW")
        stamp = ms.getcol("TIME_CENTROID")
        np.testing.assert_array_equal(groups["BASELINE"], 256 * (p + 1) + q + 1)
        original = (
            np.column_stack([groups[k] for k in ("UU", "VV", "WW")]).astype(float) * c
        )
        np.testing.assert_allclose(original, uvw, rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            (groups["DATE"] - 2400000.5) * 86400, stamp, rtol=0, atol=5e-5
        )
        np.testing.assert_allclose(stamp[0], tstart * 86400, rtol=0, atol=5e-5)
        with table(ms.getkeyword("ANTENNA"), ack=False) as antennas:
            xyz = antennas.getcol("POSITION")
            assert [antennas.getcell("NAME", i) for i in PAIR] == ["15", "22"]
        with table(ms.getkeyword("FIELD"), ack=False) as fields:
            centre = fields.getcell("PHASE_DIR", 0)[0]
        source = SkyCoord(*centre, unit="rad", frame="icrs")
        ids = np.flatnonzero((p == PAIR[0]) & (q == PAIR[1]))
        assert len(ids) == nblocks * nt
        nbl = len(p) // len(ids)
        for x in (p, q):
            assert np.all(x.reshape(-1, nbl) == x[:nbl])
        block = uvw.reshape(nblocks, nt, nbl, 3)
        assert np.all(block == block[:, :1])
        stored = block[:, 0]
        j = ids[0]
        b = xyz[p[:nbl]] - xyz[q[:nbl]]
        with np.load(DEMO / "askap-visibility.npz") as archive:
            np.testing.assert_array_equal(xyz, archive["itrf_m"])
            hit = (archive["antenna1"] == PAIR[0]) & (archive["antenna2"] == PAIR[1])
            archived = archive["uvw_m"][0, hit][0]
            np.testing.assert_allclose(
                archive["mjd"][0] * 86400, stamp[0], rtol=0, atol=2e-6
            )

        # One UVW per baseline for every eight integrations. Its epoch differs from
        # the centroid of the first visibility in the block.
        original_times = Time(stamp[:: nt * nbl] / 86400, format="mjd", scale="utc")
        times = Time(
            tstart,
            (shift + np.arange(nblocks) * block_time) / 86400,
            format="mjd",
            scale="utc",
        )
        initial = b @ projection(source, original_times)[0]
        np.testing.assert_allclose(initial[0, j], archived, rtol=0, atol=1e-6)
        local, unit, tangent = projection(source, times)
        print(
            f"All {len(p)} FITS rows match MS pairs, dates and UVW. FITS BUNIT = {header['BUNIT']}"
        )
        print(
            f"Missing sample offset {first_sample:.6f} s. UVW midpoint relative to TSTART +{shift:.6f} s"
        )
        print(
            "First recorded time",
            original_times[0].isot,
            "UTC. Estimated first visibility centre",
            Time(
                tstart, (first_sample + dt / 2 - raw) / 86400, format="mjd", scale="utc"
            ).isot,
            "UTC. Estimated first UVW epoch",
            times[0].isot,
            "UTC",
        )
        print("First archived UVW", archived, "m")
        print("First stored UVW", stored[0, j], "m")
        print(
            "UV residuals (m)             15–22 first   all median   all max   first signed W error"
        )
        for label, values in [
            ("Original simulator", initial),
            ("Block time", b @ local),
            ("+ celestial orientation", b @ unit),
            ("+ differential scale", b @ tangent),
        ]:
            error = values - stored
            r = np.linalg.norm(error[..., :2], axis=-1)
            print(
                f"{label:28} {r[0, j]:11.6f} {np.median(r):12.6f} {r.max():10.6f} {error[0, j, 2]:13.6f}"
            )
        print(f"Distinct baseline-block pairs {nblocks * nbl}")
        for name, vec in [("Stored", stored), ("Reconstructed", b @ tangent)]:
            print(
                name,
                "net UV motion",
                np.linalg.norm(vec[-1, j, :2] - vec[0, j, :2]),
                "m",
            )
        check_spectrum(ms, ids, xyz, centre[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uvfits", type=Path)
    with iers.conf.set_temp("auto_download", False):
        diagnose(parser.parse_args().uvfits)
