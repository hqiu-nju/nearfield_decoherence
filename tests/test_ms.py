"""Exercise real casacore tables, including variable cell shapes and row order."""

import numpy as np
import pytest

from nearfield.ms import ms_times_mjd, simulate_ms
from nearfield.tracks import Track

ct = pytest.importorskip("casacore.tables")


T0 = 60_000 * 86_400.0
X = 6_378_137.0
FREQ = (np.array([1_100, 1_098]) * 1e6, np.array([800, 801, 802]) * 1e6)
WIDTH = (-2e6, 1e6)
CORR = ([9, 10, 11, 12], [5, 8])  # XX XY YX YY, then RR LL


@pytest.fixture
def template(tmp_path):
    """Two antennas, three integrations and alternating data descriptions."""
    path = tmp_path / "original.ms"
    columns = [
        ct.makearrcoldesc(
            name, 0j, ndim=2, valuetype="complex", keywords={"QuantumUnits": ["Jy"]}
        )
        for name in ("DATA", "CORRECTED_DATA")
    ]
    with ct.default_ms(str(path), ct.maketabdesc(columns)) as ms:
        ms.putcolkeyword("UVW", "MEASINFO", {"type": "uvw", "Ref": "J2000"})
        ms.addrows(6)
        for row in range(6):
            epoch, ddid = divmod(row, 2)
            first = epoch % 2
            direction = 1 - 2 * first
            shape = (len(FREQ[1 - ddid]), len(CORR[ddid]))
            ms.putcell("TIME_CENTROID", row, T0 + epoch)
            ms.putcell("TIME", row, T0 + epoch - 0.03125)
            ms.putcell("INTERVAL", row, 0.25)
            ms.putcell("EXPOSURE", row, 0.1)
            ms.putcell("ANTENNA1", row, first)
            ms.putcell("ANTENNA2", row, 1 - first)
            ms.putcell(
                "UVW", row, direction * np.array([0, np.sqrt(80**2 - 12.5**2), 12.5])
            )
            ms.putcell("FIELD_ID", row, 0)
            ms.putcell("DATA_DESC_ID", row, ddid)
            ms.putcell("DATA", row, np.full(shape, row + 1j, np.complex64))
            ms.putcell("CORRECTED_DATA", row, np.full(shape, row - 2j, np.complex64))
            flags = np.zeros(shape, bool)
            flags[0, 0] = True
            ms.putcell("FLAG", row, flags)
            ms.putcell("FLAG_ROW", row, row == 2)

    def writable(name):
        return ct.table(str(path / name), readonly=False, ack=False)

    with writable("ANTENNA") as antennas:
        antennas.addrows(2)
        antennas.putcol("POSITION", np.array([[X, 0, 40], [X, 0, -40]]))
    with writable("FIELD") as fields:
        fields.addrows(1)
        fields.putcell("NUM_POLY", 0, 0)
        fields.putcell("PHASE_DIR", 0, np.array([[2.693, np.arcsin(12.5 / 80)]]))
    with writable("DATA_DESCRIPTION") as descriptions:
        descriptions.addrows(2)
        descriptions.putcol("SPECTRAL_WINDOW_ID", np.array([1, 0]))
        descriptions.putcol("POLARIZATION_ID", np.array([0, 1]))
    with writable("SPECTRAL_WINDOW") as windows, writable("POLARIZATION") as pol:
        windows.addrows(2)
        pol.addrows(2)
        for i in range(2):
            windows.putcell("NUM_CHAN", i, len(FREQ[i]))
            windows.putcell("CHAN_FREQ", i, FREQ[i])
            windows.putcell("CHAN_WIDTH", i, np.full_like(FREQ[i], WIDTH[i]))
            windows.putcell("MEAS_FREQ_REF", i, 5)
            pol.putcell("NUM_CORR", i, len(CORR[i]))
            pol.putcell("CORR_TYPE", i, np.array(CORR[i]))
    return path


def overhead(end=5.0):
    # Symmetry about the equator gives exactly equal path lengths to both antennas.
    offsets = np.array([-3.0, end])
    positions = np.tile([X + 550_000.0, 0, 0], (2, 1))
    return Track("overhead", T0 + offsets, positions, flux_jy=5 + offsets)


def test_propagation_epochs_use_unique_centroids(template):
    np.testing.assert_array_equal(ms_times_mjd(template), (T0 + np.arange(3)) / 86400)


def test_narrowband_injection_and_flagging(template, tmp_path):
    from nearfield import image_ms

    band = (801e6, 802e6)
    mixed = simulate_ms(
        template,
        tmp_path / "mixed.ms",
        [overhead()],
        add_to="DATA",
        emission_band_hz=band,
    )
    with ct.table(str(mixed), ack=False) as ms:
        model = ms.getcell("NEARFIELD_DATA", 0)[:, 0]
        np.testing.assert_array_equal(model[[0, 2]], 0)
        assert abs(model[1]) > 0
        np.testing.assert_array_equal(ms.getcell("NEARFIELD_DATA", 1), 0)
    options = {"ddid": 0, "npix": 32, "niter": 0}
    with ct.table(str(mixed), readonly=False, ack=False) as ms:
        ms.putcol("WEIGHT", np.ones((3, 4), np.float32), 0, 3, 2)
    flagged = image_ms(mixed, flag_band_hz=band, **options)
    retained = image_ms(mixed, channels=slice(2, 3), **options)
    np.testing.assert_allclose(flagged.dirty, retained.dirty)
    np.testing.assert_allclose(flagged.psf, retained.psf)
    assert flagged.samples == 2
    assert image_ms(mixed, **options).samples == 4


@pytest.mark.parametrize("add_to", [None, "DATA", "CORRECTED_DATA"])
def test_model_and_optional_injection(template, tmp_path, add_to):
    output = tmp_path / "simulation.ms"
    simulate_ms(
        template,
        output,
        [overhead()],
        add_to=add_to,
        chunk_rows=3,
        uvw_convention="casa",
    )
    with (
        ct.table(str(template), ack=False) as src,
        ct.table(str(output), ack=False) as dst,
    ):
        assert "NEARFIELD_DATA" not in src.colnames()
        assert dst.getcolkeyword("NEARFIELD_DATA", "QuantumUnits") == ["Jy"]
        with ct.table(dst.getkeyword("ANTENNA"), ack=False) as antennas:
            assert (output / "ANTENNA").samefile(antennas.name())
        assert dst.nrows() == src.nrows() == 6
        for row in range(6):
            epoch, ddid = divmod(row, 2)
            spw = 1 - ddid
            delay = -src.getcell("UVW", row)[2] / 299_792_458.0
            phase = np.exp(2j * np.pi * FREQ[spw] * delay)
            vis = (5 + epoch) * phase * np.sinc(WIDTH[spw] * delay)
            expected = vis[:, None] * ([1, 0, 0, 1] if ddid == 0 else [1, 1])
            model = dst.getcell("NEARFIELD_DATA", row)
            np.testing.assert_allclose(model, expected, rtol=2e-6, atol=1e-7)
            for key in ("FLAG", "FLAG_ROW", "UVW", "DATA_DESC_ID"):
                np.testing.assert_array_equal(
                    dst.getcell(key, row), src.getcell(key, row)
                )
            masked = src.getcell("FLAG", row) | src.getcell("FLAG_ROW", row)
            for name, offset in (("DATA", 1j), ("CORRECTED_DATA", -2j)):
                original = src.getcell(name, row)
                np.testing.assert_array_equal(original, row + offset)
                if name == add_to:
                    original[~masked] += model[~masked]
                np.testing.assert_allclose(dst.getcell(name, row), original, rtol=2e-6)


def test_refuse_incompatible_units(template, tmp_path):
    with ct.table(str(template), readonly=False, ack=False) as ms:
        ms.putcolkeyword("DATA", "QuantumUnits", ["K"])
    with pytest.raises(ValueError, match="Jy"):
        simulate_ms(template, tmp_path / "result.ms", [overhead()], add_to="DATA")


def test_refuse_non_topocentric_window(template, tmp_path):
    with ct.table(str(template / "SPECTRAL_WINDOW"), readonly=False, ack=False) as spw:
        spw.putcell("MEAS_FREQ_REF", 0, 1)  # LSRK
    with pytest.raises(ValueError, match="TOPO"):
        simulate_ms(template, tmp_path / "result.ms", [overhead()])


def test_refuse_existing_output(template, tmp_path):
    output = tmp_path / "existing.ms"
    output.mkdir()
    marker = output / "keep"
    marker.write_text("untouched")
    with pytest.raises(FileExistsError):
        simulate_ms(template, output, [overhead()])
    assert marker.read_text() == "untouched"


def test_uncovered_final_integration_leaves_no_output(template, tmp_path):
    output = tmp_path / "partial.ms"
    with pytest.raises(ValueError, match="coverage|outside|cover"):
        simulate_ms(template, output, [overhead(end=1.5)], add_to="DATA", chunk_rows=2)
    assert not output.exists()
    with ct.table(str(template), ack=False) as src:
        assert "NEARFIELD_DATA" not in src.colnames()
        np.testing.assert_array_equal(src.getcell("DATA", 1), 1 + 1j)


def test_cli_scepter_ephemeris(template, tmp_path, capsys):
    from nearfield.cli import main

    csv = tmp_path / "scepter.csv"
    csv.write_text(
        "mjd,norad,sat_az,sat_el,sat_range_km\n"
        "59999.99999,123,0,90,550\n"
        "60000.00004,123,0,90,550\n"
    )
    output = tmp_path / "injected.ms"
    main(
        [
            str(template),
            str(csv),
            str(output),
            "--observer",
            "0",
            "0",
            "0",
            "--scepter-frame",
            "wgs84",
            "--flux-jy",
            "10",
            "--add-to",
            "DATA",
            "--time-steps",
            "2",
            "--no-bandwidth-average",
        ]
    )
    assert "NEARFIELD_DATA" in capsys.readouterr().out
    with ct.table(str(output), ack=False) as ms:
        model = ms.getcell("NEARFIELD_DATA", 0)
        np.testing.assert_allclose(abs(model[:, 0]), 10, rtol=1e-6)
        assert ms.getcell("DATA", 0)[0, 0] == 1j  # flagged
        np.testing.assert_allclose(ms.getcell("DATA", 0)[1, 0], 1j + model[1, 0])


@pytest.mark.parametrize("spectrum", ["none", "mixed", "all"])
def test_image_ms_weights_selection_and_fits(template, tmp_path, spectrum):
    from astropy.io import fits
    from astropy.wcs import WCS
    from nearfield import image_ms

    with ct.table(str(template), readonly=False, ack=False) as ms:
        ms.putcell("WEIGHT", 0, np.ones(4, dtype=np.float32))
        ms.putcell("WEIGHT", 4, np.full(4, 3, dtype=np.float32))
        if spectrum != "none":
            col = ct.makearrcoldesc("WEIGHT_SPECTRUM", 0.0, ndim=2, valuetype="float")
            ms.addcols(ct.maketabdesc(col))
            ms.putcell("WEIGHT_SPECTRUM", 4, np.ones((3, 4), dtype=np.float32))
            if spectrum == "all":
                weights = np.full((3, 4), 2, dtype=np.float32)
                weights[2, 0] = 0
                ms.putcell("WEIGHT_SPECTRUM", 0, weights)

    with pytest.raises(ValueError, match="single field_id and ddid"):
        image_ms(template)
    with pytest.raises(ValueError, match="correlation"):
        image_ms(template, ddid=0, corr=1)
    with pytest.raises(ValueError, match="nonempty slice"):
        image_ms(template, ddid=0, channels=slice(10, 11))

    # Row 2 is flagged. In rows 0 and 4 the first channel is flagged.
    out = image_ms(template, ddid=0, field_id=0, npix=32, niter=0)
    assert out.samples == (3 if spectrum == "all" else 4)
    expected = 3 if spectrum == "none" else 2
    assert out.dirty[16, 16] == pytest.approx(expected)
    assert out.unit == "Jy"
    path = tmp_path / "sky.fits"
    out.write_fits(path)
    with fits.open(path) as fits_file:
        header = fits_file[0].header
        assert header["BUNIT"] == "Jy/beam"
        assert header["RADESYS"] == "FK5"
        assert "BUNIT" not in fits_file["PSF"].header
        assert fits_file["MODEL"].header["BUNIT"] == "Jy/pixel"
        centre = WCS(header).pixel_to_world_values(16, 16)
        np.testing.assert_allclose(centre, np.rad2deg([2.693, np.arcsin(12.5 / 80)]))
    with ct.table(str(template), readonly=False, ack=False) as ms:
        # Autocorrelation must not contribute.
        ms.putcell("ANTENNA2", 4, ms.getcell("ANTENNA1", 4))
    out = image_ms(
        template,
        column="CORRECTED_DATA",
        ddid=0,
        corr=3,
        channels=slice(1, 2),
        niter=0,
        npix=32,
    )
    assert out.samples == 1
    assert out.dirty[16, 16] == pytest.approx(0, abs=1e-12)


def test_rephase_round_trip(template, tmp_path):
    from nearfield import rephase_ms

    focused = tmp_path / "focused.ms"
    restored = tmp_path / "restored.ms"
    rephase_ms(
        template,
        focused,
        to="near",
        column="CORRECTED_DATA",
        track=overhead(),
        chunk_rows=3,
    )
    rephase_ms(focused, restored, to="far", chunk_rows=2)
    with (
        ct.table(str(template), ack=False) as src,
        ct.table(str(restored), ack=False) as dst,
    ):
        assert "NEARFIELD_DELAY" not in src.colnames()
        assert dst.getcolkeyword("FARFIELD_DATA", "QuantumUnits") == ["Jy"]
        for i in range(src.nrows()):
            ddid = src.getcell("DATA_DESC_ID", i)
            freq = FREQ[1 - ddid]
            delay = -src.getcell("UVW", i)[2] / 299_792_458.0
            assert dst.getcell("NEARFIELD_DELAY", i) == pytest.approx(delay, abs=1e-16)
            original = src.getcell("CORRECTED_DATA", i)
            flagged = src.getcell("FLAG", i) | src.getcell("FLAG_ROW", i)
            expected = original * np.exp(-2j * np.pi * freq * delay)[:, None]
            expected[flagged] = original[flagged]
            np.testing.assert_allclose(
                dst.getcell("FOCUSED_DATA", i), expected, rtol=1e-7
            )
            np.testing.assert_allclose(
                dst.getcell("FARFIELD_DATA", i), original, rtol=1.5e-7
            )
            for name in ("UVW", "FLAG", "FLAG_ROW", "CORRECTED_DATA", "DATA"):
                np.testing.assert_array_equal(
                    src.getcell(name, i), dst.getcell(name, i)
                )


def test_reverse_external_focus(template, tmp_path):
    from nearfield.rephase import main

    out = tmp_path / "far.ms"
    with ct.table(str(template), readonly=False, ack=False) as ms:
        ms.addcols(
            ct.maketabdesc(
                ct.makescacoldesc(
                    "ORIGINAL_DELAY", 0.0, keywords={"QuantumUnits": ["s"]}
                )
            )
        )
        ms.putcol("ORIGINAL_DELAY", np.full(6, 1.1e-9))
    main(
        [
            str(template),
            str(out),
            "--to",
            "far",
            "--column",
            "DATA",
            "--delay-column",
            "ORIGINAL_DELAY",
        ]
    )
    with ct.table(str(out), ack=False) as ms:
        expected = 1j * np.exp(2j * np.pi * FREQ[1] * 1.1e-9)
        data = ms.getcell("FARFIELD_DATA", 0)
        np.testing.assert_allclose(data[:, 1], expected, rtol=1e-7)
        assert data[0, 0] == 1j


def test_rephase_moving_track(template, tmp_path):
    from nearfield import rephase_ms, simulate_ms

    model = tmp_path / "model.ms"
    focused = tmp_path / "focused.ms"
    restored = tmp_path / "restored.ms"
    track = Track(
        "moving", T0 + np.array([0, 2]), [[X + 550000, 0, 200], [X + 550000, 0, 15200]]
    )
    simulate_ms(template, model, [track], time_average=False, bandwidth_average=False)
    rephase_ms(model, focused, column="NEARFIELD_DATA", to="near", track=track)
    with ct.table(str(focused), ack=False) as ms:
        for i in (0, 1, 3, 4, 5):
            np.testing.assert_allclose(
                ms.getcell("FOCUSED_DATA", i)[:, -1], 1, atol=1e-7
            )
    rephase_ms(model, restored, column="DATA", to="far", track=track)
    with ct.table(str(restored), ack=False) as ms:
        for i in (0, 1, 3, 4, 5):
            expected = ms.getcell("NEARFIELD_DATA", i)[:, -1] * (i + 1j)
            np.testing.assert_allclose(
                ms.getcell("FARFIELD_DATA", i)[:, -1], expected, rtol=2e-7
            )


def test_rephase_requires_known_delay(template, tmp_path):
    from nearfield import rephase_ms

    output = tmp_path / "invalid.ms"
    with pytest.raises(ValueError, match="NEARFIELD_DELAY"):
        rephase_ms(template, output, to="far", column="DATA")
    with pytest.raises(ValueError, match="outside"):
        rephase_ms(template, output, to="near", track=overhead(), time_offset_s=10)
    assert not output.exists()


def test_two_point_sky_then_injection(template, tmp_path):
    from nearfield import PointSource, simulate_farfield_ms

    # Start with existing observed and model columns, as in the ASKAP demo.
    old = simulate_ms(template, tmp_path / "old.ms", [overhead()])
    sources = [PointSource(1.5, 1, 1), PointSource(-1.5, -1, 0.3)]
    far = simulate_farfield_ms(old, tmp_path / "sky.ms", sources, chunk_rows=3)
    mixed = simulate_ms(far, tmp_path / "mix.ms", [overhead()], add_to="DATA")
    with (
        ct.table(str(old), ack=False) as src,
        ct.table(str(far), ack=False) as sky,
        ct.table(str(mixed), ack=False) as out,
    ):
        assert "NEARFIELD_DATA" in src.colnames()
        assert "CORRECTED_DATA" in src.colnames()
        assert "NEARFIELD_DATA" not in sky.colnames()
        assert "CORRECTED_DATA" not in sky.colnames()
        assert sky.getcolkeyword("DATA", "QuantumUnits") == ["Jy"]
        np.testing.assert_array_equal(
            out.getcolkeyword("DATA", "FARFIELD_SKY")["flux_jy"], [1, 0.3]
        )
        for row in range(src.nrows()):
            for name in ("FLAG", "FLAG_ROW", "TIME_CENTROID", "UVW", "EXPOSURE"):
                np.testing.assert_array_equal(
                    sky.getcell(name, row), src.getcell(name, row)
                )
                np.testing.assert_array_equal(
                    out.getcell(name, row), src.getcell(name, row)
                )
            grid = 1 - row % 2
            # Evaluate the full (u, v, w) phase independently of the generator.
            u, v, w = src.getcell("UVW", row)
            east, north = np.deg2rad([1.5, 1.0]) / 60
            n = np.sqrt(1 - east**2 - north**2)
            expected = 0
            for sign, flux in [(1, 1), (-1, 0.3)]:
                delay = (sign * (u * east + v * north) + w * (n - 1)) / 299792458
                expected += (
                    flux
                    * np.exp(2j * np.pi * delay * FREQ[grid])
                    * np.sinc(delay * WIDTH[grid])
                )
            response = [1, 0, 0, 1] if grid == 1 else [1, 1]
            values = sky.getcell("DATA", row)
            np.testing.assert_allclose(values, expected[:, None] * response, atol=1e-7)
            np.testing.assert_array_equal(src.getcell("DATA", row), row + 1j)
            mask = sky.getcell("FLAG", row) | sky.getcell("FLAG_ROW", row)
            injected = out.getcell("NEARFIELD_DATA", row)
            np.testing.assert_array_equal(
                out.getcell("DATA", row), values + np.where(mask, 0, injected)
            )


def test_farfield_averaging_against_quadrature(template, tmp_path):
    from nearfield import PointSource, simulate_farfield_ms
    from nearfield.model import C, OMEGA

    # At dec=0, (0,0,b) rotates to (b*sin(h),0,b*cos(h)).
    with ct.table(str(template), readonly=False, ack=False) as ms:
        ms.putcell("EXPOSURE", 0, 2.0)
        ms.putcell("UVW", 0, np.array([0.0, 0.0, 5000.0]))
        with ct.table(ms.getkeyword("FIELD"), readonly=False, ack=False) as field:
            field.putcell("PHASE_DIR", 0, np.array([[0.0, 0.0]]))
    source = PointSource(120, 0, 2)
    path = simulate_farfield_ms(template, tmp_path / "average.ms", [source])
    z, weights = np.polynomial.legendre.leggauss(32)
    east = np.deg2rad(2.0)
    delay = (
        5000
        * (
            np.sin(OMEGA * z) * east
            + np.cos(OMEGA * z) * (np.sqrt(1 - east * east) - 1)
        )
        / C
    )
    f = FREQ[1][:, None] + WIDTH[1] * z / 2
    expected = 2 * np.einsum(
        "tcf,t,f->c",
        np.exp(2j * np.pi * delay[:, None, None] * f),
        weights / 2,
        weights / 2,
    )
    with ct.table(str(path), ack=False) as sky:
        np.testing.assert_allclose(sky.getcell("DATA", 0)[:, 0], expected, atol=2e-6)


def test_farfield_input_guards(template, tmp_path):
    from nearfield import PointSource, simulate_farfield_ms

    output = tmp_path / "invalid.ms"
    for sources in [[], [PointSource(0, 0, -1)], [PointSource(4000, 0, 1)]]:
        with pytest.raises(ValueError):
            simulate_farfield_ms(template, output, sources)
    assert not output.exists()
    with pytest.raises(FileExistsError):
        simulate_farfield_ms(template, template, [PointSource(1, 2, 3)])
