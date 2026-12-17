"""Exercise the direct ASKAP demo with small archives and no casacore."""

import numpy as np
import pytest
from astropy.io import fits

from examples import askap_injection, askap_npz
from examples.uv_subtraction import UVSubtraction
from nearfield import image_visibilities, image_visibility_chunks


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """UVW repeats within a block while the near-field signal changes."""
    rng = np.random.default_rng(17)
    shape = (1, 2, 380, 2)
    freq = np.array([943e6, 1.1e9])
    source = tmp_path / "demo" / "askap-reference"
    source.mkdir(parents=True)
    parts = []
    a1, a2 = np.triu_indices(29, k=1)
    for i in range(6):
        part = dict(
            frequency_hz=freq,
            channel_width_hz=np.full(2, 1e6),
            antenna1=np.broadcast_to(a1[:380], shape[:-1]),
            antenna2=np.broadcast_to(a2[:380], shape[:-1]),
            phase_centre_deg=np.array([8.0, -12.0]),
            uvw_m=np.broadcast_to(
                rng.normal(size=(1, 1, 380, 3)) * [2500, 1800, 0], shape[:-1] + (3,)
            ),
            flags=rng.random(shape) < 0.15,
            weights=rng.uniform(0.1, 2, size=shape).astype(np.float32),
            farfield_jy=np.ones((1, 1, 380, 2), dtype=np.complex64),
            nearfield_jy=(
                0.1 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
            ).astype(np.complex64),
        )
        part["nearfield_jy"][part["flags"]] = 1e5
        np.savez(source / f"part-{i:02d}.npz", **part)
        parts.append(part)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        askap_injection, "GRID", dict(npix=64, cell_arcsec=2.0, beam_arcsec=6.0)
    )
    monkeypatch.setattr(askap_npz, "_tables", lambda: pytest.fail("MS access"))
    return source, parts


def test_direct_demo_without_ms_or_setup(archive, monkeypatch):
    _, parts = archive
    plots = []
    uv_plots = []
    monkeypatch.setattr(askap_injection, "plot_comparison", plots.append)
    monkeypatch.setattr(
        askap_npz, "plot_subtraction", lambda data, path: uv_plots.append((data, path))
    )
    askap_npz.main([])
    (output,) = plots
    ((summary, path),) = uv_plots
    assert path == output / "uv-subtraction.png"
    assert summary.integrations == 12
    assert output.as_posix() == "demo/askap-npz"
    assert {p.name for p in output.iterdir()} == {
        "farfield.fits",
        "injected.fits",
        "flagged.fits",
        "difference.fits",
    }

    def join(key):
        return np.concatenate([part[key] for part in parts])

    # Check all six files, including a batch crossing a part boundary.
    near = join("nearfield_jy")
    near[..., 1] = 0  # Only 943 MHz lies in the satellite band.
    sky = np.broadcast_to(join("farfield_jy"), near.shape)
    weights = np.where(join("flags"), 0, join("weights")).astype(float)
    uv, means = summary.means()
    np.testing.assert_allclose(
        uv,
        np.average(
            np.broadcast_to(join("uvw_m")[..., None, :2], near.shape + (2,)),
            weights=np.broadcast_to(weights[..., None], near.shape + (2,)),
            axis=(0, 1),
        ),
    )
    np.testing.assert_allclose(
        means["isolated"],
        np.average(abs(near), weights=weights, axis=(0, 1)),
        atol=1e-7,
    )
    np.testing.assert_allclose(means["recovered"], 1, atol=1e-7)
    for name, vis in [("injected", sky + near), ("farfield", sky), ("flagged", sky)]:
        flags = join("flags")
        if name == "flagged":
            flags[..., 0] = True
        expected = image_visibilities(
            join("uvw_m"),
            parts[0]["frequency_hz"],
            vis,
            weights=join("weights"),
            flags=flags,
            **askap_injection.GRID,
            **askap_injection.CLEAN,
        )
        with fits.open(output / f"{name}.fits") as result:
            header = result[0].header
            assert header["NSAMPLE"] == np.count_nonzero(~flags)
            assert header["BUNIT"] == "Jy/beam"
            assert header["CRVAL1"] == 8.0 and header["CRVAL2"] == -12.0
            assert header["RADESYS"] == "FK5"
            for hdu in result:
                np.testing.assert_allclose(
                    hdu.data, getattr(expected, hdu.name.lower()), atol=1e-12
                )
    with pytest.raises(SystemExit):
        askap_npz.main([])


def test_complex_subtraction_before_averaging():
    # Opposite phases cancel coherently. The mean of the two magnitudes is 4 Jy.
    shape = (1, 6, 1, 2)
    metadata = dict(
        antenna1=np.zeros(shape[:-1]),
        antenna2=np.ones(shape[:-1]),
        channel_width_hz=np.ones(2),
    )
    satellite = np.broadcast_to(
        np.array([4j, -4j, 100, 200, np.nan, 300])[None, :, None, None], shape
    )
    sky = np.full(shape, 3 + 0j)
    flags = np.zeros(shape, dtype=bool)
    flags[..., 1] = True
    flags[:, 2] = True
    weights = np.ones(shape)
    weights[:, 3] = 0
    weights[:, 5] = np.inf
    result = UVSubtraction(np.array([1e9, 1.1e9]))
    result.add(
        metadata,
        np.ones(shape[:-1] + (3,)),
        weights,
        flags,
        sky,
        satellite,
        sky + satellite,
    )
    _, values = result.means()
    for name, amplitude in [
        ("injected", 5),
        ("isolated", 4),
        ("recovered", 3),
        ("sky", 3),
    ]:
        np.testing.assert_equal(values[name], [[amplitude, np.nan]])
    assert result.sky_error_jy == result.satellite_error_jy == 0


def test_uv_only_with_replacement(archive, monkeypatch):
    pytest.importorskip("matplotlib")
    source, parts = archive
    monkeypatch.setattr(
        askap_npz, "image_visibility_chunks", lambda *a, **k: pytest.fail("imaging")
    )
    monkeypatch.setattr(askap_npz, "load_tracks", lambda *a, **k: ["replacement"])
    calls = []

    def replacement(data, tracks, time_steps):
        calls.append((tracks, time_steps))
        return np.zeros_like(data["nearfield_jy"])

    monkeypatch.setattr(askap_npz, "_satellite", replacement)
    askap_npz.main(["--uv-only", "--track", "track.csv", "--time-steps", "3"])
    assert calls == [(["replacement"], 3)] * len(parts)
    (path,) = (source.parent / "askap-uv").iterdir()
    assert path.name == "uv-subtraction.png"
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(SystemExit):
        askap_npz.main(["--ms-only", "--uv-only"])


def test_replacement_uses_npz_geometry_and_averaging(monkeypatch):
    args = {}

    def simulate(xyz, tracks, **options):
        args.update(options)
        return np.full((len(options["time_s"]), 2), 2 + 3j)

    monkeypatch.setattr(askap_npz, "simulate_rows", simulate)
    data = dict(
        itrf_m=np.zeros((2, 3)),
        time_s=np.array([[[1.0], [2.0]]]),
        antenna1=np.array([[[0], [0]]]),
        antenna2=np.array([[[1], [1]]]),
        uvw_m=np.ones((1, 2, 1, 3)),
        frequency_hz=np.array([1e9, 1.1e9]),
        channel_width_hz=np.array([1e6, 2e6]),
        exposure_s=np.array([[[0.1], [0.2]]]),
        phase_centre_deg=[10, -30],
    )
    replacement = askap_npz._satellite(data, ["track"], 4)
    assert replacement.shape == (1, 2, 1, 2)
    assert replacement.dtype == np.complex128  # keep faint sky in bright injections
    np.testing.assert_array_equal(replacement, 2 + 3j)
    np.testing.assert_array_equal(args["channel_width_hz"], data["channel_width_hz"])
    np.testing.assert_array_equal(args["exposure_s"], [0.1, 0.2])
    assert args["time_steps"] == 4
    assert args["emission_band_hz"] == (918.5e6, 968.5e6)
    assert args["declination_rad"] == pytest.approx(-np.pi / 6)


def test_askap_emission_channels():
    with np.load("demo/askap-reference/part-00.npz") as data:
        band = askap_injection.satellite_channels(data["frequency_hz"])
        np.testing.assert_array_equal(np.flatnonzero(band), np.arange(119, 169))
        assert abs(data["channel_width_hz"][band]).sum() == 50e6
        assert (~band).sum() == 238


def test_optional_ms_only(archive, monkeypatch):
    source, _ = archive
    calls = []
    monkeypatch.setattr(
        askap_npz, "restore", lambda a, b: calls.append((a.resolve(), b.name))
    )
    askap_npz.main(["--ms-only"])
    assert calls == [(source, "askap-injection")]
    with pytest.raises(SystemExit):
        askap_npz.main(["--ms-only", "--track", "track.csv"])


def test_missing_part_does_not_publish_partial_results(archive, tmp_path):
    source, _ = archive
    (source / "part-04.npz").rename(source / "other.npz")
    out = tmp_path / "new"
    with pytest.raises(FileNotFoundError, match="part-04"):
        askap_npz.image_npz(source, out)
    assert not out.exists()


def test_malformed_batch():
    with pytest.raises(ValueError, match="UVW"):
        image_visibility_chunks(
            [(np.ones((2, 3)), [1e9], np.zeros((1, 1)), 1, False)], npix=16
        )
