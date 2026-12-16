"""Exercise the direct ASKAP demo with small archives and no casacore."""

import numpy as np
import pytest
from astropy.io import fits

from examples import askap_injection, askap_npz
from nearfield import image_visibilities, image_visibility_chunks


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """UVW repeats within a block while the near-field signal changes."""
    rng = np.random.default_rng(17)
    shape = (1, 2, 380, 2)
    freq = np.array([800e6, 1.1e9])
    source = tmp_path / "demo" / "askap-reference"
    source.mkdir(parents=True)
    parts = []
    for i in range(6):
        part = dict(
            frequency_hz=freq,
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
    monkeypatch.setattr(askap_injection, "plot_comparison", plots.append)
    askap_npz.main([])
    (output,) = plots
    assert output.as_posix() == "demo/askap-npz"
    assert {p.name for p in output.iterdir()} == {
        "farfield.fits",
        "injected.fits",
        "difference.fits",
    }

    def join(key):
        return np.concatenate([part[key] for part in parts])

    # Check all six files, including a batch crossing a part boundary.
    near = join("nearfield_jy")
    sky = np.broadcast_to(join("farfield_jy"), near.shape)
    for name, vis in [("injected", sky + near), ("farfield", sky)]:
        expected = image_visibilities(
            join("uvw_m"),
            parts[0]["frequency_hz"],
            vis,
            weights=join("weights"),
            flags=join("flags"),
            **askap_injection.GRID,
            **askap_injection.CLEAN,
        )
        with fits.open(output / f"{name}.fits") as result:
            header = result[0].header
            assert header["NSAMPLE"] == np.count_nonzero(~join("flags"))
            assert header["BUNIT"] == "Jy/beam"
            assert header["CRVAL1"] == 8.0 and header["CRVAL2"] == -12.0
            assert header["RADESYS"] == "FK5"
            for hdu in result:
                np.testing.assert_allclose(
                    hdu.data, getattr(expected, hdu.name.lower()), atol=1e-12
                )
    with pytest.raises(SystemExit):
        askap_npz.main([])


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
    np.testing.assert_array_equal(replacement, 2 + 3j)
    np.testing.assert_array_equal(args["channel_width_hz"], data["channel_width_hz"])
    np.testing.assert_array_equal(args["exposure_s"], [0.1, 0.2])
    assert args["time_steps"] == 4
    assert args["declination_rad"] == pytest.approx(-np.pi / 6)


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
