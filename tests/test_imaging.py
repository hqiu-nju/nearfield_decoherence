"""Check phase sign, flux, edge treatment and natural weighting independently."""

import numpy as np
import pytest
from astropy.io import fits

from nearfield import hogbom_clean, image_visibilities
from nearfield.model import C


@pytest.mark.parametrize("n", [32, 33])
def test_weighted_wideband_image_matches_direct_sum(n):
    rng = np.random.default_rng(7)
    uvw = rng.normal(size=(2, 10, 3)) * 800
    uvw[1, 0] = uvw[0, 0]  # repeated UVW, different weights and phases
    freq = np.array([0.7e9, 1.4e9])
    vis = rng.normal(size=(2, 10, 2)) + 1j * rng.normal(size=(2, 10, 2))
    weight = rng.random(vis.shape)
    flags = np.zeros(vis.shape, bool)
    flags[0, 3, 0] = True
    weight[0, 4] = [0, -1]
    weight[1, 2, 0] = np.nan
    vis[1, 3, 1] = np.inf
    result = image_visibilities(
        uvw, freq, vis, weights=weight, flags=flags, npix=n, cell_arcsec=4, niter=0
    )
    y, x = np.mgrid[:n, :n] - n // 2
    valid = ~flags & (weight > 0) & np.isfinite(vis)
    waves = uvw[..., None, :] * (freq[:, None] / C)
    u, v = waves[valid][:, :2].T
    argument = np.outer(u, x.ravel()) + np.outer(v, y.ravel())
    kernel = np.exp(-2j * np.pi * np.deg2rad(4 / 3600) * argument)
    expected = np.average(kernel * vis[valid, None], weights=weight[valid], axis=0)
    response = np.average(kernel, weights=weight[valid], axis=0)
    assert result.samples == valid.sum()
    assert result.iterations == 0
    assert result.psf[n // 2, n // 2] == pytest.approx(1)
    np.testing.assert_allclose(result.psf, response.real.reshape(n, n), atol=5e-6)
    np.testing.assert_allclose(result.dirty, expected.real.reshape(n, n), atol=5e-6)
    np.testing.assert_array_equal(result.restored, result.dirty)


@pytest.mark.parametrize("n", [63, 64])
def test_casa_off_axis_source_recovers_flux_and_position(n):
    rng = np.random.default_rng(42)
    uvw = rng.normal(size=(500, 3)) * [4000, 2500, 0]
    freq = 1e9
    # A point near the edge tests the full PSF footprint on the opposite side.
    phase = np.deg2rad(2 / 3600) * (27 * uvw[:, 0] - 25 * uvw[:, 1]) * freq / C
    vis = 2 * np.exp(2j * np.pi * phase)
    out = image_visibilities(uvw, freq, vis, npix=n, gain=1, threshold=1e-4)
    pos = (n // 2 - 25, n // 2 + 27)
    assert out.iterations == 1
    assert out.model[pos] == pytest.approx(2, abs=5e-6)
    assert np.unravel_index(out.restored.argmax(), out.restored.shape) == pos
    assert out.restored[pos] == pytest.approx(2, abs=5e-6)
    assert abs(out.residual).max() < 1e-5
    assert out.beam[0] > out.beam[1] > 0


def test_mask_negative_components_and_no_wrap():
    psf = np.zeros((6, 6))
    psf[3, 2:5] = [0.5, 1, 0.5]
    dirty = np.zeros_like(psf)
    dirty[2, :2] = [-4, -2]
    dirty[2, -1] = 10
    mask = dirty < 0
    model, residual, steps = hogbom_clean(dirty, psf, mask=mask, gain=0.5, threshold=1)
    assert steps == 2
    assert model[2, 0] == -3
    assert residual[2, 0] == -1
    assert residual[2, -1] == 10
    assert dirty[2, 0] == -4


def test_single_channel_weight_and_flags_and_fits(tmp_path):
    uvw = [[620, 1100, 0], [1900, -850, 0], [500, 500, 0]]
    out = image_visibilities(
        uvw,
        1e9,
        [1, 3, 100],
        weights=[1, 3, 1],
        flags=[False, False, True],
        npix=32,
        beam_arcsec=8,
        threshold=0.1,
        niter=1,
        gain=0.2,
    )
    assert out.iterations == 1
    assert out.dirty[16, 16] == pytest.approx(2.5)
    assert out.model.sum() == pytest.approx(0.5)
    assert out.residual[16, 16] == pytest.approx(2)
    path = tmp_path / "image.fits"
    out.write_fits(path)
    with fits.open(path) as hdus:
        hdus.verify("exception")
        assert [h.name for h in hdus] == [
            "RESTORED",
            "DIRTY",
            "PSF",
            "MODEL",
            "RESIDUAL",
        ]
        assert "BUNIT" not in hdus[0].header
        assert hdus[0].header["CRPIX1"] == 17
        assert hdus[0].header["BMAJ"] == pytest.approx(8 / 3600)
        np.testing.assert_array_equal(hdus["RESIDUAL"].data, out.residual)
    with pytest.raises(OSError):
        out.write_fits(path)


@pytest.mark.parametrize(
    "options",
    [
        {"flags": True},
        {"weights": 0},
        {"cell_arcsec": -1},
        {"gain": 0},
        {"gain": 1.1},
        {"threshold": -1},
        {"niter": -1},
        {"mask": np.zeros((8, 8))},
    ],
)
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        image_visibilities([[1, 2, 3]], 1e9, [1], npix=8, beam_arcsec=2, **options)


def test_sampling_and_w_term_guards():
    with pytest.raises(ValueError, match="Nyquist"):
        image_visibilities([[30000, 0, 0]], 1e9, [1], npix=8)
    with pytest.warns(UserWarning, match="w phase"):
        result = image_visibilities([[0, 0, 1e6]], 1e9, [1], npix=64, niter=0)
    assert result.max_w_phase_rad > 0.3
