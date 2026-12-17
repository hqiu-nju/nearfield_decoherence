"""Check the crossings using both the recorded UVW and the catalogue field."""

import numpy as np
from astropy.coordinates import ITRS, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from examples import askap_crossings as crossings
from nearfield import load_tracks


def test_both_triples_cross_the_image(tmp_path):
    site, times, axes = crossings.field_grid()
    crossings.write_tracks(tmp_path, site, times, axes)
    _, positions, inside, runs = crossings.check_tracks(tmp_path, site, times, axes)
    # Reconstruct the pointing independently at the cutout epochs inferred
    # from CRACO counters. See demo/uv-diagnosis.md for the sample time offset.
    with np.load(crossings.REFERENCE / "part-00.npz") as data:
        source = SkyCoord(*data["phase_centre_deg"], unit="deg", frame="icrs")
    epoch = Time((times + 266.972544) / 86400, format="mjd", scale="utc")
    with iers.conf.set_temp("auto_download", False):
        w = source.transform_to(ITRS(obstime=epoch)).cartesian.xyz.value.T
    np.testing.assert_array_less(
        np.linalg.norm(w - axes[:, :, 2], axis=1), 0.12 * crossings.ARCMIN
    )
    for case, run in zip(crossings.CASES, runs):
        for old in load_tracks(crossings.INPUTS / f"{case}.csv"):
            new = run[old.name]
            np.testing.assert_array_equal(new.flux_jy, old.flux_jy)
            np.testing.assert_array_equal(new.time_s, old.time_s)
            velocity = new.at(times)[1]
            np.testing.assert_allclose(
                np.linalg.norm(velocity, axis=1), 7500, rtol=1e-7
            )
    shared = np.logical_and.reduce(list(inside.values()))
    assert shared.sum() >= 25
    for name, (x, y, dx, dy) in crossings.PATHS.items():
        xy = positions[name]
        assert xy[0] @ [dx, dy] < crossings.LOW
        assert xy[-1] @ [dx, dy] > crossings.HIGH
        # Also require a simultaneous crossing within the inscribed circle
        # around the independently reconstructed sky direction.
        line = runs[0][name].at(times)[0] - site
        unit = line / np.linalg.norm(line, axis=1)[:, None]
        shared &= np.linalg.norm(unit - w, axis=1) < 4 * crossings.ARCMIN
    assert shared.sum() >= 25
