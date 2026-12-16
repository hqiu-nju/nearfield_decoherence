"""Generate a short synthetic straight-line pass above an MS array.

Run from the project root with the package installed. This is a test
trajectory. Use a propagation tool for physical satellite positions.
"""

import argparse

import numpy as np
from astropy.coordinates import EarthLocation
from casacore.tables import table


def make_pass(template, output):
    with table(template, ack=False) as ms:
        t = ms.getcol("TIME_CENTROID")
        half = ms.getcol("EXPOSURE") / 2
        with table(ms.getkeyword("ANTENNA"), ack=False) as antennas:
            centre = antennas.getcol("POSITION").mean(axis=0)
    site = EarthLocation.from_geocentric(*centre, unit="m")
    lon, lat = site.lon.rad, site.lat.rad
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    up = np.array([np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)])
    epochs = np.linspace((t - half).min() - 1, (t + half).max() + 1, 21)
    # Use round-tripped times so the written coordinates match their timestamps.
    mjd = epochs / 86400
    offset = mjd * 86400 - epochs.mean()
    xyz = centre + 550_000 * up + 7_500 * offset[:, None] * east
    with open(output, "x") as stream:
        np.savetxt(
            stream,
            np.column_stack((mjd, xyz)),
            fmt="%.17g",
            delimiter=",",
            header="mjd,x_m,y_m,z_m",
            comments="",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template")
    parser.add_argument("output")
    args = parser.parse_args()
    make_pass(args.template, args.output)
