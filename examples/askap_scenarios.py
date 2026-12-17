"""Repeat the ASKAP demo with one bright, three steady and three variable passes.

Run python -m examples.askap_scenarios from the project root. Each saved CSV
can also be used directly with python -m examples.askap_npz --track.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.coordinates import EarthLocation

from nearfield import load_tracks

from .askap_npz import PARTS, image_npz

REFERENCE = Path("demo/askap-reference")
CASES = ("bright", "steady", "variable")


class Scenario:
    """Labels for the fixed ASKAP experiment defined by write_tracks."""

    def __init__(self, case, *, in_field=False):
        self.case = case
        self.in_field = in_field
        self.title = {
            "original": "Original pass  ·  One satellite at 100 Jy",
            "bright": "One bright satellite  ·  10,000 Jy",
            "steady": "Three steady satellites  ·  100 Jy each",
            "variable": "Three variable satellites  ·  0.1–10,000 Jy each",
            "overview": "Satellite contamination in far-field images",
        }[case]

    def header(self, fig, bottom, product, detail):
        """Extend the canvas above the panels without shrinking the data."""
        from matplotlib.lines import Line2D
        from matplotlib.transforms import Bbox

        height = fig.get_figheight()
        ink, muted, teal = "#112940", "#475f73", "#007c82"
        paths = "Satellite A passes directly overhead, moving east."
        if self.case in ("steady", "variable", "overview"):
            paths = "A overhead, moving east    ·    B 40 km east, moving north    ·    C 40 km south, moving west"
        flux = "Constant apparent flux density across time and frequency"
        if self.case == "variable":
            flux = "Sinusoidal in log flux    ·    A, B and C complete 2, 3 and 4 cycles with different peak times"
        if self.case == "overview":
            flux = "Single passes use A. Both triples use A, B and C. Variable flux is sinusoidal in log space."
        rows = [
            (
                "Sky",
                "Two point sources at 1.00 and 0.30 Jy    ·    Flat spectra    ·    XX    ·    Channel centres 800–1,087 MHz",
            ),
            (
                "Sampling",
                "276 baselines    ·    288 × 1 MHz channels    ·    336 × 13.824 ms integrations    ·    2 time steps each",
            ),
            ("Motion", "Straight tracks at 7.5 km/s in a plane 550 km above the array"),
            ("Midpoint", paths),
            ("Flux", flux),
            ("Method", detail),
        ]
        if self.in_field:
            rows[2:4] = [
                (
                    "Motion",
                    "7.5 km/s at 550 km midpoint height    ·    A moves east, B north and C west in the image",
                ),
                (
                    "Field",
                    "All three cross the 8.53′ square at the stored ASKAP pointing    ·    No primary-beam weighting",
                ),
            ]
        left = 0.067
        for i, (key, text) in enumerate(reversed(rows)):
            y = bottom + (0.16 + 0.245 * i) / height
            fig.text(left, y, key, color=teal, weight="bold", size=10.7)
            fig.text(0.168, y, text, color=muted, size=10.7)
        fig.text(
            left, bottom + 1.72 / height, self.title, color=ink, weight="bold", size=22
        )
        fig.text(
            left,
            bottom + 2.13 / height,
            "ASKAP    /    SYNTHETIC OBSERVATION    /    " + product,
            color=teal,
            weight="bold",
            size=11,
        )
        fig.add_artist(
            Line2D(
                [left, 0.96],
                [bottom, bottom],
                transform=fig.transFigure,
                color="#c8d9df",
                linewidth=1,
            )
        )
        return Bbox.from_bounds(0, 0, fig.get_figwidth(), bottom * height + 2.5)


def redraw(output, case, tracks):
    """Read the existing FITS planes and reconstruct the UV diagnostic only."""
    from .askap_injection import plot_comparison
    from .askap_npz import _parts
    from .uv_subtraction import UVSubtraction, plot_subtraction

    dest = output / case
    source = REFERENCE if case == "original" else dest
    dest.mkdir(exist_ok=True)
    setup = Scenario(case)
    plot_comparison(source, setup=setup, path=dest / "comparison.png")
    paths = [REFERENCE / f"part-{i:02d}.npz" for i in range(PARTS)]
    with np.load(paths[0]) as data:
        centre, freq = data["phase_centre_deg"], data["frequency_hz"]
    summary = UVSubtraction(freq)
    for _ in _parts(paths, centre, freq, "injected", tracks, 2, subtraction=summary):
        pass
    plot_subtraction(summary, dest / "uv-subtraction.png", setup=setup)


def write_tracks(output):
    original = load_tracks("demo/askap-pass.csv")[0]
    times = []
    for i in range(PARTS):
        with np.load(REFERENCE / f"part-{i:02d}.npz") as data:
            times.extend(data["time_s"][..., 0].ravel())
            centre = data["itrf_m"].mean(axis=0)

    # Keep the original CSV samples for the 100x test. For both triples use
    # identical positions at each integration plus a guard sample on each end.
    index = np.arange(-1, len(times) + 1)
    mjd = np.r_[original.time_s[0], times, original.time_s[-1]] / 86400
    seconds = mjd * 86400
    site = EarthLocation.from_geocentric(*centre, unit="m")
    lon, lat = site.lon.rad, site.lat.rad
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array(
        [-np.cos(lon) * np.sin(lat), -np.sin(lon) * np.sin(lat), np.cos(lat)]
    )
    midpoint = original.time_s.mean()
    overhead = original.at(np.array([midpoint]))[0][0]
    travel = 7500 * (seconds - midpoint)[:, None]
    positions = [
        original.at(seconds)[0],
        overhead + 40000 * east + travel * north,
        overhead - 40000 * north - travel * east,
    ]
    for case in CASES:
        with (output / f"{case}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("mjd", "source", "x_m", "y_m", "z_m", "flux_jy"))
            if case == "bright":
                for t, xyz in zip(original.time_s / 86400, original.itrf_m):
                    writer.writerow((t, "A", *xyz, 10000))
                continue
            for name, xyz, cycles, shift in zip(
                "ABC", positions, [2, 3, 4], [20, 62, 40]
            ):
                phase = 2 * np.pi * cycles * (index - shift) / len(times)
                # Smooth variation in log flux from 0.1 to 10,000 Jy.
                flux = 10 ** (1.5 + 2.5 * np.cos(phase))
                for t, point, value in zip(mjd, xyz, flux):
                    writer.writerow(
                        (t, name, *point, value if case == "variable" else 100)
                    )


def summarize(output):
    """Compare the signed changes on one scale and record CLEAN diagnostics."""
    from astropy.io import fits
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import AsinhNorm
    from matplotlib.figure import Figure

    maps = []
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "case",
                "dirty_abs_peak_mjy_beam",
                "dirty_rms_mjy_beam",
                "restored_abs_peak_change_mjy_beam",
                "clean_iterations",
                "clean_residual_abs_peak_mjy_beam",
            )
        )
        for case in ("original", *CASES):
            folder = REFERENCE if case == "original" else output / case
            dirty = 1000 * fits.getdata(folder / "difference.fits", "DIRTY_DIFF")
            restored = 1000 * fits.getdata(folder / "difference.fits", "RESTORED_DIFF")
            maps.append(dirty)
            with fits.open(folder / "injected.fits") as hdus:
                writer.writerow(
                    (
                        case,
                        abs(dirty).max(),
                        np.sqrt(np.mean(dirty**2)),
                        abs(restored).max(),
                        hdus[0].header["NITER"],
                        1000 * abs(hdus["RESIDUAL"].data).max(),
                    )
                )

    ink, muted, teal = "#112940", "#475f73", "#007c82"
    fig = Figure(figsize=(13, 9), facecolor="white")
    FigureCanvasAgg(fig)
    bounds = Scenario("overview").header(
        fig,
        0.843,
        "SCENARIO COMPARISON",
        "Dirty image with satellites minus the sky-only dirty image    ·    Natural weighting    ·    2″ pixels",
    )
    labels = ["Original", "One bright", "Three steady", "Three variable"]
    inputs = ["1 × 100 Jy", "1 × 10,000 Jy", "3 × 100 Jy", "0.1–10,000 Jy each"]
    norm = AsinhNorm(linear_width=2, vmin=-1200, vmax=1200)
    for j, (title, flux, data) in enumerate(zip(labels, inputs, maps)):
        x = 0.07 + 0.23 * j
        fig.text(x, 0.798, title, color=ink, weight="bold", size=14)
        fig.text(x, 0.77, flux, color=muted, size=11)
        ax = fig.add_axes([x, 0.463, 0.2, 0.289])
        image = ax.imshow(
            data, norm=norm, cmap="RdBu_r", origin="lower", interpolation="nearest"
        )
        ax.set_axis_off()
        fig.text(
            x,
            0.43,
            f"Peak  {abs(data).max():.2f} mJy/beam",
            color=ink,
            weight="bold",
            size=11,
        )
    bar = fig.colorbar(
        image,
        cax=fig.add_axes([0.07, 0.383, 0.89, 0.014]),
        orientation="horizontal",
        ticks=[
            -1200,
            -500,
            -200,
            -100,
            -50,
            -20,
            -10,
            -5,
            -2,
            0,
            2,
            5,
            10,
            20,
            50,
            100,
            200,
            500,
            1200,
        ],
        format="%g",
    )
    bar.outline.set_visible(False)
    bar.ax.minorticks_off()
    bar.ax.tick_params(colors=muted, length=0)
    bar.set_label(
        "Change in mJy/beam  ·  shared asinh scale  ·  each field spans 8.53 arcmin",
        color=muted,
        labelpad=5,
    )

    fig.text(
        0.07, 0.262, "Input flux in the variable run", weight="bold", size=14, color=ink
    )
    ax = fig.add_axes([0.1, 0.075, 0.86, 0.16])
    for track, color in zip(
        load_tracks(output / "variable.csv"), [teal, "#c65720", "#6952ae"]
    ):
        t = track.time_s[1:-1]
        ax.semilogy(
            t - t[0],
            track.flux_jy[1:-1],
            label=f"{track.name}  ·  {2 + 'ABC'.index(track.name)} cycles",
            color=color,
            lw=2,
        )
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.03),
        frameon=False,
        ncol=3,
        labelcolor=ink,
        borderaxespad=0,
    )
    ax.set(xlabel="Seconds from first integration centre", ylabel="Flux density (Jy)")
    ax.set_yticks(
        [0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"]
    )
    ax.margins(x=0)
    ax.grid(color="#dfe7ed", lw=0.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted, length=0)
    fig.savefig(output / "overview.png", dpi=150, bbox_inches=bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/askap-scenarios"))
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Redraw existing results from FITS and track files",
    )
    args = parser.parse_args()
    output = args.output
    if not args.figures_only:
        output.mkdir(parents=True)
        write_tracks(output)
    for case in ("original", *CASES):
        tracks = None if case == "original" else load_tracks(output / f"{case}.csv")
        print(f"Preparing {case} figures", flush=True)
        if args.figures_only or case == "original":
            redraw(output, case, tracks)
        else:
            image_npz(
                REFERENCE,
                output / case,
                tracks=tracks,
                time_steps=2,
                setup=Scenario(case),
            )
    summarize(output)


if __name__ == "__main__":
    main()
