"""Build two synthetic ASKAP Measurement Sets and compare their far-field images."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits

from nearfield import (
    PointSource,
    image_ms,
    load_tracks,
    simulate_farfield_ms,
    simulate_ms,
)

SKY = (PointSource(1.5, 1.0, 1.0), PointSource(-1.5, -1.0, 0.30))
GRID = dict(npix=256, cell_arcsec=2.0)
CLEAN = dict(gain=0.1, niter=2000, threshold=0.001)


def make_observations(template, output, track_path, flux_jy=100.0, time_steps=2):
    tracks = load_tracks(track_path, flux_jy=flux_jy)
    far = simulate_farfield_ms(template, output / "farfield.ms", SKY)
    print(f"Wrote {far} with two simulated point sources", flush=True)
    mixed = simulate_ms(
        far, output / "injected.ms", tracks, add_to="DATA", time_steps=time_steps
    )
    print(f"Wrote {mixed} with the near-field pass added to DATA", flush=True)
    return far, mixed


def image_pair(far, mixed, output):
    before = image_ms(far, column="DATA", **GRID, **CLEAN)
    after = image_ms(mixed, column="DATA", **GRID, **CLEAN)
    added = image_ms(mixed, column="NEARFIELD_DATA", **GRID, niter=0)
    return write_comparison(before, after, added, output)


def write_comparison(before, after, added, output):
    """Check the linear dirty-image response, then write both CLEAN runs."""
    np.testing.assert_array_equal(before.psf, after.psf)
    np.testing.assert_allclose(
        after.dirty - before.dirty, added.dirty, atol=1e-8, rtol=0
    )
    before.write_fits(output / "farfield.fits")
    after.write_fits(output / "injected.fits")
    print(
        f"Samples per image: {before.samples:,}. CLEAN iterations: "
        f"{before.iterations} and {after.iterations}."
    )
    print(f"Peak dirty-image change: {1000 * abs(added.dirty).max():.4f} mJy/beam")
    with fits.open(output / "farfield.fits") as ref:
        hdus = fits.HDUList()
        for name, hdu in [("dirty", fits.PrimaryHDU), ("restored", fits.ImageHDU)]:
            delta = getattr(after, name) - getattr(before, name)
            header = ref[name.upper()].header.copy()
            header.remove("NITER", ignore_missing=True)
            header.remove("THRESH", ignore_missing=True)
            header["EXTNAME"] = f"{name.upper()}_DIFF"
            header.add_history(
                "Injected DATA minus far-field-only DATA, in the image plane."
            )
            hdus.append(hdu(delta, header=header))
        hdus.writeto(output / "difference.fits")
    return before, after


def plot_comparison(output, *, setup=None, path=None):
    """Show both images on a common scale and their signed difference in mJy."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse
    from matplotlib.ticker import FormatStrFormatter

    ink, muted, teal = "#112940", "#475f73", "#007c82"
    fig = Figure(figsize=(13, 10.8), facecolor="white")
    FigureCanvasAgg(fig)
    bounds = None
    if setup is None:
        fig.text(
            0.067,
            0.961,
            "ASKAP   /   SYNTHETIC OBSERVATION",
            color=teal,
            weight="bold",
            size=11,
        )
        fig.text(
            0.067,
            0.918,
            "Satellite interference in a far-field image",
            color=ink,
            weight="bold",
            size=24,
        )
        fig.text(
            0.067,
            0.888,
            "Two point sources at 1.00 and 0.30 Jy    ·    Natural weighting    ·    "
            "Identical UV coverage and phase centre",
            color=muted,
            size=12,
        )
    else:
        with fits.open(output / "injected.fits") as data:
            iters = data[0].header["NITER"]
            target = 1000 * data[0].header["THRESH"]
            peak = 1000 * abs(data["RESIDUAL"].data).max()
        detail = (
            f"Natural weighting   ·   2″ pixels   ·   CLEAN target {target:g} mJy/beam"
            f"   ·   {iters:,}/{CLEAN['niter']:,} iterations   ·   Peak residual {peak:.2f} mJy/beam"
        )
        bounds = setup.header(fig, 0.89, "FAR-FIELD IMAGING", detail)

    # Keep the demo limits unless the injected signal extends beyond them.
    with fits.open(output / "injected.fits") as hdus:
        planes = [hdus[name].data for name in ("DIRTY", "RESTORED")]
        lower = min(-0.05, np.floor(100 * np.min(planes)) / 100)
        upper = max(1.01, np.ceil(100 * np.max(planes)) / 100)
    sky_norm = AsinhNorm(linear_width=0.025, vmin=lower, vmax=upper)
    zero = float(sky_norm(0))
    sky_cmap = LinearSegmentedColormap.from_list(
        "sky",
        [
            (0, "#b34823"),
            (zero, "#f8f9f6"),
            (zero + 0.44 * (1 - zero), "#64b9b0"),
            (1, "#0c243f"),
        ],
        N=1024,
    )
    diff = fits.getdata(output / "difference.fits", "DIRTY_DIFF")
    rest_diff = fits.getdata(output / "difference.fits", "RESTORED_DIFF")
    low = min(-0.1, float(np.floor(1000 * min(diff.min(), rest_diff.min()))))
    high = max(1.0, float(np.ceil(1000 * max(diff.max(), rest_diff.max()))))
    diff_norm = Normalize(low, high)
    headings = ["Far field only", "With satellite signal", "Change after injection"]
    with (
        fits.open(output / "farfield.fits") as far,
        fits.open(output / "injected.fits") as mix,
    ):
        header = far[0].header
        dx = header["CDELT1"] * 60
        x0 = (0.5 - header["CRPIX1"]) * dx
        extent = (x0, x0 + dx * header["NAXIS1"]) * 2
        for row, (name, delta) in enumerate([("DIRTY", diff), ("RESTORED", rest_diff)]):
            y = 0.55 - row * 0.346
            maps = (far[name].data, mix[name].data, 1000 * delta)
            for col, z in enumerate(maps):
                x = 0.087 + col * 0.305
                ax = fig.add_axes([x, y, 0.246, 0.296])
                im = ax.imshow(
                    z,
                    origin="lower",
                    extent=extent,
                    interpolation="nearest",
                    cmap="inferno" if col == 2 else sky_cmap,
                    norm=diff_norm if col == 2 else sky_norm,
                )
                if row == 0:
                    ax.set_title(
                        headings[col], color=ink, weight="bold", fontsize=13, pad=9
                    )
                if col == 0:
                    ax.set_ylabel("North offset (arcmin)", color=muted, fontsize=10)
                    fig.text(
                        0.019,
                        y + 0.148,
                        "Dirty" if row == 0 else "CLEAN",
                        rotation=90,
                        va="center",
                        color=teal,
                        weight="bold",
                        size=12,
                    )
                if row == 1:
                    ax.set_xlabel("East offset (arcmin)", color=muted, fontsize=10)
                    if col < 2:
                        ax.add_patch(
                            Ellipse(
                                (-3.03, -3.5),
                                header["BMIN"] * 60,
                                header["BMAJ"] * 60,
                                angle=-header["BPA"],
                                edgecolor=ink,
                                fill=False,
                                lw=1.1,
                            )
                        )
                ax.set(xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
                ax.tick_params(labelsize=9, colors=muted, length=3)
                for spine in ax.spines.values():
                    spine.set_color("#b7c6cf")
                if row and col != 1:
                    bar = fig.add_axes([x, 0.112, 0.246 if col == 2 else 0.551, 0.012])
                    ticks = (
                        np.linspace(0, high, 5) if col == 2 and low >= -0.1 else None
                    )
                    if col == 0:
                        ticks = [lower]
                        if lower < -0.4:
                            ticks.extend([-0.3, -0.1, -0.05])
                        ticks.extend([0, 0.05, 0.1, 0.3, 0.5, 1])
                        if upper > 1.4:
                            ticks.append(upper)
                        if upper >= 5:
                            decades = 10.0 ** np.arange(
                                -1, 1 + np.log10(max(-lower, upper))
                            )
                            values = np.r_[-decades[::-1], 0, decades]
                            ticks = values[(values >= lower) & (values <= upper)]
                    cb = fig.colorbar(
                        im,
                        cax=bar,
                        orientation="horizontal",
                        ticks=ticks,
                        format=FormatStrFormatter("%g"),
                    )
                    cb.outline.set_visible(False)
                    bar.tick_params(colors=muted, labelsize=9, length=3)
                    bar.minorticks_off()
                    bar.set_xlabel(
                        "Difference (mJy/beam)"
                        if col == 2
                        else "Intensity (Jy/beam, asinh scale)",
                        color=muted,
                        fontsize=10,
                    )
    fig.text(
        0.067,
        0.023,
        "The dirty difference isolates the injected signal. "
        "The restored difference also includes changes in the CLEAN model.",
        color=muted,
        size=10.5,
    )
    fig.savefig(path or output / "comparison.png", dpi=150, bbox_inches=bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "template",
        type=Path,
        help="Original candidate MS or the previous ASKAP model MS",
    )
    parser.add_argument("--output", type=Path, default=Path("demo/askap-injection"))
    parser.add_argument("--track", type=Path, default=Path("demo/askap-pass.csv"))
    parser.add_argument("--flux-jy", type=float, default=100.0)
    parser.add_argument("--time-steps", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to preserve existing products")
    if args.time_steps < 1:
        parser.error("--time-steps must be positive")
    far, mixed = make_observations(
        args.template, args.output, args.track, args.flux_jy, args.time_steps
    )
    image_pair(far, mixed, args.output)
    plot_comparison(args.output)


if __name__ == "__main__":
    main()
