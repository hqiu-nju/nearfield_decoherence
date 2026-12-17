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
from nearfield.model import _band_mask

SKY = (PointSource(1.5, 1.0, 1.0), PointSource(-1.5, -1.0, 0.30))
GRID = dict(npix=256, cell_arcsec=2.0)
CLEAN = dict(gain=0.1, niter=2000, threshold=0.001)
# The central 50 of the 288 ASKAP channels. Select by channel centre.
SATELLITE_BAND_HZ = (918.5e6, 968.5e6)


def satellite_channels(frequency_hz):
    return _band_mask(frequency_hz, SATELLITE_BAND_HZ)


def make_observations(template, output, track_path, flux_jy=100.0, time_steps=2):
    tracks = load_tracks(track_path, flux_jy=flux_jy)
    far = simulate_farfield_ms(template, output / "farfield.ms", SKY)
    print(f"Wrote {far} with two simulated point sources", flush=True)
    mixed = simulate_ms(
        far,
        output / "injected.ms",
        tracks,
        add_to="DATA",
        time_steps=time_steps,
        emission_band_hz=SATELLITE_BAND_HZ,
    )
    print(f"Wrote {mixed} with the near-field pass added to DATA", flush=True)
    return far, mixed


def image_pair(far, mixed, output):
    before = image_ms(far, column="DATA", **GRID, **CLEAN)
    after = image_ms(mixed, column="DATA", **GRID, **CLEAN)
    added = image_ms(mixed, column="NEARFIELD_DATA", **GRID, niter=0)
    flagged = image_ms(
        mixed, column="DATA", flag_band_hz=SATELLITE_BAND_HZ, **GRID, **CLEAN
    )
    return write_comparison(before, after, added, flagged, output)


def write_comparison(before, after, added, flagged, output):
    """Check the full-band dirty response and write the three CLEAN runs."""
    np.testing.assert_array_equal(before.psf, after.psf)
    np.testing.assert_allclose(
        after.dirty - before.dirty, added.dirty, atol=1e-8, rtol=0
    )
    before.write_fits(output / "farfield.fits")
    after.write_fits(output / "injected.fits")
    flagged.write_fits(output / "flagged.fits")
    print(
        f"Samples per image: {before.samples:,} full band, {flagged.samples:,} after flagging. "
        f"CLEAN iterations: {before.iterations}, {after.iterations}, {flagged.iterations}."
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


def _flagging_summary(fig, far, flagged):
    """Separate the noiseless CLEAN comparison from the thermal-noise forecast."""
    from matplotlib.lines import Line2D

    ink, muted, teal = "#112940", "#475f73", "#007c82"
    peak = 1000 * np.max(abs(flagged["RESTORED"].data - far["RESTORED"].data))
    rms = [1000 * np.sqrt(np.mean(im["RESIDUAL"].data ** 2)) for im in (far, flagged)]
    full, kept = far[0].header["NSAMPLE"], flagged[0].header["NSAMPLE"]
    ratio = np.sqrt(full / kept)
    # Use the equivalent bandwidth ratio on the uniformly sampled ASKAP grid.
    fraction = "288/238" if full * 238 == kept * 288 else f"{full}/{kept}"
    fig.add_artist(
        Line2D(
            [0.067, 0.96],
            [0.008, 0.008],
            transform=fig.transFigure,
            color="#c8d9df",
            lw=1,
        )
    )
    fig.text(
        0.067,
        -0.029,
        "Flagged vs full-band sky  ·  No thermal noise added",
        color=teal,
        weight="bold",
        size=12,
    )
    fig.text(
        0.067,
        -0.066,
        f"Maximum change in the restored image   {peak:.3f} mJy/beam",
        color=ink,
        size=12,
    )
    fig.text(
        0.067,
        -0.097,
        f"CLEAN residual RMS   {rms[0]:.4f} → {rms[1]:.4f} mJy/beam",
        color=muted,
        size=11,
    )
    fig.text(
        0.533,
        -0.029,
        "Expected sensitivity after flagging",
        color=teal,
        weight="bold",
        size=12,
    )
    formula = rf"$\sigma_{{\rm flagged}}/\sigma_{{\rm full}} = \sqrt{{{fraction}}} = {ratio:.3f}$"
    fig.text(0.533, -0.066, formula, color=ink, size=13)
    fig.text(
        0.758,
        -0.066,
        f"{ratio - 1:+.1%} noise    ·    {1 / ratio - 1:+.1%} S/N",
        color=ink,
        weight="bold",
        size=12,
    )
    fig.text(
        0.533,
        -0.097,
        "Assumes equal weights and independent samples with equal noise.",
        color=muted,
        size=11,
    )


def plot_comparison(output, *, setup=None, path=None):
    """Show the sky, injection and flagged image on one scale beside the change."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse
    from matplotlib.ticker import FormatStrFormatter
    from matplotlib.transforms import Bbox

    ink, muted, teal = "#112940", "#475f73", "#007c82"
    fig = Figure(figsize=(16.5, 10.8), facecolor="white")
    FigureCanvasAgg(fig)
    bounds = fig.bbox_inches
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
            "Satellite emission confined to 50 MHz near 943.5 MHz",
            color=muted,
            size=12,
        )
    else:
        with fits.open(output / "injected.fits") as data:
            iters = data[0].header["NITER"]
            target = 1000 * data[0].header["THRESH"]
            peak = 1000 * abs(data["RESIDUAL"].data).max()
        detail = (
            f"Natural weighting   ·   2″ pixels   ·   Unflagged injection CLEAN target {target:g} mJy/beam"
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
    headings = [
        "Far field only",
        "Sky + satellite signal",
        "Sky + satellites, 50 MHz flagged",
        "Injected minus sky",
    ]
    with (
        fits.open(output / "farfield.fits") as far,
        fits.open(output / "injected.fits") as mix,
        fits.open(output / "flagged.fits") as flagged,
    ):
        _flagging_summary(fig, far, flagged)
        header = far[0].header
        dx = header["CDELT1"] * 60
        x0 = (0.5 - header["CRPIX1"]) * dx
        extent = (x0, x0 + dx * header["NAXIS1"]) * 2
        for row, (name, delta) in enumerate([("DIRTY", diff), ("RESTORED", rest_diff)]):
            y = 0.55 - row * 0.346
            maps = (far[name].data, mix[name].data, flagged[name].data, 1000 * delta)
            for col, z in enumerate(maps):
                x = 0.067 + col * 0.233
                ax = fig.add_axes([x, y, 0.194, 0.296])
                im = ax.imshow(
                    z,
                    origin="lower",
                    extent=extent,
                    interpolation="nearest",
                    cmap="inferno" if col == 3 else sky_cmap,
                    norm=diff_norm if col == 3 else sky_norm,
                )
                if row == 0:
                    ax.set_title(
                        headings[col], color=ink, weight="bold", fontsize=12, pad=9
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
                    if col < 3:
                        beam = (far, mix, flagged)[col][0].header
                        ax.add_patch(
                            Ellipse(
                                (-3.03, -3.5),
                                beam["BMIN"] * 60,
                                beam["BMAJ"] * 60,
                                angle=-beam["BPA"],
                                edgecolor=ink,
                                fill=False,
                                lw=1.1,
                            )
                        )
                ax.set(xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
                ax.tick_params(labelsize=9, colors=muted, length=3)
                for spine in ax.spines.values():
                    spine.set_color("#b7c6cf")
                if row and col in (0, 3):
                    bar = fig.add_axes([x, 0.112, 0.194 if col == 3 else 0.66, 0.012])
                    ticks = (
                        np.linspace(0, high, 5) if col == 3 and low >= -0.1 else None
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
                        if col == 3
                        else "Intensity (Jy/beam, asinh scale)",
                        color=muted,
                        fontsize=10,
                    )
    fig.text(
        0.067,
        0.023,
        "Flagging removes the central 50 channels and leaves 238 for imaging. "
        "The difference uses all 288 channels and includes changes to the CLEAN model in the lower row.",
        color=muted,
        size=10.5,
    )
    # Extend the canvas below the panels without rescaling the image axes.
    bounds = Bbox.from_extents(bounds.x0, -1.36, bounds.x1, bounds.y1)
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
