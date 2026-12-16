"""Reproducible two-source CLEAN check using the archived ASKAP UV coverage."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from nearfield import image_visibilities
from nearfield.model import C


def two_sources(archive):
    """Use the archived baselines with a known, static sky in place of the pass."""
    with np.load(archive) as data:
        uvw, freq = data["uvw_m"], data["frequency_hz"]
    u, v = np.moveaxis(uvw[..., :2], -1, 0)[..., None] * (freq / C)
    vis = sum(
        flux * np.exp(2j * np.pi * np.deg2rad((east * u + north * v) / 60))
        for east, north, flux in [(1.5, 1.0, 1.0), (-1.5, -1.0, 0.30)]
    )
    return image_visibilities(uvw, freq, vis, cell_arcsec=2, threshold=0.001)


def plot(result, output):
    ink, muted, teal = "#112940", "#475f73", "#007c82"
    fig = Figure(figsize=(11, 11.3), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.065, 0.96, "ASKAP   /   SYNTHETIC SKY", color=teal, weight="bold")
    fig.text(
        0.065,
        0.919,
        "Two point sources before and after CLEAN",
        color=ink,
        weight="bold",
        size=22,
    )
    fig.text(
        0.065,
        0.885,
        "Input fluxes of 1.00 and 0.30 Jy   ·   Natural weighting   ·   "
        f"{result.iterations} iterations   ·   1 mJy/beam stopping threshold",
        color=muted,
        size=11.5,
    )
    length = len(result.dirty)
    scale = result.cell_arcsec / 60
    edge = (-length // 2 - 0.5) * scale
    extent = (edge, edge + length * scale) * 2
    panels = [
        ("Dirty image", result.dirty, "Jy/beam"),
        ("Restored image", result.restored, "Jy/beam"),
        ("Point-spread function", result.psf, "Unit peak"),
        ("Residual", result.residual * 1000, "mJy/beam"),
    ]
    for i, (title, values, unit) in enumerate(panels):
        x, y = 0.088 + 0.48 * (i % 2), 0.528 - 0.427 * (i // 2)
        ax = fig.add_axes([x, y, 0.313, 0.305])
        ax.set_title(title, color=ink, size=14, weight="bold", loc="left", pad=9)
        lo = -1 if i == 3 else -0.15
        cmap = LinearSegmentedColormap.from_list(
            "sky",
            [
                (0, "#b44220"),
                (-lo / (1 - lo), "#f7f9f8"),
                ((0.16 - lo) / (1 - lo), "#74c3bf"),
                (1, "#102845"),
            ],
            N=1024,
        )
        im = ax.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=lo,
            vmax=1,
            interpolation="nearest",
        )
        ax.set(xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
        ax.tick_params(colors=muted, labelsize=10, length=3)
        for spine in ax.spines.values():
            spine.set_color("#bacbd0")
        if i >= 2:
            ax.set_xlabel("East offset (arcmin)", color=muted, fontsize=11)
        if not i % 2:
            ax.set_ylabel("North offset (arcmin)", color=muted, fontsize=11)
        if i == 1:
            major, minor, pa = result.beam
            ax.add_patch(
                Ellipse(
                    (-3.52, -3.52),
                    minor / 60,
                    major / 60,
                    angle=-pa,
                    fill=False,
                    edgecolor=ink,
                    lw=1.4,
                )
            )
        bar = fig.add_axes([x + 0.339, y, 0.012, 0.282])
        ticks = [-1, -0.5, 0, 0.5, 1] if i == 3 else [-0.15, 0, 0.25, 0.5, 0.75, 1]
        cb = fig.colorbar(im, cax=bar, ticks=ticks)
        cb.outline.set_visible(False)
        bar.tick_params(colors=muted, labelsize=9, length=3)
        bar.set_title(unit, color=muted, fontsize=10, pad=10, x=1.1)
    fig.text(
        0.065,
        0.018,
        "The ellipse shows the fitted restoring beam. "
        "The residual panel uses a scale in millijanskys per beam.",
        color=muted,
        size=10.5,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155)


if __name__ == "__main__":
    result = two_sources("demo/askap-visibility.npz")
    plot(result, Path("docs/clean.png"))
    print(
        f"{result.iterations} iterations, peak residual {abs(result.residual).max():.6g} Jy/beam"
    )
