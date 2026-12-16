"""Compare the saved steady and variable ASKAP tracks in local coordinates."""

import argparse
from pathlib import Path

import numpy as np
from astropy.coordinates import EarthLocation
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from nearfield import load_tracks


def plot_trajectories(output):
    with np.load("demo/askap-reference/part-00.npz") as data:
        centre = data["itrf_m"].mean(axis=0)
    site = EarthLocation.from_geocentric(*centre, unit="m")
    lon, lat = site.lon.rad, site.lat.rad
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    up = np.array([np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)])
    axes = np.stack([east, np.cross(up, east), up])
    runs = [
        {track.name: track for track in load_tracks(output / f"{case}.csv")}
        for case in ("steady", "variable")
    ]
    if not all(set(run) == set("ABC") for run in runs):
        raise ValueError("Expected satellites A, B and C in both files")
    # Compare every stored point, then exclude the two interpolation guards.
    for name in "ABC":
        steady, variable = (run[name] for run in runs)
        np.testing.assert_array_equal(steady.time_s, variable.time_s)
        np.testing.assert_array_equal(steady.itrf_m, variable.itrf_m)
    epochs = runs[0]["A"].time_s[1:-1]
    span = epochs[-1] - epochs[0]
    ink, muted, teal = "#112940", "#475f73", "#007c82"
    fig = Figure(figsize=(13, 8.2), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.069,
        0.942,
        "ASKAP    /    SIMULATED SATELLITE TRAJECTORIES",
        color=teal,
        weight="bold",
        size=11,
    )
    fig.text(
        0.069,
        0.88,
        "Same satellite paths, different brightness",
        color=ink,
        weight="bold",
        size=23,
    )
    fig.text(
        0.069,
        0.836,
        f"Top view relative to the array centre    ·    550 km above ASKAP    ·    7.5 km/s    ·    "
        f"{len(epochs)} samples per satellite over {span:.3f} s",
        color=muted,
        size=11.5,
    )

    norm = LogNorm(vmin=0.1, vmax=10000)
    titles = ("Steady   ·   100 Jy each", "Variable   ·   0.1–10,000 Jy each")
    for i, (run, title) in enumerate(zip(runs, titles)):
        ax = fig.add_axes([0.082 + i * 0.468, 0.221, 0.403, 0.56], facecolor="#f6f9fb")
        ax.set_title(title, loc="left", weight="bold", color=ink, pad=10, size=14)
        ax.set(
            xlim=(-26, 54),
            ylim=(-50, 20),
            aspect="equal",
            xticks=np.arange(-20, 51, 10),
            yticks=np.arange(-50, 21, 10),
        )
        ax.set_xlabel("East offset (km)", color=muted, labelpad=5)
        if i == 0:
            ax.set_ylabel("North offset (km)", color=muted, labelpad=6)
        ax.set_axisbelow(True)
        ax.grid(color="#d8e3eb", lw=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, labelsize=9.5, length=0, pad=5)
        for name in "ABC":
            track = run[name]
            np.testing.assert_array_equal(track.time_s[1:-1], epochs)
            enu = (track.itrf_m[1:-1] - centre) @ axes.T / 1000
            np.testing.assert_allclose(enu[:, 2], 550, atol=1e-7)
            pos = enu[:, :2]
            flux = track.flux_jy[1:-1]
            # Each sample colours the interval halfway to its neighbours.
            edges = np.vstack((pos[0], (pos[1:] + pos[:-1]) / 2, pos[-1]))
            lines = LineCollection(
                np.stack((edges[:-1], edges[1:]), axis=1),
                array=flux,
                norm=norm,
                cmap="plasma",
                lw=8,
                capstyle="butt",
                antialiased=False,
                zorder=3,
            )
            ax.plot(*pos.T, lw=10, color=ink, solid_capstyle="butt", zorder=2)
            ax.add_collection(lines)
            ax.scatter(
                *pos[0], s=80, edgecolors=ink, facecolors="white", lw=1.8, zorder=4
            )
            ax.scatter(
                *pos[-1],
                s=135,
                marker={"A": ">", "B": "^", "C": "<"}[name],
                color=ink,
                zorder=4,
            )
        for x, y, text in [
            (0, 5, "A  ·  East"),
            (29, 0, "B  ·  North"),
            (0, -35, "C  ·  West"),
        ]:
            ax.text(
                x, y, text, ha="center", va="center", weight="bold", color=ink, size=11
            )
        ax.scatter(
            0, 0, marker="*", s=230, color="white", edgecolors=ink, lw=1.3, zorder=5
        )
        ax.text(
            0,
            -5.5,
            "ASKAP",
            color=ink,
            weight="bold",
            ha="center",
            va="center",
            size=10,
        )

    legend = [
        Line2D(
            [],
            [],
            marker=m,
            ls="none",
            mec=ink,
            mew=1.5,
            mfc=face,
            markersize=ms,
            label=label,
        )
        for m, face, ms, label in [
            ("o", "white", 8, "Start"),
            (">", ink, 9, "End and direction"),
            ("*", "white", 13, "Array centre"),
        ]
    ]
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.064, 0.085),
        frameon=False,
        ncol=3,
        handletextpad=0.4,
        columnspacing=1.25,
        labelcolor=ink,
        fontsize=10.5,
    )
    fig.text(
        0.55,
        0.109,
        "Input flux density (Jy, logarithmic scale)",
        size=10.5,
        color=ink,
        weight="bold",
    )
    cb = fig.colorbar(
        lines, cax=fig.add_axes([0.55, 0.078, 0.403, 0.014]), orientation="horizontal"
    )
    cb.set_ticks(
        [0.1, 1, 10, 100, 1000, 10000],
        labels=["0.1", "1", "10", "100", "1,000", "10,000"],
    )
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=0, colors=muted, pad=5)
    fig.savefig(output / "trajectories.png", dpi=165)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/askap-scenarios"))
    plot_trajectories(parser.parse_args().output)
