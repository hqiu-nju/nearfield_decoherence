"""Run the steady and variable triples through the archived ASKAP image field.

From the project root run python -m examples.askap_crossings. The existing
off-axis results and both single-satellite examples are left untouched.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.coordinates import EarthLocation
from scipy.optimize import brentq

from nearfield import load_tracks
from nearfield.model import OMEGA, C, _array_up, _rotate_back

from .askap_injection import GRID
from .askap_npz import PARTS, image_npz
from .askap_scenarios import REFERENCE, Scenario

INPUTS = Path("docs/askap-scenarios")
CASES = ("steady", "variable")
ARCMIN = np.pi / 10800
# The phase centre is at zero-based pixel N/2. Include half-pixel edges.
LOW, HIGH = (np.array([-1, 1]) * GRID["npix"] - 1) * GRID["cell_arcsec"] / 120
# East and north SIN offsets at mid-pass (arcmin), then sky-plane direction.
PATHS = {"A": (0, 2.5, 1, 0), "B": (-0.7, 0, 0, 1), "C": (0, -2.5, -1, 0)}


def field_grid():
    """Fit the stored CASA baseline rotation, avoiding the cutout time offset."""
    times, rotations = [], []
    for i in range(PARTS):
        with np.load(REFERENCE / f"part-{i:02d}.npz") as data:
            xyz = data["itrf_m"]
            times.append(data["time_s"][..., 0].ravel())
            baseline = xyz[data["antenna1"]] - xyz[data["antenna2"]]
            # The closest rotation takes Earth-fixed baseline rows to UVW.
            left, _, right = np.linalg.svd(baseline.swapaxes(-2, -1) @ data["uvw_m"])
            axes = left @ right
            if np.any(np.linalg.det(axes) < 0):
                raise ValueError("Invalid UVW handedness")
            rotations.append(axes.reshape(-1, 3, 3))
    return xyz.mean(axis=0), np.concatenate(times), np.concatenate(rotations)


def trajectory(site, frame, offsets, dt):
    """Build a straight pass tangent to the 550 km height surface at midpoint."""
    x, y, dx, dy = offsets
    east, north = x * ARCMIN, y * ARCMIN
    ray = frame @ [east, north, np.sqrt(1 - east**2 - north**2)]

    def height_error(distance):
        xyz = site + distance * ray
        return EarthLocation.from_geocentric(*xyz, unit="m").height.value - 550000

    middle = site + brentq(height_error, 0, 3000000) * ray
    normal = _array_up(middle)
    direction = frame @ [dx, dy, 0]
    # Add a radial component so the velocity is horizontal at the satellite.
    direction -= ray * (normal @ direction) / (normal @ ray)
    velocity = direction * (7500 / np.linalg.norm(direction))
    return middle + dt[:, None] * velocity


def write_tracks(output, site, times, axes):
    mid = len(times) // 2
    centre_time = times[mid - 1 : mid + 1].mean()
    left, _, right = np.linalg.svd(axes[mid - 1 : mid + 1].mean(axis=0))
    frame = left @ right
    for case in CASES:
        tracks = load_tracks(INPUTS / f"{case}.csv")
        with (output / f"{case}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("mjd", "source", "x_m", "y_m", "z_m", "flux_jy"))
            for track in tracks:
                np.testing.assert_allclose(track.time_s[1:-1], times, atol=2e-6, rtol=0)
                xyz = trajectory(
                    site, frame, PATHS[track.name], track.time_s - centre_time
                )
                for t, p, f in zip(track.time_s, xyz, track.flux_jy):
                    writer.writerow((t / 86400, track.name, *p, f))


def project(track, site, times, axes):
    """Topocentric SIN offsets, with the simulator's light-time correction."""
    pos, vel, _ = track.at(times)
    line = pos - site
    for _ in range(3):
        tau = np.linalg.norm(line, axis=1) / C
        line = _rotate_back(pos - tau[:, None] * vel, OMEGA * tau) - site
    view = np.einsum("ij,ijk->ik", line, axes)
    if (view[:, 2] <= 0).any():
        raise ValueError("Pass behind the pointing")
    return view[:, :2] / np.linalg.norm(view, axis=1)[:, None] / ARCMIN


def check_tracks(output, site, times, axes):
    runs = [{t.name: t for t in load_tracks(output / f"{case}.csv")} for case in CASES]
    offsets = {}
    inside = {}
    elapsed = times - times[0]
    for name in PATHS:
        a, b = (run[name] for run in runs)
        np.testing.assert_array_equal(a.time_s, b.time_s)
        np.testing.assert_array_equal(a.itrf_m, b.itrf_m)
        xy = offsets[name] = project(a, site, times, axes)
        mask = inside[name] = ((xy >= LOW) & (xy <= HIGH)).all(axis=1)
        if mask[0] or mask[-1] or np.count_nonzero(np.diff(mask)) != 2:
            raise ValueError(f"{name} must enter and exit the image once")
        print(
            name,
            "first and last offsets",
            xy[[0, -1]],
            "in field",
            mask.sum(),
            elapsed[mask][[0, -1]],
            flush=True,
        )
    common = np.logical_and.reduce(list(inside.values()))
    if not common.any():
        raise ValueError("No simultaneous crossing")
    print("All three", common.sum(), elapsed[common][[0, -1]], flush=True)
    with (output / "positions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "elapsed_s",
                "source",
                "east_arcmin",
                "north_arcmin",
                "in_image",
                "steady_jy",
                "variable_jy",
            )
        )
        for i, t in enumerate(elapsed):
            for name in PATHS:
                writer.writerow(
                    (
                        t,
                        name,
                        *offsets[name][i],
                        int(inside[name][i]),
                        *(run[name].flux_jy[i + 1] for run in runs),
                    )
                )
    return elapsed, offsets, inside, runs


def plot_crossings(output, elapsed, offsets, inside, runs):
    """Show the shared sky projection and the time spent inside each boundary."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    ink, muted = "#112940", "#475f73"
    colors = {"A": "#007c82", "B": "#bb4d18", "C": "#6952ae"}
    fig = Figure(figsize=(13, 7.4), facecolor="white")
    FigureCanvasAgg(fig)
    common = np.logical_and.reduce(list(inside.values()))
    first, last = elapsed[common][[0, -1]]
    fig.text(
        0.066,
        0.935,
        "ASKAP    /    SIMULATED FIELD CROSSINGS",
        size=11,
        weight="bold",
        color=colors["A"],
    )
    fig.text(
        0.066,
        0.867,
        "All three satellites cross the image together",
        size=23,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.066,
        0.82,
        "Identical paths in both runs    ·    550 km midpoint height    ·    7.5 km/s    ·    "
        "100 Jy each in the steady run and 0.1–10,000 Jy each in the variable run",
        size=11,
        color=muted,
    )
    ax = fig.add_axes([0.074, 0.158, 0.348, 0.611], facecolor="#eef3f7")
    ax.add_patch(
        Rectangle(
            (LOW, LOW), HIGH - LOW, HIGH - LOW, facecolor="white", edgecolor=ink, lw=1.6
        )
    )
    ax.set(
        xlim=(-6, 6),
        ylim=(-6, 6),
        aspect="equal",
        xlabel="East offset (arcmin)",
        ylabel="North offset (arcmin)",
    )
    ax.set_xticks(range(-6, 7, 2))
    ax.set_yticks(range(-6, 7, 2))
    for line in (ax.axvline, ax.axhline):
        line(0, color="#dce6ed", ls="--", lw=1)
    for name, xy in offsets.items():
        color = colors[name]
        ax.plot(*xy.T, lw=3.1, color=color)
        # Arrows follow increasing time at the outer edge of the zoom.
        x, y, dx, dy = PATHS[name]
        axis = 0 if dx else 1
        point = xy[np.argmin(abs(xy[:, axis] - 5.2 * (dx + dy)))]
        ax.scatter(
            *point,
            marker={"A": ">", "B": "^", "C": "<"}[name],
            s=160,
            color=color,
            zorder=6,
        )
    for x, y, label in [
        (-2.65, 3.05, "A  ·  East"),
        (1, 3.62, "B  ·  North"),
        (2.5, -3.32, "C  ·  West"),
    ]:
        ax.text(
            x, y, label, color=colors[label[0]], size=11.5, weight="bold", ha="center"
        )
    ax.scatter(0, 0, marker="+", color=ink, s=110, lw=1.6, zorder=5)
    ax.text(0.35, -0.15, "Phase centre", color=muted, fontsize=9.5)
    ax.text(
        2.1,
        -5.3,
        f"{HIGH - LOW:.2f}′ × {HIGH - LOW:.2f}′ image",
        color=ink,
        weight="bold",
        ha="center",
    )
    ax.tick_params(length=0, pad=5, colors=muted)
    ax.spines[:].set_visible(False)

    fig.text(0.495, 0.725, "Time inside the image", weight="bold", color=ink, size=15)
    fig.text(
        0.495,
        0.679,
        f"All three inside from {first:.3f} to {last:.3f} s   ·   {common.sum()} integration centres",
        size=11,
        color=muted,
    )
    timing = fig.add_axes([0.53, 0.465, 0.418, 0.176])
    flux = fig.add_axes([0.53, 0.143, 0.418, 0.172])
    fig.text(
        0.495,
        0.357,
        "Variable run during the crossings",
        weight="bold",
        color=ink,
        size=14,
    )
    for panel in (timing, flux):
        panel.set_xlim(1.89, 2.76)
        panel.axvspan(first, last, color="#dfedf1", zorder=0)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6, colors=muted)
        panel.set_axisbelow(True)
        panel.grid(axis="x", color="#cbd9e2", lw=0.6)
    for y, name in zip([2, 1, 0], PATHS):
        mask = inside[name]
        a, b = elapsed[mask][[0, -1]]
        color = colors[name]
        timing.plot([a, b], [y, y], lw=9, solid_capstyle="butt", color=color)
        timing.text(
            a - 0.012, y, f"{a:.3f}", va="center", ha="right", color=color, size=10
        )
        timing.text(
            b + 0.012, y, f"{b:.3f}", va="center", ha="left", color=color, size=10
        )
        values = runs[1][name].flux_jy[1:-1]
        flux.semilogy(elapsed, values, color=color, lw=1.1, ls=":", alpha=0.7)
        flux.semilogy(elapsed[mask], values[mask], color=color, lw=2.5)
    timing.set_yticks([2, 1, 0], list(PATHS), weight="bold")
    timing.set_ylim(-0.55, 2.55)
    flux.set_ylim(0.06, 16000)
    flux.set_yticks(
        [0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"]
    )
    flux.minorticks_off()
    flux.set_xlabel("Seconds from first integration centre", labelpad=6)
    flux.set_ylabel("Flux (Jy)", labelpad=3)
    fig.text(
        0.066,
        0.027,
        "The square marks the imaged field at the array centre. Shading marks the shared interval. Dotted lines show flux outside the image.",
        color=muted,
        size=10.5,
    )
    fig.savefig(output / "trajectories.png", dpi=165)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/askap-crossings"))
    args = parser.parse_args()
    output = args.output
    grid = field_grid()
    output.mkdir(parents=True)
    write_tracks(output, *grid)
    plot_crossings(output, *check_tracks(output, *grid))
    for case in CASES:
        image_npz(
            REFERENCE,
            output / case,
            tracks=load_tracks(output / f"{case}.csv"),
            time_steps=2,
            setup=Scenario(case, in_field=True),
        )


if __name__ == "__main__":
    main()
