"""Plot the demo's observed and model visibilities and compare UV projections.

Requires a complete time x cross-baseline grid with one field and one
data description. Supply a simulate_array archive in the same antenna order.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
from astropy.time import Time
from casacore.tables import table
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy.constants import c

INK = "#112940"
MUTED = "#475f73"
GRID = "#dae4eb"
TEAL = "#007c82"
RUST = "#c65720"
NIGHT = "#0c2034"


@dataclass
class Observation:
    times: np.ndarray
    pairs: np.ndarray
    names: list
    uv: np.ndarray
    frequencies: np.ndarray
    widths: np.ndarray
    amplitudes: np.ndarray
    units: str
    pol: str
    xyz: np.ndarray
    phase_centre: np.ndarray
    telescope: str

    @property
    def seconds(self):
        return self.times - self.times[0]

    def label(self, index):
        return "–".join(self.names[a] for a in self.pairs[index])


def read_ms(path, corr=0):
    """Sort by actual time and antenna IDs. Amplitudes are invariant to reversal."""
    with table(str(path), ack=False) as ms:
        dd, field = (np.unique(ms.getcol(k)) for k in ("DATA_DESC_ID", "FIELD_ID"))
        if len(dd) != 1 or len(field) != 1:
            raise ValueError("Select a single data description and field first")
        with table(ms.getkeyword("ANTENNA"), ack=False) as ant:
            names = list(ant.getcol("NAME"))
            xyz = ant.getcol("POSITION")
        with table(ms.getkeyword("FIELD"), ack=False) as fields:
            phase_centre = np.rad2deg(fields.getcell("PHASE_DIR", int(field[0]))[0])
        with table(ms.getkeyword("OBSERVATION"), ack=False) as metadata:
            telescope = metadata.getcell(
                "TELESCOPE_NAME", ms.getcell("OBSERVATION_ID", 0)
            )
        with table(ms.getkeyword("DATA_DESCRIPTION"), ack=False) as desc:
            spw = desc.getcell("SPECTRAL_WINDOW_ID", int(dd[0]))
            pol = desc.getcell("POLARIZATION_ID", int(dd[0]))
        with table(ms.getkeyword("SPECTRAL_WINDOW"), ack=False) as windows:
            freq = windows.getcell("CHAN_FREQ", spw)
            widths = abs(windows.getcell("CHAN_WIDTH", spw))
        with table(ms.getkeyword("POLARIZATION"), ack=False) as pols:
            codes = pols.getcell("CORR_TYPE", pol)
            if not 0 <= corr < len(codes):
                raise ValueError("Invalid correlation index")
            pol = ("? I Q U V RR RL LR LL XX XY YX YY".split())[codes[corr]]
        units = ms.getcolkeywords("DATA").get("QuantumUnits", ["native units"])[0]
        if ms.getcolkeywords("NEARFIELD_DATA").get("QuantumUnits", [""])[0] != "Jy":
            raise ValueError("Expected NEARFIELD_DATA in Jy")
        a, b = ms.getcol("ANTENNA1"), ms.getcol("ANTENNA2")
        rows = np.flatnonzero(a != b)
        if not rows.size:
            raise ValueError("No cross-correlations")
        order = np.sort(np.column_stack((a[rows], b[rows])), axis=1)
        pairs, bi = np.unique(order, axis=0, return_inverse=True)
        times, ti = np.unique(ms.getcol("TIME_CENTROID")[rows], return_inverse=True)
        shape = (len(times), len(pairs))
        key = ti.ravel() * len(pairs) + bi.ravel()
        if len(key) != np.prod(shape) or len(np.unique(key)) != len(key):
            raise ValueError("Expected one row per cross-baseline at each centroid")
        idx = np.argsort(key)
        sign = np.where(a[rows] < b[rows], 1, -1)
        uv = (ms.getcol("UVW")[rows, :2] * sign[:, None])[idx].reshape(*shape, 2)
        bad_rows = ms.getcol("FLAG_ROW")[rows, None]
        amps = np.empty((2, len(pairs), len(freq)))
        for lo in range(0, len(freq), 32):
            hi = min(lo + 32, len(freq))
            corners = ([lo, corr], [hi - 1, corr])
            bad = ms.getcolslice("FLAG", *corners)[rows, :, 0] | bad_rows
            for k, col in enumerate(("DATA", "NEARFIELD_DATA")):
                values = np.abs(ms.getcolslice(col, *corners)[rows, :, 0])
                masked = np.ma.array(values, mask=bad | ~np.isfinite(values))
                block = masked[idx].reshape(*shape, hi - lo)
                amps[k, :, lo:hi] = np.ma.median(block, axis=0).filled(np.nan)
        if not np.all(np.isfinite(amps).any(axis=(1, 2))):
            raise ValueError("No valid amplitudes for this correlation")
    return Observation(
        times,
        pairs,
        names,
        uv,
        freq,
        widths,
        amps,
        units,
        pol,
        xyz,
        phase_centre,
        telescope,
    )


def match_projection(obs, path):
    """Join by ordered antenna pair and time, allowing 2 µs MJD round-off."""
    with np.load(path) as archive:
        if not np.allclose(obs.xyz, archive["itrf_m"], rtol=0, atol=1e-4):
            raise ValueError("Array coordinates or antenna order differ")
        offset = (archive["phase_centre_deg"] - obs.phase_centre + 180) % 360 - 180
        if np.max(np.abs(offset)) > 1e-6:
            raise ValueError("The two phase centres differ")
        times = archive["mjd"] * 86400
        pairs = list(zip(archive["antenna1"], archive["antenna2"]))
        uv = archive["uvw_m"][..., :2]
    pair_index = {p: j for j, p in enumerate(pairs)}
    if not all(tuple(pair) in pair_index for pair in obs.pairs):
        raise ValueError("The projection lacks observed baselines")
    common = np.array([pair_index[tuple(pair)] for pair in obs.pairs])
    extra = np.setdiff1d(np.arange(len(pairs)), common)
    ix = np.searchsorted(obs.times, times)
    ix = np.clip(ix, 0, len(obs.times) - 1)
    prev = np.maximum(0, ix - 1)
    ix = np.where(abs(obs.times[prev] - times) < abs(obs.times[ix] - times), prev, ix)
    if (
        len(ix) < 2
        or np.any(abs(obs.times[ix] - times) > 2e-6)
        or np.any(np.diff(ix) <= 0)
    ):
        raise ValueError("Expected increasing array epochs matching MS centroids")
    return ix, uv[:, common], uv[:, extra]


def figure(title, subtitle, ident):
    fig = Figure(figsize=(13.2, 8.4), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.055, 0.951, ident, fontsize=10, color=TEAL, weight="bold")
    fig.text(0.055, 0.887, title, fontsize=24, weight="bold", color=INK)
    fig.text(0.055, 0.848, subtitle, fontsize=11.5, color=MUTED)
    return fig


def text(fig, x, y, title, desc):
    fig.text(x, y, title, color=INK, fontsize=14, weight="bold")
    fig.text(x, y - 0.03, desc, color=MUTED, fontsize=10.4)


def axes(fig, box, xlabel, ylabel, dark=False):
    ax = fig.add_axes(box, facecolor=NIGHT if dark else "white")
    ax.spines[["right", "top"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, pad=5, labelsize=9.5)
    ax.set_axisbelow(True)
    ax.grid(color="#2a4156" if dark else GRID, lw=0.6)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    return ax


def amplitude_figure(obs, j):
    f = obs.frequencies / 1e6
    fig = figure(
        "Visibility amplitude across the UV plane",
        f"{obs.pol}   /   {f.min():.2f}–{f.max():.2f} MHz   /   {len(f)} channels   /   "
        f"{len(obs.pairs)} baselines   /   {len(obs.times)} integrations over {obs.seconds[-1]:.3f} s",
        obs.telescope + "     /     01    VISIBILITIES",
    )
    # Each independent channel covers a finite radial interval in kλ.
    uv = np.median(obs.uv, axis=0)
    edges = obs.frequencies[:, None] + obs.widths[:, None] * np.array([-0.5, 0.5])
    segments = uv[:, None, None, :] * edges[None, :, :, None] / (c * 1000)
    segments = segments.reshape(-1, 2, 2)
    xspan = 0.244
    height = 0.566
    ratio = height * 8.4 / (xspan * 13.2)
    limit = np.max(np.abs(segments) * [ratio, 1]) * 1.065
    data = obs.amplitudes[0]
    low, high = np.nanpercentile(data, [1, 99])
    cmaps = [
        ["#19558b", "#16a6b2", "#79e3d4", "#f4fdbe"],
        ["#63428a", "#c0517a", "#ff9957", "#fff4ab"],
    ]
    if low == high:
        low, high = 0, max(high, 1)
    model_max = np.nanmax(obs.amplitudes[1])
    ceiling = 1 if model_max == 0 else 10 ** np.ceil(np.log10(model_max))
    top = np.ceil(10 * model_max / ceiling) * ceiling / 10 if model_max else 1
    norms = [Normalize(low, high), PowerNorm(0.5, vmin=0, vmax=top)]
    for i, (x, title, unit) in enumerate(
        [(0.092, "Observed data", obs.units), (0.409, "Near-field model", "Jy")]
    ):
        text(fig, x - 0.025, 0.782, title, f"Median |V|   ·   {unit}")
        ax = axes(fig, [x, 0.127, xspan, height], "u  (kλ)", "v  (kλ)", dark=True)
        ax.set(
            xlim=(-limit / ratio, limit / ratio), ylim=(-limit, limit), aspect="equal"
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        cmap = LinearSegmentedColormap.from_list("amplitude", cmaps[i])
        colors = obs.amplitudes[i].ravel()
        lines = LineCollection(
            np.concatenate([segments, -segments]),
            array=np.tile(colors, 2),
            cmap=cmap,
            norm=norms[i],
            linewidths=1.15,
            capstyle="round",
            rasterized=True,
        )
        ax.add_collection(lines)
        # Mark the positive and mirrored outer edge of the example baseline.
        for sign in (1, -1):
            tip = sign * uv[j] * f.max() * 1000 / c
            ax.scatter(
                *tip, s=53, facecolors="none", edgecolors="white", lw=1.15, zorder=4
            )
        cb = fig.colorbar(
            lines,
            cax=fig.add_axes([x, 0.049, xspan, 0.011]),
            orientation="horizontal",
            extend="both" if i == 0 else "neither",
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=9, pad=4, colors=MUTED)
        if i == 1:
            cb.set_ticks(np.array([0, 0.05, 0.2, 0.5, 1]) * top)
        else:
            cb.set_ticks(
                np.linspace(low, high, 5),
                labels=[f"{v:.3g}" for v in np.linspace(low, high, 5)],
            )
    text(
        fig,
        0.708,
        0.782,
        "Baseline " + obs.label(j),
        "Channel medians at the circled UV track",
    )
    for i, (y, label, col) in enumerate(
        [(0.494, "Observed", TEAL), (0.185, "Model", RUST)]
    ):
        ax = axes(fig, [0.725, y, 0.239, 0.198], "", "")
        ax.set_title(
            f"{label}   ·   {obs.units if i == 0 else 'Jy'}",
            loc="left",
            color=col,
            weight="bold",
            fontsize=10.5,
        )
        order = np.argsort(f)
        ax.plot(f[order], obs.amplitudes[i, j, order], color=col, lw=1.05)
        ax.set_xlim(f.min(), f.max())
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if not i:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Frequency  (MHz)")
    fig.text(
        0.708,
        0.074,
        "Frequency spreads each baseline radially.\nBoth maps include conjugates.\nColour scales are independent.",
        fontsize=10.1,
        color=MUTED,
        va="center",
        linespacing=1.5,
    )
    return fig


def track_figure(obs, matched, j, k):
    ix, projected, extra = matched
    uv0 = obs.uv[ix[0]]
    start = Time(obs.times[ix[0]] / 86400, format="mjd", scale="utc").iso
    elapsed = obs.seconds[ix[0] : ix[-1] + 1] - obs.seconds[ix[0]]
    points = obs.uv[ix[0] : ix[-1] + 1, j]
    calc = projected[:, j]
    offset = np.linalg.norm(calc[0] - points[0])
    deltas = [points - points[0], calc - calc[0]]
    drift = [np.linalg.norm(x[-1]) for x in deltas]
    scale = obs.frequencies[k] / (1000 * c)
    fig = figure(
        "UV coverage and baseline motion",
        f"{start} UTC   /   {elapsed[-1]:.3f} s   /   {obs.frequencies[k] / 1e6:.3f} MHz   /   "
        f"{len(ix)} shared epochs",
        obs.telescope + "     /     02    TRACKS",
    )
    text(
        fig,
        0.055,
        0.782,
        "Array coverage",
        "First shared epoch   ·   conjugate points included",
    )
    ax = axes(fig, [0.087, 0.145, 0.374, 0.57], "u  (kλ)", "v  (kλ)")
    for arr, co, size, label in [
        (extra[0], "#92a5bb", 8, "Additional projected pairs"),
        (uv0, TEAL, 12, "Recorded pairs"),
    ]:
        coords = np.concatenate([arr, -arr]) * scale
        ax.scatter(*coords.T, s=size, color=co, lw=0, label=f"{label}  ({len(arr)})")
    limit = np.max(abs(np.vstack([uv0, extra[0]]))) * scale * 1.06
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_locator(MaxNLocator(nbins=7, symmetric=True))
    ax.axhline(0, color="#adbdcb", lw=0.65, zorder=0)
    ax.axvline(0, color="#adbdcb", lw=0.65, zorder=0)
    ax.scatter(*(uv0[j] * scale), s=92, facecolors="none", edgecolors=INK, lw=1.2)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.125),
        frameon=False,
        ncol=2,
        fontsize=9.2,
        markerscale=1.8,
        columnspacing=0.95,
        handletextpad=0.2,
    )
    text(
        fig,
        0.535,
        0.782,
        "Baseline " + obs.label(j),
        f"Starting positions differ by {offset:.2f} m in the UV plane",
    )
    ax = axes(fig, [0.59, 0.482, 0.368, 0.208], "Δu  (m)", "Δv  (m)")
    for i, (data, label, co, m) in enumerate(
        zip(deltas, ["Stored MS", "Standalone"], [TEAL, RUST], ["o", "^"])
    ):
        a = np.unique(data, axis=0, return_index=True)[1]
        line = data[np.sort(a)]
        ax.plot(
            *line.T,
            marker=m,
            ms=3.3,
            lw=1,
            ls="--" if i else "-",
            color=co,
            label=f"{label}   {drift[i]:.3f} m",
        )
    ax.scatter(0, 0, s=54, color=INK, marker="o", edgecolors="white", zorder=5)
    ax.margins(0.09, 0.18)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=9.4,
        frameon=False,
        ncol=2,
    )
    ax = axes(fig, [0.59, 0.136, 0.368, 0.178], "Elapsed time  (s)", "UV shift  (m)")
    ax.set_title(
        "Distance from the starting point",
        loc="left",
        fontsize=11,
        color=INK,
        weight="bold",
        pad=10,
    )
    ax.step(
        elapsed, np.linalg.norm(deltas[0], axis=1), where="post", color=TEAL, lw=1.5
    )
    ax.plot(
        obs.seconds[ix] - obs.seconds[ix[0]],
        np.linalg.norm(deltas[1], axis=1),
        color=RUST,
        lw=1.1,
        ls="--",
        marker="^",
        ms=3.3,
    )
    ax.set(xlim=(0, elapsed[-1]), ylim=(0, None))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    n = len(np.unique(points, axis=0))
    fig.text(
        0.535,
        0.04,
        f"Each track starts at its own origin. The MS has {n} distinct UV positions.",
        color=MUTED,
        fontsize=10,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ms", type=Path, default="demo/askap-model.ms")
    parser.add_argument("--array", type=Path, default="demo/askap-visibility.npz")
    parser.add_argument("--output", type=Path, default="demo")
    parser.add_argument("--baseline", nargs=2, help="Antenna names, e.g. 15 22")
    parser.add_argument("--channel", type=int, help="Zero-based channel for coverage")
    parser.add_argument(
        "--corr", type=int, default=0, help="Zero-based correlation index"
    )
    args = parser.parse_args()
    obs = read_ms(args.ms, args.corr)
    matched = match_projection(obs, args.array)
    k = (len(obs.frequencies) - 1) // 2 if args.channel is None else args.channel
    if not 0 <= k < len(obs.frequencies):
        parser.error("Channel outside the spectral window")
    j = np.argmax(np.linalg.norm(obs.uv[matched[0][0]], axis=1))
    if args.baseline:
        try:
            pair = sorted(obs.names.index(a) for a in args.baseline)
            j = obs.pairs.tolist().index(pair)
        except ValueError:
            parser.error("Requested pair is absent from the MS")
    mpl.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.labelpad": 5,
            "font.size": 10,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )
    args.output.mkdir(exist_ok=True, parents=True)
    with PdfPages(args.output / "uv-comparison.pdf") as pdf:
        for fig, stem in [
            (amplitude_figure(obs, j), "uv-plane"),
            (track_figure(obs, matched, j, k), "uv-tracks"),
        ]:
            fig.savefig(args.output / (stem + ".png"), dpi=180)
            pdf.savefig(fig, dpi=220)
    print(
        f"Rendered {len(obs.pairs)} baselines, highlighting {obs.label(j)} in {args.output}"
    )


if __name__ == "__main__":
    main()
