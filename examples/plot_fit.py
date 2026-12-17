"""Phase, coherent S/N and range diagnostics for the simulated ASKAP pass."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from nearfield import Track, simulate_rows

INK, MUTED = "#112940", "#475f73"
PRIOR, FIT, TRUTH = "#b94e19", "#007c82", "#6153a3"


def _panels(title, subtitle, left, right):
    fig = Figure(figsize=(12.8, 5.5), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.04,
        0.923,
        "ASKAP    /    SIMULATED PASS    /    50 MHz",
        size=10.5,
        color=FIT,
        weight="bold",
    )
    fig.text(0.04, 0.835, title, size=21, weight="bold", color=INK)
    fig.text(0.04, 0.769, subtitle, size=12, color=MUTED)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.083, right=0.97, top=0.615, bottom=0.135, wspace=0.29)
    for ax, heading in zip(axes, (left, right)):
        ax.set_title(heading, loc="left", pad=15, size=13, weight="bold", color=INK)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe5ec", lw=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10.5)
        ax.xaxis.label.set(color=MUTED, size=11)
        ax.xaxis.labelpad = 9
    return fig, *axes


def _diagnostics(model, data, sigma, ntime):
    # The archive has the same ordered antenna pairs at each integration.
    cross = (data * model.conj()).reshape(ntime, -1, data.shape[1])
    power = (abs(model) ** 2).reshape(cross.shape)
    phase = np.angle(cross.sum(axis=(0, 2)), deg=True)
    signal = cross.real.sum(axis=(1, 2)).cumsum()
    noise = sigma * np.sqrt(power.sum(axis=(1, 2)).cumsum())
    return phase, signal / noise


def plot_fit(output, predicted, fit, actual, xyz, vis, sigma, flags, rows):
    """Plot the same weighted correlations used in the fit, with fixed noise."""
    output.mkdir(parents=True, exist_ok=True)
    n = len(fit.time_s)
    vis = np.where(flags, 0, vis)

    def model(track):
        return np.where(flags, 0, simulate_rows(xyz, [track], **rows))

    before, initial = _diagnostics(model(predicted), vis, sigma, n)
    after, final = _diagnostics(model(fit.track), vis, sigma, n)
    baseline = np.linalg.norm(xyz[rows["antenna1"]] - xyz[rows["antenna2"]], axis=1)
    fig, phase, snr = _panels(
        "Phase alignment increases coherent S/N",
        f"Median absolute phase residual falls from {np.median(abs(before)):.1f}° to "
        f"{np.median(abs(after)):.1f}°.  Coherent S/N improves by {100 * (fit.snr / fit.initial_snr - 1):.1f}%.",
        "Phase residual by antenna pair (degrees)",
        "Cumulative coherent S/N",
    )
    for residual, scores, color, marker, name in (
        (before, initial, PRIOR, "^", "Prediction"),
        (after, final, FIT, "o", "3D fit"),
    ):
        phase.scatter(
            baseline[: len(residual)],
            residual,
            s=21,
            color=color,
            alpha=0.72,
            marker=marker,
            linewidths=0,
        )
        snr.plot(
            np.arange(1, n + 1),
            scores,
            color=color,
            marker=marker,
            lw=2.6,
            ms=7,
            mec="white",
            label=name,
        )
        snr.annotate(
            f"{scores[-1]:.2f}",
            (n, scores[-1]),
            xytext=(9, -4),
            textcoords="offset points",
            color=color,
            weight="bold",
            size=11,
        )
    phase.set(
        xlabel="Baseline length (m)", ylim=(-195, 195), yticks=np.arange(-180, 181, 60)
    )
    snr.legend(loc="upper left", frameon=False, labelcolor=INK)
    snr.set(
        xlabel="Integrations combined",
        xticks=np.arange(1, n + 1),
        xlim=(0.8, n + 1.35),
        ylim=(0, fit.snr * 1.15),
    )
    fig.savefig(output / "phase-snr.png", dpi=160)

    # Translate the entire trajectory along its first ray. These are two
    # slices of the 3D search, with no further optimization at each range.
    fig, scan, ranges = _panels(
        "Distance from the array centre",
        f"At the first integration, the fit gives {fit.distance_m[0] / 1000:.3f} km.  "
        f"The simulated range is {actual[0] / 1000:.3f} km.",
        "Coherent S/N at fixed initial direction",
        "Slant range over eight integrations (km)",
    )
    centre = xyz.mean(axis=0)
    first_ray = predicted.at(fit.time_s[:1])[0][0] - centre
    first_range = np.linalg.norm(first_ray)
    trials = first_range + np.linspace(-30_000, 30_000, 81)
    for track, score, color, marker, name in (
        (predicted, fit.initial_snr, PRIOR, "^", "Predicted direction"),
        (fit.track, fit.snr, FIT, "o", "Fitted direction"),
    ):
        ray = track.at(fit.time_s[:1])[0][0] - centre
        distance = np.linalg.norm(ray)
        scores = []
        for trial in trials:
            offset = ray * (trial / distance - 1)
            shifted = Track(
                track.name,
                track.time_s,
                track.itrf_m + offset,
                track.flux_jy,
                track.velocity_m_s,
            )
            m = model(shifted)
            scores.append(np.vdot(m, vis).real / (sigma * np.linalg.norm(m)))
        scan.plot(trials / 1000, scores, color=color, lw=2.5, label=name)
        scan.plot(distance / 1000, score, marker, ms=10, color=color, mec="white")
        scan.annotate(
            f"{distance / 1000:.3f} km",
            (distance / 1000, score),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            size=10.5,
            color=color,
            weight="bold",
        )
    scan.set(
        xlabel="Trial range at first integration (km)",
        ylim=(0.55 * fit.snr, 1.1 * fit.snr),
    )
    scan.legend(loc="lower right", edgecolor="none", labelcolor=INK)
    elapsed = (fit.time_s - fit.time_s[0]) * 1000
    for series, color, marker, label in (
        (fit.distance_m, FIT, "o", "3D fit"),
        (actual, TRUTH, "s", "Simulated"),
    ):
        ranges.plot(
            elapsed,
            series / 1000,
            color=color,
            lw=2.5,
            marker=marker,
            ms=7,
            mec="white",
        )
        ranges.annotate(
            label,
            (elapsed[-1], series[-1] / 1000),
            xytext=(8, -4),
            textcoords="offset points",
            color=color,
            weight="bold",
            size=11,
        )
    mid = n // 2
    bottom, top = actual[mid] / 1000, fit.distance_m[mid] / 1000
    ranges.annotate(
        "",
        (elapsed[mid], top),
        (elapsed[mid], bottom),
        arrowprops={"arrowstyle": "<->", "color": MUTED, "shrinkA": 5, "shrinkB": 5},
    )
    ranges.annotate(
        f"{abs(top - bottom) * 1000:.0f} m",
        (elapsed[mid], (top + bottom) / 2),
        xytext=(8, -4),
        textcoords="offset points",
        color=INK,
        weight="bold",
        size=11,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )
    ranges.set(
        xlabel="Time from first integration centre (ms)",
        xlim=(-3, 128),
        xticks=np.arange(0, 101, 20),
        ylim=(
            min(actual.min(), fit.distance_m.min()) / 1000 - 0.025,
            max(actual.max(), fit.distance_m.max()) / 1000 + 0.025,
        ),
    )
    ranges.yaxis.set_major_locator(MultipleLocator(0.03))
    ranges.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.savefig(output / "range.png", dpi=160)
