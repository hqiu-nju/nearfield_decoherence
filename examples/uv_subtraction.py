"""Complex UV subtraction on the synthetic ASKAP time/baseline/channel grid."""

import numpy as np

from nearfield.model import C


class UVSubtraction:
    """Accumulate weighted mean amplitudes without keeping the time cube."""

    def __init__(self, frequency_hz):
        self.frequency_hz = frequency_hz
        self.pairs = None
        self.integrations = 0
        self.sky_error_jy = self.satellite_error_jy = 0.0

    def add(self, data, uvw, weights, flags, sky, satellite, injected):
        """Subtract at native resolution, before taking magnitudes or averaging."""
        pairs = np.stack([data["antenna1"], data["antenna2"]], axis=-1)
        widths = data["channel_width_hz"]
        if self.pairs is None:
            self.pairs = pairs[0, 0].copy()
            self.widths = widths
            shape = (len(self.pairs), len(self.frequency_hz))
            self.weight = np.zeros(shape)
            self.uv_sum = np.zeros((*shape, 2))
            self.sums = {
                key: np.zeros(shape)
                for key in ("sky", "injected", "isolated", "recovered")
            }
        if pairs.shape != uvw.shape[:-1] + (2,) or not np.all(pairs == self.pairs):
            raise ValueError("Expected the same ordered baselines at every integration")
        if not np.array_equal(widths, self.widths):
            raise ValueError("Inconsistent channel widths")

        valid = (
            ~flags
            & np.isfinite(weights)
            & (weights > 0)
            & np.isfinite(uvw).all(axis=-1)[..., None]
            & np.isfinite(sky)
            & np.isfinite(satellite)
            & np.isfinite(injected)
        )
        weight = np.where(valid, weights, 0.0).astype(float)
        self.integrations += flags.shape[0] * flags.shape[1]
        self.weight += weight.sum(axis=(0, 1))
        self.uv_sum += np.einsum(
            "itbc,itbd->bcd",
            weight,
            np.where(np.isfinite(uvw[..., :2]), uvw[..., :2], 0),
        )

        isolated = injected - sky
        recovered = injected - satellite
        for key, vis in (
            ("sky", sky),
            ("injected", injected),
            ("isolated", isolated),
            ("recovered", recovered),
        ):
            self.sums[key] += (weight * np.where(valid, np.abs(vis), 0)).sum(
                axis=(0, 1)
            )
        # Bound the complex error over individual samples, including phase.
        self.sky_error_jy = max(
            self.sky_error_jy, np.max(abs(recovered - sky), where=valid, initial=0)
        )
        self.satellite_error_jy = max(
            self.satellite_error_jy,
            np.max(abs(isolated - satellite), where=valid, initial=0),
        )

    def means(self):
        """Return mean UV coordinates in metres and mean amplitudes in Jy."""
        if self.pairs is None or not np.any(self.weight):
            raise ValueError("No valid UV samples")
        denominator = np.where(self.weight > 0, self.weight, np.nan)
        return self.uv_sum / denominator[..., None], {
            key: values / denominator for key, values in self.sums.items()
        }


def plot_subtraction(result, path, *, setup=None):
    """Show the same UV sampling for both subtraction directions and one spectrum."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    uv, amplitudes = result.means()
    freq = result.frequency_hz
    edges = freq[:, None] + np.abs(result.widths[:, None]) * np.array([-0.5, 0.5])
    tracks = uv[:, :, None, :] * edges[None, :, :, None] / (1000 * C)
    segments = tracks.reshape(-1, 2, 2)
    segments = np.concatenate([segments, -segments])
    available = result.weight.any(axis=1)
    # The demo's antenna names are the one-based ANTENNA row numbers.
    preferred = available & np.all(result.pairs == [14, 21], axis=1)
    j = np.flatnonzero(preferred if preferred.any() else available)[0]
    pair = "–".join(str(a + 1) for a in result.pairs[j])
    tip = tracks[j, np.argmax(np.where(result.weight[j] > 0, freq, -np.inf)), 1]

    ink, muted, teal, rust = "#112940", "#475f73", "#007c82", "#c65720"
    fig = Figure(figsize=(13, 11), facecolor="white")
    FigureCanvasAgg(fig)
    bounds = None
    if setup is None:
        fig.text(
            0.067,
            0.96,
            "ASKAP   /   SYNTHETIC OBSERVATION",
            color=teal,
            weight="bold",
            size=11,
        )
        fig.text(
            0.067,
            0.916,
            "Subtracting the satellite signal in the UV plane",
            color=ink,
            weight="bold",
            size=23,
        )
        fig.text(
            0.067,
            0.884,
            f"XX    ·    {result.integrations} integrations    ·    {len(uv)} baselines    ·    "
            f"{len(freq)} channels    ·    Weighted time mean of |V| in Jy    ·    Conjugates shown",
            color=muted,
            size=11.5,
        )
    else:
        detail = "Exact model subtracted before averaging   ·   Weighted time mean of |V| in Jy   ·   Conjugates shown"
        bounds = setup.header(fig, 0.86, "UV SUBTRACTION", detail)

    sky_cmap = LinearSegmentedColormap.from_list(
        "sky", ["#2869ad", "#15a6b5", "#75e1cf", "#fff8b8"]
    )
    pass_cmap = LinearSegmentedColormap.from_list(
        "pass", ["#7666bc", "#cf577c", "#ff9853", "#fff6ae"]
    )
    sky_norm = Normalize(0.7, 1.3)  # |1.0 ± 0.3| Jy
    peak = max(np.nanmax(amplitudes[k]) for k in ("injected", "isolated"))
    pass_norm = AsinhNorm(linear_width=0.5, vmin=0, vmax=max(peak, 1.0))
    panels = [
        ("sky", "Original sky", "Two far-field sources"),
        ("injected", "Injected data", "Sky + satellite signal"),
        ("isolated", "Isolated signal", "Injected − original sky"),
        ("recovered", "Recovered sky", "Injected − satellite model"),
    ]
    width, height = 0.204, 0.465
    ratio = height * fig.get_figheight() / (width * fig.get_figwidth())
    limit = 1.055 * np.nanmax(np.abs(segments) * [ratio, 1]) or 1.0
    for i, (key, title, subtitle) in enumerate(panels):
        x = 0.067 + 0.232 * i
        fig.text(x, 0.836, title, color=ink, size=13, weight="bold")
        fig.text(x, 0.813, subtitle, color=muted, size=10.5)
        ax = fig.add_axes([x, 0.333, width, height], facecolor="#0c2034")
        sky_panel = key in ("sky", "recovered")
        lines = LineCollection(
            segments,
            array=np.tile(amplitudes[key].ravel(), 2),
            cmap=sky_cmap if sky_panel else pass_cmap,
            norm=sky_norm if sky_panel else pass_norm,
            linewidths=1.15,
            capstyle="round",
        )
        ax.add_collection(lines)
        ax.scatter(
            [tip[0], -tip[0]],
            [tip[1], -tip[1]],
            s=65,
            facecolors="none",
            edgecolors="white",
            lw=1.25,
            zorder=4,
        )
        ax.set(
            xlim=(-limit / ratio, limit / ratio), ylim=(-limit, limit), aspect="equal"
        )
        ax.set_xlabel("u  (kλ)", color=muted, labelpad=2)
        if i == 0:
            ax.set_ylabel("v  (kλ)", color=muted)
        ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        ax.tick_params(colors=muted, labelleft=i == 0, length=0, labelsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(color="#2a4156", lw=0.6)
        ax.spines[:].set_visible(False)
        cb = fig.colorbar(
            lines, cax=fig.add_axes([x, 0.275, width, 0.011]), orientation="horizontal"
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=9, pad=4, colors=muted)
        if sky_panel:
            ticks = np.linspace(0.7, 1.3, 4)
        else:
            ticks = [
                0,
                *(t for t in (0.5, 2, 10, 50) if t < 0.6 * pass_norm.vmax),
                pass_norm.vmax,
            ]
        cb.set_ticks(
            ticks,
            labels=[f"{t / 1000:.3g}k" if t >= 1000 else f"{t:.3g}" for t in ticks],
        )
        cb.ax.minorticks_off()

    fig.text(
        0.067,
        0.216,
        f"Baseline {pair}   /   circled tracks",
        color=ink,
        weight="bold",
        size=13,
    )
    ax = fig.add_axes([0.09, 0.085, 0.876, 0.115])
    order = np.argsort(freq)
    for key, label, color, style in [
        ("injected", "Injected", ink, dict(lw=1.8)),
        ("isolated", "Isolated signal", rust, dict(lw=2, ls="--")),
        ("recovered", "Recovered sky", teal, dict(lw=2.2)),
        (
            "sky",
            "Original sky",
            teal,
            dict(
                ls="none",
                marker="o",
                mfc="white",
                ms=4.5,
                markevery=max(1, len(freq) // 22),
            ),
        ),
    ]:
        ax.plot(
            freq[order] / 1e6,
            amplitudes[key][j, order],
            color=color,
            label=label,
            **style,
        )
    ax.legend(
        ncol=4,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, 1.055),
        fontsize=10,
        labelcolor=ink,
        columnspacing=1.5,
        borderaxespad=0,
    )
    ax.set(xlabel="Frequency  (MHz)", ylabel="Mean |V|  (Jy)")
    # A logarithmic axis resolves the narrow satellite null. A zero-flux
    # replacement or a nearly flat spectrum is clearer on a linear scale.
    low, high = np.nanpercentile([a[j] for a in amplitudes.values()], [0, 100])
    if low > 0 and high > 10 * low:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter("{x:g}")
        ax.minorticks_off()
    else:
        ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.margins(x=0.004, y=0.1)
    ax.set_axisbelow(True)
    ax.grid(color="#dae4eb", lw=0.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted, length=0, labelsize=9.5)
    fig.text(
        0.067,
        0.019,
        f"Maximum complex error per visibility    ·    Recovered sky vs original  "
        f"{result.sky_error_jy * 1e6:.3g} µJy    ·    Isolated signal vs model  "
        f"{result.satellite_error_jy * 1e6:.3g} µJy",
        color=muted,
        size=10.5,
    )
    fig.savefig(path, dpi=160, bbox_inches=bounds)
