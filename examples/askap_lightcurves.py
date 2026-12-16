"""Plot the three ASKAP satellite input light curves from the saved track CSV."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from nearfield import load_tracks

COLORS = ("#007c82", "#bb4d18", "#6952ae")


def plot_lightcurves(output):
    tracks = load_tracks(output / "variable.csv")
    # The first and last knots only extend the pass beyond the exposures.
    epochs = tracks[0].time_s[1:-1]
    seconds = epochs - epochs[0]
    for track in tracks:
        np.testing.assert_array_equal(track.time_s[1:-1], epochs)
    flux = np.array([track.flux_jy[1:-1] for track in tracks])
    target = output / "variable" / "light-curves"
    target.parent.mkdir(exist_ok=True)
    np.savetxt(
        target.with_suffix(".csv"),
        np.column_stack((seconds, flux.T)),
        delimiter=",",
        header="elapsed_s,A_Jy,B_Jy,C_Jy",
        comments="",
        fmt="%.17g",
    )

    ink, muted = "#112940", "#475f73"
    fig = Figure(figsize=(12, 8.6), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.05,
        0.947,
        "ASKAP    /    SIMULATED INPUT FLUX",
        weight="bold",
        color=COLORS[0],
        size=11,
    )
    fig.text(
        0.05,
        0.89,
        "Satellite brightness over time",
        color=ink,
        size=23,
        weight="bold",
    )
    fig.text(
        0.05,
        0.847,
        "Each varies from 0.1 to 10,000 Jy. Each step up the vertical scale is a tenfold increase.",
        color=muted,
        size=12,
    )
    left, width = 0.234, 0.723
    for i, (track, y, color) in enumerate(zip(tracks, flux, COLORS)):
        bottom = 0.625 - 0.242 * i
        ax = fig.add_axes([left, bottom, width, 0.174])
        peak = np.flatnonzero(y == y.max())
        period = np.diff(seconds[peak]).mean()
        fig.text(
            0.05,
            bottom + 0.102,
            f"Satellite {track.name}",
            color=color,
            size=14,
            weight="bold",
        )
        fig.text(0.05, bottom + 0.066, f"{len(peak)} peaks", color=ink, size=11)
        fig.text(0.05, bottom + 0.035, f"{period:.3f} s period", color=muted, size=10.5)
        ax.semilogy(seconds, y, color=color, lw=2.4)
        ax.scatter(seconds[peak], y[peak], c=color, s=44, edgecolor="white", zorder=4)
        for x in seconds[peak]:
            ax.annotate(
                f"{x:.3f} s",
                (x, y.max()),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=10,
                weight="bold",
            )
        ax.set(xlim=(0, seconds[-1]), ylim=(0.072, 14700))
        ax.set_yticks(
            [0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"]
        )
        ax.set_xticks(np.arange(0, 4.6, 0.5))
        ax.minorticks_off()
        ax.set_axisbelow(True)
        ax.grid(color="#dbe5ec", lw=0.75)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelbottom=i == 2, colors=muted, labelsize=9.5, pad=6)
    ax.set_xlabel(
        "Seconds from first integration centre", color=ink, labelpad=8, size=11
    )
    fig.text(
        0.05,
        0.029,
        f"Apparent flux density in Jy    ·    {len(epochs)} integration centres    ·    "
        "13.824 ms exposures    ·    Input before visibility averaging",
        size=10.5,
        color=muted,
    )
    png = target.with_suffix(".png")
    fig.savefig(png, dpi=160)
    html = (
        HTML.replace("DATA_JSON", json.dumps([seconds.tolist(), *flux.tolist()]))
        .replace("IMAGE_DATA", base64.b64encode(png.read_bytes()).decode())
        .replace("AXIS_LEFT", str(left))
        .replace("AXIS_WIDTH", str(width))
    )
    target.with_suffix(".html").write_text(html, encoding="utf-8")


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ASKAP satellite light curves</title>
<style>
body{font:16px system-ui;color:#112940;margin:0 auto;max-width:1050px}
section{position:relative;cursor:crosshair;touch-action:pan-y}
img{display:block;width:100%;user-select:none}
#cursor{position:absolute;top:20%;bottom:14%;width:2px;background:#112940a8;pointer-events:none}
footer{margin:0 5% 2%;padding:12px 0;border-top:1px solid #c8d9df}
output{display:flex;flex-wrap:wrap;gap:8px 3%;justify-content:space-between;font-variant-numeric:tabular-nums}
b:nth-child(2){color:#007c82}b:nth-child(3){color:#bb4d18}b:nth-child(4){color:#6952ae}
input{width:100%;accent-color:#007c82;margin:14px 0}label{color:#475f73;font-size:14px}
</style>
<section><img draggable="false" alt="Simulated satellite flux density in Jy against elapsed seconds. A has two peaks, B three and C four." src="data:image/png;base64,IMAGE_DATA"><div id="cursor"></div></section>
<footer>
<output aria-live="polite"><b></b><b></b><b></b><b></b></output>
<input type="range" min="0" id="sample" aria-label="Integration centre">
<label for="sample">Move across the plots, drag the slider or use the arrow keys to compare individual samples.</label>
</footer>
<script>
const [t,...flux]=DATA_JSON, left=AXIS_LEFT, width=AXIS_WIDTH;
const slider=document.querySelector('input'), plot=document.querySelector('section');
const labels=document.querySelectorAll('b'), line=document.querySelector('#cursor');
slider.max=t.length-1;
function show(i){
  slider.value=i;
  line.style.left=100*(left+width*t[i]/t.at(-1))+'%';
  labels[0].textContent=t[i].toFixed(3)+' s';
  flux.forEach((f,j)=>labels[j+1].textContent='ABC'[j]+'   '+f[i].toLocaleString('en-US',{maximumSignificantDigits:5})+' Jy');
}
slider.oninput=()=>show(+slider.value);
plot.onpointerdown=plot.onpointermove=e=>{
  const r=plot.getBoundingClientRect(), x=((e.clientX-r.left)/r.width-left)/width*t.at(-1);
  show(t.reduce((near,v,i)=>Math.abs(v-x)<Math.abs(t[near]-x)?i:near,0));
};
show(t.findIndex(v=>v>=4));
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo/askap-scenarios"))
    plot_lightcurves(parser.parse_args().output)
