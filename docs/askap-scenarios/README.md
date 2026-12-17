# ASKAP satellite simulations

[Compare all four cases](overview.png) or [open the metrics](metrics.csv).
Each run uses the demo's two-source sky, 336 integrations, 276 baselines,
288 channels of XX and two sub-exposures per integration. The three new runs use simulated
satellite visibilities that retain double precision when added to the archived sky.

| Case | Input per satellite | Peak absolute dirty change (mJy/beam) | CLEAN iterations | Peak absolute CLEAN residual (mJy/beam) |
| --- | --- | ---: | ---: | ---: |
| [Original pass](original/comparison.png) · [UV](original/uv-subtraction.png) | 100 Jy | 2.15 | 213 | 1.00 |
| [One bright](bright/comparison.png) · [UV](bright/uv-subtraction.png) | 10,000 Jy | 215.22 | 2,000 | 5.57 |
| [Three steady](steady/comparison.png) · [UV](steady/uv-subtraction.png) | 100 Jy | 22.90 | 1,191 | 1.00 |
| [Three variable](variable/comparison.png) · [UV](variable/uv-subtraction.png) | 0.1–10,000 Jy | 852.66 | 2,000 | 25.17 |

Each comparison includes a third column showing the combined data with the 50 emission channels flagged. The imager uses the remaining 238 channels for `flagged.fits` and recomputes the beam. The table reports results before flagging.

The dirty difference is the injected image minus the sky-only image. The
restored difference also depends on the CLEAN model. The bright and variable
runs hit the iteration limit before reaching the 1 mJy/beam target. The UV
plots subtract the exact injected complex model, so the sky recovery error
is a numerical check.

## Inputs

All passes are synthetic straight lines at 7.5 km/s in the tangent plane
550 km above the array. [A](bright.csv) follows the original eastward pass.
At mid-observation B is 40 km east of A and moving north, while C is 40 km
south of A and moving west. The [steady](steady.csv) and [variable](variable.csv)
triples have identical trajectories. Their apparent fluxes are flat within the central 50 MHz (channel centres near 919–968 MHz) and zero elsewhere. Variable fluxes oscillate sinusoidally in log10 Jy with two,
three and four cycles across the 336 integrations and different peak times.
Each averages about 1,703 Jy at integration centres. The steady and variable
cases differ in both mean flux and variability.

![The three satellite paths with colour showing the steady and variable input fluxes](trajectories.png)

[Compare the light curves](variable/light-curves.png) or
[download the samples](variable/light-curves.csv). To explore individual samples,
download [the interactive plot](variable/light-curves.html) and open it locally.

## Reproduce

From the project root with the demo dependencies installed, run these commands.
Use the same fresh directory for all three commands.

```sh
python -m examples.askap_scenarios --output demo/askap-scenarios
python -m examples.askap_lightcurves --output demo/askap-scenarios
python -m examples.askap_trajectories --output demo/askap-scenarios
```

The first command writes all four sets of FITS images under `demo/askap-scenarios/`.
The original pass uses the central 50 channels from the [ASKAP archive](../../demo/askap-reference).
Use the `DIRTY_DIFF` and `RESTORED_DIFF` planes in each `difference.fits`
for quantitative comparisons in Jy/beam. The overview shares a colour scale
across cases. The individual plots adapt their scales to each case.

To redraw the image and UV comparisons from existing outputs, run
`python -m examples.askap_scenarios --figures-only`. This uses the saved FITS
planes and recalculates the UV comparisons from the archive and saved tracks.
