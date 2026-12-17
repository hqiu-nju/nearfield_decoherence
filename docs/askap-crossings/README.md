# Three simultaneous ASKAP field crossings

![Sky paths, in-field intervals and variable input brightness](trajectories.png)

These runs keep the [earlier flux histories](../askap-scenarios/README.md) and change the satellite positions. Both use identical synthetic straight tracks at 7.5 km/s, tangent to a height of 550 km at the midpoint. A moves east, B north and C west in the image. The paths are distinct in three dimensions.

The field is the 256 × 256 pixel SIN image with 2 arcsec pixels, viewed from the array centre. The simulator has no primary-beam model. It includes the satellites over all 336 integrations, even outside this image. The plotted intervals show the first and last **sample centres** in the image.

| Satellite | First sample (s) | Last sample (s) | Samples inside |
| --- | ---: | ---: | ---: |
| A | 1.991 | 2.640 | 48 |
| B | 2.115 | 2.516 | 30 |
| C | 1.991 | 2.654 | 49 |

[Per-sample coordinates and fluxes](positions.csv) use elapsed seconds from the first integration centre. The pointing is fitted to the archived UVW baselines at each integration. Positions account for light travel time. An independent projection from the catalogue field with the [cutout timing correction](../../demo/uv-diagnosis.md) gives a shared interval starting one sample later. Both estimates give about 0.4 seconds of overlap.

| Tracks | Images | UV subtraction | Peak absolute dirty change (Jy/beam) | Peak CLEAN residual (Jy/beam) |
| --- | --- | --- | ---: | ---: |
| [Steady](steady.csv) | [Comparison](steady/comparison.png) | [UV](steady/uv-subtraction.png) | 1.511 | 0.021 |
| [Variable](variable.csv) | [Comparison](variable/comparison.png) | [UV](variable/uv-subtraction.png) | 39.995 | 1.095 |

All three emitters share the central 50 MHz, with channel centres near 919–968 MHz. The third column of each comparison shows the combined sky and satellite data with those channels flagged. The remaining 238 channels reproduce the sky observed with the same flags. The beam changes slightly from the full-band image.

CLEAN on the unflagged injection reached the 2,000-iteration cap in both runs before meeting the 1 mJy/beam target. The dirty difference isolates the simulated satellite response. The variable run also has a higher mean input flux.

To regenerate the plots, CSVs and FITS files from the project root, choose a fresh output directory.

```sh
python -m examples.askap_crossings --output demo/askap-crossings
```
