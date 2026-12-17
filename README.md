# Nearfield Decoherence

## Introduction

**Nearfield Decoherence?**
From a distant galaxy, a radio wave arrives almost perfectly flat across the array. A satellite is close enough for the antennas to detect the curve of its wavefront. That’s the **near field**. As the satellite moves, an array tracking the galaxy sees the satellite’s signal drift in phase. Average those measurements together and they can partly cancel. That’s **decoherence**.

A satellite can leave its mark on a radio image without ever crossing the frame. With `nearfield-vis`, you can simulate that interference, see how it changes the image, then refocus the array on the satellite itself. The twist is that the same phase shifts that make the satellite fade also give away its distance. You can also fit the curve of the wavefront and you can bring the satellite into focus.

The Python package converts the trajectories and apparent flux densities of nearby sources into complex visibilities that share the phase reference of a far-field observation. It models wavefront curvature, source motion and averaging over time and frequency for each antenna pair.

- **Simulate separate visibilities.** Save the near-field signal as a NumPy array or in a dedicated `NEARFIELD_DATA` column in a copy of a Measurement Set (MS).
- **Add the signal to existing data.** Match the observation's antenna pairs, timestamps and channels, then add the simulated visibilities to unflagged samples in `DATA` or `CORRECTED_DATA` in a new MS. The original observation stays unchanged.
- **[Change the phase reference](#focus-and-restore-visibilities).** Focus measured visibilities on a nearby source using its trajectory, or restore the original far-field phase reference using saved delays. Each operation writes a new MS and preserves the input data.
- **[Fit a point source](#fit-a-point-source).** Refine a predicted trajectory over several integrations by maximizing coherent signal-to-noise and measure the distance from the array.

See the [release notes](CHANGELOG.md). Licensed under the [GNU General Public License, version 3 only](LICENSE).

## Contents

- [Introduction](#introduction)
- [Installation](#installation)
- [Example simulation with ASKAP](#example-simulation-with-askap)
  - [Single satellite at two brightness levels](#single-satellite-at-two-brightness-levels)
  - [Three simultaneous field crossings](#three-simultaneous-field-crossings)
  - [Flag the satellite channels](#flag-the-satellite-channels)
  - [Reproduce the comparison](#reproduce-the-comparison)
  - [Fit a satellite position from noisy visibilities](#fit-a-satellite-position-from-noisy-visibilities)
- [Function usage](#function-usage)
  - [Load source trajectories](#load-source-trajectories)
  - [Simulate an array](#simulate-an-array)
  - [Simulate selected rows](#simulate-selected-rows)
  - [Fit a point source](#fit-a-point-source)
  - [Work with Measurement Sets](#work-with-measurement-sets)
  - [Simulation options](#simulation-options)
  - [Focus and restore visibilities](#focus-and-restore-visibilities)
  - [Image visibilities and write FITS files](#image-visibilities-and-write-fits-files)

## Installation

Use Python 3.10 or later. The examples and ASKAP archive are in the [source repository](https://github.com/hqiu-nju/nearfield_decoherence). From the repository root, install the simulator and plotting dependencies.

```bash
python -m pip install -e '.[demo]'
```

All four simulations use the [bundled ASKAP archive](demo/askap-reference). For the optional Measurement Set (MS) functions, install `python-casacore` with `python -m pip install -e '.[ms]'`. If a wheel is unavailable, use `conda install -c conda-forge python-casacore` in the active Conda environment.

## Example simulation with ASKAP

Compare one satellite passing outside the image at two brightness levels with three satellites crossing the image together. All four runs use the same sky of two stationary point sources (1.00 and 0.30 Jy), 276 antenna pairs, 336 integrations of 13.824 ms and 288 channels of 1 MHz each.

The two sky sources emit across all 288 channels. Each satellite emits only in the **central 50 MHz**, with the quoted flux density in each of channels 119–168 (zero-based, centres about 919–968 MHz) and zero flux elsewhere. The examples apply this selection when reading the broadband archive or generating new tracks. The input archive stays unchanged.

The **peak change** is the largest absolute pixel difference between the dirty images with and without satellites. All four values use the same units.

| Satellite paths | Flux density per satellite | Peak change (Jy/beam) | Results |
| --- | ---: | ---: | --- |
| [One overhead](demo/askap-pass.csv) | 100 Jy | 0.00215 | [Images](docs/askap-scenarios/original/comparison.png) · [UV subtraction](docs/askap-scenarios/original/uv-subtraction.png) |
| [One overhead, brighter](docs/askap-scenarios/bright.csv) | 10,000 Jy | 0.21522 | [Images](docs/askap-scenarios/bright/comparison.png) · [UV subtraction](docs/askap-scenarios/bright/uv-subtraction.png) |
| [Three crossing, steady](docs/askap-crossings/steady.csv) | 100 Jy | 1.511 | [Images](docs/askap-crossings/steady/comparison.png) · [UV subtraction](docs/askap-crossings/steady/uv-subtraction.png) |
| [Three crossing, variable](docs/askap-crossings/variable.csv) | 0.1–10,000 Jy | 39.995 | [Images](docs/askap-crossings/variable/comparison.png) · [UV subtraction](docs/askap-crossings/variable/uv-subtraction.png) |

### Single satellite at two brightness levels

One satellite passes 550 km above the array, moving east at 7.5 km/s. It stays outside the 8.53′ square image. Its signal still contributes to the measured visibilities because the simulation applies no primary-beam attenuation. The imager aligns phases for a stationary, distant sky, so the moving satellite's signal partly cancels as the imager combines measurements.

Repeating the same pass at 10,000 Jy instead of 100 Jy isolates the effect of brightness. The peak change grows by a factor of 100, from **2.15 to 215.22 mJy/beam**, because the dirty image is a linear combination of the visibilities.

### Three simultaneous field crossings

Satellite A moves east, B moves north and C moves west. Each travels at 7.5 km/s at a midpoint height of 550 km. All three appear inside the image together for about **0.4 seconds**, from 2.115 to 2.516 seconds after the first integration centre. The simulator includes all 336 integrations, even when the satellites are outside the image.

![ASKAP satellite paths, time intervals inside the field and variable flux densities](docs/askap-crossings/trajectories.png)

The steady and variable runs use identical crossing tracks. In the variable run, bright intervals contribute more strongly and each satellite averages about 1,703 Jy at the integration centres. The larger peak therefore reflects both higher mean brightness and variability. Comparing the single-satellite and crossing runs also changes the trajectories, so the difference cannot be attributed to satellite count alone.

### Flag the satellite channels

The variable crossing shows the effect most clearly. The first three columns use the same intensity scale. Compare the combined data in the second column with the **same data after flagging the 50 emission channels** in the third. The fourth column shows the change caused by injection before flagging.

![Dirty and CLEAN images of the sky alone, sky with three variable satellites, the combined data after flagging 50 MHz, and the full-band injection difference](docs/askap-crossings/variable/comparison.png)

Flagging retains 238 of 288 channels (82.6% of the bandwidth), leaving 22,071,168 samples. The imager recomputes the beam and runs CLEAN again. The flagged image matches a sky-only image made with the same flags pixel for pixel. Small differences from the first column come from the change in frequency coverage.

The plots separate the **measured image change** from the **expected sensitivity loss**. These simulations have no added thermal noise. The maximum difference between the flagged and full-band sky-only restored images is 0.136 mJy/beam. For independent samples with equal weights and equal noise, the thermal RMS ratio is $\sigma_{\rm flagged}/\sigma_{\rm full} = \sqrt{288/238} \approx 1.100$. At fixed source brightness that gives **10.0% higher thermal noise and 9.1% lower S/N**.

### Reproduce the comparison

Run these commands from the project root with fresh output directories. The first uses the archived 100 Jy pass, the second repeats it at 10,000 Jy, and the third generates both crossing runs.

```bash
python -m examples.askap_npz --output demo/askap-single
python -m examples.askap_npz --track docs/askap-scenarios/bright.csv --output demo/askap-bright
python -m examples.askap_crossings --output demo/askap-crossings
```

Each run produces `farfield.fits`, `injected.fits`, `flagged.fits`, `difference.fits` and comparison plots. See the [crossing guide](docs/askap-crossings/README.md) for the projection method and [per-sample positions and fluxes](docs/askap-crossings/positions.csv).

### Fit a satellite position from noisy visibilities

How accurately can we recover the satellite's distance when its predicted position is about 9 km off? The [fitting example](examples/fit_askap.py) uses the archived 100 Jy pass, selects all 50 emission channels and adds Gaussian noise with a standard deviation of 20 Jy in each real and imaginary component. It fits one 3D position correction across eight integrations, keeping the predicted velocity fixed.

Run the example from the project root to print the fitted position correction and distances and save both figures.

```bash
python -m examples.fit_askap --output demo/askap-fit
```

To try the fit in Python, load the same seeded data. The fitter receives the displaced prediction. We use the simulated trajectory only to check the result.

```python
import numpy as np
import nearfield as nf
from examples.fit_askap import load_example

truth, predicted, xyz, vis, sigma, flags, rows = load_example()
fit = nf.fit_nearfield(
    xyz, predicted, vis,
    search_half_width_m=(80, 80, 30_000),
    weights=1 / sigma**2, flags=flags, **rows,
)
focused = np.where(flags, vis, vis * np.exp(-1j * fit.phase_rad))
actual = np.linalg.norm(truth.at(fit.time_s)[0] - xyz.mean(axis=0), axis=1)
print(f"Coherent S/N improved from {fit.initial_snr:.2f} to {fit.snr:.2f}")
print(f"First range {fit.distance_m[0] / 1000:.3f} km")
print(f"First range error {fit.distance_m[0] - actual[0]:+.0f} m")
```

**Phase and signal-to-noise.** Each point on the left shows the phase of the summed complex correlation between the data and the model for one antenna pair. Across 276 pairs, the median absolute residual drops from **35.5° to 1.7°**. The right panel applies the same fitted trajectory to successively longer portions of the observation. After eight integrations, coherent S/N rises from **557.38 to 732.39**.

![Phase residuals by baseline length before and after fitting, and cumulative coherent signal-to-noise over eight integrations](docs/askap-fit/phase-snr.png)

**Distance recovery.** The left panel varies the first integration's range while holding its direction fixed, once for the prediction and once for the fit. The orange triangle marks the original prediction. Changing range alone misses the higher peak found by the 3D fit. The right panel compares the fitted and simulated distances from the array centre. The first range error falls from **9.005 km to 110 m**. All eight estimates share one position correction, so their errors are correlated.

![Coherent signal-to-noise versus trial range for two directions, and fitted versus simulated slant range over time](docs/askap-fit/range.png)

See [Fit a point source](#fit-a-point-source) for search bounds, noise weights and phase conventions.

## Function usage

Use `simulate_array` to generate all antenna pairs, `simulate_rows` to match a specific set of samples, or `simulate_ms` to preserve an observation's sampling and metadata. The Python snippets below share the same imports and use the three steady ASKAP crossing tracks. Run them from the project root.

### Load source trajectories

`load_tracks(path, *, observer=None, flux_jy=1.0, scepter_frame="cysgp4")` returns a list of `Track` objects, one per source. Supply the apparent Stokes I flux density in Jy. A file's `flux_jy` values take precedence over the function argument or `--flux-jy`.

```python
import numpy as np
import nearfield as nf

band_hz = (918.5e6, 968.5e6)
tracks = nf.load_tracks("docs/askap-crossings/steady.csv")
track = next(t for t in tracks if t.name == "A")
position, velocity, flux = track.at(track.time_s[:2])
```

Use UTC Modified Julian Dates (MJD) in **days** in trajectory files. Keep times strictly increasing for each source and preserve double precision. The track must cover all requested times, including sub-exposure midpoints. The simulator interpolates within the supplied interval and rejects extrapolation.

| File format | Required data | Optional data and conventions |
| --- | --- | --- |
| Earth-fixed CSV | `mjd,x_m,y_m,z_m` in ITRF metres | Use `source` to distinguish emitters and `flux_jy` for brightness. |
| SCEPTer CSV | `mjd,norad,sat_az,sat_el,sat_range_km` | Supply `observer=(lon_deg, lat_deg, height_km)` or `--observer LON LAT HEIGHT_KM`. Angles are in degrees, azimuth east of north. Use `scepter_frame="wgs84"` or `--scepter-frame wgs84` for WGS84 tangent-plane angles. The default is `cysgp4`. |
| TEME NPZ | `mjd` of shape `(T,)` and `eci_pos` in km of shape `(T, S, 3)`, `(T, 1, S, 3)` or `(T, 3)` | Supply matching `eci_vel` in km/s, unique `source` or `norad` labels and `flux_jy` as a scalar, `(S,)`, `(T, S)` or `(T,)` for one source. Here `T` counts epochs and `S` counts sources. |

To construct a track directly, use `nf.Track(name, time_s, itrf_m, flux_jy=1.0, velocity_m_s=None)`. Here `time_s` is a vector of UTC MJD **seconds**. Positions and optional velocities have shape `(T, 3)` in metres and m/s. Flux can be a nonnegative scalar or one value per epoch. `track.at(times_s)` returns position, velocity and flux at the requested times. Positions use cubic interpolation, with Hermite interpolation when velocities are supplied. Flux varies linearly between samples.

### Simulate an array

`simulate_array` takes antenna positions of shape `(antenna, 3)` in ITRF metres, UTC MJD days, an ICRS phase centre in degrees (RA, Dec) and channel frequencies in Hz. This call uses the first eight integrations of the observation.

```python
with np.load("demo/askap-reference/part-00.npz") as data:
    result = nf.simulate_array(
        data["itrf_m"], tracks,
        mjd=data["time_s"][0, :, 0] / 86400,
        phase_centre_deg=data["phase_centre_deg"],
        frequency_hz=data["frequency_hz"],
        emission_band_hz=band_hz,
        channel_width_hz=data["channel_width_hz"],
        exposure_s=data["exposure_s"][0, :, 0],
        time_steps=2,
    )

print(result["vis_jy"].shape)  # (time, baseline, channel)
np.savez("visibilities.npz", **result)
```

The result contains complex Stokes I visibilities in Jy, `uvw_m` of shape `(time, baseline, 3)`, antenna indices and the input grid. The function computes its own UVW coordinates for every pair with `antenna1 < antenna2`. To reproduce the exact baseline selection and UVW coordinates of the archive, use `simulate_rows`.

### Simulate selected rows

`simulate_rows` uses one frequency grid per call. Supply one UTC MJD time in **seconds**, two zero-based antenna indices and one UVW vector in metres per row. The following call selects every recorded baseline in the first integration.

```python
with np.load("demo/askap-reference/part-00.npz") as data:
    vis = nf.simulate_rows(
        data["itrf_m"], tracks,
        time_s=data["time_s"][0, 0],
        antenna1=data["antenna1"][0, 0],
        antenna2=data["antenna2"][0, 0],
        uvw_m=data["uvw_m"][0, 0],
        frequency_hz=data["frequency_hz"],
        emission_band_hz=band_hz,
        channel_width_hz=data["channel_width_hz"],
        exposure_s=data["exposure_s"][0, 0],
        declination_rad=np.deg2rad(data["phase_centre_deg"][1]),
        time_steps=2,
    )
    print(vis.shape)  # (276 rows, 288 channels)
```

The return value is a complex128 array in Jy with shape `(row, channel)`. For nonzero exposures, supply the phase-centre declination in radians as a scalar or one value per row.

### Fit a point source

`fit_nearfield` fits a single 3D position correction in Earth-fixed metres to all selected integrations. Use a short interval over which the predicted velocity is accurate. Supply calibrated Stokes I visibilities with other sources subtracted. Flatten integrations and baselines into rows, keeping the channel axis. Pass the same row metadata, UVW convention, light-time and averaging settings as for `simulate_rows`.

The [worked ASKAP example](#fit-a-satellite-position-from-noisy-visibilities) includes the input data and diagnostic plots. For your own data, collect the observation arguments shared with `simulate_rows` in the dictionary `row_metadata` and supply the predicted `Track` separately.

```python
fit = nf.fit_nearfield(
    itrf_m, predicted_track, vis_jy,
    search_half_width_m=(80, 80, 30_000),
    weights=1 / sigma_jy**2, flags=flags, **row_metadata,
)
print(fit.initial_snr, fit.snr, fit.at_bound)
print(fit.offset_m)  # ITRF X, Y, Z correction in metres
print(np.column_stack((fit.time_s, fit.distance_m)))
focused = np.where(flags, vis_jy, vis_jy * np.exp(-1j * fit.phase_rad))
```

- **Search region.** The example allows ±80 m along each transverse axis and ±30 km along the line of sight. The axes point toward increasing longitude, latitude and range of the predicted array-centred ITRF direction at the middle of the interval. A scalar gives equal bounds. The fitter samples a grid based on the predicted phase gradients, then refines the best point continuously. Set `grid_shape` to three positive odd counts to override the grid or use `(1, 1, 1)` for local refinement. Automatic grids above 10,000 trials require explicit counts. Wrapped phases can give competing peaks. Check the bounds if `at_bound` is true and verify the result with different grid spacings or independent integrations.
- **Signal and noise.** For measured visibilities $V$, simulated visibilities $M$ and weights $w$, the score is $\mathrm{Re}\sum w V M^* / \sqrt{\sum w |M|^2}$. The model includes the predicted light curve and any requested averaging. `flux_scale` is the fitted multiplier of that light curve. Use inverse noise variances per real or imaginary component for independent samples. Unit or relative weights give a relative score unless the noise scale is known. The peak S/N does not account for the number of trial positions. Flags and weights broadcast to the visibility shape. Flagged samples, zero weights and autocorrelations are excluded.
- **Geometry and phase.** `position_m` gives the fitted ITRF coordinates at each sorted unique `time_s` in UTC MJD seconds. `distance_m` is the slant range from the mean of all supplied antenna positions. `phase_rad` is the wrapped model phase for each input row and channel, including phase reversals from averaging. Keep flags when using the focused data. The corrected `fit.track` preserves the original fluxes and can be passed to `rephase_ms` for geometric phase correction at integration centres.

### Work with Measurement Sets

The MS functions require the [optional MS dependency](#installation). Use a template with UTC exposure centroids, ITRF antenna positions, UVW in metres and topocentric channel frequencies. Time averaging requires fixed J2000 or ICRS fields. Each writing function returns the absolute path of a new MS and leaves the input unchanged. Choose a fresh destination outside the template and allow space for a full copy.

**Prepare the template.** Use your own MS with matching tracks, or export the bundled archive to a new directory. Use the sky-only `farfield.ms` as the template for the crossing tracks.

```bash
python -m examples.askap_npz --ms-only --output demo/askap-template
```

**Get observation times.** `ms_times_mjd(template)` returns sorted, unique UTC exposure centroids in MJD days for an external propagator. Extend the trajectory at both ends when using multiple time steps.

```python
template = "demo/askap-template/farfield.ms"
epochs = nf.ms_times_mjd(template)
np.save("epochs.npy", epochs)
```

**Create a sky or inject a pass.** Use `simulate_farfield_ms` to replace the copied `DATA` with a noiseless sky for a single fixed field. Each `PointSource(east_arcmin, north_arcmin, flux_jy)` uses SIN-projected offsets from the phase centre. The copy retains flags and weights and drops stale visibility models and corrections. Skip this step to inject directly into a calibrated observation.

```python
sources = [nf.PointSource(1.5, 1.0, 1.0), nf.PointSource(-1.5, -1.0, 0.3)]
sky = nf.simulate_farfield_ms(template, "sky.ms", sources)
mixed = nf.simulate_ms(
    sky, "mixed.ms", tracks, add_to="DATA", time_steps=2, emission_band_hz=band_hz,
)
flagged = nf.image_ms(mixed, column="DATA", flag_band_hz=band_hz)
flagged.write_fits("flagged.fits")
```

`simulate_ms` always writes `NEARFIELD_DATA` in Jy, including flagged samples and autocorrelations. Each cell has shape `(channel, correlation)`. I, XX, YY, RR and LL receive Stokes I. Cross-hands and Q, U, V receive zero. The template must be free of an existing `NEARFIELD_DATA` column.

Omit `add_to` to save only the model alongside the original columns. Set it to `"DATA"` or `"CORRECTED_DATA"` to add the signal to unflagged samples in an existing column calibrated in Jy. Flags and weights stay unchanged. The `flag_band_hz` option on `image_ms` excludes the specified channels for this image only and preserves existing flags.

**Command line.** The argument order is `nearfield TEMPLATE TRACKS OUTPUT`. The following command uses the same sky and crossing tracks as the Python call and writes to a separate destination.

```bash
nearfield sky.ms docs/askap-crossings/steady.csv mixed-cli.ms --add-to DATA --time-steps 2 --emission-band-hz 918500000 968500000
```

### Simulation options

| Python argument | Command-line option | Effect |
| --- | --- | --- |
| `emission_band_hz=None` | `--emission-band-hz LOW HIGH` | Limit all sources to whole channels with centres in [LOW, HIGH) Hz. Omit for broadband emission. |
| `time_steps=1` | `--time-steps N` | Divide each integration into N segments. Increase N until the complex visibilities converge. |
| `light_time=True` | `--instantaneous` | By default, account for light travel and Earth rotation. The flag sets `light_time=False` and uses positions at reception. |
| `min_elevation_deg=None` | `--min-elevation-deg DEG` | Set an elevation cutoff at the array centre. Use 0 for the horizon. The default includes all elevations. |
| `reference_distance_m=None` | `--reference-distance-m D` | Apply spherical spreading for flux specified at distance D in metres. Leave unset for apparent fluxes. |
| `uvw_convention="casa"` | `--uvw-convention ant2-ant1` | For rows or MS input, use `ant2-ant1` if the supplied UVW baseline is reversed relative to CASA's antenna 1 minus antenna 2. |
| `time_average=True` | `--no-time-average` | For MS simulation, disable exposure averaging with `False` or the flag. |
| `bandwidth_average=True` | `--no-bandwidth-average` | For MS simulation, disable channel averaging with `False` or the flag. |
| `chunk_rows=1024` | `--chunk-rows N` | Reduce the number of rows processed together to limit memory during MS writes. |

For `simulate_array` and `simulate_rows`, `channel_width_hz` accepts a scalar or one value per channel. `exposure_s` accepts a scalar or one value per time or row, respectively. Both default to zero, which disables the corresponding average.

### Focus and restore visibilities

`rephase_ms` rotates the phase of measured visibilities using one trajectory or one saved delay per row. It leaves flagged samples, UVW, weights and the original columns unchanged. Use the exact saved delays and keep flags fixed for a round trip.

```python
focused = nf.rephase_ms(mixed, "focused.ms", to="near", track=track)
restored = nf.rephase_ms(focused, "restored.ms", to="far")
```

| Direction | Default input | Output | Delay |
| --- | --- | --- | --- |
| `to="near"` | `DATA` | `FOCUSED_DATA` | A single track generates `NEARFIELD_DELAY` in seconds. |
| `to="far"` | `FOCUSED_DATA` | `FARFIELD_DATA` | The saved delay reverses the phase rotation. |

Use `column` to select another input. For an external correction, pass `delay_column` instead of `track`. The column must contain one delay in seconds per row, with the forward rotation $\exp(-2\pi i\nu\tau)$ at channel frequency $\nu$ in Hz. With a track, `time_offset_s=0.0` shifts only the trajectory lookup times. Match the original light-time and UVW settings. Restoring the phase reference cannot recover signal lost during averaging.

The Python call above focuses on satellite A. The command-line tool also requires a single source for `--track`, so first extract A from the bundled CSV. Use `python -m nearfield.rephase --help` for all options.

```bash
awk -F, 'NR == 1 || $2 == "A"' docs/askap-crossings/steady.csv > crossing-a.csv
python -m nearfield.rephase mixed.ms focused-cli.ms --to near --track crossing-a.csv
python -m nearfield.rephase focused-cli.ms restored-cli.ms --to far
```

### Image visibilities and write FITS files

Use `image_visibilities` with the array result above. Optional `weights` and boolean `flags` must broadcast to the visibility shape. Set the units and phase centre before saving the image.

```python
image = nf.image_visibilities(
    result["uvw_m"], result["frequency_hz"], result["vis_jy"],
    npix=256, cell_arcsec=2, niter=0,
)
image.unit = "Jy"
image.phase_centre_deg = tuple(result["phase_centre_deg"])
image.write_fits("crossings.fits")
```

- For streamed data, pass `nf.image_visibility_chunks(chunks, niter=0)` an iterable of `(uvw_m, frequency_hz, vis, weights, flags)` batches sharing a phase centre. Use shapes `(row, 3)`, `(channel,)` and `(row, channel)` for the first three arrays.
- For an MS, use `nf.image_ms(mixed, column="NEARFIELD_DATA", corr=0, niter=0)`. Select a single `field_id` and `ddid` when needed. Choose a zero-based Stokes I or parallel-hand index with `corr` and a channel range with `channels=slice(100, 150)`.
- All three calls accept `npix` and `cell_arcsec`. Use `niter=0` for a dirty image. Read `image.dirty` and `image.psf` in `[north, east]` order. The small-field imager reports the largest omitted W phase at the image corners in `image.max_w_phase_rad`. FITS output requires a new path unless you pass `overwrite=True`.
