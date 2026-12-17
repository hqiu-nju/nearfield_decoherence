# Near-field visibility simulator

## Introduction

This software converts the trajectories and apparent flux densities of near-field sources, such as satellites, into complex visibilities in the same format and phase reference used for far-field radio interferometry. It calculates the signal for each antenna pair, time and frequency channel, accounting for wavefront curvature, source motion and averaging over time and frequency.

- **Simulate separate visibilities.** Save the near-field signal as a NumPy array or in a dedicated `NEARFIELD_DATA` column in a copy of a Measurement Set (MS).
- **Add the signal to existing data.** Match the observation's antenna pairs, timestamps and channels, then add the simulated visibilities to unflagged samples in `DATA` or `CORRECTED_DATA` in a new MS. The original observation stays unchanged.
- **[Change the phase reference](#focus-and-restore-visibilities).** Focus measured visibilities on a nearby source using its trajectory, or restore the original far-field phase reference using saved delays. Each operation writes a new MS and preserves the input data.

Licensed under the [GNU General Public License, version 3 only](LICENSE).

## Contents

- [Introduction](#introduction)
- [Installation](#installation)
- [Example simulation with ASKAP](#example-simulation-with-askap)
  - [Single satellite at two brightness levels](#single-satellite-at-two-brightness-levels)
  - [Three simultaneous field crossings](#three-simultaneous-field-crossings)
  - [Reproduce the comparison](#reproduce-the-comparison)
- [Function usage](#function-usage)
  - [Load source trajectories](#load-source-trajectories)
  - [Simulate an array](#simulate-an-array)
  - [Simulate selected rows](#simulate-selected-rows)
  - [Work with Measurement Sets](#work-with-measurement-sets)
  - [Simulation options](#simulation-options)
  - [Focus and restore visibilities](#focus-and-restore-visibilities)
  - [Image visibilities and write FITS files](#image-visibilities-and-write-fits-files)

## Installation

Use Python 3.10 or later. From the project root, install the simulator and plotting dependencies.

```bash
python -m pip install -e '.[demo]'
```

All four simulations use the [bundled ASKAP archive](demo/askap-reference). For the optional Measurement Set (MS) functions, install `python-casacore` with `python -m pip install -e '.[ms]'`. If a wheel is unavailable, use `conda install -c conda-forge python-casacore` in the active Conda environment.

## Example simulation with ASKAP

Compare one satellite passing outside the image at two brightness levels with three satellites crossing the image together. All four runs use the same sky of two stationary point sources (1.00 and 0.30 Jy), 276 antenna pairs, 336 integrations of 13.824 ms and 288 channels of 1 MHz each.

The **peak change** is the largest absolute pixel difference between the dirty images with and without satellites. All four values use the same units.

| Satellite paths | Flux density per satellite | Peak change (Jy/beam) | Results |
| --- | ---: | ---: | --- |
| [One overhead](demo/askap-pass.csv) | 100 Jy | 0.00759 | [Images](docs/askap-scenarios/original/comparison.png) · [UV subtraction](docs/askap-scenarios/original/uv-subtraction.png) |
| [One overhead, brighter](docs/askap-scenarios/bright.csv) | 10,000 Jy | 0.75890 | [Images](docs/askap-scenarios/bright/comparison.png) · [UV subtraction](docs/askap-scenarios/bright/uv-subtraction.png) |
| [Three crossing, steady](docs/askap-crossings/steady.csv) | 100 Jy | 8.457 | [Images](docs/askap-crossings/steady/comparison.png) · [UV subtraction](docs/askap-crossings/steady/uv-subtraction.png) |
| [Three crossing, variable](docs/askap-crossings/variable.csv) | 0.1–10,000 Jy | 219.297 | [Images](docs/askap-crossings/variable/comparison.png) · [UV subtraction](docs/askap-crossings/variable/uv-subtraction.png) |

### Single satellite at two brightness levels

One satellite passes 550 km above the array, moving east at 7.5 km/s. It stays outside the 8.53′ square image. Its signal still contributes to the measured visibilities because the simulation applies no primary-beam attenuation. The imager aligns phases for a stationary, distant sky, so the moving satellite's signal partly cancels as the imager combines measurements.

Repeating the same pass at 10,000 Jy instead of 100 Jy isolates the effect of brightness. The peak change grows by a factor of 100, from **7.59 to 758.90 mJy/beam**, because the dirty image is a linear combination of the visibilities.

### Three simultaneous field crossings

Satellite A moves east, B moves north and C moves west. Each travels at 7.5 km/s at a midpoint height of 550 km. All three appear inside the image together for about **0.4 seconds**, from 2.115 to 2.516 seconds after the first integration centre. The simulator includes all 336 integrations, even when the satellites are outside the image.

![ASKAP satellite paths, time intervals inside the field and variable flux densities](docs/askap-crossings/trajectories.png)

The steady and variable runs use identical crossing tracks. In the variable run, bright intervals contribute more strongly and each satellite averages about 1,703 Jy at the integration centres. The larger peak therefore reflects both higher mean brightness and variability. Comparing the single-satellite and crossing runs also changes the trajectories, so the difference cannot be attributed to satellite count alone.

### Reproduce the comparison

Run these commands from the project root with fresh output directories. The first uses the archived 100 Jy pass, the second repeats it at 10,000 Jy, and the third generates both crossing runs.

```bash
python -m examples.askap_npz --output demo/askap-single
python -m examples.askap_npz --track docs/askap-scenarios/bright.csv --output demo/askap-bright
python -m examples.askap_crossings --output demo/askap-crossings
```

Each run produces FITS images and comparison plots. See the [crossing guide](docs/askap-crossings/README.md) for the projection method and [per-sample positions and fluxes](docs/askap-crossings/positions.csv).

## Function usage

Use `simulate_array` to generate all antenna pairs, `simulate_rows` to match a specific set of samples, or `simulate_ms` to preserve an observation's sampling and metadata. The Python snippets below share the same imports and use the three steady ASKAP crossing tracks. Run them from the project root.

### Load source trajectories

`load_tracks(path, *, observer=None, flux_jy=1.0, scepter_frame="cysgp4")` returns a list of `Track` objects, one per source. Supply the apparent Stokes I flux density in Jy. A file's `flux_jy` values take precedence over the function argument or `--flux-jy`.

```python
import numpy as np
import nearfield as nf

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
        channel_width_hz=data["channel_width_hz"],
        exposure_s=data["exposure_s"][0, 0],
        declination_rad=np.deg2rad(data["phase_centre_deg"][1]),
        time_steps=2,
    )
    print(vis.shape)  # (276 rows, 288 channels)
```

The return value is a complex128 array in Jy with shape `(row, channel)`. For nonzero exposures, supply the phase-centre declination in radians as a scalar or one value per row.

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
mixed = nf.simulate_ms(sky, "mixed.ms", tracks, add_to="DATA", time_steps=2)
```

`simulate_ms` always writes `NEARFIELD_DATA` in Jy, including flagged samples and autocorrelations. Each cell has shape `(channel, correlation)`. I, XX, YY, RR and LL receive Stokes I. Cross-hands and Q, U, V receive zero. The template must be free of an existing `NEARFIELD_DATA` column.

Omit `add_to` to save only the model alongside the original columns. Set it to `"DATA"` or `"CORRECTED_DATA"` to add the signal to unflagged samples in an existing column calibrated in Jy. Flags and weights stay unchanged.

**Command line.** The argument order is `nearfield TEMPLATE TRACKS OUTPUT`. The following command uses the same sky and crossing tracks as the Python call and writes to a separate destination.

```bash
nearfield sky.ms docs/askap-crossings/steady.csv mixed-cli.ms --add-to DATA --time-steps 2
```

### Simulation options

| Python argument | Command-line option | Effect |
| --- | --- | --- |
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
