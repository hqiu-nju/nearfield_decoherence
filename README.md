# Near-field visibility simulator

Turn externally propagated source coordinates into complex radio interferometer visibilities. The simulator works independently of [SCEPTer](https://gitlab.com/ska-telescope/rfims/ska-scepter). It accepts SCEPTer look angles, TEME state vectors or Earth-fixed Cartesian tracks.

- **For the [ASKAP injection demo](#askap-injection-demo)**, add a satellite pass to a two-source sky and compare far-field images directly from NPZ files.
- **With an existing Measurement Set**, use its actual antenna pairs, timestamps, UVW, exposure times, channel grids and correlations. The simulator writes a new MS with a `NEARFIELD_DATA` column. Optionally add the signal to `DATA` or `CORRECTED_DATA` in that copy.
- **To change the phase reference**, [focus measured visibilities or restore their original far-field reference](#focus-and-restore-measured-visibilities) in a new MS.
- **With an array layout**, pass the antenna coordinates directly and choose a pointing, time grid and band. Save the simulated visibility cube and its coordinates as a NumPy archive.
- **To image the result**, grid the complex samples, form the dirty image and point-spread function, and run [Högbom CLEAN](#image-visibilities-and-run-clean).

[UV subtraction](#uv-plane-subtraction) · [UV coverage and spectra](#compare-uv-coverage-and-tracks) · [Baseline 15–22](demo/uv-diagnosis.md) · [CLEAN example](#image-visibilities-and-run-clean) · [Near-field focus](#why-distance-matters)

## Why distance matters

A nearby emitter sends a curved wavefront across the array. A conventional sky image can spread its signal over many pixels even when the antenna phases close. This synthetic 64-antenna example compares a distant point source and a source at 500 km.

![Four dirty images showing far-field focus, defocus at 500 km, recovery with spherical focusing and loss from time averaging](nearfield_dirty_images.png)

The top row uses a plane-wave focus. The lower left uses the true spherical path lengths and recovers the peak. In the lower right, motion during the 0.25 s integration has already reduced the coherent signal. Focusing at the midpoint cannot recover that loss. This illustration uses a separate 150 MHz array from the ASKAP example below.

## Run against an observation

For a fresh installation with Measurement Set support, run the following from the project root. If you already have the local project environment, activate it with `conda activate "$PWD/.conda"`.

```bash
conda create -n nearfield -c conda-forge python=3.13 python-casacore numpy scipy astropy pytest pip
conda activate nearfield
python -m pip install --no-deps -e .
```

For an array-only installation, `python -m pip install .` is sufficient. On systems with compatible casacore wheels, `python -m pip install '.[ms,test]'` also installs MS support and pytest.

To exercise the workflow with any short observation, generate a synthetic eastward pass 550 km above the array at 7.5 km/s. This straight-line trajectory is a numerical example.

```bash
python examples/make_pass.py observation.ms pass.csv
nearfield observation.ms pass.csv model.ms --flux-jy 100 --time-steps 2
```

Inspect the model in the new MS. Each cell has shape `(channel, correlation)`.

```python
from casacore.tables import table

with table("model.ms", ack=False) as ms:
    signal = ms.getcell("NEARFIELD_DATA", 0)
    print(signal.shape, signal[:3])
```

To inject into calibrated data, start from the original template and choose a new destination.

```bash
nearfield observation.ms pass.csv injected.ms --add-to CORRECTED_DATA --flux-jy 100 --time-steps 2
```

Use `--add-to DATA` if that column is calibrated in Jy. The code rejects explicitly incompatible units and warns if units are missing. **Coordinates alone do not specify received power.** Supply the apparent Stokes I flux density in Jy for each emitter. The default is 1 Jy per source, flat across the band. A file's `flux_jy` takes precedence over `--flux-jy`.

The input is opened read-only. An existing output path or a template that already has `NEARFIELD_DATA` is refused. A complete copy is staged alongside the output, so allow space for the full MS and an extra complex64 column. The model includes all samples, including autocorrelations and flagged data. Addition skips `FLAG` and `FLAG_ROW` samples. Weights and flags stay unchanged. For large channel counts reduce `--chunk-rows` from 1024 to limit memory.

## ASKAP injection demo

From the project root, run the [demo](examples/askap_npz.py) directly from the six bundled NPZ parts. It needs NumPy, SciPy, Astropy and Matplotlib. The default run requires neither python-casacore nor a Measurement Set.

```bash
python -m pip install -e '.[demo]'
python -m examples.askap_npz
```

The demo combines all six parts on a common UV grid before imaging and CLEAN. It writes `farfield.fits`, `injected.fits`, `difference.fits`, `comparison.png` and `uv-subtraction.png` to `demo/askap-npz/`. Use `--output` to choose a new directory for subsequent runs.

The synthetic, noiseless sky uses the ASKAP field direction, UVW, antennas, timestamps, exposures, 288 channels of XX, flags and weights. It contains two stationary unpolarized point sources with flat spectra.

| Source | East offset | North offset | Flux density |
| --- | ---: | ---: | ---: |
| A | +1.5 arcmin | +1.0 arcmin | 1.00 Jy |
| B | −1.5 arcmin | −1.0 arcmin | 0.30 Jy |

The [NPZ dataset](demo/askap-reference) contains the complete synthetic observation. Six parts in time order cover all 336 integrations, 276 baselines and 288 channels of XX. Each part is about 37 MB. You can inspect one part with NumPy alone.

```python
import numpy as np

with np.load("demo/askap-reference/part-00.npz", allow_pickle=False) as data:
    satellite = data["nearfield_jy"]
    sky = np.broadcast_to(data["farfield_jy"], satellite.shape)
    injected = sky + np.where(data["flags"], 0, satellite)
    print(injected.shape)  # (7 blocks, 8 integrations, 276 baselines, 288 channels)
```

The far-field signal repeats while UVW is held fixed for eight integrations. Each file stores it once per block and retains the satellite at every time sample. Each part also contains `uvw_m`, `time_s` (UTC MJD seconds), `frequency_hz`, `channel_width_hz`, `exposure_s`, antenna indices and positions, phase centre, flags and weights. `setup.npz` supplies the remaining array and MS metadata.

### Inject a different trajectory directly

The default run adds the archived satellite visibilities to the sky on unflagged samples. Supply `--track` to recompute the satellite contribution from a trajectory on the same NPZ grid. This replaces the archived contribution and uses each integration's exposure and each channel's width. For example, rerun the [original pass](demo/askap-pass.csv) with the same 100 Jy source and two time segments per integration.

```bash
python -m examples.askap_npz --track demo/askap-pass.csv --flux-jy 100 \
    --time-steps 2 --output demo/askap-rerun
```

For a SCEPTer look-angle CSV, also supply `--observer LON_DEG LAT_DEG HEIGHT_KM` for the propagation site. Tracks must cover the archived epochs, including the sub-exposure midpoints. The example pass has a height of 550 km at closest approach and an eastward speed of 7.5 km/s. Both simulations account for the 1 MHz channels and 13.824 ms integrations.

### UV plane subtraction

Run just the [visibility comparison](examples/uv_subtraction.py) to skip imaging and CLEAN. This writes `demo/askap-uv/uv-subtraction.png` and also accepts the `--track` and `--output` options above.

```bash
python -m examples.askap_npz --uv-only
```

![Four UV maps of the original two-source sky, injected data, isolated satellite and recovered sky, with the spectrum of baseline 15–22 below](docs/uv-subtraction.png)

The demo subtracts **complex visibilities** at each integration, baseline and channel, before taking amplitudes. Subtracting the original sky from the injected data isolates the satellite. Subtracting the satellite model instead recovers the two-source sky. The model is exactly the one used for injection, so the maximum sky error of 5.4 µJy per visibility measures single-precision roundoff in this synthetic test.

Each radial track spans the band in thousands of wavelengths (kλ). The colours show the weighted time mean of the amplitude in Jy, excluding flagged or invalid samples. The two outer panels share a linear scale, and the two middle panels share an inverse hyperbolic sine scale. The reflected tracks are complex conjugates.

The circles mark baseline **15–22**. Near 1002 MHz its isolated satellite signal dips to 0.033 Jy while the recovered sky remains at 0.71 Jy. The open circles on the spectrum show the original sky. The imager uses the complex samples, so the mean amplitudes plotted here do not translate directly into image peaks.

### Image comparison

![ASKAP dirty and CLEAN images of the two-source sky before and after satellite injection and the change in mJy per beam](docs/askap-injection.png)

The left and middle columns use the same intensity scale. The right column shows injected minus original in **mJy/beam**. The dirty-image difference isolates the satellite's response in this field and peaks at 7.59 mJy/beam. The lower difference also includes the effects of fitting separate CLEAN models. The pass is averaged over the observation and imaged at the original far-field phase centre, so its input flux does not appear as a compact 100 Jy peak.

The repository includes the [far-field FITS](demo/askap-reference/farfield.fits), [injected FITS](demo/askap-reference/injected.fits) and [difference FITS](demo/askap-reference/difference.fits) for comparison.

### Bright and variable satellites

[Compare the four ASKAP scenarios](docs/askap-scenarios/README.md) and reproduce the images, UV subtraction, [trajectories](docs/askap-scenarios/trajectories.png) and [light curves](docs/askap-scenarios/variable/light-curves.png). The two three-satellite runs use identical positions and timestamps. The variable satellites change in both mean brightness and variability relative to the steady 100 Jy sources.

![Dirty-image changes for the original, bright, steady and variable passes and the three input light curves](docs/askap-scenarios/overview.png)

### Three satellites crossing the image

The [field-crossing simulation](docs/askap-crossings/README.md) redirects both triples through the 8.53′ square image while retaining their flux histories. All three are inside together for about 0.4 seconds. Run `python -m examples.askap_crossings` to generate the tracks, images and UV comparisons.

### Optional Measurement Set export

If you need MS files for another tool, install `python-casacore` and run

```bash
python -m examples.askap_npz --ms-only --output demo/askap-injection
```

This uses `setup.npz` to restore the archived observation. In `farfield.ms`, `DATA` contains the two sources. In `injected.ms`, `DATA` includes the satellite on unflagged samples and `NEARFIELD_DATA` holds the satellite alone. To run another injection through the [MS workflow](examples/askap_injection.py), reuse the restored far-field sky.

```python
from nearfield import image_ms, load_tracks, simulate_ms

tracks = load_tracks("demo/askap-pass.csv", flux_jy=100)
mixed = simulate_ms("demo/askap-injection/farfield.ms", "another-pass.ms",
                    tracks, add_to="DATA", time_steps=2)
image_ms(mixed, column="DATA", npix=256, cell_arcsec=2,
         niter=2000, threshold=0.001).write_fits("another-pass.fits")
```

For a different far-field sky, call `simulate_farfield_ms(template, output, sources)` with a list of `PointSource(east_arcmin, north_arcmin, flux_jy)` objects. The offsets are SIN projection coordinates relative to a single fixed field. The generator includes the W term in the source phase and removes stale corrected, model and focused visibility columns in the copy. The original MS stays unchanged.

## Focus and restore measured visibilities

To undo a phase-only near-field correction, use the exact delay that was
applied. For a Measurement Set focused by this package, run

```bash
python -m nearfield.rephase focused.ms restored.ms --to far
```

This reads `FOCUSED_DATA` and the saved delays, then writes `FARFIELD_DATA`
in a new copy. Use `image_ms("restored.ms", column="FARFIELD_DATA")` to image
it. The standard `DATA` column stays unchanged.

If another pipeline focused `CORRECTED_DATA` and saved a scalar residual
delay in seconds per MS row, specify its column name. For example,

```bash
python -m nearfield.rephase external.ms restored.ms --to far \
    --column CORRECTED_DATA --delay-column ORIGINAL_DELAY
```

The forward correction must have multiplied each visibility by
\(\exp(-2\pi i\nu\tau)\), where \(\nu\) is the topocentric channel
frequency in Hz. Restoration uses the conjugate. Verify the sign, units,
channel grid and original far-field UVW and FIELD metadata. A delay applied
with the opposite sign must be negated before using it here.

To focus an observation and then undo the operation in Python, run

```python
from nearfield import load_tracks, rephase_ms

track, = load_tracks("pass.csv")
rephase_ms("observation.ms", "focused.ms", to="near", track=track)
rephase_ms("focused.ms", "restored.ms", to="far")
```

On the command line, the forward step is
`python -m nearfield.rephase observation.ms focused.ms --to near --track pass.csv`.
It uses `DATA` by default. A single track generates a double-precision
`NEARFIELD_DELAY` column with \(\tau=(R_q-R_p-W)/c\) and ignores source flux.
You can also supply `--track` for the reverse step when no delay column
exists and the original correction used this exact model. Match the original
track, times, light-time setting and UVW convention. `--time-offset-s` shifts
track lookup times only. See the [CRACO timing notes](demo/uv-diagnosis.md)
before using a real ephemeris with the example cutout.

Both operations rotate every unflagged correlation and copy flagged values
unchanged. Keep flags fixed for a round trip. UVW, field directions, weights,
and input columns are preserved. This restores the previous phase reference
up to numerical precision. It cannot recover coherence lost during averaging
or undo other calibration steps. The simulator's `NEARFIELD_DATA` contains
synthetic visibilities, separate from the focused observations.

## Prepare a trajectory

Use UTC Modified Julian Dates **in days** for files. Preserve double precision. Samples must be strictly increasing per source. Provide a continuous trajectory spanning all requested epochs, including the first and last sub-exposure midpoints when using multiple time steps. The simulator interpolates inside each track and rejects extrapolation. A single sample works only at that epoch and assumes zero Earth-fixed velocity if omitted.

To send observation times to a separate propagation environment, export the sorted unique MS exposure centroids.

```python
import numpy as np
from nearfield import ms_times_mjd

mjd = ms_times_mjd("observation.ms")
np.save("epochs.npy", mjd)
```

### SCEPTer ephemeris CSV

Run this part in a SCEPTer environment with access to the TLE archive. The observer coordinates here are examples. Keep the same longitude, latitude and height when loading the file. Choose the desired satellites before simulation.

```python
import numpy as np
from scepter.scenario.tlefinder import propagate_constellation

mjd = np.load("epochs.npy")
eph = propagate_constellation(
    const_name="starlink", obs_mjds=mjd, tle_folder="/path/to/TLEs",
    obs_lon=116.6708, obs_lat=-26.7033, obs_height_km=0.377,
    backend="cpu", min_elevation_deg=None,
)
# Example selection of the satellite with the highest peak elevation.
sat_id = eph.loc[eph.sat_el.idxmax(), "norad"]
selected = eph[eph.norad == sat_id].sort_values("mjd")
selected.to_csv("satellite.csv", index=False, float_format="%.17g")
```

```bash
nearfield observation.ms satellite.csv satellite.ms \
  --observer 116.6708 -26.7033 0.377 --flux-jy 10 --min-elevation-deg 0
```

Required fields are `mjd,norad,sat_az,sat_el,sat_range_km`. Azimuth is measured east of north in degrees, elevation in degrees and slant range in km. The observer height is in **km**. The default conversion reverses the cysgp4 WGS72 and GMST(UTC) geometry and uses Astropy to transform TEME to ITRS. Use `--scepter-frame wgs84` for angles already referenced to a WGS84 terrestrial tangent plane.

Keep samples below the horizon in the trajectory and apply `--min-elevation-deg 0` during simulation. Otherwise a spline can bridge gaps between passes. The mask uses the geodetic horizon at the antenna centroid. By default there is no elevation cut, which also permits terrestrial transmitters.

### TEME positions and velocities

For precise work, prefer unrounded Cartesian states. Export the propagation arrays together with their UTC epochs. The simulator uses [Astropy's TEME to ITRS transform](https://docs.astropy.org/en/stable/coordinates/satellites.html), including the frame rotation in the velocity. It uses local IERS tables with network updates disabled. Keep `astropy-iers-data` current for the observation date.

```python
np.savez("states.npz", mjd=mjd, eci_pos=result["eci_pos"], eci_vel=result["eci_vel"])
```

```bash
nearfield observation.ms states.npz satellite-model.ms --min-elevation-deg 0
```

| NPZ key | Meaning |
| --- | --- |
| `mjd` | UTC days, shape `(T,)` |
| `eci_pos` | TEME km, shape `(T,S,3)`, `(T,1,S,3)` or `(T,3)` |
| `eci_vel` | Optional TEME km/s with matching axes |
| `source` or `norad` | Optional unique labels, one per source |
| `flux_jy` | Optional scalar, `(S,)`, `(T,S)` or `(T,)` for a single source |

For repeated observer axes, export one observer slice of the geocentric state. Archived TLE files and scenario power outputs must first be propagated into coordinates.

### Other propagators

For Earth-fixed ITRF / ECEF metres, use a CSV with columns `mjd,x_m,y_m,z_m` and optional `source` and `flux_jy`. Sources may be interleaved. The following synthetic example shows the format.

```csv
mjd,source,x_m,y_m,z_m,flux_jy
60000.000000000000,object1,6928137,0,0,12
60000.000011574074,object1,6928133,7500,0,12
```

Use `Track(name, time_s, itrf_m, flux_jy, velocity_m_s)` directly in Python for Earth-fixed velocities. Here `time_s` is UTC MJD **seconds**, matching the MS. Positions are interpolated with cubic Hermite splines when velocities are supplied and cubic splines otherwise. Flux uses linear interpolation. Choose the propagation cadence by checking convergence of complex phase. Sparse or discontinuous tracks can dominate the error.

## Simulate a SCEPTer array without an MS

Given a SCEPTer `ArrayLayout`, save `np.save("antennas.npy", layout.itrf_m)`. Any real antenna coordinate array of shape `(antenna, 3)` in ITRF metres works. In the standalone environment, run the following.

```python
import numpy as np
from nearfield import load_tracks, simulate_array

tracks = load_tracks("states.npz", flux_jy=10)
result = simulate_array(
    np.load("antennas.npy"), tracks,
    mjd=tracks[0].time_s / 86400,
    phase_centre_deg=(45.0, -40.0),  # ICRS RA and Dec
    frequency_hz=np.arange(800, 816) * 1e6,
    channel_width_hz=1e6, exposure_s=0.013824,
    min_elevation_deg=0,
)
np.savez("visibilities.npz", **result)
```

`vis_jy` has shape `(time, baseline, channel)` for every pair with `antenna1 < antenna2`. The archive includes the antenna indices, ITRF positions, epochs, pointing, CASA-oriented UVW in metres, frequencies, widths and exposures. For exact alignment with a real MS, use `simulate_ms(template, output, tracks)` or the CLI. The standalone grid has its own baseline order.

## Compare UV coverage and tracks

The ASKAP example compares a CRACO observation with a synthetic 100 Jy pass. The two maps below use the **same stored UV coordinates**. Their colours show the median magnitude of each channel's unflagged visibilities. At right, each spectrum follows baseline 15–22 across the band.

![ASKAP UV plane with the observed XX spectrum above and the simulated near-field spectrum below for antennas 15–22](demo/uv-plane.png)

The observed `DATA` values are uncalibrated. Only the simulated `NEARFIELD_DATA` values are in Jy. The dip near 1002 MHz occurs because the simulated phase turns almost a full cycle during a 13.824 ms integration, cancelling much of the signal from a spectrally flat source.

### Stored and projected tracks

![ASKAP UV coverage and track comparison showing the initial displacement and motion of baseline 15–22](demo/uv-tracks.png)

The 32.95 m separation compares stored MS coordinates with an independent projection from the archive. Accounting for the timing of the cutout and the celestial tangent axes reduces the initial discrepancy to 5.51 mm. The [diagnostic report](demo/uv-diagnosis.md) walks through the evidence. Both figures are also available in a [two-page PDF](demo/uv-comparison.pdf).

### Reproduce the plots

Install the plotting dependencies with `python -m pip install -e '.[plot]'`. The repository includes the synthetic pass and standalone archive. Recreating the observed plots also requires the original candidate MS. Skip the first command if you already have the local model MS.

```bash
nearfield /path/to/candidate.ms demo/askap-pass.csv demo/askap-model.ms \
    --flux-jy 100 --time-steps 2
python examples/plot_uv.py --ms demo/askap-model.ms \
    --array demo/askap-visibility.npz --output demo
```

The script writes `uv-plane.png`, `uv-tracks.png` and the two-page `uv-comparison.pdf`. By default it highlights the longest observed projected baseline at the first shared epoch. Use `--baseline 1 2` to select antenna **names**, `--channel 143` for the coverage frequency and `--corr 0` for the correlation. Channel and correlation indices start at zero.

The amplitude maps use a short-scan approximation. Each channel's median unflagged magnitude is plotted at the baseline's time-median UV coordinates, scaled by frequency. The radial segments span the channel widths. Mirrored points are conjugates. The observed colour scale spans its 1st to 99th percentiles. The Jy model uses a square-root colour scale. The spectra use linear axes and include all unflagged values in the medians.

The track comparison uses the stored MS coordinates and the independent array projection. It matches antennas and epochs, reports the initial separation and shows displacement from each track's own starting point. The overview uses the MS for recorded baselines and the archive for the additional projected baselines. The plotter expects a single field and data description, a complete cross-baseline grid, and an archive with matching antenna order, pointing and a subset of the MS epochs.

## Image visibilities and run CLEAN

The imager combines channels using each sample's frequency to convert metres to wavelengths. It Fourier transforms the weighted complex visibilities to make a dirty image and the same sampling weights to make a unit-peak point-spread function (PSF). Högbom CLEAN then deconvolves the **image** by subtracting shifted PSFs at the strongest positive or negative residuals.

![Dirty and restored images of two point sources alongside the ASKAP point-spread function and CLEAN residual](docs/clean.png)

This check puts two stationary sources of 1.00 and 0.30 Jy on the archived ASKAP UV coverage. The upper panels share a Jy/beam scale. The lower right shows the much smaller residual in **mJy/beam**. The peak residual falls below 1 mJy/beam in 121 iterations. Reproduce the figure with `python -m examples.plot_clean` using the bundled archive and Matplotlib.

### From a Measurement Set

```python
from nearfield import image_ms

image = image_ms(
    "demo/askap-model.ms", column="NEARFIELD_DATA", corr=0,
    npix=256, cell_arcsec=2, niter=500, gain=0.1,
)
print(image.iterations, image.threshold, abs(image.residual).max())
image.write_fits("clean.fits")
```

Select `DATA` or `CORRECTED_DATA` to image an observed column. The MS is opened read-only. Choose one field, data description and parallel hand or Stokes I using `field_id`, `ddid` and the zero-based `corr` index. Use `channels=slice(100, 150)` to limit the band. The imager excludes autocorrelations, flagged samples and invalid or nonpositive weights. Natural weighting uses `WEIGHT_SPECTRUM` when available and otherwise `WEIGHT`.

### From a standalone simulation

```python
import numpy as np
from nearfield import image_visibilities

with np.load("demo/askap-visibility.npz") as data:
    image = image_visibilities(
        data["uvw_m"], data["frequency_hz"], data["vis_jy"],
        npix=256, cell_arcsec=2, threshold=0.05, niter=2000,
    )
    image.unit = "Jy"
    image.phase_centre_deg = tuple(data["phase_centre_deg"])
image.write_fits("pass.fits")
```

The same three keys are available directly from `simulate_array`. Pass optional `weights` and boolean `flags` broadcastable to the visibility shape. Pixels are indexed as `[north, east]` with the phase centre at `[npix // 2, npix // 2]`.

- **Stopping** uses the first of `niter` iterations or a peak at or below `threshold`. The threshold is in the dirty image's units per beam. The default is three times the scaled median absolute deviation of the dirty image, a heuristic that can stop immediately on diffuse signals. Use `niter=0` for a dirty image alone or a boolean `mask` to restrict component selection.
- **Restoration** convolves the signed component map with an elliptical Gaussian fitted to the central half-power lobe and adds the residual. Supply `beam_arcsec` for a circular FWHM if the fit is poorly constrained. The residual retains its dirty-beam scale.
- **Output** includes `restored`, `dirty`, `psf`, `model` and `residual` arrays. The FITS file stores the restored image in the primary HDU and the other four maps in named extensions. Existing files are protected by default.

This is a small-field, static-sky imager. It ignores the non-coplanar W term and reports the maximum omitted phase at the image corners in `max_w_phase_rad`. It assumes one continuum sky across the selected channels. CLEAN removes sidelobes under that assumption. A moving near-field source can remain defocused, and its restored peak need not equal its input flux.

## Phase and averaging

For each ordered pair \(p,q\), let \(R_p,R_q\) be the spherical source-to-antenna path lengths. In [CASA's UVW convention](https://casa.nrao.edu/Memos/CoordConvention.pdf), \(W=(P_p-P_q)\cdot\hat s_0\). The residual delay and instantaneous point-source visibility are

\[
\tau = (R_q-R_p-W)/c, \qquad V_{pq}(\nu) = I\exp(2\pi i\nu\tau).
\]

This produces the [positive CASA Fourier phase](https://codex-africanus.readthedocs.io/en/latest/rime-api.html) in the far-field limit. The MS path uses stored \(W\) at `TIME_CENTROID`. Use `--uvw-convention ant2-ant1` for input UVW computed with the opposite baseline, such as SCEPTer's ordered baselines. This changes the input UVW orientation and retains CASA output ordering.

- The default solves for emission time per antenna with constant Earth-fixed velocity during light travel and includes Earth rotation. `--instantaneous` uses the supplied positions at reception.
- An optional `--reference-distance-m D` multiplies flux by \(D^2/(R_p R_q)\). Use it when the supplied flux is normalized to a fixed distance. Leave it off for apparent fluxes already computed by a link model.
- A rectangular channel multiplies the response by \(\mathrm{sinc}(\Delta\nu\tau)\). Each sub-exposure of duration \(h\) contributes \(\mathrm{sinc}(\nu h\dot\tau)\) times its central phasor and channel response, using normalized sinc. Signed sidelobes are retained.
- The default is one linear fringe-rate segment per exposure. For rapid acceleration, long integrations or varying flux, increase `--time-steps` and compare complex results until stable. Pad the propagated time grid at both ends. `--no-time-average` and `--no-bandwidth-average` isolate each effect.

## Scope and checks

The [MSv2](https://casacore.github.io/casacore-notes/229.html) path supports UTC centroids, ITRF antenna positions, topocentric channel frequencies and multiple data descriptions. Time averaging assumes fixed J2000 or ICRS fields and approximates the change of UVW during each exposure by Earth rotation. Correlations I, XX, YY, RR and LL receive Stokes I. Q, U, V and cross-hands receive zero. Each emitter is an independent, unpolarized point source. Beam patterns, transmitter spectral structure, ionosphere, receiver gains and noise are outside this model. Absolute phase depends on the trajectory and the correlator delay model.

Run `python -m pytest -q` with python-casacore installed. Tests cover spherical curvature, baseline reversal, closure, retarded paths, time and bandwidth decorrelation, SCEPTer frame conversion, mixed spectral windows and flag-preserving injection. Imaging tests compare the FFT with a direct Fourier sum and check point-source positions, flux recovery, mask boundaries, weighting and FITS coordinates. MS tests skip when casacore is absent.

## License

This software is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).
