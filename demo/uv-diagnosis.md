# ASKAP beam 32 • Baseline 15–22

## Why the two tracks begin 32.95 m apart

The [track plot](uv-tracks.png) compares two sets of coordinates. The Measurement Set (MS) contains the UVW values written by CRACO. The standalone array simulation calculated its own UVW from the MS timestamps, antenna positions and field direction. **The cutout timestamps omit approximately 267 seconds of scan time.** Earth rotation during that interval explains most of the difference. The standalone projection's definition of the tangent axes explains most of the rest.

| First sample, metres | U | V | W |
| --- | ---: | ---: | ---: |
| Stored MS | 537.32932 | −1560.30549 | 193.46930 |
| Standalone archive | 568.28364 | −1549.00822 | 195.17469 |
| Standalone minus stored | +30.95432 | +11.29727 | +1.70539 |

The quoted 32.95146 m is the length of the difference in **U and V only**. Antennas 15 and 22 are table rows 14 and 21. I verified that the antenna coordinates match the archive and that all 92,736 MS rows preserve the original UVFITS baseline IDs, dates within 50 µs, and UVW coordinates after converting seconds to metres.

### Timing evidence

The original `candidate.uvfits` records `IBLKSTRT=2414`, `VISNT=8`, `SMPSTRT=19312` and `INTTIM=0.013824` s. Its first group date matches `TSTART` to within the rounding of the Julian Date. But the first saved sample is **19,312 × 13.824 ms = 266.969088 s** into the scan. This is independently supported by the trigger. `CNTOTALS=19513` places it 201 samples into the cutout, and `CNMJD` places it 269.744255 s after `TSTART`.

The local CRACO writer uses the original block index to retrieve UVW, but starts the output file's date counter at zero. It adds one raw integration of 3.456 ms to the scan origin for `TSTART`. The FITS history specifies four raw integrations per saved visibility. UVW is held fixed for each group of eight saved integrations and evaluated at its block midpoint. The table gives the resulting times for 2026-10-23.

| Event | UTC | Relative to header TSTART |
| --- | --- | ---: |
| First recorded MS centroid | 07:10:45.726 | approximately 0 s |
| Inferred first cutout sample start | 07:15:12.692 | +266.965632 s |
| Inferred first visibility centre | 07:15:12.699 | +266.972544 s |
| Inferred first UVW block midpoint | 07:15:12.747 | +267.020928 s |

The last three times assume the frame origin represents the start of the block. A real satellite ephemeris should be evaluated at the actual exposure times. The UVW block midpoint is a separate epoch. These offsets are specific to this cutout. For a real observation, verify the time reference against scan metadata before associating a predicted satellite with the data.

Local source evidence in `~/Documents/scepter-dev/craco-python/src/craco/` includes `cutout_buffer.py` lines 219–243 and 262–270, `uvfitsfile_sink.py` lines 212–218, 311–358 and 403–444, `vissource.py` lines 272–297, and `candidate_writer.py` lines 242–248 and 272–278. The local checkout explains the observed header and row pattern. Its exact version at the telescope is unconfirmed.

### Independent projection check

The [standalone implementation](../nearfield/array.py) transforms the pointing into ITRS and defines east relative to the terrestrial pole. The stored UVW is labelled J2000. To test the effect, the diagnostic offsets the catalogue direction by ±10⁻⁵ rad along celestial east and north before transforming to ITRS. Centred differences give the change in apparent geometric path per unit angular offset. Normalizing the derivatives tests orientation alone. Retaining their lengths also includes the local angular scale of about 1.000042. This follows the principle of [DiFX celestial baseline coordinates](https://difx.readthedocs.io/en/latest/sources/difx_conventions.html) and [delay-based UV calculations](https://difx.readthedocs.io/en/latest/sources/difx_programs.html#calcif2).

| Cumulative calculation | First 15–22 UV error | Median UV error across all pairs and blocks |
| --- | ---: | ---: |
| Original timestamp and standalone projection | 32.95146 m | 9.14238 m |
| Reconstructed block midpoint | 1.79186 m | 0.47375 m |
| Celestial tangent orientation, normalized | 72.84 mm | 24.78 mm |
| Celestial tangent derivatives with angular scale | **5.51 mm** | **6.51 mm** |

All four calculations use the same physical antenna positions. The full test uses 276 baselines × 42 distinct UVW blocks, one sample per block. The maximum final UV residual is 23.01 mm. Net 15–22 motion over those blocks is 0.529193 m stored and 0.529199 m reconstructed. The first W discrepancy falls from +1.70539 m to −1.24 mm on timing alone. The original beam's CALC11 polynomial was unavailable, so the remaining millimetres cannot be assigned to a specific effect.

## What the spectrum panels show

In the [UV-plane plot](uv-plane.png), both visibility columns use the **same stored MS coordinates**. For baseline 15–22 the [plotting script](../examples/plot_uv.py) computes the magnitude of each complex XX visibility and takes its median over unflagged integrations separately for each 1 MHz channel. The circles mark the high-frequency end of the selected radial segment and its conjugate. The plotted spectra span the entire segment.

The upper curve is observed `DATA`. The UVFITS header says `BUNIT=UNCALIB`. Its peak at 976.991 MHz is in native units and its origin is undetermined. The lower curve is the simulated source alone, `NEARFIELD_DATA`, in Jy. It starts with a flat apparent 100 Jy source. The two curves cannot be compared on an absolute flux scale.

Rerunning the [model](../nearfield/model.py) for the original demo gives these time-median amplitudes at 1001.991 MHz.

| Time averaging | Channel averaging | Median amplitude |
| --- | --- | ---: |
| Off | Off | 100.000 Jy |
| Off | On | 44.839 Jy |
| On | Off | 0.030 Jy |
| On | On | 0.025 Jy |

The median absolute residual delay rate is approximately 72.17 ns/s. Near 1002 MHz the phase wraps once during 13.824 ms, nearly cancelling the complex signal as the correlator integrates. This produces the model's dip even though the source spectrum is flat. With channel averaging alone the median amplitude is constant across the band because every channel has the same width. The diagnostic reproduces the existing synthetic signal at its original demo epochs, without retiming it.

## Repeat the check

From the project root, run the following read-only diagnostic. It needs the original UVFITS plus the demo MS, NPZ and CSV. It leaves all timestamps, coordinates and visibilities unchanged.

```bash
.conda/bin/python -m examples.diagnose_craco "$HOME/Documents/scepter-dev/craco_sat/candidate.uvfits"
```
