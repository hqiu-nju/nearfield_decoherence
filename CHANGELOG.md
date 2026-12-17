# Release notes

## 0.1.0

This first release of `nearfield-vis` supports near-field visibility simulation, trajectory fitting and imaging for radio interferometers.

- Simulate Stokes I visibilities from Earth-fixed or orbital trajectories, with light travel time, time and bandwidth averaging, and optional frequency limits.
- Inject a simulated signal into a copy of a Measurement Set, focus on a predicted trajectory and restore the original phase reference using saved delays.
- Fit a 3D position correction across integrations with `fit_nearfield`. The result includes the corrected track, model phases, slant ranges and coherent signal-to-noise.
- Make dirty and CLEAN images, export FITS files and exclude a frequency range during imaging without changing the input flags.
- Reproduce the [ASKAP examples](README.md#example-simulation-with-askap), including 50 MHz satellite emission, channel flagging and the expected loss of sensitivity.

### Requirements and scope

Python 3.10 or later is required. Install the `ms` extra for Measurement Sets and the `demo` extra for plotting. The repository includes the synthetic ASKAP data and example scripts separately from the Python package.

The position fit assumes a constant Earth-fixed offset and preserves the predicted velocity. Use a short observing interval and check for competing phase peaks. The imaging examples use a noiseless sky. Their thermal-noise estimates assume independent, equally weighted samples with equal noise.
