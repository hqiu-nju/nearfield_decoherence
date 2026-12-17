"""Fit a displaced prediction to eight noisy integrations of the ASKAP pass."""

import argparse
from pathlib import Path

import numpy as np

from nearfield import Track, fit_nearfield, load_tracks

from .askap_injection import satellite_channels


def load_example():
    """Return the known and predicted tracks and a reproducible noisy observation."""
    (truth,) = load_tracks("demo/askap-pass.csv")
    bias = np.array([-3400, 7300, -4030])
    predicted = Track("prediction", truth.time_s, truth.itrf_m + bias)

    # Fit only the 50 emission channels. The archive contains a noiseless
    # 100 Jy pass, so add independent noise to both components in Jy.
    rng = np.random.default_rng(42)
    sigma = 20.0
    with np.load("demo/askap-reference/part-00.npz") as data:
        xyz = data["itrf_m"]
        times = data["time_s"][0].ravel()
        channels = satellite_channels(data["frequency_hz"])
        vis = data["nearfield_jy"][0][..., channels].reshape(len(times), -1)
        noise = sigma * (rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape))
        flags = data["flags"][0][..., channels].reshape(vis.shape)
        rows = {
            "time_s": times,
            "antenna1": data["antenna1"][0].ravel(),
            "antenna2": data["antenna2"][0].ravel(),
            "uvw_m": data["uvw_m"][0].reshape(-1, 3),
            "frequency_hz": data["frequency_hz"][channels],
            "channel_width_hz": data["channel_width_hz"][channels],
            "exposure_s": data["exposure_s"][0].ravel(),
            "declination_rad": np.deg2rad(data["phase_centre_deg"][1]),
            "time_steps": 2,
        }
    return truth, predicted, xyz, vis + noise, sigma, flags, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write diagnostic figures here")
    args = parser.parse_args()

    truth, predicted, xyz, vis, sigma, flags, rows = load_example()
    fit = fit_nearfield(
        xyz,
        predicted,
        vis,
        search_half_width_m=(80, 80, 30_000),
        weights=1 / sigma**2,
        flags=flags,
        **rows,
    )
    actual = np.linalg.norm(truth.at(fit.time_s)[0] - xyz.mean(axis=0), axis=1)
    print(f"Coherent S/N increased from {fit.initial_snr:.2f} to {fit.snr:.2f}")
    print("Fitted ITRF correction (m)", fit.offset_m.round(2))
    print("Injected ITRF correction (m)", truth.itrf_m[0] - predicted.itrf_m[0])
    print("Seconds    Range (km)    Error (m)")
    for t, distance, error in zip(
        fit.time_s - fit.time_s[0], fit.distance_m, fit.distance_m - actual
    ):
        print(f"{t:7.4f}    {distance / 1000:10.5f}    {error:9.2f}")

    if args.output:
        from .plot_fit import plot_fit

        plot_fit(args.output, predicted, fit, actual, xyz, vis, sigma, flags, rows)
        print(f"Wrote diagnostic figures in {args.output}")


if __name__ == "__main__":
    main()
