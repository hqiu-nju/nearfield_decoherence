"""Image the synthetic ASKAP demo directly from NumPy arrays.

Each part has seven UVW blocks of eight integrations each. The far-field
sky repeats exactly inside a block, so a singleton time axis is sufficient.
The near-field source changes at every integration. No observed samples,
telescope history or local MS paths are exported.
"""

import argparse
from pathlib import Path

import numpy as np

from nearfield import image_visibility_chunks, load_tracks, simulate_rows
from nearfield.ms import _tables

from .askap_injection import SATELLITE_BAND_HZ, satellite_channels
from .uv_subtraction import UVSubtraction, plot_subtraction

PARTS = 6
SHAPE = (7, 8, 276, 288)  # block, integration, baseline, channel
ROWS = int(np.prod(SHAPE[:-1]))
SUBTABLES = (
    "ANTENNA",
    "DATA_DESCRIPTION",
    "FEED",
    "FIELD",
    "POLARIZATION",
    "SPECTRAL_WINDOW",
)


def _archived_satellite(data):
    """Keep the original in-band flux and leave the broadband archive intact."""
    return np.where(satellite_channels(data["frequency_hz"]), data["nearfield_jy"], 0)


def _satellite(data, tracks, time_steps):
    if tracks is None:
        return _archived_satellite(data)
    # Use exactly the stored far-field tracking grid, just as simulate_ms does.
    times = data["time_s"]
    vis = simulate_rows(
        data["itrf_m"],
        tracks,
        time_s=times.ravel(),
        antenna1=data["antenna1"].ravel(),
        antenna2=data["antenna2"].ravel(),
        uvw_m=data["uvw_m"].reshape(-1, 3),
        frequency_hz=data["frequency_hz"],
        emission_band_hz=SATELLITE_BAND_HZ,
        channel_width_hz=data["channel_width_hz"],
        exposure_s=data["exposure_s"].ravel(),
        declination_rad=np.deg2rad(data["phase_centre_deg"][1]),
        time_steps=time_steps,
    )
    # Preserve double precision when adding a faint sky to a very bright pass.
    return vis.reshape(*times.shape, -1)


def _parts(paths, centre, freq, product, tracks, time_steps, *, subtraction=None):
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if not (
                np.array_equal(data["frequency_hz"], freq)
                and np.array_equal(data["phase_centre_deg"], centre)
            ):
                raise ValueError(
                    f"Inconsistent frequency grid or phase centre in {path}"
                )
            flags = data["flags"]
            uvw = data["uvw_m"]
            weights = data["weights"]
            if (
                flags.shape != uvw.shape[:-1] + (len(freq),)
                or uvw.shape[-1] != 3
                or flags.shape != weights.shape
            ):
                raise ValueError(f"Inconsistent sample shapes in {path}")
            if product == "nearfield":
                vis = _satellite(data, tracks, time_steps)
            else:
                vis = np.broadcast_to(data["farfield_jy"], flags.shape)
                if product in ("injected", "flagged"):
                    sky = vis
                    satellite = _satellite(data, tracks, time_steps)
                    if satellite.shape != flags.shape:
                        raise ValueError(f"Inconsistent satellite shape in {path}")
                    vis = sky + np.where(flags, 0, satellite)
                    if product == "flagged":
                        flags = flags | satellite_channels(freq)
                    elif subtraction is not None:
                        subtraction.add(data, uvw, weights, flags, sky, satellite, vis)
            if vis.shape != flags.shape:
                raise ValueError(f"Inconsistent visibility shape in {path}")
            yield (
                uvw.reshape(-1, 3),
                vis.reshape(-1, len(freq)),
                weights.reshape(-1, len(freq)),
                flags.reshape(-1, len(freq)),
            )


def _batches(parts, freq):
    # Keep the same summation order as the MS imager, including batches that
    # span two files. Only the final partial batch needs to carry over.
    step = min(4096, max(1, 1_200_000 // len(freq)))
    tail = None
    for arrays in parts:
        if tail is not None:
            arrays = tuple(np.concatenate((a, b)) for a, b in zip(tail, arrays))
        stop = len(arrays[0]) // step * step
        for start in range(0, stop, step):
            uvw, vis, weights, flags = (a[start : start + step] for a in arrays)
            yield uvw, freq, vis, weights, flags
        tail = tuple(a[stop:].copy() for a in arrays) if stop < len(arrays[0]) else None
    if tail is not None:
        uvw, vis, weights, flags = tail
        yield uvw, freq, vis, weights, flags


def image_npz(source, output, *, tracks=None, time_steps=2, uv_only=False, setup=None):
    """Compare the complex UV samples and optionally image all six parts."""
    from .askap_injection import CLEAN, GRID, plot_comparison, write_comparison

    paths = [Path(source) / f"part-{i:02d}.npz" for i in range(PARTS)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing ASKAP data part: {path}")
    with np.load(paths[0], allow_pickle=False) as data:
        centre, freq = data["phase_centre_deg"], data["frequency_hz"]

    subtraction = UVSubtraction(freq)

    def parts(product):
        return _parts(
            paths, centre, freq, product, tracks, time_steps, subtraction=subtraction
        )

    def image(product, **options):
        print(f"Imaging {product} from NPZ", flush=True)
        result = image_visibility_chunks(
            _batches(parts(product), freq), **GRID, **options
        )
        result.unit = "Jy"
        result.phase_centre_deg = tuple(centre)
        result.frame = "J2000"
        return result

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if uv_only:
        for _ in parts("injected"):
            pass
    else:
        before = image("farfield", **CLEAN)
        after = image("injected", **CLEAN)
        added = image("nearfield", niter=0)
        flagged = image("flagged", **CLEAN)
    output.mkdir(parents=True)
    plot_options = {} if setup is None else {"setup": setup}
    plot_subtraction(subtraction, output / "uv-subtraction.png", **plot_options)
    print(f"Wrote {output / 'uv-subtraction.png'}")
    if uv_only:
        return
    write_comparison(before, after, added, flagged, output)
    plot_comparison(output, **plot_options)
    print(f"Wrote FITS images and {output / 'comparison.png'}")
    return before, after


def _setup(ms):
    """Keep the measurement grid and instrument metadata, never the MS history."""
    ct = _tables()
    setup = {}
    for name in SUBTABLES:
        with ct.table(ms.getkeyword(name), ack=False) as sub:
            for col in sub.colnames():
                values = sub.getcol(col)
                if isinstance(values, dict):  # casacore string arrays
                    values = np.array(values["array"]).reshape(values["shape"])
                if name == "FIELD" and col == "NAME":
                    values = ["Synthetic ASKAP field"]
                if name == "FIELD" and col == "SOURCE_ID":
                    values = [-1]
                setup[f"{name}__{col}"] = np.asarray(values)
    for name, values in ms.getcolkeyword("DATA", "FARFIELD_SKY").items():
        setup[f"sky_{name}"] = values
    for col in (
        "WEIGHT",
        "SIGMA",
        "SCAN_NUMBER",
        "ARRAY_ID",
        "DATA_DESC_ID",
        "FEED1",
        "FEED2",
        "FIELD_ID",
        "OBSERVATION_ID",
        "PROCESSOR_ID",
        "STATE_ID",
        "FLAG_ROW",
        "INTERVAL",
    ):
        setup[f"MAIN__{col}"] = ms.getcol(col)
    return setup


def pack(source, output):
    """Export only the two synthetic MSs produced by examples.askap_injection."""
    ct = _tables()
    with (
        ct.table(str(source / "farfield.ms"), ack=False) as far,
        ct.table(str(source / "injected.ms"), ack=False) as mixed,
    ):
        if far.nrows() != PARTS * ROWS or mixed.nrows() != far.nrows():
            raise ValueError("Expected the full 92,736-row ASKAP demo")
        setup = _setup(far)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "setup.npz").open("xb") as f:
            np.savez_compressed(f, **setup)
        for part in range(PARTS):
            start = part * ROWS

            def column(name, ms=far):
                return ms.getcol(name, start, ROWS)

            def repeated(values, axis):
                first = np.take(values, [0], axis=axis)
                if not np.all(first == values):
                    raise ValueError("Unexpected variation within the ASKAP grid")
                return first

            sky = repeated(column("DATA").reshape(SHAPE), 1)
            near = column("NEARFIELD_DATA", mixed).reshape(SHAPE)
            flags = column("FLAG").reshape(SHAPE)
            flags |= column("FLAG_ROW").reshape(*SHAPE[:-1], 1)
            np.testing.assert_array_equal(
                column("DATA", mixed).reshape(SHAPE), sky + np.where(flags, 0, near)
            )
            np.testing.assert_array_equal(column("TIME_CENTROID"), column("TIME"))
            path = output / f"part-{part:02d}.npz"
            with path.open("xb") as f:
                np.savez_compressed(
                    f,
                    farfield_jy=sky,
                    nearfield_jy=near,
                    uvw_m=column("UVW").reshape(*SHAPE[:-1], 3),
                    time_s=column("TIME_CENTROID").reshape(SHAPE[:-1]),
                    exposure_s=column("EXPOSURE").reshape(SHAPE[:-1]),
                    antenna1=column("ANTENNA1").reshape(SHAPE[:-1]),
                    antenna2=column("ANTENNA2").reshape(SHAPE[:-1]),
                    frequency_hz=setup["SPECTRAL_WINDOW__CHAN_FREQ"][0],
                    channel_width_hz=setup["SPECTRAL_WINDOW__CHAN_WIDTH"][0],
                    phase_centre_deg=np.rad2deg(setup["FIELD__PHASE_DIR"][0, 0]),
                    itrf_m=setup["ANTENNA__POSITION"],
                    flags=flags,
                    weights=column("WEIGHT_SPECTRUM").reshape(SHAPE),
                )
            print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def _write_setup(ms, setup):
    ct = _tables()
    ms.addrows(ROWS * PARTS)
    ms.putcolkeyword("UVW", "MEASINFO", {"type": "uvw", "Ref": "J2000"})
    ms.putcolkeyword(
        "DATA",
        "FARFIELD_SKY",
        {key[4:]: setup[key] for key in setup if key.startswith("sky_")},
    )
    for key in setup:
        if key.startswith("MAIN__"):
            ms.putcol(key[6:], setup[key])
    for name in SUBTABLES:
        with ct.table(ms.getkeyword(name), readonly=False, ack=False) as sub:
            sub.addrows(len(setup[f"{name}__{sub.colnames()[0]}"]))
            for col in sub.colnames():
                values = setup[f"{name}__{col}"]
                if values.dtype.kind == "U":
                    for i, value in enumerate(values.tolist()):
                        sub.putcell(col, i, value)
                else:
                    sub.putcol(col, values)
    with ct.table(ms.getkeyword("OBSERVATION"), readonly=False, ack=False) as obs:
        obs.addrows(1)
        obs.putcell("TELESCOPE_NAME", 0, "ASKAP")
        obs.putcell("OBSERVER", 0, "Simulation")
        obs.putcell("PROJECT", 0, "Synthetic two-source demo")
        obs.putcell("FLAG_ROW", 0, False)
        obs.putcell("LOG", 0, [])
        obs.putcell("SCHEDULE", 0, [])


def restore(source, output):
    """Build the sky and 50 MHz injection MSs from the archived arrays."""
    ct = _tables()
    far, mixed = output / "farfield.ms", output / "injected.ms"
    output.mkdir(parents=True, exist_ok=False)
    for target in (far, mixed):
        columns = [ct.makearrcoldesc("WEIGHT_SPECTRUM", 0.0, ndim=2, valuetype="float")]
        for name in ["DATA"] if target == far else ["DATA", "NEARFIELD_DATA"]:
            columns.append(
                ct.makearrcoldesc(
                    name,
                    0j,
                    ndim=2,
                    valuetype="complex",
                    keywords={"QuantumUnits": ["Jy"]},
                )
            )
        with ct.default_ms(str(target), ct.maketabdesc(columns)) as ms:
            with np.load(source / "setup.npz", allow_pickle=False) as setup:
                _write_setup(ms, setup)
            for part in range(PARTS):
                with np.load(source / f"part-{part:02d}.npz", allow_pickle=False) as d:
                    start = part * ROWS
                    ms.putcol("UVW", d["uvw_m"].reshape(ROWS, 3), start, ROWS)
                    for col, key in [
                        ("TIME_CENTROID", "time_s"),
                        ("TIME", "time_s"),
                        ("EXPOSURE", "exposure_s"),
                        ("ANTENNA1", "antenna1"),
                        ("ANTENNA2", "antenna2"),
                    ]:
                        ms.putcol(col, d[key].ravel(), start, ROWS)
                    flags = d["flags"]
                    sky = np.broadcast_to(d["farfield_jy"], SHAPE)
                    if target == mixed:
                        near = _archived_satellite(d)
                        sky = sky + np.where(flags, 0, near)
                        ms.putcol(
                            "NEARFIELD_DATA", near.reshape(ROWS, -1, 1), start, ROWS
                        )
                    for name, values in [
                        ("DATA", sky),
                        ("FLAG", flags),
                        ("WEIGHT_SPECTRUM", d["weights"]),
                    ]:
                        ms.putcol(name, values.reshape(ROWS, -1, 1), start, ROWS)
            with ct.table(
                ms.getkeyword("OBSERVATION"), readonly=False, ack=False
            ) as obs:
                obs.putcell(
                    "TIME_RANGE",
                    0,
                    np.array(
                        [ms.getcell("TIME", 0), ms.getcell("TIME", ms.nrows() - 1)]
                    ),
                )
            ms.flush(recursive=True)
        print(f"Wrote {target}", flush=True)
    return far, mixed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("demo/askap-reference"))
    parser.add_argument("--output", type=Path, help="New directory for the products")
    parser.add_argument(
        "--track", type=Path, help="Simulate a replacement pass on the NPZ grid"
    )
    parser.add_argument(
        "--observer",
        type=float,
        nargs=3,
        metavar=("LON_DEG", "LAT_DEG", "HEIGHT_KM"),
        help="Propagation site for a SCEPTer look-angle track",
    )
    parser.add_argument("--scepter-frame", choices=("cysgp4", "wgs84"))
    parser.add_argument(
        "--flux-jy", type=float, help="Default flux for --track (100 Jy)"
    )
    parser.add_argument(
        "--time-steps", type=int, help="Segments per integration for --track (2)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--uv-only",
        action="store_true",
        help="Plot the visibility subtraction without gridding or CLEAN",
    )
    mode.add_argument(
        "--ms-only",
        action="store_true",
        help="Export sky and 50 MHz injection Measurement Sets instead of imaging",
    )
    args = parser.parse_args(argv)
    default = "demo/askap-uv" if args.uv_only else "demo/askap-npz"
    output = args.output or Path("demo/askap-injection" if args.ms_only else default)
    if output.exists():
        parser.error("Choose a new output directory")
    if args.ms_only and args.track is not None:
        parser.error(
            "--ms-only restores the archived pass and cannot be used with --track"
        )
    if args.track is None and any(
        option is not None
        for option in (args.flux_jy, args.time_steps, args.observer, args.scepter_frame)
    ):
        parser.error("Trajectory options require --track")
    if args.time_steps is not None and args.time_steps < 1:
        parser.error("--time-steps must be positive")
    try:
        if args.ms_only:
            restore(args.input, output)
        else:
            tracks = None
            if args.track is not None:
                tracks = load_tracks(
                    args.track,
                    flux_jy=100 if args.flux_jy is None else args.flux_jy,
                    observer=args.observer,
                    scepter_frame=args.scepter_frame or "cysgp4",
                )
            image_npz(
                args.input,
                output,
                tracks=tracks,
                time_steps=args.time_steps or 2,
                uv_only=args.uv_only,
            )
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
