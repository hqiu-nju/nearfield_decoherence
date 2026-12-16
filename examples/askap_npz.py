"""Pack or restore the synthetic ASKAP demo using ordinary NumPy arrays.

Each part has seven UVW blocks of eight integrations each. The far-field
sky repeats exactly inside a block, so a singleton time axis is sufficient.
The near-field source changes at every integration. No observed samples,
telescope history or local MS paths are exported.
"""

import argparse
from pathlib import Path

import numpy as np

from nearfield.ms import _tables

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
    """Reconstruct both MSs from the archived arrays without resimulating."""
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
                        near = d["nearfield_jy"]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("demo/askap-reference"))
    parser.add_argument("--output", type=Path, default=Path("demo/askap-injection"))
    parser.add_argument(
        "--ms-only", action="store_true", help="Skip imaging and plotting"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    far, mixed = restore(args.input, args.output)
    if not args.ms_only:
        from .askap_injection import image_pair, plot_comparison

        image_pair(far, mixed, args.output)
        plot_comparison(args.output)


if __name__ == "__main__":
    main()
