"""Apply or undo a geometric phase correction in a new Measurement Set."""

import argparse
from pathlib import Path

from .ms import rephase_ms
from .tracks import load_tracks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--to", choices=("near", "far"), required=True)
    parser.add_argument("--column", help="input column (near: DATA, far: FOCUSED_DATA)")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--track", type=Path, help="one source, CSV or NPZ")
    model.add_argument(
        "--delay-column", help="seconds per row (default NEARFIELD_DELAY)"
    )
    parser.add_argument("--observer", type=float, nargs=3, metavar=("LON", "LAT", "KM"))
    parser.add_argument(
        "--scepter-frame", choices=("cysgp4", "wgs84"), default="cysgp4"
    )
    parser.add_argument("--instantaneous", action="store_true")
    parser.add_argument(
        "--uvw-convention", choices=("casa", "ant2-ant1"), default="casa"
    )
    parser.add_argument(
        "--time-offset-s",
        type=float,
        default=0.0,
        help="seconds added to track lookup times only",
    )
    parser.add_argument("--chunk-rows", type=int, default=1024)
    args = parser.parse_args(argv)
    try:
        track = None
        if args.track is not None:
            tracks = load_tracks(
                args.track, observer=args.observer, scepter_frame=args.scepter_frame
            )
            if len(tracks) != 1:
                parser.error("Rephasing requires exactly one source")
            track = tracks[0]
        path = rephase_ms(
            args.template,
            args.output,
            to=args.to,
            column=args.column,
            track=track,
            delay_column=args.delay_column,
            light_time=not args.instantaneous,
            uvw_convention=args.uvw_convention,
            time_offset_s=args.time_offset_s,
            chunk_rows=args.chunk_rows,
        )
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    target = "FOCUSED_DATA" if args.to == "near" else "FARFIELD_DATA"
    print(f"Wrote {target} in {path}")


if __name__ == "__main__":
    main()
