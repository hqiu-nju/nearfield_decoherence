"""Command-line interface for model generation and injection."""

import argparse
from pathlib import Path

from .ms import MODEL, simulate_ms
from .tracks import load_tracks


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="nearfield",
        description=f"Simulate sources in a new copy of an MS. Always write {MODEL} in Jy.",
    )
    parser.add_argument("template", type=Path, help="input Measurement Set (read only)")
    parser.add_argument("tracks", type=Path, help="SCEPTer CSV, ITRF CSV or TEME NPZ")
    parser.add_argument("output", type=Path, help="new Measurement Set path")
    parser.add_argument(
        "--add-to",
        choices=["DATA", "CORRECTED_DATA"],
        help="also add to unflagged samples of this column in the copy",
    )
    parser.add_argument(
        "--flux-jy",
        type=float,
        default=1.0,
        help="Stokes I per source when absent from file (default 1 Jy)",
    )
    parser.add_argument(
        "--observer",
        type=float,
        nargs=3,
        metavar=("LON_DEG", "LAT_DEG", "HEIGHT_KM"),
        help="original propagation site, required for SCEPTer look angles",
    )
    parser.add_argument(
        "--scepter-frame",
        choices=["cysgp4", "wgs84"],
        default="cysgp4",
        help="look-angle geometry (default cysgp4)",
    )
    parser.add_argument(
        "--emission-band-hz",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="emit only in channels with LOW <= centre frequency < HIGH (Hz)",
    )
    parser.add_argument(
        "--min-elevation-deg",
        type=float,
        help="mask sources below this elevation at the array centroid",
    )
    parser.add_argument(
        "--reference-distance-m",
        type=float,
        help="flux is specified at this distance. Apply spherical spreading",
    )
    parser.add_argument(
        "--uvw-convention",
        choices=["casa", "ant2-ant1"],
        default="casa",
        help="stored UVW orientation (default casa = ant1-ant2)",
    )
    parser.add_argument(
        "--instantaneous",
        action="store_true",
        help="use source positions at reception without light-time correction",
    )
    parser.add_argument(
        "--no-bandwidth-average", action="store_true", help="use channel centres only"
    )
    parser.add_argument(
        "--no-time-average", action="store_true", help="use exposure centroids only"
    )
    parser.add_argument(
        "--time-steps",
        type=int,
        default=1,
        help="linear fringe-rate segments per integration (default 1)",
    )
    parser.add_argument(
        "--chunk-rows", type=int, default=1024, help="MS rows per chunk (default 1024)"
    )
    args = parser.parse_args(argv)
    try:
        sources = load_tracks(
            args.tracks,
            observer=args.observer,
            flux_jy=args.flux_jy,
            scepter_frame=args.scepter_frame,
        )
        path = simulate_ms(
            args.template,
            args.output,
            sources,
            add_to=args.add_to,
            emission_band_hz=args.emission_band_hz,
            time_average=not args.no_time_average,
            bandwidth_average=not args.no_bandwidth_average,
            time_steps=args.time_steps,
            light_time=not args.instantaneous,
            min_elevation_deg=args.min_elevation_deg,
            reference_distance_m=args.reference_distance_m,
            uvw_convention=args.uvw_convention,
            chunk_rows=args.chunk_rows,
        )
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    detail = f" and added to unflagged {args.add_to}" if args.add_to else ""
    print(f"Simulated {len(sources)} source(s) in {path}. Wrote {MODEL}{detail}.")
