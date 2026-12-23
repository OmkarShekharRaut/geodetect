"""Run the whole pipeline with one command: GeoTIFF in, GeoJSON out."""

import argparse
import json
import sys
import time
from pathlib import Path

import psutil
import rasterio
from rasterio.errors import RasterioError
from rasterio.windows import Window

from geodetect.detect import DEFAULT_CONFIDENCE, VehicleDetector
from geodetect.georef import georeference, write_geojson
from geodetect.measure import add_measurements
from geodetect.merge import merge_detections, to_image_pixels
from geodetect.tiling import (
    DEFAULT_GSD_M,
    DEFAULT_OVERLAP_M,
    DEFAULT_TILE_SIZE,
    iter_tiles,
    plan_windows,
)

# 1 cm for sizes and about 1 cm for positions; more digits would imply false precision.
DECIMALS = {"confidence": 3, "length_m": 2, "width_m": 2, "area_m2": 2, "lon": 7, "lat": 7}


def peak_memory_mb() -> float:
    """Return the most memory this process has used so far, in MB."""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 1e6
    import resource  # not available on Windows

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak * 1024 / 1e6


def run_pipeline(
    image: str | Path,
    output: str | Path,
    weights: str | Path,
    target_gsd: float = DEFAULT_GSD_M,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap_m: float = DEFAULT_OVERLAP_M,
    confidence: float = DEFAULT_CONFIDENCE,
    region: Window | None = None,
) -> dict:
    """Write the vehicles to ``output`` and return a summary of the run.

    The summary is also saved next to the output as ``<name>.summary.json``, so
    any number we quote can be traced to the settings that produced it.
    """
    start = time.perf_counter()
    tiling = (target_gsd, tile_size, overlap_m, region)
    with rasterio.open(image) as src:  # fail on a bad image before loading the model
        tile_count = len(plan_windows(src, *tiling))
    detector = VehicleDetector(weights, confidence)
    loaded = time.perf_counter()

    raw = []
    for number, tile in enumerate(iter_tiles(image, *tiling), start=1):
        raw += to_image_pixels(detector.detect(tile.image), tile)
        print(f"\rTile {number}/{tile_count}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    detected = time.perf_counter()

    vehicles = add_measurements(georeference(merge_detections(raw), image)).round(DECIMALS)
    write_geojson(vehicles, output)
    finished = time.perf_counter()

    summary = {
        "image": str(image),
        "weights": str(weights),
        "target_gsd_m": target_gsd,
        "tile_size_px": tile_size,
        "overlap_m": overlap_m,
        "confidence": confidence,
        "region_px": list(region.flatten()) if region else None,
        "tiles": tile_count,
        "raw_detections": len(raw),
        "vehicles": len(vehicles),
        "vehicles_by_label": vehicles["label"].value_counts().to_dict(),
        "possibly_cut_off": int(vehicles["touches_edge"].sum()),
        "seconds": {
            "load_model": round(loaded - start, 2),
            "read_and_detect": round(detected - loaded, 2),
            "merge_measure_export": round(finished - detected, 2),
            "total": round(finished - start, 2),
        },
        "peak_memory_mb": round(peak_memory_mb()),
    }
    Path(output).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def fraction(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geodetect",
        description="Detect vehicles in a GeoTIFF and write them to GeoJSON with real-world sizes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", type=Path, help="input GeoTIFF")
    parser.add_argument(
        "-o", "--output", type=Path, help="output GeoJSON (if not set: outputs/<image name>.geojson)"
    )
    parser.add_argument("--weights", type=Path, default="yolov8n-obb.pt", help="YOLO-OBB weights")
    parser.add_argument("--gsd", type=float, default=DEFAULT_GSD_M, help="metres per pixel to detect at")
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE, help="tile size in pixels")
    parser.add_argument(
        "--overlap", type=float, default=DEFAULT_OVERLAP_M,
        help="tile overlap in metres; keep it above the longest vehicle",
    )
    parser.add_argument("--conf", type=fraction, default=DEFAULT_CONFIDENCE, help="minimum confidence")
    parser.add_argument(
        "--region", type=int, nargs=4, metavar=("COL", "ROW", "WIDTH", "HEIGHT"),
        help="only process this window, in source pixels",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = args.output or Path("outputs") / f"{args.image.stem}.geojson"
    try:
        summary = run_pipeline(
            args.image, output, args.weights, args.gsd, args.tile_size, args.overlap, args.conf,
            Window(*args.region) if args.region else None,
        )
    except (OSError, ValueError, RasterioError) as error:
        # Expected problems, such as a wrong path, get a message rather than a traceback.
        print(f"geodetect: error: {error}", file=sys.stderr)
        return 1

    print(f"{summary['vehicles']} vehicles written to {output}")
    print(f"{summary['seconds']['total']} s, peak memory {summary['peak_memory_mb']} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
