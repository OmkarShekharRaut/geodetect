"""Read a GeoTIFF as overlapping tiles, resampled to a target ground resolution.

Windows are planned in whole *source* pixels, then each one is resampled to the
tile size while it is read. Every tile keeps its source window, so detections in
tile pixels can be moved back to full-image pixels exactly.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.windows import Window

DEFAULT_GSD_M = 0.15
DEFAULT_TILE_SIZE = 1024
# Must exceed the longest vehicle: a US tractor-trailer is roughly 22 m.
DEFAULT_OVERLAP_M = 30.0


@dataclass(frozen=True)
class Tile:
    """One resampled tile and where it came from."""

    image: np.ndarray  # height x width x 3, uint8, RGB order
    window: Window  # area covered, in source pixels


def ground_pixel_size(src: rasterio.DatasetReader) -> tuple[float, float]:
    """Return the (column, row) pixel size in metres on the ground.

    Measures the geodesic distance across pixels at the image centre, rather than
    trusting the CRS units. The same code therefore handles feet, metres, degrees
    and Web Mercator (whose "metres" are stretched away from the equator).
    """
    if src.crs is None:
        raise ValueError(f"{src.name} has no CRS, so its ground resolution is unknown")

    crs = CRS.from_wkt(src.crs.to_wkt())
    to_lonlat = Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
    geod = crs.get_geod()

    step = 100  # measure across several pixels to keep rounding error negligible
    col, row = src.width / 2, src.height / 2
    lon0, lat0 = to_lonlat.transform(*(src.transform @ (col, row)))
    lon1, lat1 = to_lonlat.transform(*(src.transform @ (col + step, row)))
    lon2, lat2 = to_lonlat.transform(*(src.transform @ (col, row + step)))
    return (
        geod.inv(lon0, lat0, lon1, lat1)[2] / step,
        geod.inv(lon0, lat0, lon2, lat2)[2] / step,
    )


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Return tile start offsets that cover ``length`` pixels along one axis.

    Neighbours overlap by at least ``overlap``. The last tile is shifted back to
    end at the image edge, which gives extra overlap instead of a thin sliver.
    """
    if not 0 <= overlap < tile:
        raise ValueError(f"overlap ({overlap} px) must be >= 0 and smaller than the tile ({tile} px)")
    if length <= tile:
        return [0]
    return [*range(0, length - tile, tile - overlap), length - tile]


def plan_windows(
    src: rasterio.DatasetReader,
    target_gsd: float = DEFAULT_GSD_M,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap_m: float = DEFAULT_OVERLAP_M,
    region: Window | None = None,
) -> list[tuple[Window, tuple[int, int]]]:
    """Return ``(source window, (output height, output width))`` for each tile."""
    if target_gsd <= 0 or tile_size <= 0:
        raise ValueError("target_gsd and tile_size must be positive")

    full = Window(0, 0, src.width, src.height)
    # Raises WindowError if the region lies completely outside the image.
    region = full if region is None else region.round_offsets().round_lengths().intersection(full)

    def plan_axis(offset: int, length: int, pixel_m: float) -> list[tuple[int, int, int]]:
        """Return (start, source length, output length) for each tile on one axis."""
        source_tile = max(1, round(tile_size * target_gsd / pixel_m))
        overlap = math.ceil(overlap_m / pixel_m)
        size = min(source_tile, length)
        out = max(1, round(tile_size * size / source_tile))
        return [(offset + s, size, out) for s in tile_starts(length, source_tile, overlap)]

    pixel_x, pixel_y = ground_pixel_size(src)
    cols = plan_axis(region.col_off, region.width, pixel_x)
    rows = plan_axis(region.row_off, region.height, pixel_y)
    return [
        (Window(col, row, width, height), (out_h, out_w))
        for row, height, out_h in rows
        for col, width, out_w in cols
    ]


def iter_tiles(
    path: str | Path,
    target_gsd: float = DEFAULT_GSD_M,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap_m: float = DEFAULT_OVERLAP_M,
    region: Window | None = None,
) -> Iterator[Tile]:
    """Yield tiles one at a time, so memory use does not grow with image size.

    ``region`` limits processing to a window given in source pixels. Images
    smaller than a tile give a smaller tile rather than a padded one.
    """
    with rasterio.open(path) as src:
        if src.count < 3 or any(dtype != "uint8" for dtype in src.dtypes[:3]):
            raise ValueError(f"{path} must have at least 3 uint8 bands (RGB)")

        for window, (out_h, out_w) in plan_windows(src, target_gsd, tile_size, overlap_m, region):
            shrinking = window.width >= out_w
            image = src.read(
                (1, 2, 3),
                window=window,
                out_shape=(3, out_h, out_w),
                # Averaging uses every source pixel, which avoids aliasing.
                resampling=Resampling.average if shrinking else Resampling.bilinear,
            )
            yield Tile(np.ascontiguousarray(image.transpose(1, 2, 0)), window)
