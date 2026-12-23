"""Combine detections from all tiles and remove duplicates from the overlaps."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from shapely import STRtree, area, intersection, polygons

from geodetect.detect import Detection
from geodetect.tiling import Tile

DEFAULT_OVERLAP_THRESHOLD = 0.5
# A box this close to a tile edge (in tile pixels) may show only part of a vehicle.
EDGE_MARGIN_PX = 3


@dataclass(frozen=True)
class ImageDetection:
    """One vehicle, in the pixel coordinates of the full source image."""

    corners: np.ndarray  # 4 x 2 array of (col, row), in order around the box
    confidence: float
    label: str
    touches_edge: bool  # box reached the edge of its tile, so it may be cut short


def to_image_pixels(detections: Iterable[Detection], tile: Tile) -> list[ImageDetection]:
    """Move detections from one tile's pixels into full-image pixels."""
    height, width = tile.image.shape[:2]
    size = np.array([width, height])
    scale = np.array([tile.window.width, tile.window.height]) / size
    offset = np.array([tile.window.col_off, tile.window.row_off])
    return [
        ImageDetection(
            corners=d.corners * scale + offset,
            confidence=d.confidence,
            label=d.label,
            touches_edge=bool(
                (d.corners <= EDGE_MARGIN_PX).any() or (d.corners >= size - EDGE_MARGIN_PX).any()
            ),
        )
        for d in detections
    ]


def merge_detections(
    detections: list[ImageDetection], threshold: float = DEFAULT_OVERLAP_THRESHOLD
) -> list[ImageDetection]:
    """Keep one box per vehicle using rotated-box non-maximum suppression.

    Boxes are visited best first, and each one kept removes the boxes that
    overlap it. This differs from standard NMS in two ways:

    * Complete boxes come before boxes touching a tile edge, whatever their
      confidence, because a cut-off box would give the wrong length.
    * Overlap is measured against the smaller box, not the union. A cut-off box
      inside a complete one has a low IoU but is still the same vehicle.

    Classes are ignored: one vehicle can be "small" in one tile and "large" in
    the next.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    if not detections:
        return []

    ordered = sorted(detections, key=lambda d: (d.touches_edge, -d.confidence))
    boxes = polygons([d.corners for d in ordered])
    areas = area(boxes)
    tree = STRtree(boxes)  # finds nearby boxes without comparing every pair

    removed = np.zeros(len(ordered), dtype=bool)
    kept = []
    for i, detection in enumerate(ordered):
        if removed[i]:
            continue
        kept.append(detection)
        nearby = tree.query(boxes[i], predicate="intersects")
        nearby = nearby[nearby > i]  # earlier boxes have already been decided
        shared = area(intersection(boxes[i], boxes[nearby]))
        removed[nearby[shared > threshold * np.minimum(areas[i], areas[nearby])]] = True
    return kept
