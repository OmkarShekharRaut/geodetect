import numpy as np
import pytest
from rasterio.windows import Window

from geodetect.detect import Detection
from geodetect.merge import ImageDetection, merge_detections, to_image_pixels
from geodetect.tiling import Tile


def corners(x, y, length, width, degrees=0):
    """Corners of a box centred on (x, y)."""
    a = np.radians(degrees)
    along = np.array([np.cos(a), np.sin(a)]) * length / 2
    across = np.array([-np.sin(a), np.cos(a)]) * width / 2
    return np.array([x, y]) + [along + across, along - across, -along - across, -along + across]


def box(x, y, length=60, width=25, degrees=0, conf=0.8, label="small vehicle", edge=False):
    return ImageDetection(corners(x, y, length, width, degrees), conf, label, edge)


def test_moves_tile_pixels_to_image_pixels():
    tile = Tile(np.zeros((100, 200, 3), np.uint8), Window(300, 700, 400, 300))
    (moved,) = to_image_pixels([Detection(corners(50, 40, 20, 10), 0.7, "small vehicle")], tile)
    assert moved.corners.mean(axis=0) == pytest.approx([300 + 50 * 2, 700 + 40 * 3])
    assert (moved.confidence, moved.label, moved.touches_edge) == (0.7, "small vehicle", False)


@pytest.mark.parametrize("centre", [(5, 50), (195, 50), (100, 5), (100, 95)])
def test_flags_boxes_at_each_tile_edge(centre):
    tile = Tile(np.zeros((100, 200, 3), np.uint8), Window(0, 0, 200, 100))
    (moved,) = to_image_pixels([Detection(corners(*centre, 10, 10), 0.7, "small vehicle")], tile)
    assert moved.touches_edge


def test_same_vehicle_in_four_tiles_becomes_one():
    boxes = [box(100 + d, 100, conf=0.6 + d / 10, degrees=30 + d) for d in range(4)]
    assert merge_detections(boxes) == [boxes[3]]  # the most confident


def test_complete_box_beats_more_confident_cut_off_box():
    whole = box(100, 100, length=60, conf=0.5)
    cut = box(80, 100, length=20, conf=0.95, edge=True)  # IoU is only 0.33
    assert merge_detections([cut, whole]) == [whole]


def test_cut_off_box_is_kept_when_it_is_the_only_one():
    cut = box(80, 100, length=20, edge=True)
    assert merge_detections([cut]) == [cut]


def test_duplicates_with_different_classes_are_merged():
    small, large = box(100, 100, conf=0.6), box(101, 100, conf=0.7, label="large vehicle")
    assert merge_detections([small, large]) == [large]


def test_diagonally_parked_neighbours_are_both_kept():
    # Upright boxes around these two would overlap heavily; the real ones do not touch.
    step = 28 * np.array([-np.sin(np.pi / 4), np.cos(np.pi / 4)])
    cars = [box(100, 100, degrees=45), box(*(np.array([100, 100]) + step), degrees=45)]
    assert len(merge_detections(cars)) == 2


def test_empty_input_and_bad_threshold():
    assert merge_detections([]) == []
    with pytest.raises(ValueError, match="threshold"):
        merge_detections([], threshold=1.5)
