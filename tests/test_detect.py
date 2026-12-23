from pathlib import Path

import numpy as np
import pytest
import torch
from rasterio.windows import Window
from ultralytics.engine.results import Results

from geodetect import detect
from geodetect.detect import VehicleDetector
from geodetect.tiling import iter_tiles

ROOT = Path(__file__).parents[1]
WEIGHTS = ROOT / "yolov8n-obb.pt"
SAMPLE = ROOT / "data" / "sample.tif"


class FakeYOLO:
    """Stands in for the network, so our own logic is tested without weights."""

    task = "obb"
    names = {0: "plane", 1: "large vehicle", 2: "small vehicle"}
    boxes = [[50, 40, 20, 10, 0, 0.9, 2]]  # centre x, centre y, w, h, angle, conf, class

    def __init__(self, weights):
        pass

    def predict(self, image, **options):
        self.image, self.options = image, options
        obb = torch.tensor(self.boxes, dtype=torch.float32).reshape(-1, 7)
        return [Results(image, path="", names=self.names, obb=obb)]


@pytest.fixture
def weights(tmp_path, monkeypatch):
    monkeypatch.setattr(detect, "YOLO", FakeYOLO)
    path = tmp_path / "fake.pt"
    path.touch()
    return path


def test_converts_result_to_detection(weights):
    (found,) = VehicleDetector(weights).detect(np.zeros((100, 100, 3), np.uint8))
    assert found.label == "small vehicle"
    assert found.confidence == pytest.approx(0.9)
    corners = {tuple(c) for c in found.corners.round(3).tolist()}
    assert corners == {(40, 35), (60, 35), (60, 45), (40, 45)}


def test_model_gets_bgr_at_native_size_and_vehicle_classes_only(weights):
    image = np.zeros((64, 96, 3), np.uint8)
    image[:] = (10, 20, 30)  # RGB
    detector = VehicleDetector(weights, confidence=0.4)
    detector.detect(image)
    assert detector.model.image[0, 0].tolist() == [30, 20, 10]
    assert detector.model.options["imgsz"] == 96
    assert detector.model.options["classes"] == [1, 2]
    assert detector.model.options["conf"] == 0.4


def test_empty_tile_gives_empty_list(weights, monkeypatch):
    monkeypatch.setattr(FakeYOLO, "boxes", [])
    assert VehicleDetector(weights).detect(np.zeros((64, 64, 3), np.uint8)) == []


def test_unsuitable_models_are_rejected(weights, monkeypatch):
    with pytest.raises(FileNotFoundError):
        VehicleDetector("missing.pt")
    monkeypatch.setattr(FakeYOLO, "names", {0: "plane"})
    with pytest.raises(ValueError, match="none of the classes"):
        VehicleDetector(weights)
    monkeypatch.setattr(FakeYOLO, "task", "detect")
    with pytest.raises(ValueError, match="obb"):
        VehicleDetector(weights)


@pytest.mark.skipif(
    not (WEIGHTS.exists() and SAMPLE.exists()), reason="needs the model weights and sample image"
)
def test_real_model_finds_cars_in_the_car_park():
    tile = next(iter_tiles(SAMPLE, region=Window(300, 7500, 2016, 2016)))
    found = VehicleDetector(WEIGHTS).detect(tile.image)
    # A loose sanity check, not an accuracy figure.
    assert len(found) > 50
    assert {d.label for d in found} <= set(detect.VEHICLE_CLASSES)
    # Typical car: 3-7 m long, so 20-47 px at 15 cm/px.
    lengths = [max(np.linalg.norm(np.diff(d.corners[:3], axis=0), axis=1)) for d in found]
    assert 20 < np.median(lengths) < 47
