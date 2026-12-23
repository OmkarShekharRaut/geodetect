import json

import numpy as np
import pytest
from conftest import FEET, US_SURVEY_FOOT

from geodetect import cli
from geodetect.detect import Detection


class BrightSpotDetector:
    """Stands in for the model: boxes the bright pixels in a tile."""

    def __init__(self, weights, confidence):
        pass

    def detect(self, image):
        rows, cols = np.nonzero(image[..., 0] > 127)
        if len(rows) == 0:
            return []
        left, right, top, bottom = cols.min(), cols.max() + 1, rows.min(), rows.max() + 1
        corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], float)
        return [Detection(corners, 0.8, "small vehicle")]


@pytest.fixture
def raster_with_car(make_raster, monkeypatch):
    monkeypatch.setattr(cli, "VehicleDetector", BrightSpotDetector)
    data = np.zeros((4, 400, 600), np.uint8)
    data[3] = 255  # opaque alpha
    data[:3, 200:224, 270:334] = 255  # 64 x 24 px at 0.25 ft = 16 x 6 ft
    return make_raster(FEET, data=data)


def test_feet_raster_to_measured_geojson(raster_with_car, tmp_path, capsys):
    out = tmp_path / "out" / "cars.geojson"
    # Small tiles, so the car appears in several and must be merged back into one.
    args = [str(raster_with_car), "-o", str(out), "--tile-size", "150", "--overlap", "8"]
    assert cli.main(args) == 0
    assert "1 vehicles" in capsys.readouterr().out

    (feature,) = json.loads(out.read_text())["features"]
    car = feature["properties"]
    # Allow one 15 cm pixel, because the fake detector snaps to whole pixels.
    assert car["length_m"] == pytest.approx(16 * US_SURVEY_FOOT, abs=0.15)
    assert car["width_m"] == pytest.approx(6 * US_SURVEY_FOOT, abs=0.15)

    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["vehicles"] == 1 < summary["raw_detections"]
    assert summary["peak_memory_mb"] > 0


def test_region_without_vehicles(raster_with_car, tmp_path):
    out = tmp_path / "none.geojson"
    args = [str(raster_with_car), "-o", str(out), "--region", "0", "0", "100", "100"]
    assert cli.main(args) == 0
    assert json.loads(out.read_text())["features"] == []


@pytest.mark.parametrize(
    "extra", [["--overlap", "500"], ["--gsd", "-1"], ["--region", "9000", "0", "10", "10"]]
)
def test_bad_settings_give_a_message(raster_with_car, tmp_path, capsys, extra):
    out = tmp_path / "x.geojson"
    assert cli.main([str(raster_with_car), "-o", str(out), *extra]) == 1
    assert "geodetect: error:" in capsys.readouterr().err
    assert not out.exists()


def test_missing_files_give_a_message(make_raster, capsys):
    assert cli.main(["missing.tif"]) == 1
    assert "missing.tif" in capsys.readouterr().err
    assert cli.main([str(make_raster()), "--weights", "missing.pt"]) == 1
    assert "missing.pt" in capsys.readouterr().err


def test_confidence_must_be_a_fraction():
    with pytest.raises(SystemExit):
        cli.main(["image.tif", "--conf", "25"])
