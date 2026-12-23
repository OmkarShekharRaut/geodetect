import base64
import importlib.util
import io
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from conftest import FEET
from PIL import Image
from shapely.geometry import box
from streamlit.testing.v1 import AppTest

VIEWER = Path(__file__).parents[1] / "app" / "viewer.py"
spec = importlib.util.spec_from_file_location("viewer", VIEWER)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


@pytest.fixture
def vehicles():
    return gpd.GeoDataFrame(
        {
            "label": ["small vehicle", "small vehicle", "large vehicle"],
            "confidence": [0.9, 0.3, 0.8],
            "touches_edge": [False, False, True],
            "length_m": [4.8, 4.4, 2.0],
            "width_m": [2.0, 1.8, 2.5],
            "area_m2": [9.6, 7.9, 5.0],
        },
        geometry=[box(x, 39.81, x + 1e-5, 39.81005) for x in (-105.08, -105.079, -105.078)],
        crs="EPSG:4326",
    )


def test_filters(vehicles):
    both = ["small vehicle", "large vehicle"]
    assert len(viewer.filter_vehicles(vehicles, both, 0.25, False)) == 3
    assert len(viewer.filter_vehicles(vehicles, both, 0.5, False)) == 2
    assert len(viewer.filter_vehicles(vehicles, both, 0.25, True)) == 2
    assert len(viewer.filter_vehicles(vehicles, ["large vehicle"], 0.25, False)) == 1


def test_overlay_puts_a_marker_at_its_true_position(make_raster):
    data = np.zeros((4, 400, 600), np.uint8)
    data[3] = 255  # opaque alpha
    data[:3, 100:120, 400:420] = 255  # centre at col 410, row 110
    path = make_raster(FEET, data=data)
    crs, pixel, (x0, y0), _ = FEET
    true = gpd.GeoSeries.from_xy([x0 + 410 * pixel], [y0 - 110 * pixel], crs=crs).to_crs(4326)[0]

    url, ((south, west), (north, east)) = viewer.image_overlay(str(path), 0)
    image = np.array(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))
    rows, cols = np.nonzero(image[..., 0] > 127)
    lon = west + (cols.mean() + 0.5) / image.shape[1] * (east - west)
    lat = north - (rows.mean() + 0.5) / image.shape[0] * (north - south)
    assert (lon, lat) == pytest.approx((true.x, true.y), abs=1e-6)  # about 10 cm


def test_app_runs_and_filters(vehicles, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("outputs").mkdir()
    vehicles.to_file("outputs/run.geojson", driver="GeoJSON")
    Path("outputs/run.summary.json").write_text(json.dumps({"image": "gone.tif", "confidence": 0.25}))

    app = AppTest.from_file(str(VIEWER), default_timeout=30).run()
    assert not app.exception
    assert app.metric[0].value == "3 of 3"
    assert app.metric[1].value == "4.60 m"  # the cut-off vehicle is left out
    assert "not found" in app.warning[0].value

    app.slider[0].set_value(0.5).run()
    assert app.metric[0].value == "2 of 3"
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.metric[1].value == "–"


def test_app_without_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(VIEWER), default_timeout=30).run()
    assert not app.exception
    assert "No results yet" in app.info[0].value
