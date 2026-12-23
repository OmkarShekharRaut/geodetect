import json

import geopandas as gpd
import numpy as np
import pytest
from conftest import FEET, US_SURVEY_FOOT, UTM

from geodetect.detect import Detection
from geodetect.georef import georeference, write_geojson
from geodetect.merge import ImageDetection, to_image_pixels
from geodetect.tiling import iter_tiles


def rectangle(col, row, width, height):
    return np.array(
        [[col, row], [col + width, row], [col + width, row + height], [col, row + height]], float
    )


def detection(*args):
    return ImageDetection(rectangle(*args), 0.8, "small vehicle", False)


def test_pixels_map_to_utm_metres(make_raster):
    result = georeference([detection(100, 50, 40, 20)], make_raster(UTM))
    assert result.crs.to_epsg() == 32613
    # Origin (500000, 4400000), 0.1 m pixels, and rows count downwards (south).
    assert result.geometry[0].bounds == pytest.approx((500_010, 4_399_993, 500_014, 4_399_995))
    assert result.iloc[0][["label", "confidence", "touches_edge"]].tolist() == [
        "small vehicle", 0.8, False,
    ]


def test_feet_become_metres(make_raster):
    result = georeference([detection(100, 50, 60, 24)], make_raster(FEET))
    assert result.crs.to_epsg() == 32613
    # 60 x 24 px at 0.25 ft is 15 x 6 ft.
    assert result.area[0] == pytest.approx(15 * 6 * US_SURVEY_FOOT**2, rel=2e-3)


def test_position_matches_the_published_projection_origin(make_raster):
    """EPSG:6428 defines (3000000, 1000000) ft as 105.5 W, 37 deg 50 min N."""
    spec = ("EPSG:6428", 0.25, (3_000_000 - 50, 1_000_000 + 50), None)
    # Pixel (200, 200) is 50 ft east and 50 ft south of the corner: the origin.
    result = georeference([detection(190, 190, 20, 20)], make_raster(spec))
    centre = result.to_crs("EPSG:4326").geometry[0].centroid
    assert (centre.x, centre.y) == pytest.approx((-105.5, 37 + 50 / 60), abs=1e-7)  # about 1 cm


@pytest.mark.parametrize("spec", [UTM, FEET], ids=["metres", "feet"])
def test_marker_in_any_tile_maps_to_its_true_position(make_raster, spec):
    """Follow a visible marker through tiling, merging and georeferencing."""
    data = np.zeros((4, 400, 600), np.uint8)
    data[3] = 255  # opaque alpha
    data[:3, 200:210, 290:300] = 255  # centre at col 295, row 205
    path = make_raster(spec, data=data)
    crs, pixel, (x0, y0), _ = spec
    expected = gpd.GeoSeries.from_xy([x0 + 295 * pixel], [y0 - 205 * pixel], crs=crs)

    seen = 0
    for tile in iter_tiles(path, target_gsd=0.15, tile_size=150, overlap_m=5):
        w = tile.window
        if not (w.col_off <= 290 and 300 <= w.col_off + w.width
                and w.row_off <= 200 and 210 <= w.row_off + w.height):
            continue
        weight = tile.image[..., 0].astype(float)
        rows, cols = np.indices(weight.shape) + 0.5  # pixel centres
        col, row = (cols * weight).sum() / weight.sum(), (rows * weight).sum() / weight.sum()
        found = Detection(rectangle(col - 3, row - 3, 6, 6), 0.8, "small vehicle")

        result = georeference(to_image_pixels([found], tile), path)
        error_m = result.geometry[0].centroid.distance(expected.to_crs(result.crs)[0])
        assert error_m < 0.01
        seen += 1
    assert seen >= 2  # it sits in an overlap, so more than one tile is checked


def test_geojson_is_wgs84_longitude_latitude(make_raster, tmp_path):
    out = tmp_path / "new_folder" / "vehicles.geojson"
    utm = georeference([detection(100, 50, 60, 24)], make_raster(FEET))
    write_geojson(utm, out)

    (feature,) = json.loads(out.read_text())["features"]
    lon, lat = feature["geometry"]["coordinates"][0][0]
    assert -109.1 < lon < -102 and 37 < lat < 41  # inside Colorado, longitude first
    assert feature["properties"]["label"] == "small vehicle"
    assert gpd.read_file(out).to_crs(utm.crs).geometry[0].centroid.distance(
        utm.geometry[0].centroid
    ) < 0.02


def test_no_detections_still_writes_a_valid_file(make_raster, tmp_path):
    out = tmp_path / "empty.geojson"
    write_geojson(georeference([], make_raster()), out)
    assert json.loads(out.read_text())["features"] == []


def test_missing_crs_is_rejected(make_raster):
    with pytest.raises(ValueError, match="no CRS"):
        georeference([], make_raster((None, 0.1, (0, 0), None)))
