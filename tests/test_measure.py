import geopandas as gpd
import numpy as np
import pytest
from conftest import FEET, US_SURVEY_FOOT
from shapely import affinity
from shapely.geometry import box

from geodetect.georef import georeference
from geodetect.measure import add_measurements
from geodetect.merge import ImageDetection


def car(length=4.8, width=1.9, degrees=0):
    """A length x width box centred on a point on UTM zone 13N's centre line."""
    x, y = 500_000, 4_400_000
    shape = box(x - length / 2, y - width / 2, x + length / 2, y + width / 2)
    return gpd.GeoDataFrame(geometry=[affinity.rotate(shape, degrees)], crs="EPSG:32613")


@pytest.mark.parametrize("degrees", [0, 30, 45, 90, 135, 200])
def test_size_does_not_depend_on_heading(degrees):
    row = add_measurements(car(degrees=degrees)).iloc[0]
    assert (row.length_m, row.width_m) == pytest.approx((4.8, 1.9))
    assert row.area_m2 == pytest.approx(4.8 * 1.9)


def test_longer_side_is_always_the_length():
    row = add_measurements(car(length=2, width=5)).iloc[0]
    assert (row.length_m, row.width_m) == pytest.approx((5, 2))


def test_centre_is_longitude_latitude():
    row = add_measurements(car()).iloc[0]
    assert row.lon == pytest.approx(-105)  # zone 13N's centre line, by definition
    assert 39 < row.lat < 40


def test_raster_in_feet_gives_metres(make_raster):
    corners = np.array([[100, 50], [164, 50], [164, 74], [100, 74]], float)  # 16 x 6 ft
    found = [ImageDetection(corners, 0.8, "small vehicle", False)]
    row = add_measurements(georeference(found, make_raster(FEET))).iloc[0]
    assert (row.length_m, row.width_m) == pytest.approx(
        (16 * US_SURVEY_FOOT, 6 * US_SURVEY_FOOT), rel=1e-3
    )


@pytest.mark.parametrize("crs", [None, "EPSG:4326", "EPSG:6428"], ids=["none", "degrees", "feet"])
def test_crs_not_in_metres_is_rejected(crs):
    with pytest.raises(ValueError, match="metres"):
        add_measurements(car().set_crs(crs, allow_override=True))


def test_no_detections(make_raster):
    result = add_measurements(georeference([], make_raster()))
    assert len(result) == 0
    assert {"length_m", "width_m", "area_m2", "lon", "lat"} <= set(result.columns)
