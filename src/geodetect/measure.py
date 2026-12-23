"""Measure the length, width and area of each detected vehicle in metres."""

import geopandas as gpd
import numpy as np
import shapely


def add_measurements(detections: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a copy with ``length_m``, ``width_m``, ``area_m2``, ``lon`` and ``lat``.

    These describe the detected box, so any error in how tightly the box fits the
    vehicle carries straight into them. ``area_m2`` is the area of the box, not
    the vehicle's exact outline. ``lon`` and ``lat`` are the centre in WGS84.

    Rows with ``touches_edge`` set may show only part of a vehicle, so their
    sizes should be left out of any statistics.
    """
    crs = detections.crs
    if crs is None or not crs.is_projected or crs.axis_info[0].unit_conversion_factor != 1:
        raise ValueError("Detections must be in a projected CRS in metres, such as UTM")

    # Each closed box has 5 points (the first is repeated), which gives 4 sides.
    points = shapely.get_coordinates(detections.geometry.array).reshape(-1, 5, 2)
    sides = np.linalg.norm(np.diff(points, axis=1), axis=2)
    # Opposite sides are equal apart from rounding, so average each pair.
    pairs = (sides[:, :2] + sides[:, 2:]) / 2

    centres = detections.geometry.centroid.to_crs("EPSG:4326")
    return detections.assign(
        # The model's angle does not say which side is the front, so the longer
        # side is always called the length.
        length_m=pairs.max(axis=1),
        width_m=pairs.min(axis=1),
        area_m2=detections.geometry.area,
        lon=centres.x,
        lat=centres.y,
    )
