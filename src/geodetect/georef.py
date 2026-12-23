"""Convert detections from image pixels to real-world map coordinates."""

from pathlib import Path

import geopandas as gpd
import rasterio
from shapely.geometry import Polygon, box

from geodetect.merge import ImageDetection

WGS84 = "EPSG:4326"


def georeference(detections: list[ImageDetection], image_path: str | Path) -> gpd.GeoDataFrame:
    """Return one polygon per detection, in the image's local UTM zone (metres).

    Pixels go to the image's own CRS using its geotransform, then to UTM. The
    zone is chosen from the image, so it does not depend on what was detected.
    """
    with rasterio.open(image_path) as src:
        if src.crs is None:
            raise ValueError(f"{image_path} has no CRS, so detections cannot be placed on a map")
        crs = src.crs.to_wkt()
        transform = src.transform
        footprint = gpd.GeoSeries([box(*src.bounds)], crs=crs)

    in_image_crs = gpd.GeoDataFrame(
        {
            "label": [d.label for d in detections],
            "confidence": [d.confidence for d in detections],
            "touches_edge": [d.touches_edge for d in detections],
        },
        geometry=[Polygon([transform @ tuple(corner) for corner in d.corners]) for d in detections],
        crs=crs,
    )
    return in_image_crs.to_crs(footprint.estimate_utm_crs())


def write_geojson(detections: gpd.GeoDataFrame, path: str | Path) -> None:
    """Write detections as GeoJSON, which must be WGS84 longitude/latitude.

    RFC 7946 output keeps 7 decimal places (about 1 cm), so take measurements
    from the UTM geometry before exporting, not from the file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    detections.to_crs(WGS84).to_file(path, driver="GeoJSON", RFC7946="YES")
