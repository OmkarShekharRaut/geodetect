import numpy as np
import pytest
import rasterio
from affine import Affine

US_SURVEY_FOOT = 1200 / 3937

# CRS, pixel size in CRS units, origin, expected ground pixel size in metres
UTM = ("EPSG:32613", 0.1, (500_000, 4_400_000), 0.1)
FEET = ("EPSG:6428", 0.25, (3_117_632, 1_724_072), 0.25 * US_SURVEY_FOOT)


@pytest.fixture
def make_raster(tmp_path):
    """Write a small synthetic GeoTIFF and return its path."""

    def make(spec=UTM, width=600, height=400, data=None, dtype="uint8", count=4):
        crs, pixel, origin, _ = spec
        if data is None:
            data = np.zeros((count, height, width), dtype)
            data[3:] = 255  # GDAL treats band 4 as alpha here, so make it opaque
        path = tmp_path / "raster.tif"
        with rasterio.open(
            path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
            count=data.shape[0], dtype=data.dtype, crs=crs,
            transform=Affine(pixel, 0, origin[0], 0, -pixel, origin[1]),
        ) as dst:
            dst.write(data)
        return path

    return make
