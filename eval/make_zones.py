"""Pick the evaluation zones at random and write them to eval/zones.geojson.

The areas below only say what kind of place each part of the image is. The exact
spot inside each one is random with a fixed seed, so zones cannot be chosen
because the model happens to do well there. The model's output is not used here.
"""

import random
from pathlib import Path

import geopandas as gpd
import rasterio
from shapely.geometry import box

IMAGE = Path("data/sample.tif")
OUTPUT = Path("eval/zones.geojson")
UTM = "EPSG:32613"  # same zone the pipeline picks for this image
SEED = 0

# Areas are (left, top, right, bottom) as fractions of the image.
AREAS = [
    ("car_park", 70, (0.028, 0.800, 0.205, 0.912)),
    ("residential_north", 120, (0.285, 0.080, 0.970, 0.560)),
    ("residential_south", 120, (0.290, 0.585, 0.735, 0.995)),
]
ROAD_SIZE_M = 120
# Main roads as start and end points, also in fractions of the image.
ROADS = [
    ((0.0, 0.572), (1.0, 0.572)),
    ((0.0, 0.072), (1.0, 0.072)),
    ((0.985, 0.0), (0.985, 1.0)),
    ((0.005, 0.800), (0.080, 1.0)),
]


def main() -> None:
    rng = random.Random(SEED)
    with rasterio.open(IMAGE) as src:
        side_m = src.width * src.res[0] * src.crs.linear_units_factor[1]
        zones = []
        for name, size_m, (left, top, right, bottom) in AREAS:
            size = size_m / side_m
            zones.append((name, rng.uniform(left, right - size), rng.uniform(top, bottom - size), size))

        size = ROAD_SIZE_M / side_m
        lengths = [((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 for (x0, y0), (x1, y1) in ROADS]
        (x0, y0), (x1, y1) = rng.choices(ROADS, weights=lengths)[0]
        t = rng.random()
        # Centre the zone on the road, then keep it inside the image.
        left, top = (min(max(c - size / 2, 0), 1 - size) for c in (x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        zones.append(("main_road", left, top, size))

        shapes = []
        for _, left, top, size in zones:
            x0, y0 = src.transform @ (left * src.width, top * src.height)
            x1, y1 = src.transform @ ((left + size) * src.width, (top + size) * src.height)
            shapes.append(box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        frame = gpd.GeoDataFrame({"zone": [z[0] for z in zones]}, geometry=shapes, crs=src.crs.to_wkt())

    frame.to_crs(UTM).to_crs("EPSG:4326").to_file(OUTPUT, driver="GeoJSON", RFC7946="YES")
    print(frame.to_crs(UTM).assign(area_m2=lambda f: f.area.round()).drop(columns="geometry"))


if __name__ == "__main__":
    main()
