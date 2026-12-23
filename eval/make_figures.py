"""Draw the README images from the saved results, so they always match the scores."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.windows import Window

IMAGE = Path("data/sample.tif")
DETECTIONS = Path("outputs/sample.geojson")
MISTAKES = Path("outputs/sample.mistakes.gpkg")
LABELS = Path("eval/labels.gpkg")
DOCS = Path("docs")
CYAN, ORANGE, MAGENTA = (0, 229, 255), (255, 145, 0), (255, 0, 255)


def draw(src, window: Window, size: tuple[int, int], layers) -> Image.Image:
    """Return part of the image with each layer's shapes outlined in its colour."""
    pixels = src.read(
        (1, 2, 3), window=window, out_shape=(3, size[1], size[0]),
        resampling=Resampling.average if window.width >= size[0] else Resampling.bilinear, boundless=True,
    )
    picture = Image.fromarray(np.moveaxis(pixels, 0, -1))
    pen = ImageDraw.Draw(picture)
    to_pixel = ~src.window_transform(window)
    scale = np.array(size) / (window.width, window.height)
    for shapes, colour in layers:
        for shape in shapes:
            if shape is not None and not shape.is_empty:
                pen.line([tuple(np.array(to_pixel @ xy) * scale) for xy in shape.exterior.coords], colour, 2)
    return picture


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    with rasterio.open(IMAGE) as src:
        crs = src.crs.to_wkt()
        found = gpd.read_file(DETECTIONS).to_crs(crs)
        labels = gpd.read_file(LABELS, layer="labels").to_crs(crs)
        mistakes = gpd.read_file(MISTAKES).to_crs(crs)

        large = found["label"] == "large vehicle"
        layers = [(found.geometry[~large], CYAN), (found.geometry[large], ORANGE)]
        draw(src, Window(300, 8150, 2400, 1500), (1280, 800), layers).save(DOCS / "detections.jpg", quality=88)

        tile, gap, half = 300, 6, 75
        sheet = Image.new("RGB", (3 * tile + 2 * gap, 2 * tile + gap), "white")
        for i, shape in enumerate(mistakes.geometry[:6]):
            col, row = ~src.transform @ (shape.centroid.x, shape.centroid.y)
            window = Window(round(col) - half, round(row) - half, 2 * half, 2 * half)
            part = draw(src, window, (tile, tile), [(labels.geometry, MAGENTA), (found.geometry, CYAN)])
            sheet.paste(part, ((i % 3) * (tile + gap), (i // 3) * (tile + gap)))
        sheet.save(DOCS / "mistakes.jpg", quality=90)


if __name__ == "__main__":
    main()
