import numpy as np
import pytest
import rasterio
from conftest import FEET, UTM
from rasterio.windows import Window

from geodetect.tiling import ground_pixel_size, iter_tiles, plan_windows, tile_starts

@pytest.mark.parametrize("spec", [UTM, FEET], ids=["metres", "feet"])
def test_ground_pixel_size_is_in_metres(make_raster, spec):
    with rasterio.open(make_raster(spec)) as src:
        # Map projections stretch distances slightly (0.04% at a UTM centre line).
        assert ground_pixel_size(src) == pytest.approx((spec[3], spec[3]), rel=1e-3)


def test_web_mercator_stretch_is_removed(make_raster):
    # At 60 degrees north, 1 Web Mercator "metre" is about 0.5 m on the ground.
    spec = ("EPSG:3857", 0.2, (0, 8_399_738), None)
    with rasterio.open(make_raster(spec)) as src:
        assert ground_pixel_size(src) == pytest.approx((0.1, 0.1), rel=0.01)


def test_missing_crs_is_rejected(make_raster):
    with rasterio.open(make_raster((None, 0.1, (0, 0), None))) as src:
        with pytest.raises(ValueError, match="no CRS"):
            ground_pixel_size(src)


@pytest.mark.parametrize("length", [1, 99, 100, 101, 170, 171, 1000])
def test_object_up_to_overlap_fits_whole_in_some_tile(length):
    tile, overlap = 100, 30
    starts = tile_starts(length, tile, overlap)
    size = min(overlap, length)
    for left in range(length - size + 1):
        assert any(s <= left and left + size <= s + tile for s in starts)
    assert starts[-1] + min(tile, length) == length  # never runs past the edge


@pytest.mark.parametrize("overlap", [-1, 100, 150])
def test_invalid_overlap_is_rejected(overlap):
    with pytest.raises(ValueError, match="overlap"):
        tile_starts(1000, 100, overlap)


@pytest.mark.parametrize("spec", [UTM, FEET], ids=["metres", "feet"])
def test_tiles_have_target_resolution_and_overlap(make_raster, spec):
    path = make_raster(spec)
    tiles = list(iter_tiles(path, target_gsd=0.2, tile_size=100, overlap_m=5))
    assert all(t.image.shape == (100, 100, 3) and t.image.dtype == np.uint8 for t in tiles)

    for t in tiles:
        # A tile is a whole number of source pixels, so allow half a pixel of rounding.
        assert t.window.width / 100 * spec[3] == pytest.approx(0.2, rel=0.005)

    cols = sorted({t.window.col_off for t in tiles})
    rows = sorted({t.window.row_off for t in tiles})
    assert len(cols) > 1 and len(rows) > 1
    assert (tiles[0].window.width - max(np.diff(cols))) * spec[3] >= 5
    assert (tiles[0].window.height - max(np.diff(rows))) * spec[3] >= 5


def test_reads_rgb_bands_in_order(make_raster):
    data = np.stack([np.full((50, 50), v, np.uint8) for v in (10, 20, 30, 255)])
    (tile,) = iter_tiles(make_raster(data=data), target_gsd=0.2, overlap_m=5)
    assert tile.image.shape == (25, 25, 3)  # small image: smaller tile, no padding
    assert (tile.image == [10, 20, 30]).all()


def test_transparent_pixels_do_not_bleed_into_the_average(make_raster):
    data = np.full((4, 50, 50), 200, np.uint8)
    data[:, :, :25] = 0  # transparent black border ending halfway through an output pixel
    data[3, :, 25:] = 255
    (tile,) = iter_tiles(make_raster(data=data), target_gsd=0.2, overlap_m=5)
    assert set(np.unique(tile.image)) == {0, 200}


def test_region_limits_tiles_and_is_clipped_to_image(make_raster):
    path = make_raster()
    with rasterio.open(path) as src:
        planned = plan_windows(src, 0.1, 100, 2, region=Window(500, 300, 500, 500))
    assert [w for w, _ in planned] == [Window(500, 300, 100, 100)]


def test_unsupported_bands_are_rejected(make_raster):
    for path in (make_raster(dtype="uint16"), make_raster(count=1)):
        with pytest.raises(ValueError, match="uint8"):
            next(iter_tiles(path))
