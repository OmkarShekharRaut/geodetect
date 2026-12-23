"""Map viewer for GeoDetect results. Run with: streamlit run app/viewer.py

It only reads files the pipeline has already written; it never runs the model.
"""

import base64
import io
import json
from pathlib import Path

import folium
import geopandas as gpd
import rasterio
import streamlit as st
from PIL import Image
from rasterio.enums import ColorInterp, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

OUTPUTS = Path("outputs")
COLOURS = {"small vehicle": "#00e5ff", "large vehicle": "#ff9100"}
MAX_OVERLAY_PX = 4096  # keeps the image a few MB, which a browser handles easily
MAX_ZOOM = 23


@st.cache_data(show_spinner="Preparing the image...")
def image_overlay(path: str, modified: float) -> tuple[str, list[list[float]]]:
    """Return the GeoTIFF as a data URL, plus its [[south, west], [north, east]] bounds.

    Web maps are drawn in Web Mercator, so the image is warped to it first;
    stretching the original between its corners would shift it off the boxes.
    ``modified`` is only there so that a changed file is not served from cache.
    """
    with rasterio.open(path) as src:
        add_alpha = ColorInterp.alpha not in src.colorinterp
        with WarpedVRT(src, crs="EPSG:3857", add_alpha=add_alpha) as warped:
            scale = min(1, MAX_OVERLAY_PX / max(warped.shape))
            pixels = warped.read(
                (1, 2, 3, warped.count),  # the last band is transparency
                out_shape=(4, max(1, round(warped.height * scale)), max(1, round(warped.width * scale))),
                resampling=Resampling.average,
            )
            west, south, east, north = transform_bounds(warped.crs, "EPSG:4326", *warped.bounds)

    buffer = io.BytesIO()
    Image.fromarray(pixels.transpose(1, 2, 0)).save(buffer, "WEBP", quality=80, method=2)
    url = "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()
    return url, [[south, west], [north, east]]


@st.cache_data
def load_vehicles(path: str, modified: float) -> gpd.GeoDataFrame:
    return gpd.read_file(path)


def filter_vehicles(
    vehicles: gpd.GeoDataFrame, labels: list[str], confidence: float, hide_cut_off: bool
) -> gpd.GeoDataFrame:
    keep = vehicles["label"].isin(labels) & (vehicles["confidence"] >= confidence)
    if hide_cut_off:
        keep &= ~vehicles["touches_edge"].astype(bool)
    return vehicles[keep]


def build_map(vehicles: gpd.GeoDataFrame, overlay: tuple[str, list[list[float]]] | None) -> folium.Map:
    view = folium.Map(tiles=None, max_zoom=MAX_ZOOM)
    # Beyond zoom 19 these services have no tiles, so the last level is enlarged.
    zoom = {"max_native_zoom": 19, "max_zoom": MAX_ZOOM}
    folium.TileLayer("Esri.WorldImagery", name="Satellite (Esri)", show=False, **zoom).add_to(view)
    folium.TileLayer("OpenStreetMap", name="Street map", **zoom).add_to(view)

    bounds = None
    if overlay:
        url, bounds = overlay
        folium.raster_layers.ImageOverlay(url, bounds, name="Source image").add_to(view)
    if len(vehicles):
        fields = {
            "label": "Type", "confidence": "Confidence", "length_m": "Length (m)",
            "width_m": "Width (m)", "area_m2": "Box area (m²)", "touches_edge": "May be cut off",
        }
        folium.GeoJson(
            vehicles,
            name="Vehicles",
            style_function=lambda feature: {
                "color": COLOURS.get(feature["properties"]["label"], "#ffffff"),
                "weight": 2,
                "fillOpacity": 0.1,
            },
            tooltip=folium.GeoJsonTooltip(list(fields), aliases=list(fields.values())),
        ).add_to(view)
        if bounds is None:
            west, south, east, north = vehicles.total_bounds
            bounds = [[south, west], [north, east]]
    if bounds:
        view.fit_bounds(bounds)
    folium.LayerControl(collapsed=False).add_to(view)
    return view


def main() -> None:
    st.set_page_config(page_title="GeoDetect", layout="wide")
    st.title("GeoDetect")

    results = sorted(OUTPUTS.glob("*.geojson"))
    if not results:
        st.info("No results yet. Create some with: `geodetect data/sample.tif`")
        return

    with st.sidebar:
        path = st.selectbox("Result", results, format_func=lambda p: p.stem)
        vehicles = load_vehicles(str(path), path.stat().st_mtime)
        if vehicles.empty:
            st.info("This run found no vehicles.")
            return
        summary_path = path.with_suffix(".summary.json")
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

        options = sorted(vehicles["label"].unique(), reverse=True)
        labels = st.multiselect("Vehicle type", options, default=options)
        # The pipeline already dropped anything below its own threshold.
        lowest = float(summary.get("confidence", 0.0))
        confidence = st.slider("Minimum confidence", lowest, 1.0, lowest, 0.05)
        hide_cut_off = st.checkbox("Hide vehicles that may be cut off")

    shown = filter_vehicles(vehicles, labels, confidence, hide_cut_off)
    complete = shown[~shown["touches_edge"].astype(bool)]  # cut-off sizes are not reliable

    columns = st.columns(4)
    columns[0].metric("Detections shown", f"{len(shown)} of {len(vehicles)}")
    for column, name, field, unit in (
        (columns[1], "Median length", "length_m", "m"),
        (columns[2], "Median width", "width_m", "m"),
        (columns[3], "Median box area", "area_m2", "m²"),
    ):
        column.metric(name, f"{complete[field].median():.2f} {unit}" if len(complete) else "–")
    st.caption("These are raw model detections, including its mistakes, not a verified vehicle count.")

    image = Path(summary.get("image", ""))
    overlay = image_overlay(str(image), image.stat().st_mtime) if image.is_file() else None
    if overlay is None:
        st.warning("The source image was not found, so only the detections are shown.")
    st.iframe(build_map(shown, overlay).get_root().render(), height=650)

    st.dataframe(shown.drop(columns="geometry"), hide_index=True)
    st.download_button(
        "Download shown vehicles (GeoJSON)", shown.to_json(drop_id=True), f"{path.stem}_filtered.geojson"
    )


if __name__ == "__main__":
    main()
