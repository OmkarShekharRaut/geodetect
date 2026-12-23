"""Create the empty label file and the QGIS project used for hand labelling.

Run with QGIS's own Python, not the project's:  python-qgis-ltr.bat eval/make_labelling_project.py
The model's detections are deliberately left out, so they cannot influence the labels.
"""

from pathlib import Path

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsBookmark,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsDefaultValue,
    QgsEditorWidgetSetup,
    QgsField,
    QgsFields,
    QgsFillSymbol,
    QgsProject,
    QgsRasterLayer,
    QgsReferencedRectangle,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import QVariant

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "eval" / "labels.gpkg"
PROJECT = ROOT / "eval" / "labelling.qgz"
UTM = QgsCoordinateReferenceSystem("EPSG:32613")


def create_labels(project: QgsProject) -> None:
    fields = QgsFields()
    fields.append(QgsField("unsure", QVariant.Bool))
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "GPKG"
    options.layerName = "labels"
    writer = QgsVectorFileWriter.create(
        str(LABELS), fields, QgsWkbTypes.Polygon, UTM, project.transformContext(), options
    )
    if writer.hasError():
        raise RuntimeError(writer.errorMessage())
    del writer  # closes the file


def main() -> None:
    project = QgsProject.instance()
    project.setCrs(UTM)
    project.setTitle("GeoDetect labelling")
    project.setFilePathStorage(Qgis.FilePathType.Relative)

    if LABELS.exists():
        print("labels.gpkg already exists, keeping it")  # never overwrite hand work
    else:
        create_labels(project)

    image = QgsRasterLayer(str(ROOT / "data" / "sample.tif"), "image")
    zones = QgsVectorLayer(str(ROOT / "eval" / "zones.geojson"), "zones", "ogr")
    labels = QgsVectorLayer(f"{LABELS}|layername=labels", "labels", "ogr")
    for layer in (image, zones, labels):
        if not layer.isValid():
            raise RuntimeError(f"Could not open layer: {layer.name()}")

    zones.setReadOnly(True)
    outline = {"style": "no", "outline_width": "0.6"}
    zones.renderer().setSymbol(QgsFillSymbol.createSimple({**outline, "outline_color": "yellow"}))
    labels.renderer().setSymbol(
        QgsFillSymbol.createSimple({"color": "255,0,255,40", "outline_color": "magenta", "outline_width": "0.3"})
    )
    fid, unsure = labels.fields().indexOf("fid"), labels.fields().indexOf("unsure")
    labels.setEditorWidgetSetup(fid, QgsEditorWidgetSetup("Hidden", {}))
    labels.setEditorWidgetSetup(unsure, QgsEditorWidgetSetup("CheckBox", {}))
    labels.setDefaultValueDefinition(unsure, QgsDefaultValue("false"))

    project.addMapLayers([labels, zones, image])  # first one is drawn on top

    to_utm = QgsCoordinateTransform(zones.crs(), UTM, project)
    for i, feature in enumerate(zones.getFeatures()):
        area = QgsReferencedRectangle(to_utm.transformBoundingBox(feature.geometry().boundingBox()), UTM)
        bookmark = QgsBookmark()
        bookmark.setName(f"{i + 1} {feature['zone']}")
        bookmark.setExtent(area)
        project.bookmarkManager().addBookmark(bookmark)
        if i == 0:
            project.viewSettings().setDefaultViewExtent(area)

    if not project.write(str(PROJECT)):
        raise RuntimeError(project.error())
    print(f"Saved {PROJECT}")


if __name__ == "__main__":
    app = QgsApplication([], False)
    app.initQgis()
    main()
    QgsProject.instance().clear()
    app.exitQgis()
