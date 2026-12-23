import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.affinity import rotate
from shapely.geometry import Polygon, box

SCRIPT = Path(__file__).parents[1] / "eval" / "evaluate.py"
spec = importlib.util.spec_from_file_location("evaluate", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

UTM = "EPSG:32613"
X, Y = 493000, 4407000


def car(x, y, length=5.0, width=2.0, angle=0):
    x, y = X + x, Y + y
    return rotate(box(x - length / 2, y - width / 2, x + length / 2, y + width / 2), angle)


def labels(*shapes, unsure=()):
    flags = [i in unsure for i in range(len(shapes))]
    return gpd.GeoDataFrame({"unsure": flags}, geometry=list(shapes), crs=UTM)


def detections(*shapes, confidence=None, edge=()):
    n = len(shapes)
    return gpd.GeoDataFrame(
        {
            "label": ["small vehicle"] * n,
            "confidence": confidence or [0.9] * n,
            "touches_edge": [i in edge for i in range(n)],
        },
        geometry=list(shapes),
        crs=UTM,
    )


@pytest.fixture
def zones():
    squares = [box(X, Y, X + 100, Y + 100), box(X + 200, Y, X + 300, Y + 100)]
    return gpd.GeoDataFrame({"zone": ["a", "b"]}, geometry=squares, crs=UTM)


def counts(score):
    return score["true_positives"], score["false_positives"], score["false_negatives"]


def test_iou_known_values():
    square = box(0, 0, 2, 2)
    result = ev.iou_matrix([square], [square, box(1, 0, 3, 2), box(5, 5, 6, 6)])
    assert result[0] == pytest.approx([1, 1 / 3, 0])


def test_found_false_and_missed_per_zone(zones):
    truth = labels(car(20, 20), car(40, 20, angle=30), car(220, 20), car(240, 20))
    found = detections(car(20, 20), car(40, 20, angle=30), car(70, 70), car(220, 20))
    report, mistakes = ev.evaluate(found, truth, zones)
    assert counts(report["zones"]["a"]) == (2, 1, 0)
    assert counts(report["zones"]["b"]) == (1, 0, 1)
    assert counts(report["overall"]) == (3, 1, 1)
    assert report["overall"]["precision"] == report["overall"]["recall"] == 0.75
    assert sorted(zip(mistakes["mistake"], mistakes["zone"])) == [("false positive", "a"), ("missed", "b")]


def test_second_box_on_one_vehicle_is_a_mistake(zones):
    truth = labels(car(20, 20), car(220, 20))
    found = detections(car(20.3, 20), car(20, 20), car(220, 20), confidence=[0.5, 0.9, 0.9])
    report, mistakes = ev.evaluate(found, truth, zones)
    assert counts(report["overall"]) == (2, 1, 0)
    assert mistakes["confidence"].tolist() == [0.5]


def test_too_little_overlap_is_both_false_and_missed(zones):
    # Shifting a 5 m car by 2 m gives an IoU of 3/7, just under 0.5.
    report, _ = ev.evaluate(
        detections(car(22, 20), car(220, 20)), labels(car(20, 20), car(220, 20)), zones
    )
    assert counts(report["overall"]) == (1, 1, 1)


def test_unsure_labels_count_neither_way(zones):
    truth = labels(car(20, 20), car(40, 20), car(60, 20), car(220, 20), unsure=(1, 2))
    found = detections(car(20, 20), car(40, 20), car(220, 20))  # one unsure found, one not
    report, _ = ev.evaluate(found, truth, zones)
    assert counts(report["overall"]) == (2, 0, 0)
    assert report["unsure_labels_ignored"] == 2


def test_everything_outside_the_zones_is_ignored(zones):
    truth = labels(car(20, 20), car(220, 20), car(150, 20))
    found = detections(car(20, 20), car(220, 20), car(150, 20), car(150, 60))
    report, _ = ev.evaluate(found, truth, zones)
    assert counts(report["overall"]) == (2, 0, 0)


def test_vehicle_on_the_zone_line_is_not_a_false_positive(zones):
    # Drawn centre just outside, detected centre just inside.
    truth = labels(car(100.2, 50), car(20, 20), car(220, 20))
    found = detections(car(99.8, 50), car(20, 20), car(220, 20))
    report, _ = ev.evaluate(found, truth, zones)
    assert counts(report["overall"]) == (2, 0, 0)


def test_size_error_is_ours_minus_drawn_without_cut_off_boxes(zones):
    truth = labels(car(20, 20), car(40, 20, angle=30), car(220, 20))
    found = detections(
        car(20, 20, 5.2, 2.1), car(40, 20, 5.2, 2.1, angle=30), car(220, 20, 3, 2), edge=(2,)
    )
    report, _ = ev.evaluate(found, truth, zones)
    assert counts(report["overall"]) == (3, 0, 0)
    size = report["size_error_m"]
    assert size["vehicles"] == 2
    assert size["length_m"] == pytest.approx({"median": 0.2, "median_absolute": 0.2}, abs=0.002)
    assert size["width_m"] == pytest.approx({"median": 0.1, "median_absolute": 0.1}, abs=0.002)


def test_no_detections(zones):
    report, _ = ev.evaluate(detections(), labels(car(20, 20), car(220, 20)), zones)
    assert counts(report["overall"]) == (0, 0, 2)
    assert report["overall"]["precision"] is None
    assert "size_error_m" not in report


def test_unlabelled_zone_is_refused(zones):
    with pytest.raises(ValueError, match="No labels yet in: b"):
        ev.evaluate(detections(car(20, 20)), labels(car(20, 20)), zones)


def test_wilson_interval_known_value():
    assert ev.wilson_interval(90, 100) == pytest.approx([0.826, 0.945], abs=0.001)
    assert ev.wilson_interval(0, 0) is None


def test_command_writes_report_and_mistakes(zones, tmp_path, capsys):
    labels(car(20, 20), car(220, 20)).to_file(tmp_path / "labels.gpkg", layer="labels")
    zones.to_crs(4326).to_file(tmp_path / "zones.geojson")
    detections(car(20, 20), car(50, 50)).to_crs(4326).to_file(tmp_path / "run.geojson")
    args = [str(tmp_path / "run.geojson"), "--labels", str(tmp_path / "labels.gpkg"),
            "--zones", str(tmp_path / "zones.geojson")]
    assert ev.main(args) == 0
    assert counts(json.loads((tmp_path / "run.eval.json").read_text())["overall"]) == (1, 1, 1)
    assert len(gpd.read_file(tmp_path / "run.mistakes.gpkg")) == 2
    assert "OVERALL" in capsys.readouterr().out


def test_vehicle_drawn_twice_is_reported(tmp_path):
    labels(car(20, 20), car(20.2, 20)).to_file(tmp_path / "labels.gpkg", layer="labels")
    with pytest.raises(ValueError, match="drawn twice near .*: 4930"):
        ev.load_labels(tmp_path / "labels.gpkg")


def test_labels_without_a_shape_are_skipped(tmp_path, capsys):
    labels(car(20, 20), Polygon(), car(40, 20)).to_file(tmp_path / "labels.gpkg", layer="labels")
    assert len(ev.load_labels(tmp_path / "labels.gpkg")) == 2
    assert "Skipping 1" in capsys.readouterr().err


def test_command_accepts_a_run_that_found_nothing(zones, tmp_path):
    labels(car(20, 20), car(220, 20)).to_file(tmp_path / "labels.gpkg", layer="labels")
    zones.to_crs(4326).to_file(tmp_path / "zones.geojson")
    (tmp_path / "run.geojson").write_text('{"type": "FeatureCollection", "features": []}')
    args = [str(tmp_path / "run.geojson"), "--labels", str(tmp_path / "labels.gpkg"),
            "--zones", str(tmp_path / "zones.geojson")]
    assert ev.main(args) == 0
    assert counts(json.loads((tmp_path / "run.eval.json").read_text())["overall"]) == (0, 0, 2)
