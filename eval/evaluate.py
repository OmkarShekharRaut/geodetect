"""Score the pipeline's detections against the hand labels.

Run with:  python eval/evaluate.py outputs/sample.geojson

Only the zones count. Inside them every vehicle was labelled, so an unmatched
detection is a mistake. Outside them it may simply be a vehicle nobody labelled.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from geodetect.measure import add_measurements

LABELS = Path("eval/labels.gpkg")
ZONES = Path("eval/zones.geojson")
MIN_IOU = 0.5


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the IoU of every shape in ``a`` (rows) with every shape in ``b`` (columns)."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    shared = shapely.area(shapely.intersection(a, b))
    return shared / (shapely.area(a) + shapely.area(b) - shared)


def match(detections: gpd.GeoDataFrame, labels: gpd.GeoDataFrame, min_iou: float) -> np.ndarray:
    """Return the matched label position for each detection, or -1 for none.

    The most confident detection chooses first and takes the free label it
    overlaps most. Each label is used once, so a second box on the same vehicle
    is a mistake. Certain labels are preferred over unsure ones.
    """
    iou = iou_matrix(detections.geometry.array, labels.geometry.array)
    unsure = labels["unsure"].to_numpy()
    matched = np.full(len(detections), -1)
    free = np.ones(len(labels), dtype=bool)
    for i in np.argsort(-detections["confidence"].to_numpy(), kind="stable"):
        for group in (~unsure, unsure):
            candidates = np.flatnonzero(free & group & (iou[i] >= min_iou))
            if len(candidates):
                matched[i] = candidates[iou[i, candidates].argmax()]
                free[matched[i]] = False
                break
    return matched


def zone_of(shapes: gpd.GeoDataFrame, zones: gpd.GeoDataFrame) -> np.ndarray:
    """Return the name of the zone holding each shape's centre, or None."""
    names = np.full(len(shapes), None, dtype=object)
    for name, area in zip(zones["zone"], zones.geometry):
        names[shapes.geometry.centroid.within(area).to_numpy()] = name
    return names


def wilson_interval(successes: int, total: int) -> list[float] | None:
    """Return the 95% confidence interval for a proportion.

    It treats vehicles as independent. Ours come from only four places, so the
    true uncertainty is somewhat larger.
    """
    if total == 0:
        return None
    z, p = 1.96, successes / total
    centre = p + z**2 / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return [round((centre - spread) / scale, 3), round((centre + spread) / scale, 3)]


def scores(found: int, false: int, missed: int) -> dict:
    detected, real = found + false, found + missed
    return {
        "true_positives": found,
        "false_positives": false,
        "false_negatives": missed,
        "precision": round(found / detected, 3) if detected else None,
        "precision_95": wilson_interval(found, detected),
        "recall": round(found / real, 3) if real else None,
        "recall_95": wilson_interval(found, real),
    }


def evaluate(
    detections: gpd.GeoDataFrame,
    labels: gpd.GeoDataFrame,
    zones: gpd.GeoDataFrame,
    min_iou: float = MIN_IOU,
) -> tuple[dict, gpd.GeoDataFrame]:
    """Return the scores and the individual mistakes. All inputs must share a CRS in metres."""
    detections = detections.reset_index(drop=True)
    labels = labels.reset_index(drop=True)
    labels["unsure"] = labels["unsure"].eq(True).astype(bool)  # an empty tick box means sure

    label_zone = zone_of(labels, zones)
    empty = [name for name in zones["zone"] if name not in set(label_zone)]
    if empty:
        # Scoring an unlabelled zone would call every correct detection a mistake.
        raise ValueError(f"No labels yet in: {', '.join(empty)}")

    matched = match(detections, labels, min_iou)
    counted = ~labels["unsure"].to_numpy() & (label_zone != None)  # noqa: E711 (element-wise)
    was_found = np.isin(np.arange(len(labels)), matched)
    detection_zone = zone_of(detections, zones)
    # Detections matched to an unsure label, or one outside the zones, count neither way.
    is_false = (matched == -1) & (detection_zone != None)  # noqa: E711

    def summarise(name: str | None = None) -> dict:
        in_label_zone = counted if name is None else counted & (label_zone == name)
        in_detection_zone = is_false if name is None else is_false & (detection_zone == name)
        return scores(
            int((in_label_zone & was_found).sum()),
            int(in_detection_zone.sum()),
            int((in_label_zone & ~was_found).sum()),
        )

    report = {
        "min_iou": min_iou,
        "labels": int(counted.sum()),
        "unsure_labels_ignored": int((labels["unsure"].to_numpy() & (label_zone != None)).sum()),  # noqa: E711
        "overall": summarise(),
        "zones": {name: summarise(name) for name in zones["zone"]},
    }

    # Compare sizes only where a whole vehicle was found.
    usable = (matched >= 0) & ~detections["touches_edge"].to_numpy().astype(bool)
    usable[usable] = counted[matched[usable]]
    if usable.any():
        ours = add_measurements(detections[usable])
        drawn = add_measurements(labels.iloc[matched[usable]])
        report["size_error_m"] = {"vehicles": int(usable.sum())}
        for side in ("length_m", "width_m"):
            error = ours[side].to_numpy() - drawn[side].to_numpy()
            report["size_error_m"][side] = {
                "median": round(float(np.median(error)), 3),  # above 0: our boxes run large
                "median_absolute": round(float(np.median(np.abs(error))), 3),
            }

    false = detections[is_false].assign(mistake="false positive", zone=detection_zone[is_false])
    missing = counted & ~was_found
    missed = labels[missing].assign(mistake="missed", zone=label_zone[missing])
    columns = ["mistake", "zone", "geometry"]
    mistakes = pd.concat([false[[*columns, "label", "confidence"]], missed[columns]], ignore_index=True)
    return report, gpd.GeoDataFrame(mistakes, crs=detections.crs)


def load_labels(path: Path) -> gpd.GeoDataFrame:
    """Read the hand labels, stopping if a vehicle seems to have been drawn twice."""
    labels = gpd.read_file(path, layer="labels")
    blank = labels.geometry.isna() | labels.geometry.is_empty
    if blank.any():  # left behind when a drawing is cancelled
        print(f"Skipping {blank.sum()} label(s) with no shape", file=sys.stderr)
        labels = labels[~blank].reset_index(drop=True)
    # Also turns an accidental extra corner into a proper rectangle.
    labels = labels.set_geometry(labels.geometry.minimum_rotated_rectangle())
    overlaps = np.argwhere(np.triu(iou_matrix(labels.geometry.array, labels.geometry.array), 1) > 0.5)
    if len(overlaps):
        places = [
            f"{c.x:.1f}, {c.y:.1f}" for c in labels.geometry.iloc[overlaps[:, 0]].centroid
        ]
        raise ValueError("Vehicles drawn twice near (paste into the QGIS Coordinate box): " + "; ".join(places))
    return labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("detections", type=Path, help="GeoJSON written by geodetect")
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--zones", type=Path, default=ZONES)
    args = parser.parse_args(argv)
    try:
        labels = load_labels(args.labels)
        detections = gpd.read_file(args.detections).to_crs(labels.crs)
        if detections.empty:  # an empty GeoJSON has no columns, so name them
            detections = detections.reindex(columns=["label", "confidence", "touches_edge", "geometry"])
        zones = gpd.read_file(args.zones).to_crs(labels.crs)
        report, mistakes = evaluate(detections, labels, zones)
    except (OSError, ValueError) as error:
        print(f"evaluate: error: {error}", file=sys.stderr)
        return 1

    report = {"detections": str(args.detections), **report}
    args.detections.with_suffix(".eval.json").write_text(json.dumps(report, indent=2))
    # GeoPackage, because it can be opened in QGIS on top of the image.
    mistakes_path = args.detections.with_suffix(".mistakes.gpkg")
    mistakes_path.unlink(missing_ok=True)
    if len(mistakes):
        mistakes.to_file(mistakes_path, driver="GPKG")

    print(f"{'zone':<20}{'found':>7}{'false':>7}{'missed':>8}{'precision':>11}{'recall':>8}")
    for name, s in [*report["zones"].items(), ("OVERALL", report["overall"])]:
        precision, recall = ("-" if s[k] is None else f"{s[k]:.1%}" for k in ("precision", "recall"))
        print(
            f"{name:<20}{s['true_positives']:>7}{s['false_positives']:>7}"
            f"{s['false_negatives']:>8}{precision:>11}{recall:>8}"
        )
    print(json.dumps({k: report["overall"][k] for k in ("precision_95", "recall_95")}))
    print(json.dumps(report.get("size_error_m", "no matched vehicles to compare sizes")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
