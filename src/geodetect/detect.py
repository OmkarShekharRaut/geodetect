"""Detect vehicles in a single tile with a YOLO oriented-bounding-box model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

VEHICLE_CLASSES = ("small vehicle", "large vehicle")
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.5
# Upper limit per tile. Set explicitly so a packed car park is not silently cut off.
MAX_DETECTIONS = 2000


@dataclass(frozen=True)
class Detection:
    """One vehicle, in the pixel coordinates of the tile it was found in."""

    corners: np.ndarray  # 4 x 2 array of (col, row), in order around the box
    confidence: float
    label: str


class VehicleDetector:
    """Loads the model once, then runs it on one tile at a time."""

    def __init__(
        self,
        weights: str | Path,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
    ):
        # Without this check Ultralytics may try to download a missing file.
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}")

        self.model = YOLO(weights)
        if self.model.task != "obb":
            raise ValueError(f"{weights} is a '{self.model.task}' model, an 'obb' model is needed")

        # Look classes up by name: ids differ between models, names are meaningful.
        self.class_ids = [i for i, name in self.model.names.items() if name in VEHICLE_CLASSES]
        if not self.class_ids:
            raise ValueError(f"{weights} has none of the classes {VEHICLE_CLASSES}")

        self.confidence = confidence
        self.iou = iou

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return the vehicles found in an RGB image (height x width x 3, uint8)."""
        result = self.model.predict(
            # Ultralytics expects NumPy images in BGR order, as OpenCV loads them.
            np.ascontiguousarray(image[..., ::-1]),
            # Run at the tile's own size. The default would shrink it to 640 px and
            # undo the resolution chosen in tiling.py.
            imgsz=max(image.shape[:2]),
            conf=self.confidence,
            iou=self.iou,
            classes=self.class_ids,
            max_det=MAX_DETECTIONS,
            verbose=False,
        )[0]

        obb = result.obb.cpu().numpy()
        return [
            Detection(corners.astype(float), float(confidence), result.names[int(class_id)])
            for corners, confidence, class_id in zip(obb.xyxyxyxy, obb.conf, obb.cls)
        ]
