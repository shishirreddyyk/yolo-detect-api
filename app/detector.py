"""Object detector backends.

- UltralyticsDetector: wraps a pretrained YOLO model (real inference).
- StubDetector: deterministic, no model/torch - used by tests and CI.

The backend is selected by the DETECTOR env var ("ultralytics" by default,
"stub" for tests). Heavy imports (ultralytics/torch, PIL) are done lazily so
the stub path runs with none of them installed.
"""
import io
import os
from dataclasses import dataclass
from typing import List, Protocol


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2] in pixels


class Detector(Protocol):
    def detect(self, image_bytes: bytes, conf: float = 0.25) -> List[Detection]:
        ...


class StubDetector:
    """Returns a fixed detection. Ignores image content so tests need no model."""

    def detect(self, image_bytes: bytes, conf: float = 0.25) -> List[Detection]:
        return [Detection(label="person", confidence=0.91, bbox=[10.0, 12.0, 120.0, 240.0])]


class UltralyticsDetector:
    """Runs a pretrained YOLO model over an uploaded image."""

    def __init__(self, weights: str = "yolov8n.pt") -> None:
        from ultralytics import YOLO  # lazy: keeps torch out of the stub path

        self.model = YOLO(weights)

    def detect(self, image_bytes: bytes, conf: float = 0.25) -> List[Detection]:
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        results = self.model.predict(image, conf=conf, verbose=False)

        detections: List[Detection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls[0])
                detections.append(
                    Detection(
                        label=names.get(cls_id, str(cls_id)),
                        confidence=float(box.conf[0]),
                        bbox=[float(v) for v in box.xyxy[0].tolist()],
                    )
                )
        return detections


_detector: Detector | None = None


def get_detector() -> Detector:
    global _detector
    if _detector is None:
        backend = os.getenv("DETECTOR", "ultralytics")
        if backend == "stub":
            _detector = StubDetector()
        else:
            _detector = UltralyticsDetector(os.getenv("YOLO_WEIGHTS", "yolov8n.pt"))
    return _detector
