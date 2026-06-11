"""Response schemas."""
from typing import List

from pydantic import BaseModel


class Detection(BaseModel):
    label: str
    confidence: float
    bbox: List[float]


class DetectResponse(BaseModel):
    detections: List[Detection]
    count: int
    inference_ms: float
