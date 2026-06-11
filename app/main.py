"""YOLO Detect API - object-detection inference over HTTP.

Upload an image, get back detected objects (label, confidence, bounding box)
as JSON, or an annotated image. Per-request inference latency is tracked and
exposed at /stats.
"""
import io
import time

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import Response

from app.detector import get_detector
from app.metrics import tracker
from app.models import Detection, DetectResponse

app = FastAPI(
    title="YOLO Detect API",
    version="1.0.0",
    description="Object-detection inference over HTTP (FastAPI + Ultralytics YOLO).",
)


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


@app.post("/detect", response_model=DetectResponse, tags=["inference"])
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0, description="Confidence threshold"),
) -> DetectResponse:
    image_bytes = await file.read()

    start = time.perf_counter()
    raw = get_detector().detect(image_bytes, conf=conf)
    elapsed_ms = (time.perf_counter() - start) * 1000
    tracker.record(elapsed_ms)

    detections = [
        Detection(
            label=d.label,
            confidence=round(d.confidence, 4),
            bbox=[round(v, 1) for v in d.bbox],
        )
        for d in raw
    ]
    return DetectResponse(
        detections=detections, count=len(detections), inference_ms=round(elapsed_ms, 2)
    )


@app.post("/detect/image", tags=["inference"])
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
) -> Response:
    """Return the uploaded image with bounding boxes drawn on it."""
    from PIL import Image, ImageDraw

    image_bytes = await file.read()
    detections = get_detector().detect(image_bytes, conf=conf)

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, max(0, y1 - 12)), f"{d.label} {d.confidence:.2f}", fill="red")

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/stats", tags=["system"])
def stats() -> dict:
    return tracker.stats()
