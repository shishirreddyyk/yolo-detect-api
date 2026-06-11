# YOLO Detect API

An object-detection inference service: a **FastAPI** endpoint accepts an image,
runs a pretrained **YOLO** model (Ultralytics YOLOv8), and returns detected
objects - label, confidence, and bounding box - as JSON, or as an annotated
image. Per-request inference latency is tracked and exposed at `/stats`.

This is a scaled-down version of the "deploy, monitor, and scale object
detection models in production" work the role centers on - the same shape as
running detection over drone imagery, just with a general-purpose model.

## Endpoints

| Method | Path             | Purpose                                          |
|--------|------------------|--------------------------------------------------|
| GET    | `/health`        | Liveness check                                   |
| POST   | `/detect`        | Detect objects in an uploaded image, JSON result |
| POST   | `/detect/image`  | Same, but returns the image with boxes drawn     |
| GET    | `/stats`         | Rolling inference-latency stats (p50/p95/p99)    |

`POST /detect` takes a multipart `file` and an optional `conf` query param
(confidence threshold, 0-1). Swagger UI is at `/docs`.

```json
// POST /detect  ->
{
  "detections": [
    {"label": "person", "confidence": 0.93, "bbox": [48.1, 90.4, 245.0, 712.8]}
  ],
  "count": 1,
  "inference_ms": 38.2
}
```

## Design

- `app/main.py`     - FastAPI routes
- `app/detector.py` - `Detector` interface with two backends:
  - `UltralyticsDetector` - real YOLO inference (default)
  - `StubDetector` - deterministic, no model/torch (tests + CI)
- `app/metrics.py`  - rolling latency tracker behind `/stats`
- `app/models.py`   - Pydantic response schemas

The backend is chosen by the `DETECTOR` env var. Tests set `DETECTOR=stub` so
they need no weights and no torch.

## Run it (Docker - real YOLO)

```bash
docker build -t yolo-detect-api .
docker run -p 8000:8000 yolo-detect-api
```

The image pre-downloads `yolov8n.pt` at build time. Then:

```bash
curl -X POST localhost:8000/detect -F "file=@your_image.jpg"
curl -X POST localhost:8000/detect/image -F "file=@your_image.jpg" --output out.png
curl localhost:8000/stats
```

## Run it (local)

```bash
pip install -r requirements.txt -r requirements-ml.txt
# first call downloads yolov8n.pt (~6 MB) from the Ultralytics release
uvicorn app.main:app --reload
```

## Tests

No model, no torch - uses the stub backend (same as CI):

```bash
DETECTOR=stub pytest -q
```

CI runs on every push via `.github/workflows/ci.yml`.

## Get your REAL numbers (for the resume)

Run the service (Docker), then fire a batch of images at `/detect` and read
`/stats`:

```bash
for img in samples/*.jpg; do curl -s -X POST localhost:8000/detect -F "file=@$img" > /dev/null; done
curl -s localhost:8000/stats
```

Use the reported `avg_ms` / `p95_ms` on your resume - measured, not invented.
Note whether you ran on CPU or GPU; it matters a lot for the number.

## Deployment notes

Single Dockerfile, stateless service - scale horizontally behind a load
balancer on AWS/Kubernetes. For higher throughput, run the model on GPU nodes
and batch requests; for bursty loads, put a queue (Celery/Redis) in front and
process detections asynchronously.
