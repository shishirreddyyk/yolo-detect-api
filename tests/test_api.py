"""API tests. Run with: DETECTOR=stub pytest -q

Uses the stub detector so the suite needs no model weights and no torch
(the same way CI runs).
"""
import os

os.environ.setdefault("DETECTOR", "stub")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_detect_returns_detections():
    files = {"file": ("x.jpg", b"dummy-bytes", "image/jpeg")}
    resp = client.post("/detect", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["detections"][0]["label"] == "person"
    assert body["detections"][0]["bbox"] == [10.0, 12.0, 120.0, 240.0]
    assert "inference_ms" in body


def test_conf_out_of_range_is_rejected():
    files = {"file": ("x.jpg", b"x", "image/jpeg")}
    resp = client.post("/detect", files=files, params={"conf": 1.5})
    assert resp.status_code == 422


def test_stats_track_requests():
    files = {"file": ("x.jpg", b"x", "image/jpeg")}
    client.post("/detect", files=files)
    stats = client.get("/stats").json()
    assert stats["count"] >= 1
    assert "p95_ms" in stats
