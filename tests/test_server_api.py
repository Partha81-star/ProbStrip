from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from server import models
from server.catalog import MODALITY_CATALOG
from server.main import app

ROOT = Path(__file__).resolve().parents[1]
RETINAL_SAMPLE = ROOT / "test_results" / "Image_14L_input.png"


class _ConstantClassifier(torch.nn.Module):
    def __init__(self, probability):
        super().__init__()
        self.logit = torch.logit(torch.tensor(float(probability)))

    def forward(self, inputs):
        return self.logit.reshape(1, 1)


class _Boxes:
    def __init__(self, boxes, confidences):
        self.xyxy = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor(confidences, dtype=torch.float32)


class _Prediction:
    def __init__(self, boxes, confidences):
        self.boxes = _Boxes(boxes, confidences)


class _FakeYolo:
    def predict(self, **kwargs):
        return [_Prediction([[20, 20, 80, 90]], [0.71])]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(models, "pneumonia_model", lambda: _ConstantClassifier(0.83))
    monkeypatch.setattr(models, "fracture_model", lambda: _FakeYolo())
    return TestClient(app)


def _png(image):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    return encoded.tobytes()


def _skin_image():
    image = np.full((300, 300, 3), 220, dtype=np.uint8)
    cv2.circle(image, (150, 150), 45, (60, 45, 35), -1)
    return image


def _post(client, image_bytes, modality, **fields):
    data = {"modality": modality, **{k: str(v) for k, v in fields.items()}}
    return client.post(
        "/api/analyze",
        files={"file": ("scan.png", image_bytes, "image/png")},
        data=data,
    )


def test_health_reports_models_and_version(client):
    body = client.get("/api/health").json()

    assert body["status"] == "ok"
    assert set(body["models"]) == {entry["id"] for entry in MODALITY_CATALOG}


def test_modalities_label_engines_honestly(client):
    entries = client.get("/api/modalities").json()

    assert [entry["id"] for entry in entries] == ["retina", "bone", "chest", "breast", "skin", "blood"]
    engines = {entry["id"]: entry["engine"] for entry in entries}
    assert engines["chest"] == "trained"
    assert engines["skin"] == "rule-based"
    assert all(entry["limits"] for entry in entries)


def test_skin_analysis_returns_report_ready_result(client):
    response = _post(client, _png(_skin_image()), "skin")

    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "general"
    assert body["modality"]["id"] == "skin"
    assert "Benign" in body["finding"]["primary_condition"]
    assert body["images"]["overlay"].startswith("data:image/jpeg;base64,")
    assert body["images"]["height"].startswith("data:image/png;base64,")
    assert body["priority"]["label"] in {"Routine", "Review soon", "Review first"}
    assert body["payload"]["automated_diagnosis"]["primary_condition"] == body["finding"]["primary_condition"]
    assert body["finding"]["patient_explanation"]["patient_summary"]


def test_chest_analysis_uses_classifier_score(client):
    image = np.full((200, 200, 3), 110, dtype=np.uint8)
    body = _post(client, _png(image), "chest").json()

    assert body["finding"]["primary_condition"] == "Pneumonia pattern detected"
    assert body["finding"]["model_score"] == 83.0
    assert body["priority"]["rank"] == 3


def test_bone_analysis_reports_fracture_boxes(client):
    image = np.full((160, 160, 3), 90, dtype=np.uint8)
    body = _post(client, _png(image), "bone").json()

    assert body["finding"]["primary_condition"] == "Fracture pattern detected"
    assert body["finding"]["detections"][0]["confidence"] == pytest.approx(0.71, abs=1e-4)


@pytest.mark.skipif(not models._is_real_weights(models.RETINAL_CHECKPOINT), reason="retinal weights not present")
def test_retinal_analysis_returns_vessel_map_and_uncertainty(client):
    body = _post(client, RETINAL_SAMPLE.read_bytes(), "retina", mc_samples=5).json()

    assert body["kind"] == "retinal"
    assert body["payload"]["vessel_measures"]["visible_vessel_coverage_percent"] >= 0
    if body["outcome"]["level"] != "retake":
        assert body["images"]["probability"].startswith("data:image/png;base64,")
        assert body["images"]["uncertainty"].startswith("data:image/png;base64,")


def test_unknown_modality_is_rejected(client):
    response = _post(client, _png(_skin_image()), "brain-mri")

    assert response.status_code == 422
    assert "Unknown imaging type" in response.json()["detail"]


def test_non_image_upload_is_rejected_with_guidance(client):
    response = _post(client, b"not an image", "skin")

    assert response.status_code == 422
    assert "PNG, JPEG, or TIFF" in response.json()["detail"]


def test_pdf_report_round_trip(client):
    body = _post(client, _png(_skin_image()), "skin").json()
    response = client.post(
        "/api/report/pdf",
        json={
            "kind": body["kind"],
            "payload": body["payload"],
            "original": body["images"]["original"],
            "overlay": body["images"]["overlay"],
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert body["case_id"] in response.headers["content-disposition"]


def test_pdf_rejects_non_data_url_images(client):
    body = _post(client, _png(_skin_image()), "skin").json()
    response = client.post(
        "/api/report/pdf",
        json={"kind": "general", "payload": body["payload"], "original": "https://example.com/x.png"},
    )

    assert response.status_code == 422


def test_scan_results_include_follow_up_guidance(client):
    body = _post(client, _png(_skin_image()), "skin").json()

    assert len(body["guidance"]["questions"]) == 3
    assert body["guidance"]["seek_care_now_if"].startswith("Get urgent care")


def test_symptom_endpoints(client):
    catalog = client.get("/api/symptoms").json()
    assessed = client.post(
        "/api/symptoms/assess",
        json={"symptoms": ["fever", "cough_phlegm", "shortness_breath"], "age": 40},
    )
    rejected = client.post("/api/symptoms/assess", json={"symptoms": []})

    assert catalog["groups"]
    assert assessed.status_code == 200
    assert assessed.json()["conditions"][0]["id"] == "pneumonia"
    assert rejected.status_code == 422


def test_calculator_endpoints(client):
    catalog = client.get("/api/calculators").json()
    result = client.post("/api/calculators/bmi", json={"inputs": {"weight_kg": 70, "height_cm": 175}})
    invalid = client.post("/api/calculators/bmi", json={"inputs": {"weight_kg": 70}})
    unknown = client.post("/api/calculators/astrology", json={"inputs": {}})

    assert any(entry["id"] == "news2" for entry in catalog)
    assert result.json()["score"] == 22.9
    assert invalid.status_code == 422
    assert unknown.status_code == 404


def test_pdf_includes_clinician_sign_off(client):
    from io import BytesIO

    from pypdf import PdfReader

    body = _post(client, _png(_skin_image()), "skin").json()
    payload = {
        **body["payload"],
        "clinician_review": {
            "status": "reviewed",
            "reviewer": "Dr Asha Rao",
            "impression": "Benign naevus",
            "recommendation": "Routine skin check in 12 months",
            "reviewed_at": "2026-12-25T10:00:00Z",
        },
    }
    response = client.post("/api/report/pdf", json={"kind": "general", "payload": payload})
    text = "".join(page.extract_text() for page in PdfReader(BytesIO(response.content)).pages)

    assert "Dr Asha Rao" in text
    assert "Routine skin check" in text


def test_web_client_is_served_with_deep_link_fallback(client):
    home = client.get("/")
    deep = client.get("/reports")
    script = client.get("/js/main.js")

    assert home.status_code == 200 and "ProbStrip" in home.text
    assert deep.status_code == 200 and '<main id="main"' in deep.text
    assert script.status_code == 200


def test_unknown_api_route_returns_json_404(client):
    response = client.get("/api/does-not-exist")

    assert response.status_code == 404
    assert response.json()["detail"]
