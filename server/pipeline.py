"""Run one screening workflow and shape the result for the web client.

``analyze_steps`` is a generator that yields a request whenever a neural network has
to run, and receives the answer back. The server answers with PyTorch (``analyze``);
the in-browser engine answers the same requests with ONNX Runtime, so both share
every other step. Requests:

- ``{"task": "retina", "input": float32 (1, 1, H, W), "passes": n}``
  -> float32 (n, H, W) sigmoid probabilities from MC-dropout passes
- ``{"task": "chest", "input": float32 (1, 1, 28, 28)}`` -> pneumonia probability
- ``{"task": "bone", "image": uint8 RGB}`` -> list of fracture detections

This module imports no PyTorch, so it also runs under Pyodide.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone

import cv2
import numpy as np

from clinical.blood_cell_detection import detect_blood_cells
from clinical.breast_ultrasound import detect_breast_ultrasound
from clinical.care_guidance import guidance_for
from clinical.chest_detection import pneumonia_finding, pneumonia_input
from clinical.fracture_detection import fracture_report
from clinical.general_reporting import make_general_report_payload
from clinical.modalities import analyze_general_image
from clinical.patient_explanation import explain_model_result
from clinical.reporting import make_case_id, make_report_payload
from clinical.retinal_pipeline import finish_retinal, prepare_retinal, retinal_finding
from clinical.skin_detection import detect_skin_lesion
from server.catalog import CATALOG_BY_ID
from server.imaging import decode_image, resize_for_review, to_data_url

RISK_PRIORITY = {"High": 3, "Moderate": 2, "Low": 1}


def to_jsonable(value):
    """Convert numpy scalars/arrays and tuples into plain JSON types."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 64 else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _api_key():
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def _height_map(gray: np.ndarray, maximum_side: int = 256) -> str:
    """A small grayscale image the client turns into a 3D relief surface."""
    height, width = gray.shape[:2]
    scale = min(1.0, maximum_side / max(height, width))
    small = cv2.resize(
        gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA
    )
    return to_data_url(small, fmt="png")


def _quality_rows_retinal(quality) -> dict:
    mapping = {"Good": "pass", "Review": "review", "Retake": "fail"}
    return {
        "score": quality.score,
        "status": quality.status,
        "summary": quality.summary,
        "checks": [
            {
                "name": check.name,
                "value": round(float(check.value), 1),
                "unit": check.unit,
                "status": mapping.get(check.status, "review"),
                "guidance": check.guidance,
            }
            for check in quality.checks
        ],
    }


def _quality_rows_general(quality: dict) -> dict:
    failed = [check["name"] for check in quality["checks"] if not check["ok"]]
    return {
        "score": quality["score"],
        "status": quality["status"],
        "summary": (
            "The image passed the technical quality checks."
            if not failed
            else "Check these before relying on the result: " + ", ".join(failed) + "."
        ),
        "checks": [
            {
                "name": check["name"],
                "value": check["value"],
                "unit": check["unit"],
                "status": "pass" if check["ok"] else "review",
                "guidance": "",
            }
            for check in quality["checks"]
        ],
    }


def priority_for(finding: dict, quality_status: str) -> dict:
    """Worklist priority a clinician can sort by. Not a diagnosis."""
    risk = finding.get("risk_level", "Low")
    rank = RISK_PRIORITY.get(risk, 1)
    if "retake" in quality_status.lower() or "poor" in quality_status.lower():
        rank = max(rank, 2)
    label = {3: "Review first", 2: "Review soon", 1: "Routine"}[rank]
    return {"rank": rank, "label": label}


def _retinal(rgb, options):
    prepared = prepare_retinal(rgb)
    passes = None
    if prepared["model_input"] is not None:
        passes = yield {
            "task": "retina",
            "input": prepared["model_input"],
            "passes": int(options["mc_samples"]),
        }
    case = finish_retinal(
        prepared,
        passes,
        decision_threshold=options["decision_threshold"],
        uncertainty_threshold=options["uncertainty_threshold"],
    )
    finding = retinal_finding(case)
    images = {"original": to_data_url(case["display"], fmt="png")}
    if case["prediction"] is not None:
        probability = (np.clip(case["prediction"], 0, 1) * 255).astype(np.uint8)
        images.update(
            {
                "overlay": to_data_url(case["overlay"], fmt="png"),
                "probability": to_data_url(probability, fmt="png"),
                "uncertainty": to_data_url(case["heat"], fmt="png"),
                "height": _height_map(probability),
            }
        )
    else:
        gray = cv2.cvtColor(case["display"], cv2.COLOR_RGB2GRAY)
        images["height"] = _height_map(gray)
    return {
        "kind": "retinal",
        "case": case,
        "finding": finding,
        "quality": _quality_rows_retinal(case["quality"]),
        "quality_status": case["quality"].status,
        "measures": case["measures"],
        "images": images,
    }


def _general(rgb, modality, options):
    original = resize_for_review(rgb)
    base = analyze_general_image(
        original,
        modality["label"],
        clip_limit=options["clip_limit"],
        edge_sensitivity=options["edge_sensitivity"],
        invert=options["invert"],
    )
    overlay = base["overlay"]
    extra = {}
    modality_id = modality["id"]
    if modality_id == "bone":
        detections = yield {"task": "bone", "image": original}
        detected = fracture_report(original, detections)
        overlay = detected["overlay"]
    elif modality_id == "chest":
        probability = yield {"task": "chest", "input": pneumonia_input(original)}
        detected = pneumonia_finding(probability)
    elif modality_id == "breast":
        detected = detect_breast_ultrasound(original)
        overlay = detected["overlay"]
    elif modality_id == "skin":
        detected = detect_skin_lesion(original)
        overlay = detected["overlay"]
    elif modality_id == "blood":
        detected = detect_blood_cells(original)
        overlay = detected["overlay"]
    else:  # pragma: no cover - catalog and dispatcher are kept in step by tests
        raise ValueError(f"Unsupported imaging type: {modality_id}")
    finding = detected["finding"]
    if modality_id == "blood":
        extra["cell_counts"] = finding.get("cell_counts", {})
    return {
        "kind": "general",
        "original": original,
        "overlay": overlay,
        "base": base,
        "finding": finding,
        "quality": _quality_rows_general(base["quality"]),
        "quality_status": base["quality"]["status"],
        "measures": extra,
        "images": {
            "original": to_data_url(original),
            "overlay": to_data_url(overlay),
            "enhanced": to_data_url(base["enhanced"]),
            "height": _height_map(base["enhanced"]),
        },
    }


def drive(steps, answer):
    """Run an ``analyze_steps`` generator, answering each model request with ``answer``."""
    try:
        request = next(steps)
        while True:
            request = steps.send(answer(request))
    except StopIteration as finished:
        return finished.value


def analyze(image_bytes: bytes, modality_id: str, options: dict | None = None) -> dict:
    """Run a workflow on the server, answering model requests with PyTorch."""
    from server import models

    return drive(analyze_steps(image_bytes, modality_id, options), models.answer)


def analyze_steps(image_bytes: bytes, modality_id: str, options: dict | None = None):
    modality = CATALOG_BY_ID.get(modality_id)
    if modality is None:
        raise ValueError(f"Unknown imaging type '{modality_id}'.")
    options = {
        "mc_samples": 10,
        "decision_threshold": 0.5,
        "uncertainty_threshold": 0.02,
        "clip_limit": 2.5,
        "edge_sensitivity": 1.0,
        "invert": False,
        "language": "English",
        **(options or {}),
    }
    rgb = decode_image(image_bytes)
    fingerprint = hashlib.sha256(image_bytes).hexdigest()[:12]
    case_id = make_case_id()

    if modality_id == "retina":
        result = yield from _retinal(rgb, options)
        case = result.pop("case")
        payload = make_report_payload(
            case_id,
            case["quality"],
            case["measures"],
            case["outcome"],
            {
                "model": "ProbStrip StripConv U-Net",
                "mc_samples": options["mc_samples"],
                "decision_threshold": options["decision_threshold"],
                "uncertainty_threshold": options["uncertainty_threshold"],
                "image_fingerprint": fingerprint,
            },
            language=options["language"],
        )
        result["outcome"] = case["outcome"]
    else:
        result = yield from _general(rgb, modality, options)
        payload = None

    finding = result["finding"]
    finding["patient_explanation"] = explain_model_result(
        finding, modality["label"], api_key=_api_key()
    )
    if modality_id == "retina":
        payload["diagnosis"] = finding
        payload["diagnosis_message"] = "Retinal vessel screening completed."
    else:
        payload = make_general_report_payload(
            case_id,
            modality["label"],
            result["base"]["quality"],
            result["base"]["edge_area_percent"],
            fingerprint,
            automated_diagnosis=finding,
        )

    response = {
        "case_id": case_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": result["kind"],
        "modality": {key: modality[key] for key in ("id", "label", "title", "engine", "engine_label", "model")},
        "finding": finding,
        "quality": result["quality"],
        "measures": result["measures"],
        "outcome": result.get("outcome"),
        "priority": priority_for(finding, result["quality_status"]),
        "guidance": guidance_for(modality_id, finding),
        "images": result["images"],
        "payload": payload,
        "image_fingerprint": fingerprint,
    }
    return to_jsonable(response)
