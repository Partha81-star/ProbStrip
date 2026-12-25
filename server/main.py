"""ProbStrip web service: JSON API plus the static single-page client.

Run locally with:
    uvicorn server.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from clinical.pdf_reporting import general_report_as_pdf, retinal_report_as_pdf
from clinical.risk_calculators import CalculatorError, calculator_catalog, run_calculator
from clinical.symptom_checker import SymptomInputError, assess_symptoms, symptom_catalog
from server import models
from server.catalog import MODALITY_CATALOG
from server.imaging import MAX_UPLOAD_BYTES, ImageError, from_data_url
from server.pipeline import analyze

LOGGER = logging.getLogger("probstrip")
APP_VERSION = "2.0.0"
WEB_ROOT = Path(__file__).resolve().parents[1] / "web"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Deployments set PROBSTRIP_PRELOAD=1 so models load in the background at startup
    # while the web client is already being served.
    if os.getenv("PROBSTRIP_PRELOAD") == "1":
        threading.Thread(target=models.preload, name="model-preload", daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="ProbStrip",
    version=APP_VERSION,
    description="AI-assisted medical image screening with uncertainty, for patients and clinicians.",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    path = request.url.path
    if path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    elif path.startswith(("/fonts/", "/vendor/")):
        # Versioned third-party files that rarely change.
        response.headers.setdefault("Cache-Control", "public, max-age=604800")
    else:
        # App code: browsers revalidate with the ETag, so a deploy shows up on the next load.
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": APP_VERSION,
        "device": models.DEVICE,
        "models": models.checkpoint_status(),
        "explanations": "language-model" if (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")) else "built-in",
    }


@app.get("/api/modalities")
def modalities():
    status = models.checkpoint_status()
    return [{**entry, "available": status.get(entry["id"], False)} for entry in MODALITY_CATALOG]


@app.post("/api/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    modality: str = Form(...),
    mc_samples: int = Form(10, ge=5, le=20),
    decision_threshold: float = Form(0.5, ge=0.2, le=0.9),
    uncertainty_threshold: float = Form(0.02, ge=0.0001, le=0.1),
    clip_limit: float = Form(2.5, ge=1.0, le=5.0),
    edge_sensitivity: float = Form(1.0, ge=0.5, le=2.0),
    invert: bool = Form(False),
    language: Literal["English", "Hindi"] = Form("English"),
):
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    options = {
        "mc_samples": mc_samples,
        "decision_threshold": decision_threshold,
        "uncertainty_threshold": uncertainty_threshold,
        "clip_limit": clip_limit,
        "edge_sensitivity": edge_sensitivity,
        "invert": invert,
        "language": language,
    }
    try:
        return await run_in_threadpool(analyze, image_bytes, modality, options)
    except ImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class ReportRequest(BaseModel):
    kind: Literal["retinal", "general"]
    payload: dict
    original: str | None = Field(default=None, description="Original image as a data URL")
    overlay: str | None = Field(default=None, description="Result overlay as a data URL")


@app.post("/api/report/pdf")
def report_pdf(request: ReportRequest):
    try:
        original = from_data_url(request.original)
        overlay = from_data_url(request.overlay)
        builder = retinal_report_as_pdf if request.kind == "retinal" else general_report_as_pdf
        pdf = builder(request.payload, original, overlay)
    except ImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"The report data is incomplete: {exc}") from exc
    case_id = str(request.payload.get("case_id", "probstrip-report"))
    safe_name = "".join(ch for ch in case_id if ch.isalnum() or ch in "-_") or "probstrip-report"
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.pdf"'},
    )


class SymptomRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list, max_length=40)
    age: float | None = Field(default=None, ge=0, le=120)
    severity: Literal["mild", "moderate", "severe"] = "moderate"
    duration_days: float | None = Field(default=None, ge=0, le=3650)


@app.get("/api/symptoms")
def symptoms():
    return symptom_catalog()


@app.post("/api/symptoms/assess")
def symptoms_assess(request: SymptomRequest):
    try:
        return assess_symptoms(
            request.symptoms,
            age=request.age,
            severity=request.severity,
            duration_days=request.duration_days,
        )
    except SymptomInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class CalculatorRequest(BaseModel):
    inputs: dict = Field(default_factory=dict)


@app.get("/api/calculators")
def calculators():
    return calculator_catalog()


@app.post("/api/calculators/{calculator_id}")
def calculate(calculator_id: str, request: CalculatorRequest):
    try:
        return run_calculator(calculator_id, request.inputs)
    except CalculatorError as exc:
        status = 404 if str(exc).startswith("Unknown calculator") else 422
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.exception_handler(404)
async def spa_fallback(request, exc):
    """Unknown non-API paths load the client so deep links work."""
    if request.url.path.startswith("/api/") or not (WEB_ROOT / "index.html").is_file():
        detail = getattr(exc, "detail", "Not found")
        return JSONResponse({"detail": detail}, status_code=404)
    return FileResponse(WEB_ROOT / "index.html")


if WEB_ROOT.is_dir():
    app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="web")
