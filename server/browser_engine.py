"""Entry points for the in-browser engine.

When no ProbStrip server is present, the web client loads this module in Pyodide
(Python compiled to WebAssembly). Each function mirrors one API route of
``server.main`` and returns JSON text in the same shape, so reports match the
server. Neural networks run in JavaScript with ONNX Runtime: ``Analysis`` hands
each model request to the page and feeds the answer back into
``server.pipeline.analyze_steps``.

Every function returns ``{"ok": true, "value": ...}`` or
``{"ok": false, "status": <HTTP-like code>, "detail": <message>}``.

Only light modules load at import, so symptom triage and the calculators work
before NumPy and OpenCV have downloaded; analysis and PDFs import them on first use.
"""

from __future__ import annotations

import json

from clinical.risk_calculators import CalculatorError, calculator_catalog, run_calculator
from clinical.symptom_checker import SymptomInputError, assess_symptoms, symptom_catalog

APP_VERSION = "2.0.0"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# The same defaults and limits the API applies to form fields:
# (default, minimum, maximum, type).
OPTION_LIMITS = {
    "mc_samples": (10, 5, 20, int),
    "decision_threshold": (0.5, 0.2, 0.9, float),
    "uncertainty_threshold": (0.02, 0.0001, 0.1, float),
    "clip_limit": (2.5, 1.0, 5.0, float),
    "edge_sensitivity": (1.0, 0.5, 2.0, float),
}


class EngineError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _ok(value) -> str:
    return json.dumps({"ok": True, "value": value})


def _error(status: int, detail: str) -> str:
    return json.dumps({"ok": False, "status": status, "detail": detail})


def _guarded(function):
    """Return API-style errors instead of raising into JavaScript."""

    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except EngineError as exc:
            return _error(exc.status, exc.detail)
        except CalculatorError as exc:
            return _error(404 if str(exc).startswith("Unknown calculator") else 422, str(exc))
        except (SymptomInputError, ValueError) as exc:  # includes server.imaging.ImageError
            return _error(422, str(exc))

    wrapper.__name__ = function.__name__
    wrapper.__doc__ = function.__doc__
    return wrapper


@_guarded
def health() -> str:
    from server.catalog import MODALITY_CATALOG

    return _ok({
        "status": "ok",
        "version": APP_VERSION,
        "device": "browser",
        "engine": "browser",
        "models": {entry["id"]: True for entry in MODALITY_CATALOG},
        "explanations": "built-in",
    })


@_guarded
def modalities() -> str:
    from server.catalog import MODALITY_CATALOG

    return _ok([{**entry, "available": True} for entry in MODALITY_CATALOG])


def _options(raw: dict) -> dict:
    options = {}
    for name, (default, low, high, kind) in OPTION_LIMITS.items():
        if raw.get(name) in (None, ""):
            options[name] = default
            continue
        try:
            value = kind(float(raw[name]))
        except (TypeError, ValueError):
            raise EngineError(422, f"{name} must be a number.") from None
        if not low <= value <= high:
            raise EngineError(422, f"{name} must be between {low} and {high}.")
        options[name] = value
    options["invert"] = str(raw.get("invert", False)).lower() in ("1", "true", "on", "yes")
    language = raw.get("language", "English")
    if language not in ("English", "Hindi"):
        raise EngineError(422, "language must be English or Hindi.")
    options["language"] = language
    return options


class Analysis:
    """One analysis run, stepped by the page.

    Call ``advance()`` to start. While the returned JSON has a ``request``, run that
    model on ``input_bytes()`` (float32, shape ``request.shape``) and call
    ``advance(output_bytes, output_dims)`` with the float32 result. When it returns
    a ``value`` instead, the analysis is finished.
    """

    def __init__(self, image_bytes, modality_id: str, options_json: str):
        from server.pipeline import analyze_steps

        if hasattr(image_bytes, "to_bytes"):  # a JavaScript Uint8Array
            image_bytes = image_bytes.to_bytes()
        image_bytes = bytes(image_bytes)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise EngineError(422, "The image is larger than 20 MB. Export a smaller PNG or JPEG.")
        options = _options(json.loads(options_json or "{}"))
        self._steps = analyze_steps(image_bytes, modality_id, options)
        self._request = None
        self._input = None
        self._image_shape = None

    def input_bytes(self) -> bytes:
        import numpy as np

        return np.ascontiguousarray(self._input, dtype=np.float32).tobytes()

    def _answer(self, output_bytes, output_dims):
        import numpy as np

        from clinical import yolo_onnx

        if hasattr(output_bytes, "to_bytes"):
            output_bytes = output_bytes.to_bytes()
        if hasattr(output_dims, "to_py"):
            output_dims = output_dims.to_py()
        output = np.frombuffer(bytes(output_bytes), dtype=np.float32).reshape([int(d) for d in output_dims])
        task = self._request["task"]
        if task == "retina":
            return output.reshape(self._request["passes"], *self._input.shape[-2:])
        if task == "chest":
            return float(output.reshape(-1)[0])
        if task == "bone":
            return yolo_onnx.detections(output, self._input.shape, self._image_shape)
        raise EngineError(500, f"Unknown model task '{task}'.")

    def _describe(self, request: dict) -> str:
        import numpy as np

        from clinical import yolo_onnx

        self._request = request
        if request["task"] == "bone":
            self._image_shape = request["image"].shape
            self._input = yolo_onnx.prepare(request["image"])
        else:
            self._input = np.asarray(request["input"], dtype=np.float32)
        return json.dumps({
            "ok": True,
            "request": {
                "task": request["task"],
                "shape": list(self._input.shape),
                "passes": int(request.get("passes", 1)),
            },
        })

    @_guarded
    def advance(self, output_bytes=None, output_dims=None) -> str:
        try:
            if self._request is None:
                request = next(self._steps)
            else:
                request = self._steps.send(self._answer(output_bytes, output_dims))
        except StopIteration as finished:
            self._request = self._input = None
            return _ok(finished.value)
        return self._describe(request)


def start_analysis(image_bytes, modality_id: str, options_json: str = "{}"):
    """Create an ``Analysis``, or return error JSON if the input is rejected."""
    try:
        return Analysis(image_bytes, modality_id, options_json)
    except EngineError as exc:
        return _error(exc.status, exc.detail)
    except (ValueError, json.JSONDecodeError) as exc:
        return _error(422, str(exc))


_last_pdf = b""


@_guarded
def pdf_report(request_json: str) -> str:
    """Build a PDF; on success fetch the bytes with ``take_pdf()``."""
    from clinical.pdf_reporting import general_report_as_pdf, retinal_report_as_pdf
    from server.imaging import from_data_url

    global _last_pdf
    request = json.loads(request_json)
    kind = request.get("kind")
    if kind not in ("retinal", "general"):
        raise EngineError(422, "kind must be retinal or general.")
    payload = request.get("payload")
    if not isinstance(payload, dict):
        raise EngineError(422, "The report data is incomplete: payload")
    original = from_data_url(request.get("original"))
    overlay = from_data_url(request.get("overlay"))
    builder = retinal_report_as_pdf if kind == "retinal" else general_report_as_pdf
    try:
        _last_pdf = builder(payload, original, overlay)
    except (KeyError, TypeError) as exc:
        raise EngineError(422, f"The report data is incomplete: {exc}") from exc
    case_id = str(payload.get("case_id", "probstrip-report"))
    safe_name = "".join(ch for ch in case_id if ch.isalnum() or ch in "-_") or "probstrip-report"
    return _ok({"filename": f"{safe_name}.pdf"})


def take_pdf() -> bytes:
    global _last_pdf
    pdf, _last_pdf = _last_pdf, b""
    return pdf


@_guarded
def symptoms() -> str:
    return _ok(symptom_catalog())


@_guarded
def assess(request_json: str) -> str:
    request = json.loads(request_json)
    chosen = request.get("symptoms") or []
    if not isinstance(chosen, list) or len(chosen) > 40:
        raise EngineError(422, "Choose up to 40 symptoms.")
    age = request.get("age")
    if age is not None and not 0 <= float(age) <= 120:
        raise EngineError(422, "Age must be between 0 and 120.")
    duration = request.get("duration_days")
    if duration is not None and not 0 <= float(duration) <= 3650:
        raise EngineError(422, "Duration must be between 0 and 3650 days.")
    severity = request.get("severity", "moderate")
    if severity not in ("mild", "moderate", "severe"):
        raise EngineError(422, "Severity must be mild, moderate, or severe.")
    return _ok(assess_symptoms(chosen, age=age, severity=severity, duration_days=duration))


@_guarded
def calculators() -> str:
    return _ok(calculator_catalog())


@_guarded
def calculate(calculator_id: str, inputs_json: str) -> str:
    return _ok(run_calculator(calculator_id, json.loads(inputs_json or "{}")))
