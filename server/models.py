"""Lazy, thread-safe model loading for the web service."""

from __future__ import annotations

import logging
import os
import threading
import urllib.request
from pathlib import Path

import torch

from models.medical_classifier import CompactMedicalClassifier
from models.probabilistic_unet import ProbabilisticUNet

LOGGER = logging.getLogger("probstrip.models")

APP_ROOT = Path(__file__).resolve().parents[1]
RETINAL_CHECKPOINT = Path(
    os.getenv("PROBSTRIP_CHECKPOINT", APP_ROOT / "checkpoints" / "latest_model.pth")
)
FRACTURE_CHECKPOINT = APP_ROOT / "checkpoints" / "fracture" / "yolov8_localization_fractureAtlas.pt"
PNEUMONIA_CHECKPOINT = (
    APP_ROOT / "checkpoints" / "classifiers" / "pneumoniamnist_pneumonia" / "latest_model.pth"
)
LFS_MEDIA_ROOT = "https://media.githubusercontent.com/media/Partha81-star/ProbStrip/main/"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_lock = threading.Lock()
_cache: dict[str, object] = {}


def _is_real_weights(path: Path) -> bool:
    """A Git LFS pointer is a ~130 byte text file; real weights are megabytes."""
    return path.is_file() and path.stat().st_size > 1024


def ensure_checkpoint(path: Path) -> Path:
    """Return a usable checkpoint, fetching it from Git LFS media if only a pointer exists."""
    if _is_real_weights(path):
        return path
    try:
        relative = path.resolve().relative_to(APP_ROOT).as_posix()
    except ValueError:
        relative = None
    if relative:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            LOGGER.info("Downloading model weights %s", relative)
            urllib.request.urlretrieve(LFS_MEDIA_ROOT + relative, str(path))
        except OSError as exc:
            LOGGER.warning("Could not download %s: %s", relative, exc)
    if not _is_real_weights(path):
        raise FileNotFoundError(
            f"Model weights are missing at {path.name}. No prediction was made."
        )
    return path


def checkpoint_status() -> dict:
    return {
        "retina": _is_real_weights(RETINAL_CHECKPOINT),
        "bone": _is_real_weights(FRACTURE_CHECKPOINT),
        "chest": _is_real_weights(PNEUMONIA_CHECKPOINT),
        "breast": True,
        "skin": True,
        "blood": True,
    }


def _cached(name, loader):
    model = _cache.get(name)
    if model is not None:
        return model
    with _lock:
        model = _cache.get(name)
        if model is None:
            model = loader()
            _cache[name] = model
    return model


def retinal_model():
    def load():
        path = ensure_checkpoint(RETINAL_CHECKPOINT)
        model = ProbabilisticUNet(
            in_channels=1,
            out_channels=1,
            features=[32, 64, 128, 256],
            strip_kernel_size=7,
            dropout_prob=0.2,
        ).to(DEVICE)
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
        model.eval()
        return model

    return _cached("retina", load)


def fracture_model():
    def load():
        path = ensure_checkpoint(FRACTURE_CHECKPOINT)
        # Ultralytics writes settings under this folder; it must exist or the library
        # falls back to creating one in the working directory.
        config_dir = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(APP_ROOT / ".ultralytics")))
        config_dir.mkdir(parents=True, exist_ok=True)
        # No usage analytics or downloads from a server that handles medical images.
        os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics import YOLO

        return YOLO(str(path))

    return _cached("bone", load)


def pneumonia_model():
    def load():
        path = ensure_checkpoint(PNEUMONIA_CHECKPOINT)
        model = CompactMedicalClassifier(in_channels=1)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        return model

    return _cached("chest", load)


def preload() -> None:
    """Load every network once, so the first scan after a deploy isn't slowed by loading."""
    for name, loader in (("retina", retinal_model), ("bone", fracture_model), ("chest", pneumonia_model)):
        try:
            loader()
            LOGGER.info("Loaded %s model", name)
        except Exception as exc:  # a missing model must not stop the other workflows
            LOGGER.warning("Could not preload the %s model: %s", name, exc)


def answer(request: dict):
    """Answer a model request from ``server.pipeline.analyze_steps`` with PyTorch."""
    task = request["task"]
    if task == "retina":
        from clinical.retinal_pipeline import torch_mc_passes

        return torch_mc_passes(retinal_model(), request["input"], request["passes"], DEVICE)
    if task == "chest":
        with torch.no_grad():
            logit = pneumonia_model()(torch.from_numpy(request["input"]))
        return float(torch.sigmoid(logit.squeeze()).item())
    if task == "bone":
        from clinical.fracture_detection import fracture_detections

        return fracture_detections(request["image"], fracture_model())
    raise ValueError(f"Unknown model task '{task}'.")
