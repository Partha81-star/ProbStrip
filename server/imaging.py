"""Image decoding, resizing, and data-URL encoding for the web service."""

from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000


class ImageError(ValueError):
    """Raised when uploaded or posted image data cannot be used."""


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode PNG/JPEG/TIFF bytes to an RGB uint8 array."""
    if not image_bytes:
        raise ImageError("The uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ImageError("The image is larger than 20 MB. Export a smaller PNG or JPEG.")
    encoded = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageError("This file could not be read as an image. Use PNG, JPEG, or TIFF.")
    if bgr.shape[0] * bgr.shape[1] > MAX_PIXELS:
        raise ImageError("The image has too many pixels. Export it at a lower resolution.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_for_review(image: np.ndarray, maximum_side: int = 1400) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, maximum_side / max(height, width))
    if scale == 1.0:
        return image
    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def to_data_url(image: np.ndarray, fmt: str = "jpeg", quality: int = 90) -> str:
    """Encode an RGB or grayscale array as a base64 data URL."""
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    if fmt == "png":
        ok, encoded = cv2.imencode(".png", array)
        mime = "image/png"
    else:
        ok, encoded = cv2.imencode(".jpg", array, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"
    if not ok:
        raise ImageError("The processed image could not be encoded.")
    return f"data:{mime};base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"


def from_data_url(data_url: str | None) -> np.ndarray | None:
    """Decode a data URL produced by :func:`to_data_url` back to RGB."""
    if not data_url:
        return None
    if not data_url.startswith("data:image/") or ";base64," not in data_url:
        raise ImageError("Images must be sent as base64 data URLs.")
    try:
        raw = base64.b64decode(data_url.split(";base64,", 1)[1], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageError("An image in the request is not valid base64.") from exc
    return decode_image(raw)
