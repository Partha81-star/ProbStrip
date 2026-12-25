"""Pre- and post-processing for the ONNX fracture model, without PyTorch.

Mirrors what Ultralytics 8.4 ``predict()`` does for a PyTorch YOLOv8 model so the
in-browser engine finds the same boxes as the server:

1. rectangular letterbox: scale the long side to 640, pad to a multiple of 32 with
   grey (114), centred;
2. RGB, channel-first, scaled to 0-1;
3. keep candidates whose best class score is above the confidence threshold,
   convert centre/size boxes to corners, and run class-offset NMS at IoU 0.7
   (at most 300 boxes);
4. undo the letterbox and clip boxes to the original image.
"""

from __future__ import annotations

import cv2
import numpy as np

from clinical.fracture_detection import fracture_detection

IMAGE_SIZE = 640
STRIDE = 32
IOU_THRESHOLD = 0.7
MAX_DETECTIONS = 300
MAX_NMS = 30000
MAX_WH = 7680


def letterbox(image: np.ndarray, new_shape: int = IMAGE_SIZE, stride: int = STRIDE) -> np.ndarray:
    height, width = image.shape[:2]
    ratio = min(new_shape / height, new_shape / width)
    new_unpad = (round(width * ratio), round(height * ratio))
    pad_w = np.mod(new_shape - new_unpad[0], stride) / 2
    pad_h = np.mod(new_shape - new_unpad[1], stride) / 2
    if (width, height) != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    return cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )


def prepare(image: np.ndarray) -> np.ndarray:
    """Model input for an RGB uint8 image: float32 (1, 3, H, W), H and W multiples of 32."""
    if image is None or image.ndim != 3:
        raise ValueError("A color X-ray image is required for fracture detection.")
    boxed = letterbox(image)
    return (np.transpose(boxed, (2, 0, 1))[np.newaxis].astype(np.float32) / np.float32(255.0))


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    half = boxes[:, 2:] / np.float32(2)
    out[:, :2] = boxes[:, :2] - half
    out[:, 2:] = boxes[:, :2] + half
    return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS like torchvision.ops.nms: drop boxes overlapping a kept box above the threshold."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best = order[0]
        keep.append(best)
        rest = order[1:]
        inter_w = np.clip(np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]), 0, None)
        inter_h = np.clip(np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]), 0, None)
        inter = inter_w * inter_h
        iou = inter / (areas[best] + areas[rest] - inter)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def detections(output, input_shape, image_shape, confidence_threshold: float = 0.25) -> list[dict]:
    """Report-ready detections from the raw (1, 4 + classes, N) model output."""
    prediction = np.asarray(output, dtype=np.float32)[0].T
    classes = prediction.shape[1] - 4
    class_scores = prediction[:, 4 : 4 + classes]
    candidates = prediction[class_scores.max(axis=1) > confidence_threshold]
    if not len(candidates):
        return []
    boxes = _xywh_to_xyxy(candidates[:, :4])
    scores = candidates[:, 4 : 4 + classes].max(axis=1)
    labels = candidates[:, 4 : 4 + classes].argmax(axis=1).astype(np.float32)
    if len(scores) > MAX_NMS:
        top = np.argsort(-scores, kind="stable")[:MAX_NMS]
        boxes, scores, labels = boxes[top], scores[top], labels[top]
    keep = _nms(boxes + labels[:, None] * MAX_WH, scores, IOU_THRESHOLD)[:MAX_DETECTIONS]
    boxes, scores = boxes[keep].copy(), scores[keep]

    input_h, input_w = input_shape[-2:]
    image_h, image_w = image_shape[:2]
    gain = min(input_h / image_h, input_w / image_w)
    pad_x = round((input_w - round(image_w * gain)) / 2 - 0.1)
    pad_y = round((input_h - round(image_h * gain)) / 2 - 0.1)
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y
    boxes /= gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_h)
    return [fracture_detection(box, score) for box, score in zip(boxes, scores)]
