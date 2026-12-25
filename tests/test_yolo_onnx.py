import numpy as np
import pytest

from clinical import yolo_onnx


def _output(boxes_xywh, scores):
    """A raw (1, 5, N) single-class YOLOv8 output."""
    rows = [list(box) + [score] for box, score in zip(boxes_xywh, scores)]
    return np.asarray(rows, dtype=np.float32).T[np.newaxis]


def test_letterbox_scales_long_side_and_pads_to_stride_with_grey():
    image = np.zeros((600, 400, 3), dtype=np.uint8)
    model_input = yolo_onnx.prepare(image)

    assert model_input.dtype == np.float32
    assert model_input.shape[:2] == (1, 3)
    height, width = model_input.shape[2:]
    assert height == 640 and width % 32 == 0 and width >= round(400 * 640 / 600)
    # The image is black, so anything non-zero is padding, which is grey 114.
    assert np.isclose(model_input.max(), 114 / 255)


def test_prepare_rejects_grayscale():
    with pytest.raises(ValueError):
        yolo_onnx.prepare(np.zeros((64, 64), dtype=np.uint8))


def test_nms_keeps_the_stronger_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.5], dtype=np.float32)

    assert yolo_onnx._nms(boxes, scores, 0.5).tolist() == [1, 2]


def test_detections_maps_boxes_back_to_the_original_image():
    image_shape = (600, 400, 3)
    input_shape = yolo_onnx.prepare(np.zeros(image_shape, dtype=np.uint8)).shape
    gain = 640 / 600
    pad_x = (input_shape[3] - round(400 * gain)) / 2
    # One box at (100, 200)-(140, 260) in the original image, plus a weak one.
    x1, y1, x2, y2 = (v * gain for v in (100, 200, 140, 260))
    centre = ((x1 + x2) / 2 + pad_x, (y1 + y2) / 2)
    output = _output([(*centre, x2 - x1, y2 - y1), (300, 300, 20, 20)], [0.8, 0.1])

    found = yolo_onnx.detections(output, input_shape, image_shape)

    assert len(found) == 1
    assert found[0]["confidence"] == pytest.approx(0.8)
    assert found[0]["box"] == pytest.approx([100, 200, 140, 260], abs=0.6)


def test_detections_is_empty_when_nothing_passes_the_threshold():
    output = _output([(50, 50, 10, 10)], [0.2])
    assert yolo_onnx.detections(output, (1, 3, 640, 640), (640, 640, 3)) == []
