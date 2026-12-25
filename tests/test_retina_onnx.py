"""The exported retina model's contract with web/js/engine/worker.js.

The browser runs MC-dropout by feeding one mask per dropout layer, named like
mask3_c256_p0.2. These tests need web/models/retina.onnx (from tools/export_onnx.py
or the models release) and skip without it.
"""

import re
from pathlib import Path

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")
MODEL = Path(__file__).resolve().parents[1] / "web" / "models" / "retina.onnx"
pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="web/models/retina.onnx isn't present")
MASK_NAME = re.compile(r"^mask\d+_c(\d+)_p([\d.]+)$")


@pytest.fixture(scope="module")
def session():
    return ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def masks(session, rng=None):
    feeds = {}
    for spec in session.get_inputs()[1:]:
        channels, p = MASK_NAME.match(spec.name).groups()
        shape = (1, int(channels), 1, 1)
        if rng is None:
            feeds[spec.name] = np.ones(shape, np.float32)
        else:
            feeds[spec.name] = ((rng.random(shape) >= float(p)) / (1 - float(p))).astype(np.float32)
    return feeds


def test_inputs_are_the_image_then_named_masks(session):
    names = [spec.name for spec in session.get_inputs()]
    assert names[0] == "input"
    assert len(names) > 1 and all(MASK_NAME.match(name) for name in names[1:])


def test_graph_has_no_random_ops():
    onnx = pytest.importorskip("onnx")
    ops = {node.op_type for node in onnx.load(str(MODEL), load_external_data=False).graph.node}
    assert not {op for op in ops if op.startswith("Random")}


def test_masks_decide_the_sample(session):
    image = np.random.default_rng(0).random((1, 1, 64, 64), dtype=np.float32)
    plain = session.run(None, {"input": image, **masks(session)})[0]
    again = session.run(None, {"input": image, **masks(session)})[0]
    sampled = session.run(None, {"input": image, **masks(session, np.random.default_rng(1))})[0]

    assert plain.shape == (1, 1, 64, 64)
    assert 0 <= plain.min() and plain.max() <= 1
    np.testing.assert_array_equal(plain, again)  # same masks, same answer
    assert np.abs(sampled - plain).max() > 1e-3  # new masks, a different sample
