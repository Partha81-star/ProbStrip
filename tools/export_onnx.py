"""Export ProbStrip's three networks to ONNX for the in-browser engine.

    python tools/export_onnx.py            # writes web/models/{retina,chest,bone}.onnx

retina.onnx  StripConv U-Net. Channel dropout stays active (as MC dropout needs) and
             exports as RandomUniformLike, so every run is one stochastic pass.
             Input "input" float32 (1, 1, H, W), H and W multiples of 16;
             output "probability" (1, 1, H, W) after sigmoid.
chest.onnx   PneumoniaMNIST classifier. Input (1, 1, 28, 28); output probability (1, 1).
bone.onnx    FracAtlas YOLOv8 with dynamic height and width. Input "images"
             (1, 3, H, W); raw output (1, 4 + classes, N) for clinical/yolo_onnx.py.

Each file is checked against PyTorch with ONNX Runtime before the script finishes.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clinical import yolo_onnx  # noqa: E402
from clinical.fracture_detection import fracture_detections  # noqa: E402
from clinical.retinal_pipeline import prepare_retinal, torch_mc_passes  # noqa: E402
from inference.mc_summary import summarize_passes  # noqa: E402
from server import models  # noqa: E402

RETINAL_SAMPLE = ROOT / "web" / "samples" / "retina-sample.png"


class ChannelDropout(nn.Module):
    """nn.Dropout2d that stays active in eval mode and exports to ONNX."""

    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if self.p <= 0:
            return x
        keep = (torch.rand_like(x[:, :, :1, :1]) >= self.p).to(x.dtype)
        return x * keep / (1.0 - self.p)


class ElementDropout(ChannelDropout):
    """nn.Dropout that stays active in eval mode and exports to ONNX."""

    def forward(self, x):
        if self.p <= 0:
            return x
        keep = (torch.rand_like(x) >= self.p).to(x.dtype)
        return x * keep / (1.0 - self.p)


def with_mc_dropout(model: nn.Module, probability: float | None = None) -> nn.Module:
    """Replace dropout layers; probability=None keeps each layer's own p."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Dropout2d):
                setattr(module, name, ChannelDropout(child.p if probability is None else probability))
            elif isinstance(child, nn.Dropout):
                setattr(module, name, ElementDropout(child.p if probability is None else probability))
    return model.eval()


class Sigmoid(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x))


def _export(module: nn.Module, example: torch.Tensor, path: Path, output: str, dynamic: bool):
    axes = {"input": {2: "height", 3: "width"}, output: {2: "height", 3: "width"}} if dynamic else None
    torch.onnx.export(
        module, (example,), str(path), input_names=["input"], output_names=[output],
        dynamic_axes=axes, opset_version=17, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(str(path))


def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def export_retina(out: Path) -> None:
    rgb = cv2.cvtColor(cv2.imread(str(RETINAL_SAMPLE)), cv2.COLOR_BGR2RGB)
    model_input = prepare_retinal(rgb)["model_input"]
    example = torch.from_numpy(model_input)

    # 1. The architecture converts exactly: with dropout off, ONNX matches PyTorch eval.
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "retina-plain.onnx"
        deterministic = Sigmoid(with_mc_dropout(_fresh_retina(), probability=0.0)).eval()
        _export(deterministic, example, plain, "probability", dynamic=True)
        with torch.no_grad():
            expected = deterministic(example).numpy()
        got = _session(plain).run(None, {"input": model_input})[0]
        diff = float(np.abs(expected - got).max())
        print(f"retina   deterministic max |torch - onnx| = {diff:.2e}")
        assert diff < 1e-4, "retina export does not match PyTorch"

    # 2. The shipped model keeps dropout random; its MC statistics match PyTorch's.
    path = out / "retina.onnx"
    _export(Sigmoid(with_mc_dropout(_fresh_retina())), example, path, "probability", dynamic=True)
    ops = {node.op_type for node in onnx.load(str(path)).graph.node}
    assert "RandomUniformLike" in ops, "dropout was folded away during export"
    session = _session(path)
    passes = 40
    onnx_stack = np.concatenate([session.run(None, {"input": model_input})[0] for _ in range(passes)])
    onnx_mean, onnx_var = summarize_passes(onnx_stack.reshape(passes, *model_input.shape[-2:]))
    torch.manual_seed(0)
    torch_mean, torch_var = summarize_passes(torch_mc_passes(models.retinal_model(), model_input, passes))
    mean_gap = float(np.abs(onnx_mean - torch_mean).mean())
    var_ratio = float(onnx_var.mean() / max(torch_var.mean(), 1e-12))
    print(f"retina   MC({passes}) mean |mean gap| = {mean_gap:.4f}, variance ratio = {var_ratio:.2f}")
    assert onnx_stack.std(axis=0).max() > 0, "passes are identical; dropout is not active"
    assert mean_gap < 0.02 and 0.7 < var_ratio < 1.4, "MC statistics differ from PyTorch"


def _fresh_retina() -> nn.Module:
    # A private copy, so replacing its dropout layers can't affect the cached model.
    model = models.ProbabilisticUNet(
        in_channels=1, out_channels=1, features=[32, 64, 128, 256], strip_kernel_size=7, dropout_prob=0.2,
    )
    checkpoint = torch.load(models.ensure_checkpoint(models.RETINAL_CHECKPOINT), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return model.eval()


def export_chest(out: Path) -> None:
    path = out / "chest.onnx"
    module = Sigmoid(models.pneumonia_model()).eval()
    example = torch.rand(1, 1, 28, 28)
    _export(module, example, path, "probability", dynamic=False)
    session = _session(path)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        sample = rng.random((1, 1, 28, 28), dtype=np.float32)
        with torch.no_grad():
            expected = module(torch.from_numpy(sample)).numpy()
        worst = max(worst, float(np.abs(expected - session.run(None, {"input": sample})[0]).max()))
    print(f"chest    max |torch - onnx| over 20 inputs = {worst:.2e}")
    assert worst < 1e-5, "chest export does not match PyTorch"


def _bone_test_images() -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    images = []
    for height, width in ((512, 384), (300, 700), (640, 640), (900, 500)):
        image = np.full((height, width, 3), 30, np.uint8)
        # Bone-like bright shafts with a dark break, plus film noise.
        cv2.line(image, (width // 4, height // 6), (width // 2, height - 40), (210, 210, 210), max(12, width // 18))
        cv2.line(image, (width // 2 + 30, 30), (width - 40, height // 2), (190, 190, 190), max(10, width // 22))
        cv2.line(image, (width // 3, height // 2 - 8), (width // 3 + 30, height // 2 + 8), (40, 40, 40), 6)
        noise = rng.normal(0, 12, image.shape)
        images.append(np.clip(image + noise, 0, 255).astype(np.uint8))
    sample = cv2.cvtColor(cv2.imread(str(RETINAL_SAMPLE)), cv2.COLOR_BGR2RGB)
    images.append(sample)
    return images


def export_bone(out: Path) -> None:
    from ultralytics import YOLO

    source = models.ensure_checkpoint(models.FRACTURE_CHECKPOINT)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / source.name
        shutil.copy2(source, staged)
        exported = Path(YOLO(str(staged)).export(format="onnx", imgsz=640, dynamic=True, simplify=True, opset=17))
        shutil.copy2(exported, out / "bone.onnx")
    session = _session(out / "bone.onnx")
    input_name = session.get_inputs()[0].name
    yolo = models.fracture_model()
    compared = boxes = 0
    for image in _bone_test_images():
        # A low threshold gives many boxes to compare, not just confident ones.
        expected = fracture_detections(image, yolo, confidence_threshold=0.01)
        model_input = yolo_onnx.prepare(image)
        output = session.run(None, {input_name: model_input})[0]
        got = yolo_onnx.detections(output, model_input.shape, image.shape, confidence_threshold=0.01)
        assert len(got) == len(expected), f"{len(got)} boxes from ONNX, {len(expected)} from PyTorch"
        for a, b in zip(sorted(expected, key=lambda d: -d["confidence"]), sorted(got, key=lambda d: -d["confidence"])):
            assert max(abs(x - y) for x, y in zip(a["box"], b["box"])) <= 1.0, (a, b)
            assert abs(a["confidence"] - b["confidence"]) <= 0.002, (a, b)
        compared += 1
        boxes += len(got)
    print(f"bone     {boxes} boxes on {compared} images match Ultralytics (within 1 px, 0.2 points)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "web" / "models")
    parser.add_argument("--only", choices=["retina", "chest", "bone"], action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, export in (("retina", export_retina), ("chest", export_chest), ("bone", export_bone)):
        if args.only and name not in args.only:
            continue
        export(args.out)
        size = (args.out / f"{name}.onnx").stat().st_size / 1e6
        print(f"         wrote {name}.onnx ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
