"""The in-browser engine runs the Python that tools/build_static.py packages, in
Pyodide, without PyTorch. This runs that same package in a separate interpreter
with PyTorch, Ultralytics, and FastAPI blocked, answering model requests the way
the page does."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_static  # noqa: E402

SCRIPT = r'''
import importlib.abc, json, sys
import numpy as np, cv2

BLOCKED = {"torch", "torchvision", "ultralytics", "fastapi", "streamlit", "av"}

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"{name} isn't available in the browser")

sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv[1])
from server import browser_engine as engine

def reply(text):
    return json.loads(text)

def png(image):
    return cv2.imencode(".png", image)[1].tobytes()

def run(image_bytes, modality, answer, options="{}"):
    analysis = engine.start_analysis(image_bytes, modality, options)
    if isinstance(analysis, str):
        return reply(analysis), []
    requests = []
    step = reply(analysis.advance())
    while step.get("request"):
        requests.append(step["request"])
        output = np.ascontiguousarray(answer(step["request"]), dtype=np.float32)
        step = reply(analysis.advance(output.tobytes(), list(output.shape)))
    return step, requests

out = {}
out["health"] = reply(engine.health())
out["modalities"] = reply(engine.modalities())
out["assess"] = reply(engine.assess(json.dumps({"symptoms": ["fever", "cough"], "age": 40})))
out["assess_bad_age"] = reply(engine.assess(json.dumps({"symptoms": [], "age": 400})))
out["calc_unknown"] = reply(engine.calculate("nope", "{}"))
out["calc_bmi"] = reply(engine.calculate("bmi", json.dumps({"weight_kg": 70, "height_cm": 175})))

skin = np.full((300, 300, 3), 220, np.uint8)
cv2.circle(skin, (150, 150), 45, (35, 45, 60), -1)
out["skin"], out["skin_requests"] = run(png(skin), "skin", None)

chest = np.full((256, 256), 120, np.uint8)
out["chest"], out["chest_requests"] = run(png(chest), "chest", lambda r: [[0.83]])

bone = np.full((600, 400, 3), 60, np.uint8)
out["bone"], out["bone_requests"] = run(png(bone), "bone", lambda r: np.zeros((1, 5, 8400)))

retina = open(sys.argv[2], "rb").read()
rng = np.random.default_rng(0)
out["retina"], out["retina_requests"] = run(
    retina, "retina", lambda r: rng.uniform(0, 1, (r["passes"], *r["shape"][2:])), '{"mc_samples": 6}'
)
out["unknown_modality"], _ = run(png(skin), "spleen", None)
out["bad_option"], _ = run(png(skin), "skin", None, '{"mc_samples": 99}')

skin_case = out["skin"]["value"]
pdf_reply = reply(engine.pdf_report(json.dumps({
    "kind": skin_case["kind"], "payload": skin_case["payload"],
    "original": skin_case["images"]["original"], "overlay": skin_case["images"].get("overlay"),
})))
out["pdf"] = {"reply": pdf_reply, "head": engine.take_pdf()[:5].decode("latin-1")}
out["torch_loaded"] = "torch" in sys.modules
print(json.dumps(out))
'''


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("browser")
    archive = folder / "probstrip.zip"
    build_static.python_archive(archive)
    with zipfile.ZipFile(archive) as packaged:
        packaged.extractall(folder / "py")
    done = subprocess.run(
        [sys.executable, "-I", "-c", SCRIPT, str(folder / "py"), str(ROOT / "test_results" / "Image_14L_input.png")],
        cwd=folder, capture_output=True, text=True, timeout=600,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_package_runs_without_pytorch(results):
    assert results["torch_loaded"] is False
    assert results["health"]["value"]["engine"] == "browser"
    assert {m["id"] for m in results["modalities"]["value"]} == {"retina", "bone", "chest", "breast", "skin", "blood"}


def test_triage_and_calculators_match_api_errors(results):
    assert results["assess"]["ok"] and results["assess"]["value"]["triage"]["label"]
    assert results["assess_bad_age"] == {"ok": False, "status": 422, "detail": "Age must be between 0 and 120."}
    assert results["calc_unknown"]["status"] == 404
    assert results["calc_bmi"]["ok"]


def test_classical_workflows_need_no_model(results):
    assert results["skin_requests"] == []
    assert results["skin"]["value"]["modality"]["id"] == "skin"


def test_model_requests_and_answers(results):
    assert results["chest_requests"] == [{"task": "chest", "shape": [1, 1, 28, 28], "passes": 1}]
    assert results["chest"]["value"]["finding"]["model_score"] == pytest.approx(83.0)

    (bone,) = results["bone_requests"]
    assert bone["task"] == "bone" and bone["shape"][:3] == [1, 3, 640] and bone["shape"][3] % 32 == 0
    assert results["bone"]["value"]["finding"]["detections"] == []

    assert results["retina_requests"] == [{"task": "retina", "shape": [1, 1, 256, 256], "passes": 6}]
    assert results["retina"]["value"]["kind"] == "retinal"


def test_rejected_input_returns_api_style_errors(results):
    assert results["unknown_modality"]["ok"] is False and results["unknown_modality"]["status"] == 422
    assert results["bad_option"] == {"ok": False, "status": 422, "detail": "mc_samples must be between 5 and 20."}


def test_pdf_report(results):
    assert results["pdf"]["reply"] == {"ok": True, "value": {"filename": results["skin"]["value"]["case_id"] + ".pdf"}}
    assert results["pdf"]["head"] == "%PDF-"
