"""Build ProbStrip's static edition: the web client plus its in-browser engine.

    python tools/build_static.py              # writes site/
    python -m http.server --directory site    # try it at http://localhost:8000

Everything in the static edition runs in the visitor's browser, so any static
host can serve it; .github/workflows/deploy-pages.yml publishes it to GitHub Pages.
ProbStrip's own Python code runs in Pyodide (Python compiled to WebAssembly), and the
neural networks run in ONNX Runtime Web. The site serves both itself, so visitors
depend on no outside CDN.

The ONNX models and the runtime are too large for plain git, and Git LFS would spend
bandwidth on every build, so they are published once as assets of GitHub releases.
tools/onnx_models.json and tools/browser_runtime.json pin each file by size and
SHA-256. The build uses local copies when they match (web/models/, .cache/) and
downloads from the releases otherwise. tools/fetch_browser_runtime.py updates the
runtime.

After re-exporting the models with tools/export_onnx.py:
    python tools/build_static.py --pin-models  # re-pin web/models/*.onnx
then upload the files to a new release and set "release" in tools/onnx_models.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
MODELS_PIN = ROOT / "tools" / "onnx_models.json"
MODEL_CACHE = ROOT / ".cache" / "onnx"
RUNTIME_PIN = ROOT / "tools" / "browser_runtime.json"
RUNTIME_CACHE = ROOT / ".cache" / "browser-runtime"  # where fetch_browser_runtime.py writes

# The Python the browser runs. Package __init__ files are replaced with empty ones,
# because the real ones import PyTorch for training code.
PYTHON_SOURCES = [
    "clinical",
    "data/preprocessing.py",
    "inference/mc_summary.py",
    "server/browser_engine.py",
    "server/catalog.py",
    "server/imaging.py",
    "server/pipeline.py",
]
EMPTY_PACKAGES = ["data", "inference", "server"]
SKIPPED = {"clinical/live.py"}  # Streamlit's live camera; needs PyAV and PyTorch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_models() -> dict:
    return json.loads(MODELS_PIN.read_text(encoding="utf-8"))


def pin_models() -> None:
    pins = pinned_models()
    for task, model in pins["models"].items():
        path = WEB / "models" / model["file"]
        model["bytes"] = path.stat().st_size
        model["sha256"] = sha256(path)
        print(f"pinned  {model['file']} ({model['bytes'] / 1e6:.1f} MB)")
    MODELS_PIN.write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")


def matches(path: Path, pin: dict) -> bool:
    return path.is_file() and path.stat().st_size == pin["bytes"] and sha256(path) == pin["sha256"]


def pinned_file(pin: dict, release: str, cache: Path, local: Path | None = None) -> Path:
    """A pinned file: from the local folder, the download cache, or the release."""
    for candidate in ([local / pin["file"]] if local else []) + [cache / pin["file"]]:
        if matches(candidate, pin):
            return candidate
    url = f"{release}/{pin['file']}"
    print(f"download {url}")
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{pin['file']}.part"
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    if not matches(partial, pin):
        partial.unlink()
        raise SystemExit(f"{pin['file']} from {url} doesn't match its pinned size and SHA-256.")
    target = cache / pin["file"]
    partial.replace(target)
    return target


def browser_runtime(out: Path) -> str:
    """Copy Pyodide, ONNX Runtime Web, and ReportLab into the site; return the ReportLab wheel's name."""
    runtime = json.loads(RUNTIME_PIN.read_text(encoding="utf-8"))
    for pin in runtime["files"]:
        folder = Path(pin["to"])
        if folder.is_absolute() or ".." in folder.parts:
            raise SystemExit(f"{pin['file']} has an unsafe destination: {pin['to']}")
        (out / folder).mkdir(parents=True, exist_ok=True)
        shutil.copy2(pinned_file(pin, runtime["release"], RUNTIME_CACHE), out / folder / pin["file"])
    return next(pin["file"] for pin in runtime["files"] if pin["file"].startswith("reportlab-"))


def python_archive(target: Path) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for package in EMPTY_PACKAGES:
            archive.writestr(f"{package}/__init__.py", '"""Packaged for the in-browser engine."""\n')
        for source in PYTHON_SOURCES:
            path = ROOT / source
            for file in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
                name = file.relative_to(ROOT).as_posix()
                if name not in SKIPPED:
                    archive.write(file, name)


def catalogs(directory: Path) -> None:
    """Pre-render the catalogs so pages list workflows before Python has loaded."""
    sys.path.insert(0, str(ROOT))
    from server import browser_engine

    for name, function in (
        ("modalities", browser_engine.modalities),
        ("symptoms", browser_engine.symptoms),
        ("calculators", browser_engine.calculators),
    ):
        reply = json.loads(function())
        if not reply["ok"]:
            raise SystemExit(f"Couldn't build the {name} catalog: {reply['detail']}")
        (directory / f"{name}.json").write_text(json.dumps(reply["value"]), encoding="utf-8")


def build(out: Path) -> None:
    out = out.resolve()
    if out in (ROOT, WEB) or ROOT not in out.parents:
        raise SystemExit("Choose an output folder inside the project, such as site/.")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB, out, ignore=shutil.ignore_patterns("models", "__pycache__"))

    pins = pinned_models()
    (out / "models").mkdir()
    versions = {}
    for task, model in pins["models"].items():
        shutil.copy2(pinned_file(model, pins["release"], MODEL_CACHE, WEB / "models"), out / "models" / model["file"])
        versions[task] = {"file": model["file"], "version": model["sha256"][:12]}

    reportlab = browser_runtime(out)
    py = out / "py"
    py.mkdir(exist_ok=True)
    python_archive(py / "probstrip.zip")
    manifest = {"reportlab": reportlab, "models": versions}
    (py / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    (out / "data").mkdir()
    catalogs(out / "data")

    index = out / "index.html"
    page = index.read_text(encoding="utf-8")
    marker = '<meta name="probstrip-engine" content="auto">'
    if marker not in page:
        raise SystemExit("web/index.html has no probstrip-engine meta tag to switch.")
    index.write_text(page.replace(marker, '<meta name="probstrip-engine" content="browser">'), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")  # serve files as they are

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"built   {out.relative_to(ROOT)} ({size / 1e6:.0f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "site", help="output folder (default: site/)")
    parser.add_argument("--pin-models", action="store_true", help="re-pin web/models/*.onnx and exit")
    args = parser.parse_args()
    if args.pin_models:
        pin_models()
    else:
        build(args.out)


if __name__ == "__main__":
    main()
