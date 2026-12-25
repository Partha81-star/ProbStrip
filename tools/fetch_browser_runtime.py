"""Fetch the in-browser runtime and pin it for the static edition.

    python tools/fetch_browser_runtime.py

The static edition serves Pyodide, ONNX Runtime Web, and ReportLab from the site
itself, so visitors never depend on an outside CDN. These files are published once
as assets of a GitHub release, like the ONNX models; tools/browser_runtime.json
pins each one by size and SHA-256, and tools/build_static.py copies them into site/.

To upgrade, change the versions below, run this script, upload the files it lists
to a new release, and commit the updated pin. The browser loads exactly the files
listed here; if an upgrade needs others, the in-browser test shows which requests
leave the site.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "tools" / "browser_runtime.json"
OUT = ROOT / ".cache" / "browser-runtime"
REPOSITORY = "Partha81-star/ProbStrip"

PYODIDE_VERSION = "314.0.8"
ORT_VERSION = "1.31.1"
REPORTLAB_VERSION = "4.5.1"  # 5.x needs Pillow 13, newer than Pyodide's

PYODIDE_URL = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
ORT_URL = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/"
PYODIDE_CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
# What web/js/engine/worker.js loads: imaging packages, then the PDF writer's.
PYODIDE_PACKAGES = ["numpy", "opencv-python", "micropip", "pillow", "charset-normalizer"]
ORT_FILES = [
    # The plain WebAssembly build runs the chest and bone models.
    "ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
    # The WebGPU build runs the retina model on the graphics chip when the browser can.
    "ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm",
]
LICENSES = [
    (f"https://raw.githubusercontent.com/pyodide/pyodide/{PYODIDE_VERSION}/LICENSE", "LICENSE-pyodide.txt", "vendor/pyodide/"),
    (f"https://raw.githubusercontent.com/microsoft/onnxruntime/v{ORT_VERSION}/LICENSE", "LICENSE-onnxruntime.txt", "vendor/onnxruntime/"),
    (f"https://raw.githubusercontent.com/microsoft/onnxruntime/v{ORT_VERSION}/ThirdPartyNotices.txt",
     "ThirdPartyNotices-onnxruntime.txt", "vendor/onnxruntime/"),
]


def download(url: str, name: str, expected_sha256: str | None = None) -> bytes:
    print(f"fetch   {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise SystemExit(f"{name} doesn't match its published SHA-256.")
    (OUT / name).write_bytes(data)
    return data


def pyodide_wheels(lock: dict) -> list[tuple[str, str]]:
    """(file name, published SHA-256) for the packages and their dependencies."""
    packages = lock["packages"]
    chosen: list[str] = []

    def add(name: str) -> None:
        if name not in chosen:
            chosen.append(name)
            for dependency in packages[name].get("depends", []):
                add(dependency)

    for name in PYODIDE_PACKAGES:
        add(name)
    return [(packages[name]["file_name"], packages[name]["sha256"]) for name in chosen]


def reportlab_wheel() -> tuple[str, str, str]:
    with urllib.request.urlopen(f"https://pypi.org/pypi/reportlab/{REPORTLAB_VERSION}/json", timeout=60) as response:
        release = json.load(response)
    wheel = next(u for u in release["urls"] if u["filename"].endswith("-py3-none-any.whl"))
    return wheel["url"], wheel["filename"], wheel["digests"]["sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", default="browser-runtime-v2", help="release tag to pin (default: browser-runtime-v2)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    placed: list[tuple[str, str]] = []  # (file name, folder in site/)
    for name in PYODIDE_CORE:
        data = download(PYODIDE_URL + name, name)
        placed.append((name, "vendor/pyodide/"))
        if name == "pyodide-lock.json":
            lock = json.loads(data)
    for name, sha256 in pyodide_wheels(lock):
        download(PYODIDE_URL + name, name, sha256)
        placed.append((name, "vendor/pyodide/"))
    for name in ORT_FILES:
        download(ORT_URL + name, name)
        placed.append((name, "vendor/onnxruntime/"))
    url, name, sha256 = reportlab_wheel()
    download(url, name, sha256)
    placed.append((name, "py/"))
    for url, name, folder in LICENSES:
        download(url, name)
        placed.append((name, folder))

    files = []
    for name, folder in placed:
        data = (OUT / name).read_bytes()
        files.append({"file": name, "to": folder, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    pin = {
        "release": f"https://github.com/{REPOSITORY}/releases/download/{args.release}",
        "pyodide": PYODIDE_VERSION,
        "onnxruntime-web": ORT_VERSION,
        "reportlab": REPORTLAB_VERSION,
        "files": files,
    }
    PIN.write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
    total = sum(f["bytes"] for f in files)
    print(f"pinned  {len(files)} files ({total / 1e6:.1f} MB) in {PIN.relative_to(ROOT)}")
    print("Upload them to the release:")
    print(f"  gh release create {args.release} --repo {REPOSITORY} " + " ".join(
        f".cache/browser-runtime/{f['file']}" for f in files))


if __name__ == "__main__":
    main()
