# Deploying ProbStrip

ProbStrip can be deployed in two ways, and both run the same Python code and models:

- **Static edition (live at <https://partha81-star.github.io/ProbStrip/>).**
  Everything runs in the visitor's browser. ProbStrip's Python runs in
  [Pyodide](https://pyodide.org) (Python compiled to WebAssembly), and the three
  neural networks run in [ONNX Runtime Web](https://onnxruntime.ai). The site
  serves both runtimes itself, so it depends on no outside CDN. It needs no
  server, so any static host can serve it for free, and images never leave the
  device.
- **Server edition.** A Docker image in which FastAPI serves the API and the
  browser client. It needs a host with about 2 GB of memory.

## Static edition on GitHub Pages

`.github/workflows/deploy-pages.yml` runs `tools/build_static.py` on every push
to `main` and publishes the result. One-time setup, already done for this
repository: **Settings → Pages → Source: GitHub Actions**.

To build and try it locally:

```bash
python tools/build_static.py              # writes site/
python -m http.server --directory site    # open http://localhost:8000
```

What the build does:

- copies `web/`;
- packages the Python that analysis needs into `site/py/probstrip.zip`, which
  leaves out the training code and PyTorch;
- copies the pinned runtime into `site/vendor/pyodide/`,
  `site/vendor/onnxruntime/`, and `site/py/`: Pyodide, ONNX Runtime Web, and
  ReportLab for PDFs, with their license files;
- pre-renders the workflow, symptom, and calculator catalogs to `site/data/`;
- switches the page's `probstrip-engine` meta tag to `browser`.

**Models and runtime.** Committing these large files to git would bloat every
clone, and storing them in Git LFS would spend LFS bandwidth on every build.
Instead they are assets of two GitHub releases:

- [`onnx-models-v1`](https://github.com/Partha81-star/ProbStrip/releases/tag/onnx-models-v1)
  holds the three ONNX models (106 MB), pinned in `tools/onnx_models.json`.
- [`browser-runtime-v1`](https://github.com/Partha81-star/ProbStrip/releases/tag/browser-runtime-v1)
  holds Pyodide 314.0.8, ONNX Runtime Web 1.31.1, and ReportLab 4.5.1 (17 files),
  pinned in `tools/browser_runtime.json`.

Each pin records a file's size and SHA-256, and the build refuses a file that
doesn't match.

After retraining a model:

1. Re-export the models. `tools/export_onnx.py` checks each ONNX model against
   PyTorch before writing it to `web/models/`.
   ```bash
   python tools/export_onnx.py
   ```
2. Re-pin the files.
   ```bash
   python tools/build_static.py --pin-models
   ```
3. Upload `web/models/*.onnx` to a new release, for example `onnx-models-v2`.
4. Point `release` in `tools/onnx_models.json` at the new release.
5. Commit and push.

To upgrade the runtime:

1. Change the versions at the top of `tools/fetch_browser_runtime.py`.
2. Run it with the new release name. It downloads the files, checks each wheel
   against the SHA-256 published in Pyodide's lock file or on PyPI, and
   rewrites `tools/browser_runtime.json`.
   ```bash
   python tools/fetch_browser_runtime.py --release browser-runtime-v2
   ```
3. Upload the files with the `gh release create` command it prints.
4. Build, test the site in a browser, then commit and push.

**What visitors download.** The first visit downloads about 1 MB of app code
and fonts. The first analysis downloads the runtime from the site: Pyodide,
NumPy, OpenCV, and ONNX Runtime, about 25 MB compressed. The first PDF adds 2 MB
for ReportLab. The first analysis also downloads that workflow's model: 55 MB for retina, 45 MB for bone, and 6 MB for chest. The
browser keeps all of these, so later visits start in a few seconds. Skin, blood,
and breast use classical image analysis and need no model. On a laptop, a chest
or bone X-ray takes about 3 seconds. The retinal map takes 15–30 seconds,
because it runs the network 10 times to measure uncertainty.

## Server edition

The Docker image fetches the model weights (about 84 MB) at build time and loads
the networks in the background when the container starts.

| Host | Cost | Fits the server edition? |
| --- | --- | --- |
| Google Cloud Run | Free tier, then pay per use; needs a billing account | Yes. Scales to zero, custom domains. |
| Hugging Face Spaces (Docker) | Needs the PRO plan (about $9 a month) since 2026 | Yes. 16 GB of memory and HTTPS included. |
| Render free tier | Free: 512 MB RAM | No. With all three networks loaded, the server uses about 1.1 GB. |
| Vercel, Netlify | Free | No. Serverless bundles are capped near 250 MB, and PyTorch alone is larger. |

### Google Cloud Run

With the [gcloud CLI](https://cloud.google.com/sdk/docs/install) signed in to a
project with billing enabled:

```bash
gcloud run deploy probstrip \
  --source . \
  --region asia-south1 \
  --memory 4Gi --cpu 2 \
  --timeout 300 --concurrency 4 \
  --allow-unauthenticated
```

Cloud Build builds the Dockerfile and prints the service URL. Adding
`--min-instances 1` avoids cold starts, but that instance stays running and is
billed continuously.

### Hugging Face Spaces

With a PRO account:

1. Create a write token.
2. In this repository, add the secret `HF_TOKEN` and the variable `HF_SPACE`
   (`<username>/probstrip`).
3. Run **Actions → Deploy to Hugging Face Spaces**.

Until both are set, the workflow does nothing.

Optional: to turn on language-model explanations, set `GOOGLE_API_KEY` on the
host. Only the server edition uses it; the static edition always uses the
built-in explanation templates.

### Run the image yourself

```bash
docker build -t probstrip .
docker run --rm -p 7860:7860 probstrip
```

Open <http://localhost:7860>. `GET /api/health` reports whether each model's
weights are present.

## Moving off Streamlit

The Streamlit deployment keeps running from `main` until you delete it at
<https://share.streamlit.io>.

## Before a public demo

- ProbStrip is a research and education tool. Keep the on-screen disclaimers.
- Don't use identifiable medical images. The static edition never uploads
  images. The server edition processes them in memory and doesn't store them,
  but anyone with the link can open a public deployment.
