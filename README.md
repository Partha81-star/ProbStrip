# ProbStrip

**Live app (legacy Streamlit version):** [Open ProbStrip](https://prob-strip.streamlit.app/)

ProbStrip is a medical-image screening web app for patients and clinicians. It
runs six imaging workflows and shows where the software is unsure:

| Workflow | Engine |
| --- | --- |
| Retinal fundus vessel map with Monte Carlo dropout uncertainty | Trained network |
| Bone and joint X-ray fracture-candidate boxes (FracAtlas YOLOv8) | Trained network |
| Chest X-ray pneumonia pattern (PneumoniaMNIST classifier) | Trained network |
| Breast ultrasound lesion outline | Classical image analysis |
| Skin lesion ABCD pattern | Classical image analysis |
| Blood smear cell counts | Classical image analysis |

Around the scans:

- **For patients:** plain-language reports with what to do next, warning signs
  that need care now, and questions to ask a doctor; symptom triage against 40
  common conditions with emergency red flags; BMI and FINDRISC diabetes risk.
- **For clinicians:** a priority-sorted worklist, report sign-off that appears on
  the PDF, technical quality checks, and NEWS2, CURB-65, qSOFA, CHA₂DS₂-VA, and
  eGFR (CKD-EPI 2021) calculators.
- **Viewer:** findings overlay, before/after compare, uncertainty map, and a 3D
  relief view of the scan; the home page shows a live 3D retinal vessel tree.

Case history stays in the browser (IndexedDB); the server keeps no images.

## Model scope

The fracture detector uses the published FracAtlas YOLOv8 checkpoint. The chest
classifier was trained locally on PneumoniaMNIST and evaluated on its held-out
test split. The retinal checkpoint maps vessels from fundus images; it does not
classify retinal infection or other eye diseases. These limitations are shown
in the application because a model score is not the same as diagnostic certainty.

ProbStrip does not prescribe medication. Urgent or worsening symptoms require
medical care even when a screening result is negative.

## Run locally

Use Python 3.11 or 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn server.main:app --port 8765
```

Open <http://127.0.0.1:8765>. API documentation is at `/api/docs`. The web
client in `web/` is plain JavaScript modules with no build step.

The previous Streamlit interface still runs with `streamlit run app.py`.

The default retinal checkpoint is `checkpoints/latest_model.pth`. The fracture
checkpoint is `checkpoints/fracture/yolov8_localization_fractureAtlas.pt`; the
pneumonia checkpoint is
`checkpoints/classifiers/pneumoniamnist_pneumonia/latest_model.pth`. If a clone
has Git LFS pointer files instead of weights, `python -m server.fetch_checkpoints`
downloads them.

## Patient explanations

The app works without an external API key and falls back to deterministic text.
To enable API-assisted plain-language explanations, create a new restricted API
key and set it as the `GOOGLE_API_KEY` environment variable (a Space secret or
Cloud Run secret when deployed). Images and patient identifiers are not sent to
that service. The Streamlit app reads the same key from
`.streamlit/secrets.toml`; never commit that file.

## Camera

The scan page can take a photo with the device camera. Camera access requires
HTTPS outside `localhost`; Hugging Face Spaces and Cloud Run both serve HTTPS.
The legacy Streamlit app also has a WebRTC live retinal preview.

## Test

```powershell
python -m pip install -r requirements-dev.txt
pytest -q
```

## Train and evaluate

Retinal segmentation:

```powershell
python run_dataset.py C:\path\to\dataset --epochs 50 --patience 8 --dataset-name CHASE_DB1
python evaluate_dataset.py C:\path\to\independent-validation-data --output-dir evaluation_results
```

Fracture localization:

```powershell
python prepare_fracatlas.py "C:\path\to\FracAtlas" "C:\path\to\FracAtlas-yolo"
python train_fracatlas.py "C:\path\to\FracAtlas-yolo\dataset.yaml" --epochs 50
```

The checked-in pneumonia checkpoint was trained with the generic classification
pipeline using PneumoniaMNIST. Provenance and measured test performance are in
`checkpoints/classifiers/pneumoniamnist_pneumonia/training_report.json`.

## Deploy

The web app ships as one Docker image (`Dockerfile`). [DEPLOYMENT.md](DEPLOYMENT.md)
covers Hugging Face Spaces (free, recommended) and Google Cloud Run.

The [Review-II presentation](docs/presentations/strip-CNN-medical-predictability-TCA46-Review-II.pptx)
adds Progress & Technical Understanding and Analysis & Findings after slide 9
of the supplied TCA46 deck. All original slides remain unchanged.

Images are processed in memory and are not intentionally saved by the app. Do
not upload identifiable medical images to a public demonstration deployment.

## Project structure

```text
server/main.py                      FastAPI app: API routes and the web client
server/pipeline.py                  Runs a scan and shapes the report
server/catalog.py                   What each workflow detects, its data, and limits
web/                                Browser client (pages, 3D scenes, styles, fonts)
clinical/symptom_checker.py         Symptom triage and red flags
clinical/risk_calculators.py        BMI, FINDRISC, NEWS2, CURB-65, qSOFA, CHA2DS2-VA, eGFR
clinical/care_guidance.py           Next steps and questions per workflow
clinical/retinal_pipeline.py        Retinal analysis without the Streamlit UI
clinical/chest_detection.py         Pneumonia classifier inference
clinical/fracture_detection.py      Fracture detector inference and overlays
clinical/pdf_reporting.py           Patient PDF generation
models/                             Segmentation and classifier architectures
training/                           Reproducible offline training utilities
tests/                              Inference, safety, API, and report tests
app.py                              Legacy Streamlit interface
```

See `MODEL_CARD.md`, `model_cards/`, and `DATASETS.md` for dataset provenance,
measured performance, intended populations, and known limitations.
