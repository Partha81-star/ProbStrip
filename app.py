import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from clinical.analysis import (
    build_visuals,
    calculate_research_measures,
    model_input_channel,
    resize_scan,
    review_outcome,
)
from clinical.biomarkers import calculate_vascular_biomarkers, reviewed_mask
from clinical.chest_detection import detect_pneumonia
from clinical.breast_ultrasound import detect_breast_ultrasound
from clinical.skin_detection import detect_skin_lesion
from clinical.blood_cell_detection import detect_blood_cells
from clinical.patient_explanation import explain_model_result
from clinical.general_reporting import (
    general_report_as_json,
    make_general_report_payload,
)
from clinical.fracture_detection import detect_fractures
from clinical.modalities import MODALITIES, analyze_general_image
from clinical.pdf_reporting import general_report_as_pdf, retinal_report_as_pdf
from clinical.quality import QUALITY_POLICY_VERSION, assess_image_quality
from clinical.registration import register_followup, vessel_change_map
from clinical.live import LiveVesselProcessor
from clinical.reporting import (
    make_case_id,
    make_report_payload,
    report_as_fhir,
    report_as_html,
    report_as_json,
)
from data.preprocessing import MedicalImagePreprocessor
from inference.mc_dropout_inference import StochasticInferenceEngine
from models.probabilistic_unet import ProbabilisticUNet
from models.medical_classifier import CompactMedicalClassifier


APP_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = APP_ROOT / "checkpoints" / "latest_model.pth"
DEMO_IMAGE = APP_ROOT / "test_results" / "Image_14L_input.png"
DEFAULT_CALIBRATION = APP_ROOT / "calibration" / "profile.json"
FRACTURE_CHECKPOINT = (
    APP_ROOT / "checkpoints" / "fracture" / "yolov8_localization_fractureAtlas.pt"
)
PNEUMONIA_CHECKPOINT = (
    APP_ROOT
    / "checkpoints"
    / "classifiers"
    / "pneumoniamnist_pneumonia"
    / "latest_model.pth"
)

st.set_page_config(
    page_title="ProbStrip | Medical image review",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    :root { --ink:#173047; --muted:#566879; --teal:#087e83; --line:#dce7e9; }
    .block-container { max-width: 1120px; padding-top: 1.8rem; padding-bottom: 3.5rem; }
    h1, h2, h3 { letter-spacing: -.025em; color: var(--ink); }
    .brand { font-size: 1.52rem; font-weight: 760; color: var(--ink); margin-bottom: .1rem; letter-spacing:-.03em; }
    .brand-sub { color: var(--muted); font-size:.88rem; margin-bottom: 1.35rem; }
    .eyebrow { color:var(--teal); font-size:.74rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.55rem; }
    .hero { background:linear-gradient(125deg,#eff8f8 0%,#f7fafc 100%); border:1px solid #d7e8e8; border-radius:18px; padding:1.55rem 1.8rem; margin-bottom:1.4rem; }
    .hero-title { color:var(--ink); font-size:1.75rem; font-weight:760; line-height:1.18; letter-spacing:-.035em; margin-bottom:.55rem; }
    .hero-copy { color:#405b6d; max-width:48rem; line-height:1.55; margin:0; }
    .steps { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; margin:0 0 1.3rem; }
    .step { background:#fff; border:1px solid var(--line); border-radius:12px; padding:.85rem 1rem; color:#405b6d; font-size:.85rem; line-height:1.4; }
    .step strong { display:block; color:var(--ink); font-size:.94rem; margin-bottom:.22rem; }
    .step-number { color:var(--teal); font-weight:800; margin-right:.35rem; }
    .safety-bar { border:1px solid #f2d6a8; border-left:4px solid #b65d18; border-radius:9px; background:#fff9ed; color:#513c20; padding:.85rem 1rem; margin:.8rem 0 1.15rem; line-height:1.5; }
    .result-ready, .result-review, .result-retake { border-radius:10px; padding:1rem 1.1rem; line-height:1.55; }
    .result-ready { border:1px solid #b9ded5; border-left:4px solid #0f766e; background:#effaf6; color:#184d47; }
    .result-review { border:1px solid #f0dcb1; border-left:4px solid #ba7117; background:#fffaf0; color:#593e1e; }
    .result-retake { border:1px solid #f0c9c6; border-left:4px solid #b94138; background:#fff4f2; color:#632d2a; }
    .plain-note { color:var(--muted); font-size:.92rem; }
    [data-testid="stMetric"] { background:#f7fafb; border:1px solid var(--line); border-radius:11px; padding:.8rem 1rem; }
    [data-testid="stSidebar"] { background:#f5f9fa; border-right:1px solid var(--line); }
    [data-testid="stFileUploaderDropzone"] { min-height: 7rem; border:1.5px dashed #9db9be; border-radius:10px; background:#f9fcfc; }
    [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] { border-radius:14px; }
    video { width:100% !important; height:auto !important; border-radius:10px; }
    iframe { max-width:100%; }
    .stButton > button, .stDownloadButton > button { border-radius:9px; min-height:2.7rem; font-weight:650; }
    @media (max-width: 720px) {
      .block-container { padding: .8rem .9rem 2rem; }
      h1 { font-size:1.55rem !important; line-height:1.25; }
      h2 { font-size:1.25rem !important; }
      [data-testid="stHorizontalBlock"] { gap:.7rem; }
      [data-testid="stMetric"] { min-width:0; }
      [data-testid="stMetricValue"] { font-size:1.35rem; }
      [data-testid="stFileUploaderDropzoneInstructions"] span { font-size:.84rem; }
      .stButton > button, .stDownloadButton > button { width:100%; }
      .hero { padding:1.2rem; border-radius:14px; }
      .hero-title { font-size:1.4rem; }
      .steps { grid-template-columns:1fr; gap:.45rem; }
      .step { padding:.65rem .8rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PATIENT_TEXT = {
    "English": {
        "no_diagnosis": "Retinal vessel screening",
        "no_diagnosis_body": (
            "ProbStrip maps visible blood vessels and marks places where the software "
            "is unsure. It does not classify retinal infections or other eye diseases."
        ),
        "ready": "Retinal vessel map completed",
        "review": "Some vessel regions need closer review",
        "retake": "A clearer retinal image is needed",
        "next": "What to do next",
        "ready_body": (
            "The software produced a vessel map with limited flagged uncertainty. "
            "This describes the mapped vessels, not a disease diagnosis."
        ),
        "ready_next": "Keep the report with the original retinal image for your next eye assessment.",
        "review_body": (
            "The model was unsure in a noticeable part of the image. Amber areas "
            "show where its vessel map needs closer review."
        ),
        "review_next": "Arrange an eye assessment if you have symptoms or concerns.",
        "retake_body": (
            "The capture-quality check found issues that can make the vessel map "
            "unreliable. This result should not be interpreted clinically."
        ),
        "retake_next": "Ask the imaging professional to repeat the retinal photograph.",
    },
    "Hindi": {
        "no_diagnosis": "कोई निदान तैयार नहीं किया गया",
        "no_diagnosis_body": (
            "ProbStrip दिखाई देने वाली रक्त वाहिकाओं का नक्शा बनाता है और उन स्थानों "
            "को चिन्हित करता है जहां सॉफ्टवेयर अनिश्चित है। यह आंख की बीमारी का निदान नहीं करता।"
        ),
        "ready": "रक्त वाहिका मानचित्र डॉक्टर की समीक्षा के लिए तैयार है",
        "review": "डॉक्टर द्वारा समीक्षा विशेष रूप से जरूरी है",
        "retake": "रेटिना की अधिक स्पष्ट तस्वीर की जरूरत है",
        "next": "अब क्या करें",
        "ready_body": (
            "सॉफ्टवेयर ने सीमित अनिश्चितता के साथ रक्त वाहिकाओं का नक्शा बनाया है। "
            "केवल योग्य डॉक्टर ही आपके स्वास्थ्य के लिए इसका अर्थ बता सकते हैं।"
        ),
        "ready_next": "अपनी नियमित आंखों की जांच में डॉक्टर से इस तस्वीर पर चर्चा करें।",
        "review_body": (
            "मॉडल तस्वीर के एक महत्वपूर्ण हिस्से में अनिश्चित था। नारंगी भाग दिखाते हैं "
            "कि डॉक्टर को कहां अधिक ध्यान से समीक्षा करनी चाहिए।"
        ),
        "review_next": "मूल तस्वीर और यह रिपोर्ट आंखों के डॉक्टर को दिखाएं।",
        "retake_body": (
            "तस्वीर की गुणवत्ता में ऐसी समस्याएं मिलीं जो रक्त वाहिका मानचित्र को "
            "अविश्वसनीय बना सकती हैं। इस परिणाम की चिकित्सकीय व्याख्या न करें।"
        ),
        "retake_next": "इमेजिंग पेशेवर से रेटिना की तस्वीर दोबारा लेने को कहें।",
    },
}


def ensure_checkpoint_file(checkpoint_path) -> Path:
    """Ensure that the model weights exist and are not an un-pulled Git LFS pointer."""
    path = Path(checkpoint_path)
    if path.is_file() and path.stat().st_size > 1024:
        return path

    try:
        rel_path = path.relative_to(APP_ROOT).as_posix()
    except ValueError:
        return path

    url = f"https://media.githubusercontent.com/media/Partha81-star/ProbStrip/main/{rel_path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import urllib.request
        with st.spinner(f"Downloading model weights ({path.name})..."):
            urllib.request.urlretrieve(url, str(path))
    except Exception:
        pass
    return path


@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str, device: str, variant="report"):
    path = ensure_checkpoint_file(checkpoint_path)
    if not path.is_file() or path.stat().st_size <= 1024:
        raise FileNotFoundError(
            f"The trained model was not found at {path}. No prediction was made."
        )

    model = ProbabilisticUNet(
        in_channels=1,
        out_channels=1,
        features=[32, 64, 128, 256],
        strip_kernel_size=7,
        dropout_prob=0.2,
    ).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def get_live_processor(checkpoint_path, device, decision_threshold):
    model = load_model(checkpoint_path, device, variant="live")
    return LiveVesselProcessor(
        model=model,
        device=device,
        decision_threshold=decision_threshold,
        process_every=2,
        input_size=128,
    )


@st.cache_resource(show_spinner=False)
def load_fracture_model(checkpoint_path):
    path = ensure_checkpoint_file(checkpoint_path)
    if not path.is_file() or path.stat().st_size <= 1024:
        raise FileNotFoundError(
            "The fracture detection checkpoint is missing. Reinstall the model files."
        )
    config_dir = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(APP_ROOT / ".ultralytics")))
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    return YOLO(str(path))


@st.cache_resource(show_spinner=False)
def load_pneumonia_model(checkpoint_path):
    path = ensure_checkpoint_file(checkpoint_path)
    if not path.is_file() or path.stat().st_size <= 1024:
        raise FileNotFoundError(
            "The pneumonia detection checkpoint is missing. Reinstall the model files."
        )
    model = CompactMedicalClassifier(in_channels=1)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def explanation_api_key():
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GOOGLE_API_KEY") or st.secrets.get("GEMINI_API_KEY")
    except (FileNotFoundError, KeyError):
        return None


def decode_image(image_bytes: bytes):
    encoded = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("This file could not be read as an image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_png(image: np.ndarray) -> bytes:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("The processed image could not be exported.")
    return encoded.tobytes()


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


@st.cache_data(show_spinner=False)
def file_fingerprint(path_string: str):
    digest = hashlib.sha256()
    with Path(path_string).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@st.cache_data(show_spinner=False)
def load_calibration_profile(profile_path: str):
    path = Path(profile_path)
    if not path.is_file():
        return {
            "status": "uncalibrated default thresholds",
            "decision_threshold": 0.5,
            "uncertainty_threshold": 0.02,
            "dataset": "none",
        }
    with path.open("r", encoding="utf-8") as handle:
        profile = json.load(handle)
    required = {"status", "decision_threshold", "uncertainty_threshold"}
    if not required.issubset(profile):
        raise ValueError(f"Calibration profile is missing: {sorted(required - profile.keys())}")
    return profile


def run_analysis(rgb_image, settings):
    display = resize_scan(rgb_image)
    quality = assess_image_quality(display)
    empty_measures = {
        "visible_vessel_coverage_percent": 0.0,
        "central_vessel_coverage_percent": 0.0,
        "low_confidence_area_percent": 100.0,
        "mean_model_variance": 0.0,
        "maximum_model_variance": 0.0,
        "fractal_dimension": 0.0,
        "skeleton_length_pixels": 0,
        "estimated_mean_width_pixels": 0.0,
        "endpoint_region_count": 0,
        "branch_region_count": 0,
        "vessel_component_count": 0,
        "skeleton_density_percent": 0.0,
    }

    if quality.status == "Retake recommended":
        outcome = review_outcome(quality.status, 100.0)
        return {
            "quality": quality,
            "outcome": outcome,
            "measures": empty_measures,
            "display": display,
            "prediction": None,
        }

    channel = model_input_channel(display)
    tensor = MedicalImagePreprocessor(use_clahe=True, norm_mode="minmax").process(
        channel
    )
    model = load_model(settings["checkpoint"], settings["device"])
    engine = StochasticInferenceEngine(
        model=model,
        num_samples=settings["mc_samples"],
        decision_threshold=settings["decision_threshold"],
        uncertainty_threshold=settings["uncertainty_threshold"],
        device=settings["device"],
    )
    result = engine.predict_stochastic(tensor)
    mean_prediction = result["mean_prediction"].squeeze().cpu().numpy()
    variance_map = result["variance_map"].squeeze().cpu().numpy()
    binary, uncertain, overlay, heat = build_visuals(
        display,
        mean_prediction,
        variance_map,
        settings["decision_threshold"],
        settings["uncertainty_threshold"],
    )
    measures = calculate_research_measures(display, binary, uncertain, variance_map)
    outcome = review_outcome(
        quality.status, measures["low_confidence_area_percent"]
    )
    return {
        "quality": quality,
        "outcome": outcome,
        "measures": measures,
        "display": display,
        "prediction": mean_prediction,
        "variance": variance_map,
        "binary": binary,
        "uncertain": uncertain,
        "overlay": overlay,
        "heat": heat,
    }


def quality_table(quality):
    rows = []
    for check in quality.checks:
        rows.append(
            {
                "Capture check": check.name,
                "Measured value": f"{check.value:.1f} {check.unit}",
                "Result": check.status,
                "How to improve": check.guidance,
            }
        )
    return pd.DataFrame(rows)


def effective_mask(case):
    return case.get("reviewed_binary", case.get("binary"))


def effective_measures(case):
    return case.get("reviewed_measures", case["measures"])


def create_and_store_case(image_bytes, settings, language):
    rgb = decode_image(image_bytes)
    image_hash = hashlib.sha256(image_bytes).hexdigest()[:12]
    case = run_analysis(rgb, settings)
    case_id = make_case_id()
    report_text = PATIENT_TEXT[language]
    report_outcome = {
        **case["outcome"],
        "title": report_text[case["outcome"]["level"]],
        "explanation": report_text[f'{case["outcome"]["level"]}_body'],
        "next_step": report_text[f'{case["outcome"]["level"]}_next'],
    }
    payload = make_report_payload(
        case_id,
        case["quality"],
        case["measures"],
        report_outcome,
        {
            "model": "ProbStrip StripConv U-Net",
            "mc_samples": settings["mc_samples"],
            "decision_threshold": settings["decision_threshold"],
            "uncertainty_threshold": settings["uncertainty_threshold"],
            "image_fingerprint": image_hash,
            "calibration_status": settings["calibration_status"],
            "calibration_dataset": settings["calibration_dataset"],
            "checkpoint_sha256": settings["checkpoint_sha256"],
        },
        language=language,
    )
    if case["prediction"] is None:
        retinal_result = {
            "status": "evaluated",
            "primary_condition": "Retinal image could not be screened",
            "risk_level": "Moderate",
            "risk_score": None,
            "model_score": None,
            "score_label": "Screening status",
            "score_text": "New image needed",
            "summary": "The image did not pass the capture checks needed for vessel mapping.",
            "recommendation": "Repeat the retinal photograph with the retina centered and in focus.",
            "differential_diagnoses": [],
            "population_scope": "Retinal blood-vessel segmentation",
        }
    else:
        retinal_result = {
            "status": "evaluated",
            "primary_condition": "Retinal vessel map completed",
            "risk_level": (
                "Moderate" if case["outcome"]["level"] == "review" else "Low"
            ),
            "risk_score": None,
            "model_score": None,
            "score_label": "Screening status",
            "score_text": "Vessel map completed",
            "summary": (
                "Visible retinal vessels were mapped and uncertain regions were highlighted. "
                "This model does not classify retinal infection or other eye disease."
            ),
            "recommendation": (
                "Use the original image and vessel overlay during an eye assessment, "
                "especially when vision symptoms are present."
            ),
            "differential_diagnoses": [],
            "population_scope": "Retinal blood-vessel segmentation",
        }
    retinal_result["patient_explanation"] = explain_model_result(
        retinal_result,
        "Retinal fundus image",
        api_key=explanation_api_key(),
    )
    payload["diagnosis"] = retinal_result
    payload["diagnosis_message"] = "Retinal vessel screening completed."
    case.update({"case_id": case_id, "payload": payload})
    st.session_state.cases.append(case)
    st.session_state.active_case = len(st.session_state.cases) - 1
    return case


def render_patient_result(case, language):
    text = PATIENT_TEXT[language]
    outcome = case["outcome"]
    display_measures = effective_measures(case)
    translated_title = text.get(outcome["level"], outcome["title"])
    translated_body = text[f'{outcome["level"]}_body']
    translated_next = text[f'{outcome["level"]}_next']
    result_policy = getattr(case["quality"], "policy_version", "legacy")
    if result_policy != QUALITY_POLICY_VERSION:
        st.info(
            "This result was created with an older image-quality policy. Analyze the "
            "image again to apply the current scoring rules."
        )
    st.markdown(
        f'<div class="result-{outcome["level"]}"><strong>{translated_title}</strong>'
        f'<br>{translated_body}<br><br><strong>{text["next"]}:</strong> '
        f'{translated_next}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Your report", anchor=False)
    if case["prediction"] is None:
        status_a, status_b = st.columns(2)
        status_a.metric("Vessel map", "Not created")
        status_b.metric("Screening result", "New image needed")
        failed_checks = [
            check.name for check in case["quality"].checks if check.status == "Retake"
        ]
        if failed_checks:
            st.warning("Mapping stopped because: " + ", ".join(failed_checks) + ".")
    else:
        m1, m2 = st.columns(2)
        m1.metric(
            "Visible vessel coverage",
            f"{display_measures['visible_vessel_coverage_percent']:.1f}%",
            help="The share of the visible retinal field marked as vessel by the model. This is not a disease score.",
        )
        m2.metric(
            "Area needing review",
            f"{display_measures['low_confidence_area_percent']:.1f}%",
            help="The share of the image where repeated model passes disagreed.",
        )

    diagnosis = case["payload"].get("diagnosis")
    if diagnosis and diagnosis.get("status") == "evaluated":
        risk_level = diagnosis.get("risk_level", "Low")
        if risk_level == "High":
            box_style = "background-color: #FEF2F2; border-left: 5px solid #EF4444;"
            tag_color = "#DC2626"
        elif risk_level == "Moderate":
            box_style = "background-color: #FFFBEB; border-left: 5px solid #F59E0B;"
            tag_color = "#D97706"
        else:
            box_style = "background-color: #F0FDF4; border-left: 5px solid #10B981;"
            tag_color = "#059669"

        st.markdown(
            f'<div style="{box_style} padding: 14px 18px; border-radius: 8px; margin: 14px 0;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">'
            f'<h4 style="margin:0; color:#1E293B;">Screening result: {diagnosis.get("primary_condition")}</h4>'
            f'<span style="background:{tag_color}; color:white; padding:4px 12px; border-radius:12px; font-weight:bold; font-size:0.85rem;">'
            f'{diagnosis.get("score_text", "Screening completed")}</span>'
            f'</div>'
            f'<p style="margin: 8px 0 4px 0; color:#334155; font-size:0.95rem;">{diagnosis.get("summary")}</p>'
            f'<p style="margin: 4px 0 0 0; color:#475569; font-size:0.88rem;"><strong>Recommendation:</strong> {diagnosis.get("recommendation")}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        explanation = diagnosis.get("patient_explanation") or {}
        if explanation:
            st.markdown("**What this means**")
            st.write(explanation.get("patient_summary", diagnosis.get("summary", "")))
            st.markdown("**What to do next**")
            st.write(explanation.get("next_steps", diagnosis.get("recommendation", "")))
            st.caption(explanation.get("urgent_warning", ""))

    diag_tab, report_tab, image_tab = st.tabs(
        ["Vessel measurements", "What this means", "Your images"]
    )
    with diag_tab:
        if diagnosis and diagnosis.get("differential_diagnoses"):
            st.markdown("**Vessel measurement breakdown**")
            diff_df = pd.DataFrame(
                [
                    {
                        "Condition": d["condition"],
                        "Risk Tier": d["risk_level"],
                        "Probability Score": f"{d['probability_percent']}%",
                        "Biomarker Evidence": d["evidence"],
                    }
                    for d in diagnosis["differential_diagnoses"]
                ]
            )
            st.dataframe(diff_df, hide_index=True, width="stretch")
            st.caption("These measurements describe the vessel map; they are not disease probabilities.")
        else:
            st.info("The vessel map and uncertainty assessment are ready for interpretation by a qualified eye-care professional.")
    with report_tab:
        st.markdown("**What the numbers mean**")
        st.write(
            "Visible vessel coverage describes the software's vessel map. Area needing "
            "review describes the software's uncertainty. Neither number says whether "
            "your eye is healthy or unhealthy."
        )
        st.markdown("**When to seek care**")
        st.write(
            "Do not wait for this report if you have sudden vision loss, severe eye pain, "
            "new flashes or many new floaters. Contact a healthcare professional promptly."
        )
    with image_tab:
        if case["prediction"] is None:
            st.image(case["display"], caption="Uploaded retinal image", width="stretch")
            st.info("A vessel map was not created because the image-quality gate stopped analysis.")
        else:
            left, right = st.columns(2)
            left.image(
                case["display"], caption="Original retinal image", width="stretch"
            )
            right.image(
                case.get("reviewed_overlay", case["overlay"]),
                caption="Teal: mapped vessels. Amber: areas needing review.",
                width="stretch",
            )
    st.subheader("Download your report", anchor=False)
    st.download_button(
        "Download PDF report",
        retinal_report_as_pdf(
            case["payload"],
            case["display"],
            case.get("reviewed_overlay", case.get("overlay")),
        ),
        file_name=f"{case['case_id']}-patient-report.pdf",
        mime="application/pdf",
        width="stretch",
    )
    st.caption(
        f"Report reference {case['case_id']}. The image and report remain only in this browser session."
    )


def analyze_page(settings, language):
    st.header("Review a medical image", anchor=False)
    st.markdown(
        '<div class="hero"><div class="eyebrow">ProbStrip / Image review</div>'
        '<div class="hero-title">A clearer path from image to report</div>'
        '<p class="hero-copy">Select the image type, check the preview, and create a '
        'plain-language screening report you can share with a clinician.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="steps">'
        '<div class="step"><strong><span class="step-number">01</span> Choose</strong>Select the image type that matches your file.</div>'
        '<div class="step"><strong><span class="step-number">02</span> Check</strong>Upload a clear image and review its preview.</div>'
        '<div class="step"><strong><span class="step-number">03</span> Review</strong>Read the result and download the PDF.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    category = st.selectbox(
        "What kind of image are you reviewing?",
        [
            "Retinal fundus image",
            "Bone or joint X-ray",
            "Chest X-ray",
            "Breast ultrasound",
            "Skin or external photo",
            "Blood cell microscopy",
        ],
        key="review-image-category",
    )
    if category != "Retinal fundus image":
        general_imaging_page(category)
        return

    st.write(
        "Upload a retinal image to map visible blood vessels and highlight uncertain regions."
    )
    st.markdown(
        '<div class="safety-bar"><strong>Retinal vessel screening.</strong> '
        "ProbStrip maps visible retinal vessels and uncertain areas. The current retinal "
        "model does not classify infection or other eye disease.</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        uploaded = st.file_uploader(
            "Upload my image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            help="Upload a retinal photograph or medical scan centered and in focus.",
        )
        if uploaded is not None:
            st.image(uploaded, caption="Image preview — check focus and orientation", width=340)
        consent = st.checkbox(
            "I understand this is vessel screening and urgent vision symptoms require medical attention."
        )
        submitted = st.button(
            "Check image and create report", type="primary", width="stretch",
            disabled=uploaded is None,
        )

    if submitted:
        if not consent:
            st.warning("Please confirm that you understand the intended use before continuing.")
        elif uploaded is None:
            st.warning("Please upload an image first.")
        else:
            try:
                image_bytes = uploaded.getvalue()
                with st.spinner("Mapping retinal vessels and preparing the report..."):
                    case = create_and_store_case(image_bytes, settings, language)
                st.success(f"Report created successfully: {case['case_id']}")
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                st.error(str(exc))

    if st.session_state.active_case is not None:
        render_patient_result(
            st.session_state.cases[st.session_state.active_case], language
        )


def camera_page(settings, language):
    st.header("Camera and live preview", anchor=False)
    st.write(
        "Use a phone camera to capture a retinal photograph, or preview the vessel "
        "overlay continuously with a webcam. A fundus-camera image is still required."
    )
    capture_tab, live_tab = st.tabs(["Take a photo", "Live vessel preview"])

    with capture_tab:
        st.markdown("**Best for phones and tablets**")
        st.caption(
            "Use the rear camera when available. Center the circular retinal image, "
            "avoid screen glare, and hold the device steady."
        )
        camera_image = st.camera_input(
            "Take a retinal photograph",
            help="This opens the device camera. It is not a substitute for a fundus camera.",
        )
        camera_consent = st.checkbox(
            "I understand the captured result maps vessels and does not classify eye disease.",
            key="camera-consent",
        )
        analyze_capture = st.button(
            "Check captured image and create report",
            type="primary",
            width="stretch",
            disabled=camera_image is None,
        )
        if analyze_capture:
            if not camera_consent:
                st.warning("Confirm the intended use before creating the report.")
            else:
                try:
                    with st.spinner(
                        "Mapping retinal vessels and preparing the report..."
                    ):
                        case = create_and_store_case(
                            camera_image.getvalue(), settings, language
                        )
                    render_patient_result(case, language)
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    st.error(str(exc))

    with live_tab:
        st.markdown("**Low-latency positioning preview**")
        st.info(
            "The live overlay uses one smaller model pass for speed and does not calculate "
            "the full uncertainty map. Teal pixels are the latest vessel estimate. Use the "
            "photo tab to create a full report."
        )
        live_enabled = st.toggle(
            "Enable live webcam",
            help="Your browser will ask for camera permission after this is enabled.",
        )
        if live_enabled:
            try:
                processor = get_live_processor(
                    settings["checkpoint"],
                    settings["device"],
                    settings["decision_threshold"],
                )
                ice_configuration = {
                    "iceServers": [
                        {"urls": ["stun:stun.l.google.com:19302"]}
                    ]
                }
                webrtc_streamer(
                    key="probstrip-live-vessel-preview",
                    mode=WebRtcMode.SENDRECV,
                    frontend_rtc_configuration=ice_configuration,
                    server_rtc_configuration=ice_configuration,
                    media_stream_constraints={
                        "video": {
                            "width": {"ideal": 640},
                            "height": {"ideal": 480},
                            "facingMode": {"ideal": "environment"},
                        },
                        "audio": False,
                    },
                    video_frame_callback=processor.process,
                    async_processing=True,
                    media_toggle_controls=False,
                )
                st.caption(
                    "Camera access requires HTTPS after deployment. Streamlit Community "
                    "Cloud provides HTTPS; some restricted networks may additionally "
                    "require a TURN server."
                )
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                st.error(str(exc))
        else:
            st.caption("Enable live webcam when you are ready to grant camera access.")


def general_imaging_page(modality):
    if modality == "Bone or joint X-ray":
        capability = "fracture localization"
    elif modality == "Chest X-ray":
        capability = "pneumonia pattern screening"
    elif modality == "Breast ultrasound":
        capability = "breast lesion segmentation and pattern screening"
    elif modality == "Skin or external photo":
        capability = "skin lesion screening and border assessment"
    elif modality == "Blood cell microscopy":
        capability = "peripheral blood smear differential count and morphological pathology screening"
    else:
        capability = "structural feature review"
    st.write(
        f"Upload or capture an image for automatic {capability} and a patient-friendly report."
    )
    st.markdown(
        '<div class="safety-bar"><strong>Automatic disease screening.</strong> '
        "The result shows the detected finding, model score, and next steps. A negative "
        "screen cannot exclude disease when symptoms remain concerning.</div>",
        unsafe_allow_html=True,
    )

    modality_info = MODALITIES[modality]
    st.caption(modality_info["guidance"])
    source = st.segmented_control(
        "Image source",
        ["Upload image", "Use camera"],
        default="Upload image",
        width="stretch",
    )
    media = None
    if source == "Use camera":
        st.info(
            "Photographing an X-ray film or screen can add glare and distortion. "
            "An original de-identified digital export is more reliable."
        )
        media = st.camera_input(f"Photograph the {modality_info['short']}")
    else:
        media = st.file_uploader(
            f"Upload {modality_info['short']}",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="general-imaging-upload",
            help="Use a de-identified PNG, JPEG, or TIFF export. DICOM is not supported in this release.",
        )
    if media is not None:
        st.image(media, caption="Image preview — confirm this matches the selected image type", width=340)

    with st.expander("Image display controls"):
        control_a, control_b = st.columns(2)
        clip_limit = control_a.slider(
            "Contrast enhancement", 1.0, 5.0, 2.5, 0.5
        )
        edge_sensitivity = control_b.slider(
            "Structure-edge sensitivity", 0.5, 2.0, 1.0, 0.1
        )
        invert = st.toggle(
            "Invert black and white",
            help="Useful when the exported radiograph uses the opposite display convention.",
        )

    consent = st.checkbox(
        "I understand model confidence is not a guarantee and urgent symptoms require medical attention.",
        key="general-imaging-consent",
    )
    process = st.button(
        "Detect findings and create report",
        type="primary",
        width="stretch",
        disabled=media is None,
    )
    if process:
        if not consent:
            st.warning("Confirm the intended use before creating the image review.")
        else:
            try:
                original = resize_for_review(decode_image(media.getvalue()))
                result = analyze_general_image(
                    original,
                    modality,
                    clip_limit=clip_limit,
                    edge_sensitivity=edge_sensitivity,
                    invert=invert,
                )
                result["original"] = original
                automated_diagnosis = None
                if modality == "Bone or joint X-ray":
                    fracture_result = detect_fractures(
                        original,
                        load_fracture_model(str(FRACTURE_CHECKPOINT)),
                    )
                    result["overlay"] = fracture_result["overlay"]
                    automated_diagnosis = fracture_result["finding"]
                elif modality == "Chest X-ray":
                    pneumonia_result = detect_pneumonia(
                        original,
                        load_pneumonia_model(str(PNEUMONIA_CHECKPOINT)),
                    )
                    automated_diagnosis = pneumonia_result["finding"]
                elif modality == "Breast ultrasound":
                    ultrasound_result = detect_breast_ultrasound(original)
                    result["overlay"] = ultrasound_result["overlay"]
                    automated_diagnosis = ultrasound_result["finding"]
                elif modality == "Skin or external photo":
                    skin_result = detect_skin_lesion(original)
                    result["overlay"] = skin_result["overlay"]
                    automated_diagnosis = skin_result["finding"]
                elif modality == "Blood cell microscopy":
                    blood_result = detect_blood_cells(original)
                    result["overlay"] = blood_result["overlay"]
                    result["blood_detail"] = blood_result
                    automated_diagnosis = blood_result["finding"]
                if automated_diagnosis:
                    automated_diagnosis["patient_explanation"] = explain_model_result(
                        automated_diagnosis,
                        modality,
                        api_key=explanation_api_key(),
                    )
                fingerprint = hashlib.sha256(media.getvalue()).hexdigest()[:12]
                result["payload"] = make_general_report_payload(
                    make_case_id(),
                    modality,
                    result["quality"],
                    result["edge_area_percent"],
                    fingerprint,
                    image=original,
                    automated_diagnosis=automated_diagnosis,
                )
                st.session_state.general_image_review = result
                st.success(
                    f"Report created successfully: {result['payload']['case_id']}"
                )
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                st.error(str(exc))

    result = st.session_state.get("general_image_review")
    if result is None:
        return
    if result["modality"] != modality:
        st.info("Create a new review to apply the selected imaging type.")
        return

    st.subheader(f"{result['modality']} review", anchor=False)
    diag = result["payload"].get("automated_diagnosis")
    original_col, enhanced_col = st.columns(2)
    original_col.image(result["original"], caption="Original image", width="stretch")
    enhanced_col.image(
        result["enhanced"],
        caption="Contrast-enhanced grayscale view",
        width="stretch",
        clamp=True,
    )
    if modality == "Bone or joint X-ray":
        overlay_caption = (
            "Red boxes show fracture candidates detected by the model."
            if diag and diag.get("detections")
            else "No fracture box exceeded the detection threshold."
        )
    elif modality == "Chest X-ray":
        overlay_caption = "Chest screening uses the complete image; the overlay supports visibility."
    elif modality == "Breast ultrasound":
        overlay_caption = (
            "Highlighted mask and contour mark the segmented candidate breast lesion."
            if diag and diag.get("detections")
            else "Normal breast parenchyma: no focal lesion segmentation mask."
        )
    elif modality == "Skin or external photo":
        overlay_caption = (
            "Colored mask and perimeter delineate the segmented skin lesion boundary."
            if diag and diag.get("detections")
            else "No focal pigmented lesion segmented."
        )
    elif modality == "Blood cell microscopy":
        counts = (diag or {}).get("cell_counts", {})
        n_total = counts.get("total_cells_detected", 0)
        overlay_caption = (
            f"Cell map: {counts.get('rbc_in_frame', 0)} RBCs · "
            f"{counts.get('wbc_in_frame', 0)} WBCs · "
            f"{counts.get('platelet_in_frame', 0)} platelets detected. "
            "Red=RBC, Blue=Lymphocyte, Light-blue=Neutrophil, Orange=Monocyte, Magenta=Blast, Green=Platelet."
        ) if n_total > 0 else "No cells detected above threshold — check image focus and magnification."
    else:
        overlay_caption = "Structure-edge and feature overlay."

    st.image(
        result["overlay"],
        caption=overlay_caption,
        width="stretch",
    )
    st.subheader("Detection and diagnosis", anchor=False)
    if diag and diag.get("status") == "evaluated":
        risk_level = diag.get("risk_level", "Low")
        tag_color = "#DC2626" if risk_level == "High" else ("#D97706" if risk_level == "Moderate" else "#059669")
        bg_color = "#FEF2F2" if risk_level == "High" else ("#FFFBEB" if risk_level == "Moderate" else "#ECFDF5")
        detected = not diag.get("primary_condition", "").startswith("No ")
        if not detected:
            tag_color = "#D97706"
            bg_color = "#FFFBEB"
        model_score = diag.get("model_score")
        score_label = diag.get("score_label", "Model confidence")
        confidence_badge = (
            f"{score_label.upper()} {model_score}%"
            if model_score is not None
            else (
                f"MODEL CONFIDENCE {diag.get('risk_score', 0)}%"
                if detected
                else "NO DETECTION ABOVE 25%"
            )
        )
        st.markdown(
            f'<div style="background-color: {bg_color}; border-left: 5px solid {tag_color}; padding: 14px 18px; border-radius: 10px; margin: 12px 0;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">'
            f'<h4 style="margin:0; color:#1E293B; font-size:1rem;">Detected finding: {diag.get("primary_condition")}</h4>'
            f'<span style="background:{tag_color}; color:white; padding:4px 12px; border-radius:12px; font-weight:bold; font-size:0.8rem;">'
            f'{confidence_badge}</span>'
            f'</div>'
            f'<p style="margin: 8px 0 4px 0; color:#334155; font-size:0.9rem;">{diag.get("summary")}</p>'
            f'<p style="margin: 2px 0 0 0; color:#475569; font-size:0.85rem;"><strong>Recommendation:</strong> {diag.get("recommendation")}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        explanation = diag.get("patient_explanation") or {}
        if explanation:
            st.markdown("**What this means**")
            st.write(explanation.get("patient_summary", diag.get("summary", "")))
            st.markdown("**What to do next**")
            st.write(explanation.get("next_steps", diag.get("recommendation", "")))
            st.caption(explanation.get("urgent_warning", ""))
        differentials = diag.get("differential_diagnoses") or []
        if differentials:
            st.markdown("**Differential Pattern Assessment**")
            diff_df = pd.DataFrame(
                [
                    {
                        "Condition / Pattern": d.get("condition"),
                        "Risk Tier": d.get("risk_level"),
                        "Probability Score": f"{d.get('probability_percent', 0)}%",
                        "Clinical / Sonographic Evidence": d.get("evidence"),
                    }
                    for d in differentials
                ]
            )
            st.dataframe(diff_df, hide_index=True, width="stretch")
    else:
        st.error("The screening model could not produce a result for this image.")

    # ── Blood cell microscopy detailed breakdown ──────────────────────────────
    if result.get("modality") == "Blood cell microscopy" and diag and diag.get("status") == "evaluated":
        st.subheader("Blood smear detailed analysis", anchor=False)
        rbc_a  = diag.get("rbc_analysis", {})
        wbc_a  = diag.get("wbc_analysis", {})
        plt_a  = diag.get("platelet_analysis", {})
        counts = diag.get("cell_counts", {})

        bc1, bc2, bc3 = st.columns(3)
        bc1.metric("RBCs in frame",     counts.get("rbc_in_frame", 0))
        bc2.metric("WBCs in frame",     counts.get("wbc_in_frame", 0))
        bc3.metric("Platelets in frame", counts.get("platelet_in_frame", 0))

        with st.expander("RBC morphology", expanded=True):
            rbc_flags = rbc_a.get("flags", [])
            for flag in rbc_flags:
                icon = "🔴" if "within normal" not in flag and "Insufficient" not in flag else "🟢"
                st.write(f"{icon} {flag}")
            if rbc_a.get("mean_area") is not None:
                st.caption(
                    f"Mean RBC area: {rbc_a['mean_area']} px² · "
                    f"Circularity: {rbc_a['mean_circularity']} · "
                    f"Mean intensity: {rbc_a['mean_intensity']}"
                )

        with st.expander("WBC differential estimate", expanded=True):
            diff = wbc_a.get("differential", {})
            if diff:
                diff_rows = [{"Cell type": k.title(), "Est. % in frame": f"{v:.0f}%"}
                             for k, v in sorted(diff.items(), key=lambda x: -x[1])]
                st.dataframe(pd.DataFrame(diff_rows), hide_index=True, use_container_width=True)
            wbc_flags = wbc_a.get("flags", [])
            for flag in wbc_flags:
                icon = "🔴" if "BLAST" in flag else ("⚠️" if "expected range" not in flag else "🟢")
                st.write(f"{icon} {flag}")

        with st.expander("Platelet density", expanded=False):
            plt_flag = plt_a.get("flag", "")
            icon = "🔴" if "Thrombocytopenia" in plt_flag else ("⚠️" if "Thrombocytosis" in plt_flag else "🟢")
            st.write(f"{icon} {plt_flag}")
            if plt_a.get("platelet_rbc_ratio") is not None:
                st.caption(f"Platelet-to-RBC ratio: {plt_a['platelet_rbc_ratio']:.2f} (normal ≈ 0.08–0.30)")

        blast_detected = wbc_a.get("blast_detected", False)
        if blast_detected:
            st.error(
                "⚠️ BLAST CELLS DETECTED — This finding requires urgent haematology review. "
                "Do not delay clinical assessment based on this research screen alone."
            )

    report_id = result["payload"]["case_id"]

    st.subheader("Download report", anchor=False)
    st.download_button(
        "Download PDF report",
        general_report_as_pdf(
            result["payload"], result["original"], result["overlay"]
        ),
        file_name=f"{report_id}-patient-report.pdf",
        mime="application/pdf",
        width="stretch",
    )


def compare_page():
    st.header("Compare visits", anchor=False)
    st.write(
        "Align and compare two vessel maps from this session. The comparison describes "
        "visible structural change for clinician interpretation."
    )
    mapped = [case for case in st.session_state.cases if case["prediction"] is not None]
    if len(mapped) < 2:
        st.info("Analyze at least two usable retinal images in this session to compare them.")
        return
    labels = [case["case_id"] for case in mapped]
    c1, c2 = st.columns(2)
    first_label = c1.selectbox("Earlier visit", labels, index=0)
    second_label = c2.selectbox("Later visit", labels, index=len(labels) - 1)
    first = mapped[labels.index(first_label)]
    second = mapped[labels.index(second_label)]
    if first_label == second_label:
        st.warning("Choose two different reports.")
        return

    first_mask = effective_mask(first)
    second_mask = effective_mask(second)
    with st.spinner("Aligning the later image to the earlier visit..."):
        registration = register_followup(
            first["display"], second["display"], second_mask
        )

    if registration.success:
        st.success(
            f"Registration passed ({registration.method}, score {registration.score:.3f})."
        )
    else:
        st.warning(registration.message)

    rows = []
    fields = [
        ("Visible vessel coverage", "visible_vessel_coverage_percent", "%"),
        ("Central vessel coverage", "central_vessel_coverage_percent", "%"),
        ("Area needing review", "low_confidence_area_percent", "%"),
        ("Fractal dimension", "fractal_dimension", ""),
        ("Estimated mean width", "estimated_mean_width_pixels", " px"),
        ("Branch regions", "branch_region_count", ""),
    ]
    for label, key, unit in fields:
        earlier = effective_measures(first)[key]
        later = effective_measures(second)[key]
        rows.append(
            {
                "Research measurement": label,
                "Earlier": f"{earlier:.2f}{unit}",
                "Later": f"{later:.2f}{unit}",
                "Difference": f"{later - earlier:+.2f}{unit}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    before, after = st.columns(2)
    before.image(first["overlay"], caption=f"Earlier: {first_label}", width="stretch")
    after.image(
        registration.aligned_image if registration.success else second["display"],
        caption=(
            f"Later image aligned: {second_label}"
            if registration.success
            else f"Later image, not aligned: {second_label}"
        ),
        width="stretch",
    )

    if registration.success and registration.aligned_mask is not None:
        change = vessel_change_map(first_mask, registration.aligned_mask)
        st.metric(
            "Changed vessel-map pixels",
            f"{change['changed_vessel_percent']:.1f}%",
            help=(
                "Pixel disagreement after automated alignment. Capture differences and "
                "model errors can cause change; this is not biological progression."
            ),
        )
        st.image(
            change["visualization"],
            caption=(
                "Teal: present in both maps. Blue: only later map. Red: only earlier map."
            ),
            width="stretch",
        )
    st.caption(
        "A clinician must confirm comparable field of view, image quality, and alignment "
        "before interpreting any difference."
    )


def clinician_page():
    st.header("Clinician details", anchor=False)
    st.write(
        "AI-assisted technical output for clinical review. Every report remains preliminary until clinician sign-off."
    )
    if not st.session_state.cases:
        st.info("Analyze a retinal image to view its technical record.")
        return
    labels = [case["case_id"] for case in st.session_state.cases]
    selected = st.selectbox("Report reference", labels, index=len(labels) - 1)
    case = st.session_state.cases[labels.index(selected)]
    st.dataframe(quality_table(case["quality"]), hide_index=True, width="stretch")
    st.markdown("**Original AI measurements**")
    st.json(case["payload"]["vessel_measures"], expanded=False)

    note_key = f"note-{selected}"
    impression_key = f"impression-{selected}"
    recommendation_key = f"recommendation-{selected}"
    sign_key = f"sign-{selected}"
    candidate_mask = None
    if case["prediction"] is not None:
        p1, p2, p3 = st.columns(3)
        p1.image(case["display"], caption="Input", width="stretch")
        p2.image(
            (case["prediction"] * 255).astype(np.uint8),
            caption="Mean vessel probability",
            width="stretch",
        )
        p3.image(case["heat"], caption="MC-dropout variance", width="stretch")

        st.subheader("Review and correct the vessel map", anchor=False)
        correction_source = st.radio(
            "Correction method",
            ["Refine model threshold", "Upload corrected binary mask"],
            horizontal=True,
            key=f"correction-source-{selected}",
        )
        if correction_source == "Refine model threshold":
            controls_a, controls_b = st.columns(2)
            threshold = controls_a.slider(
                "Reviewed vessel threshold",
                0.20,
                0.90,
                float(case["payload"]["model_settings"]["decision_threshold"]),
                0.01,
                key=f"review-threshold-{selected}",
            )
            minimum_area = controls_b.slider(
                "Remove regions smaller than",
                1,
                100,
                4,
                1,
                key=f"review-area-{selected}",
                help="Pixel area at the 256 x 256 analysis resolution.",
            )
            candidate_mask = reviewed_mask(
                case["prediction"], threshold, minimum_area
            )
            correction_details = {
                "method": "threshold refinement",
                "threshold": threshold,
                "minimum_component_area": minimum_area,
            }
        else:
            corrected_upload = st.file_uploader(
                "Corrected mask",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
                key=f"corrected-mask-{selected}",
                help="Upload a black-background mask with reviewed vessels in white.",
            )
            if corrected_upload is not None:
                corrected_rgb = decode_image(corrected_upload.getvalue())
                corrected_gray = cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2GRAY)
                candidate_mask = cv2.resize(
                    corrected_gray,
                    (case["display"].shape[1], case["display"].shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ) >= 128
                correction_details = {"method": "uploaded clinician mask"}
            else:
                correction_details = {"method": "uploaded clinician mask"}
                st.info("Upload a corrected mask to preview and approve it.")

        if candidate_mask is not None:
            candidate_measures = calculate_research_measures(
                case["display"],
                candidate_mask,
                case["uncertain"],
                case["variance"],
            )
            _, _, candidate_overlay, _ = build_visuals(
                case["display"],
                candidate_mask.astype(np.float32),
                case["variance"],
                0.5,
                float(case["payload"]["model_settings"]["uncertainty_threshold"]),
            )
            original_col, candidate_col = st.columns(2)
            original_col.image(
                case.get("reviewed_overlay", case["overlay"]),
                caption="Current saved map",
                width="stretch",
            )
            candidate_col.image(
                candidate_overlay,
                caption="Candidate reviewed map",
                width="stretch",
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Research measurement": key.replace("_", " ").title(),
                            "Original AI": case["measures"].get(key),
                            "Candidate review": candidate_measures.get(key),
                        }
                        for key in (
                            "visible_vessel_coverage_percent",
                            "fractal_dimension",
                            "estimated_mean_width_pixels",
                            "branch_region_count",
                            "vessel_component_count",
                        )
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    st.text_area(
        "Clinician note",
        key=note_key,
        placeholder="Document image limitations, corrections, or follow-up here.",
    )
    st.text_input(
        "Clinical impression or diagnosis",
        key=impression_key,
        placeholder="Optional clinician-entered interpretation of the original image.",
    )
    st.text_area(
        "Recommended next step",
        key=recommendation_key,
        placeholder="Document follow-up, referral, or additional testing.",
    )
    st.checkbox("Reviewed by a qualified clinician", key=sign_key)
    save_review = st.button(
        "Save clinician review",
        type="primary",
        width="stretch",
        disabled=(case["prediction"] is not None and candidate_mask is None),
    )
    if save_review and not st.session_state.get(sign_key):
        st.warning("Confirm qualified-clinician review before saving.")
    elif save_review:
        if candidate_mask is not None:
            case["reviewed_binary"] = candidate_mask
            case["reviewed_overlay"] = candidate_overlay
            case["reviewed_measures"] = candidate_measures
        case["payload"]["clinician_review"] = {
            "status": "reviewed",
            "note": st.session_state.get(note_key, ""),
            "impression": st.session_state.get(impression_key, "").strip(),
            "recommendation": st.session_state.get(recommendation_key, "").strip(),
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "correction": correction_details if candidate_mask is not None else None,
            "reviewed_vessel_measures": (
                candidate_measures if candidate_mask is not None else None
            ),
        }
        st.success("Review status is stored for this session and included in new downloads.")

    st.download_button(
        "Download reviewed PDF",
        retinal_report_as_pdf(
            case["payload"],
            case["display"],
            case.get("reviewed_overlay", case.get("overlay")),
        ),
        file_name=f"{selected}-reviewed-report.pdf",
        mime="application/pdf",
        width="stretch",
    )
    st.caption(
        "The FHIR-shaped export is an interoperability prototype and requires local profiling and validation before EHR use."
    )
    if st.button("Delete selected session report", width="stretch"):
        index = labels.index(selected)
        st.session_state.cases.pop(index)
        st.session_state.active_case = (
            len(st.session_state.cases) - 1 if st.session_state.cases else None
        )
        st.rerun()


def safety_page():
    st.header("Safety and privacy", anchor=False)
    st.subheader("What ProbStrip does", anchor=False)
    st.write(
        "It maps retinal blood vessels, localizes fracture candidates in supported bone "
        "X-rays, screens pediatric chest X-rays for a pneumonia pattern, and creates a "
        "patient-friendly PDF report."
    )
    st.subheader("Important limits", anchor=False)
    st.write(
        "The retinal model maps vessels but does not classify infection. The chest model "
        "only screens for pneumonia in images similar to its pediatric training data. "
        "A negative screen cannot rule out disease or injury, and the app does not prescribe medication."
    )
    st.subheader("Privacy in this release", anchor=False)
    st.write(
        "Images are processed in memory and are not intentionally saved by the application. "
        "Reports stay in the current Streamlit session. Do not upload identifying clinical "
        "images to a public demonstration deployment."
    )
    st.write(
        "Use the sidebar control to clear every image and report reference held by the "
        "current browser session. Closing or expiring the session also releases them."
    )


def main():
    if "cases" not in st.session_state:
        st.session_state.cases = []
    if "active_case" not in st.session_state:
        st.session_state.active_case = None
    if "general_image_review" not in st.session_state:
        st.session_state.general_image_review = None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = os.getenv("PROBSTRIP_CHECKPOINT", str(DEFAULT_CHECKPOINT))
    calibration_path = os.getenv(
        "PROBSTRIP_CALIBRATION", str(DEFAULT_CALIBRATION)
    )
    try:
        calibration = load_calibration_profile(calibration_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Calibration profile error: {exc}")
        calibration = {
            "status": "invalid profile; default thresholds active",
            "decision_threshold": 0.5,
            "uncertainty_threshold": 0.02,
            "dataset": "none",
        }
    try:
        checkpoint_sha256 = file_fingerprint(checkpoint)
    except OSError:
        checkpoint_sha256 = "unavailable"

    with st.sidebar:
        st.markdown('<div class="brand">ProbStrip</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="brand-sub">Medical image screening</div>', unsafe_allow_html=True
        )
        page = st.radio(
            "Navigation",
            [
                "Review image",
                "Camera and live",
                "Safety and privacy",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        language = st.selectbox("Patient report language", ["English", "Hindi"])
        with st.expander("Advanced model settings"):
            mc_samples = st.slider("Repeated model passes", 5, 20, 10, 5)
            decision_threshold = st.slider(
                "Vessel decision threshold",
                0.20,
                0.90,
                float(np.clip(calibration["decision_threshold"], 0.20, 0.90)),
                0.01,
            )
            uncertainty_threshold = st.slider(
                "Uncertainty flag threshold",
                0.0001,
                0.1000,
                float(np.clip(calibration["uncertainty_threshold"], 0.0001, 0.1)),
                0.0001,
                format="%.4f",
            )
            st.caption(
                f"Calibration: {calibration['status']} | Dataset: "
                f"{calibration.get('dataset', 'unspecified')}"
            )
        st.caption(f"Compute: {device.upper()} | Session reports: {len(st.session_state.cases)}")
        st.caption(f"Model: {checkpoint_sha256[:12]}")
        if (st.session_state.cases or st.session_state.general_image_review) and st.button(
            "Clear all session images and reports", width="stretch"
        ):
            st.session_state.cases = []
            st.session_state.active_case = None
            st.session_state.general_image_review = None
            st.rerun()

    settings = {
        "device": device,
        "checkpoint": checkpoint,
        "mc_samples": mc_samples,
        "decision_threshold": decision_threshold,
        "uncertainty_threshold": uncertainty_threshold,
        "calibration_status": calibration["status"],
        "calibration_dataset": calibration.get("dataset", "unspecified"),
        "checkpoint_sha256": checkpoint_sha256,
    }

    if page == "Review image":
        analyze_page(settings, language)
    elif page == "Camera and live":
        camera_page(settings, language)
    else:
        safety_page()


if __name__ == "__main__":
    main()
