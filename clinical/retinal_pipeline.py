"""Framework-independent retinal vessel screening pipeline.

The Streamlit interface and the FastAPI service both need the same sequence:
quality gate -> MC-dropout segmentation -> overlays -> research measures ->
patient-facing outcome. Keeping it here means the web service does not import
Streamlit and the two front ends cannot drift apart.
"""

from __future__ import annotations

import numpy as np

from clinical.analysis import (
    build_visuals,
    calculate_research_measures,
    model_input_channel,
    resize_scan,
    review_outcome,
)
from clinical.quality import assess_image_quality
from data.preprocessing import MedicalImagePreprocessor
from inference.mc_summary import summarize_passes


EMPTY_MEASURES = {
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


def prepare_retinal(rgb_image: np.ndarray) -> dict:
    """Resize, run the capture-quality gate, and build the model input.

    ``model_input`` is a float32 (1, 1, H, W) array, or None when the image needs
    retaking and no prediction should be made.
    """
    display = resize_scan(rgb_image)
    quality = assess_image_quality(display)
    model_input = None
    if quality.status != "Retake recommended":
        channel = model_input_channel(display)
        model_input = MedicalImagePreprocessor(use_clahe=True, norm_mode="minmax").process_array(channel)
        model_input = model_input[np.newaxis]
    return {"display": display, "quality": quality, "model_input": model_input}


def finish_retinal(
    prepared: dict,
    passes,
    *,
    decision_threshold: float = 0.5,
    uncertainty_threshold: float = 0.02,
) -> dict:
    """Turn stochastic passes, an (n, H, W) probability stack, into the case result."""
    display, quality = prepared["display"], prepared["quality"]
    if prepared["model_input"] is None or passes is None:
        return {
            "quality": quality,
            "outcome": review_outcome(quality.status, 100.0),
            "measures": dict(EMPTY_MEASURES),
            "display": display,
            "prediction": None,
        }
    mean_prediction, variance_map = summarize_passes(passes)
    binary, uncertain, overlay, heat = build_visuals(
        display, mean_prediction, variance_map, decision_threshold, uncertainty_threshold
    )
    measures = calculate_research_measures(display, binary, uncertain, variance_map)
    return {
        "quality": quality,
        "outcome": review_outcome(quality.status, measures["low_confidence_area_percent"]),
        "measures": measures,
        "display": display,
        "prediction": mean_prediction,
        "variance": variance_map,
        "binary": binary,
        "uncertain": uncertain,
        "overlay": overlay,
        "heat": heat,
    }


def torch_mc_passes(model, model_input: np.ndarray, samples: int, device: str = "cpu") -> np.ndarray:
    """Run MC-dropout passes with a PyTorch model; returns an (n, H, W) array."""
    import torch

    from inference.mc_dropout_inference import StochasticInferenceEngine

    engine = StochasticInferenceEngine(model=model, num_samples=samples, device=device)
    result = engine.predict_stochastic(torch.from_numpy(np.ascontiguousarray(model_input)))
    height, width = model_input.shape[-2:]
    return result["stochastic_passes"].reshape(samples, height, width).cpu().numpy()


def run_retinal_analysis(
    rgb_image: np.ndarray,
    model,
    *,
    mc_samples: int = 10,
    decision_threshold: float = 0.5,
    uncertainty_threshold: float = 0.02,
    device: str = "cpu",
) -> dict:
    """Run the quality gate and, when it passes, stochastic vessel segmentation."""
    prepared = prepare_retinal(rgb_image)
    passes = None
    if prepared["model_input"] is not None:
        passes = torch_mc_passes(model, prepared["model_input"], mc_samples, device)
    return finish_retinal(
        prepared,
        passes,
        decision_threshold=decision_threshold,
        uncertainty_threshold=uncertainty_threshold,
    )


def retinal_finding(case: dict) -> dict:
    """Describe a retinal analysis in the same shape as the other detectors."""
    if case["prediction"] is None:
        return {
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
            "detections": [],
            "model": "ProbStrip StripConv U-Net (MC dropout)",
            "population_scope": "Retinal blood-vessel segmentation",
        }
    needs_review = case["outcome"]["level"] == "review"
    return {
        "status": "evaluated",
        "primary_condition": (
            "Vessel map completed with uncertain regions"
            if needs_review
            else "Retinal vessel map completed"
        ),
        "risk_level": "Moderate" if needs_review else "Low",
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
        "detections": [],
        "model": "ProbStrip StripConv U-Net (MC dropout)",
        "population_scope": "Retinal blood-vessel segmentation",
    }
