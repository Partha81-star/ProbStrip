"""What each imaging workflow can and cannot do, in words the interface shows.

The catalog is the single source for workflow names, honest engine labels
(trained network versus classical image analysis), and published or measured
model performance, so the web client never invents capability claims.
"""

from clinical.modalities import MODALITIES


MODALITY_CATALOG = [
    {
        "id": "retina",
        "label": "Retinal fundus image",
        "title": "Retina",
        "summary": "Maps the blood vessels at the back of the eye and marks where the model is unsure.",
        "engine": "trained",
        "engine_label": "Trained network",
        "model": "ProbStrip StripConv U-Net with Monte Carlo dropout",
        "dataset": "CHASE_DB1-style retinal vessel masks",
        "detects": [
            "Visible retinal blood vessels",
            "Regions where repeated model passes disagree",
            "Vessel shape measures (branching, width, fractal dimension)",
        ],
        "limits": [
            "Does not diagnose diabetic retinopathy, glaucoma, infection, or other eye disease",
            "Thresholds are research defaults, not clinically calibrated",
        ],
        "metrics": [],
        "guidance": "Use a fundus photograph with the circular retina centred, in focus, and without glare.",
        "body_region": "eye",
    },
    {
        "id": "bone",
        "label": "Bone or joint X-ray",
        "title": "Bone and joint X-ray",
        "summary": "Draws boxes around places that look like fractures in hand, leg, hip, and shoulder X-rays.",
        "engine": "trained",
        "engine_label": "Trained network",
        "model": "FracAtlas YOLOv8 localization (published checkpoint)",
        "dataset": "FracAtlas, 4,083 radiographs from three hospitals",
        "detects": ["Fracture candidates with a box and confidence score"],
        "limits": [
            "Recall is about 47%, so a clear result does not rule out a fracture",
            "Not validated for skull, spine, or chest X-rays",
        ],
        "metrics": [
            {"name": "Box precision", "value": "80.7%", "source": "Published FracAtlas validation"},
            {"name": "Box recall", "value": "47.3%", "source": "Published FracAtlas validation"},
            {"name": "mAP50", "value": "56.2%", "source": "Published FracAtlas validation"},
        ],
        "guidance": MODALITIES["Bone or joint X-ray"]["guidance"],
        "body_region": "limb",
    },
    {
        "id": "chest",
        "label": "Chest X-ray",
        "title": "Chest X-ray",
        "summary": "Screens a chest X-ray for a pneumonia pattern and gives a model score.",
        "engine": "trained",
        "engine_label": "Trained network",
        "model": "Compact CNN trained on PneumoniaMNIST",
        "dataset": "PneumoniaMNIST (paediatric chest X-rays), 624 held-out test images",
        "detects": ["Pneumonia-like pattern versus normal"],
        "limits": [
            "Trained on paediatric images at 28 x 28 pixels; adult accuracy is unknown",
            "Specificity on the held-out test set was 66%, so false alarms are common",
        ],
        "metrics": [
            {"name": "Test AUC", "value": "0.955", "source": "Held-out PneumoniaMNIST test split"},
            {"name": "Sensitivity", "value": "98.5%", "source": "Held-out test, threshold 0.29"},
            {"name": "Specificity", "value": "65.8%", "source": "Held-out test, threshold 0.29"},
        ],
        "guidance": MODALITIES["Chest X-ray"]["guidance"],
        "body_region": "chest",
    },
    {
        "id": "breast",
        "label": "Breast ultrasound",
        "title": "Breast ultrasound",
        "summary": "Outlines a candidate lesion and describes whether its shape looks benign or suspicious.",
        "engine": "rule-based",
        "engine_label": "Classical image analysis",
        "model": "Rule-based segmentation tuned on BUSI-style images",
        "dataset": "BUSI (Breast Ultrasound Images) reference set",
        "detects": ["Candidate lesion outline", "Shape and margin features linked to BI-RADS descriptors"],
        "limits": [
            "Uses hand-tuned rules, not a trained network; scores are pattern scores, not probabilities",
            "Cannot replace diagnostic ultrasound reading or biopsy",
        ],
        "metrics": [],
        "guidance": MODALITIES["Breast ultrasound"]["guidance"],
        "body_region": "chest",
    },
    {
        "id": "skin",
        "label": "Skin or external photo",
        "title": "Skin lesion photo",
        "summary": "Outlines a skin spot and scores it on the ABCD warning signs used for melanoma checks.",
        "engine": "rule-based",
        "engine_label": "Classical image analysis",
        "model": "ABCD-criteria segmentation engine",
        "dataset": "ISIC dermoscopy reference images",
        "detects": ["Lesion border", "Asymmetry, border irregularity, colour variation, and size"],
        "limits": [
            "Uses hand-tuned rules, not a trained network",
            "Cannot judge change over time, the E in ABCDE; tell a doctor about any spot that is changing",
        ],
        "metrics": [],
        "guidance": MODALITIES["Skin or external photo"]["guidance"],
        "body_region": "skin",
    },
    {
        "id": "blood",
        "label": "Blood cell microscopy",
        "title": "Blood smear",
        "summary": "Counts red cells, white cells, and platelets in a smear photo and flags unusual shapes.",
        "engine": "rule-based",
        "engine_label": "Classical image analysis",
        "model": "Watershed cell segmentation with morphology rules",
        "dataset": "BCCD blood cell reference images",
        "detects": [
            "Red cell, white cell, and platelet counts in the frame",
            "Estimated white cell differential",
            "Red cell size and shape flags",
        ],
        "limits": [
            "Counts are per image frame, not per microlitre of blood",
            "Does not replace a full blood count or a haematologist's smear review",
        ],
        "metrics": [],
        "guidance": MODALITIES["Blood cell microscopy"]["guidance"],
        "body_region": "blood",
    },
]

CATALOG_BY_ID = {entry["id"]: entry for entry in MODALITY_CATALOG}
