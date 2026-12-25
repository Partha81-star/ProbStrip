"""Plain-language follow-up guidance attached to each screening result.

The guidance never adds a diagnosis. It helps a patient prepare for the
conversation with their clinician: what to ask, what usually happens next, and
which symptoms mean they should not wait.
"""

from __future__ import annotations

GUIDANCE = {
    "retina": {
        "questions": [
            "Is my retinal photograph good enough to assess my eye health?",
            "Do I need a full eye examination with dilating drops?",
            "Given my health history, such as diabetes or high blood pressure, how often should my retina be checked?",
        ],
        "next": "An eye-care professional compares the vessel map with the original photograph and a full eye examination.",
        "seek_care": "sudden vision loss, a curtain over your vision, new flashes or many new floaters, or severe eye pain",
    },
    "bone": {
        "questions": [
            "Has a radiologist reviewed the original X-ray?",
            "Do I need a splint, cast, or a different type of scan?",
            "Which activities should I avoid while it heals?",
        ],
        "next": "A clinician examines the injured area and a radiologist reads the original X-ray. Some fractures only show on a repeat X-ray or CT.",
        "seek_care": "a limb that looks bent, numbness or cold fingers or toes, skin broken over the injury, or pain that keeps getting worse",
    },
    "chest": {
        "questions": [
            "Should a radiologist read a full-resolution chest X-ray?",
            "Do I need my oxygen level or blood tests checked?",
            "What symptoms mean I should come back sooner?",
        ],
        "next": "A clinician listens to your chest, checks your oxygen level, and decides whether treatment or further tests are needed.",
        "seek_care": "struggling to breathe, lips turning blue, chest pain, confusion, or coughing up blood",
    },
    "breast": {
        "questions": [
            "What BI-RADS category would a radiologist give this finding?",
            "Do I need a mammogram, a repeat ultrasound, or a biopsy?",
            "When should I have my next check?",
        ],
        "next": "A breast radiologist reviews the full ultrasound study. Depending on age and findings, follow-up may include mammography or a biopsy.",
        "seek_care": "a rapidly growing lump, skin that is red, hot, or dimpled, or bloody nipple discharge",
    },
    "skin": {
        "questions": [
            "Should a dermatologist look at this spot with a dermatoscope?",
            "Does this spot need removing or a biopsy?",
            "How should I check my skin at home, and how often?",
        ],
        "next": "A clinician examines the spot, ideally with a dermatoscope, and compares it with your other moles.",
        "seek_care": "a spot that bleeds, grows quickly, or changes in shape or colour over weeks",
    },
    "blood": {
        "questions": [
            "Do I need a full blood count from a laboratory?",
            "Could my results be explained by a recent infection, medicine, or diet?",
            "Should a haematologist review a blood smear?",
        ],
        "next": "A laboratory full blood count confirms cell counts per microlitre. A haematologist reviews the smear if counts or shapes are abnormal.",
        "seek_care": "unusual bleeding or bruising, high fever, severe tiredness, or shortness of breath",
    },
}


def guidance_for(modality_id: str, finding: dict) -> dict:
    """Return follow-up guidance for a finding from one workflow."""
    base = GUIDANCE.get(modality_id)
    if base is None:
        return {}
    risk = finding.get("risk_level", "Low")
    timing = {
        "High": "Arrange a medical review promptly, within a day or two, or sooner if symptoms are severe.",
        "Moderate": "Book a review with a clinician soon and take this report with you.",
        "Low": "Keep this report for your next routine appointment, and see a clinician earlier if symptoms appear or persist.",
    }.get(risk, "Discuss this report with a clinician.")
    return {
        "timing": timing,
        "questions": list(base["questions"]),
        "what_happens_next": base["next"],
        "seek_care_now_if": f"Get urgent care for {base['seek_care']}.",
    }
