from io import BytesIO
from xml.sax.saxutils import escape

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


TEAL = colors.HexColor("#0F766E")
INK = colors.HexColor("#17202A")
MUTED = colors.HexColor("#5F6B76")
PALE_TEAL = colors.HexColor("#ECFDF5")
PALE_AMBER = colors.HexColor("#FFF7ED")
LINE = colors.HexColor("#D7E3E1")


def _safe(value):
    text = str(value or "")
    ascii_text = text.encode("ascii", "ignore").decode("ascii").strip()
    if text and len(ascii_text) < len(text) * 0.55:
        return "Non-English text is available in the accompanying JSON report."
    return escape(ascii_text or text)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=5 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            "Section",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=INK,
            spaceBefore=5 * mm,
            spaceAfter=2.5 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            "BodySmall",
            parent=styles["BodyText"],
            fontSize=9,
            leading=13,
            textColor=INK,
        )
    )
    styles.add(
        ParagraphStyle(
            "Muted",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=MUTED,
        )
    )
    return styles


def _page_footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(18 * mm, 14 * mm, 192 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 9 * mm, "ProbStrip clinical decision support report")
    canvas.drawRightString(192 * mm, 9 * mm, f"Page {document.page}")
    canvas.restoreState()


def _image(array, max_width=78 * mm, max_height=60 * mm):
    image = np.asarray(array)
    height, width = image.shape[:2]
    pixel_scale = min(1.0, 900 / max(height, width))
    if pixel_scale < 1.0:
        image = cv2.resize(
            image,
            (round(width * pixel_scale), round(height * pixel_scale)),
            interpolation=cv2.INTER_AREA,
        )
    if image.ndim == 3:
        encoded_image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)
    else:
        encoded_image = image.astype(np.uint8)
    ok, encoded = cv2.imencode(".png", encoded_image)
    if not ok:
        return None
    buffer = BytesIO(encoded.tobytes())
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    return Image(buffer, width=width * scale, height=height * scale)


def _document(story):
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title="ProbStrip clinical report",
        author="ProbStrip",
    )
    document.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return output.getvalue()


def _notice(text, styles):
    table = Table([[Paragraph(f"<b>Important:</b> {_safe(text)}", styles["BodySmall"])]], colWidths=[170 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE_AMBER),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#D97706")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return table


def _diagnosis_section(payload, styles):
    diag = payload.get("diagnosis") or payload.get("automated_diagnosis") or {}
    if not diag or diag.get("status") != "evaluated":
        return []

    risk_level = diag.get("risk_level", "Low")
    if risk_level == "High":
        badge_bg = colors.HexColor("#FEE2E2")
        badge_border = colors.HexColor("#EF4444")
    elif risk_level == "Moderate":
        badge_bg = PALE_AMBER
        badge_border = colors.HexColor("#D97706")
    else:
        badge_bg = PALE_TEAL
        badge_border = TEAL

    model_score = diag.get("model_score")
    if model_score is None and diag.get("detections"):
        model_score = diag.get("risk_score")
    confidence_text = (
        f"{model_score}%"
        if model_score is not None
        else diag.get("score_text", "No detection above the configured threshold")
    )
    score_label = diag.get("score_label") or "Model confidence"
    explanation = diag.get("patient_explanation") or {}
    patient_summary = explanation.get("patient_summary") or diag.get("summary", "")
    next_steps = explanation.get("next_steps") or diag.get("recommendation", "")
    urgent_warning = explanation.get("urgent_warning") or ""
    summary_text = (
        f"<b>Detected finding:</b> {_safe(diag.get('primary_condition', ''))}<br/>"
        f"<b>{_safe(score_label)}:</b> {_safe(confidence_text)}<br/>"
        f"{_safe(patient_summary)}<br/>"
        f"<b>Recommended next step:</b> {_safe(next_steps)}"
        + (f"<br/><b>Urgent warning:</b> {_safe(urgent_warning)}" if urgent_warning else "")
    )

    card = Table([[Paragraph(summary_text, styles["BodySmall"])]], colWidths=[170 * mm])
    card.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), badge_bg),
                ("BOX", (0, 0), (-1, -1), 0.7, badge_border),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )

    differentials = diag.get("differential_diagnoses") or []
    items = [
        Paragraph("Detection result", styles["Section"]),
        card,
        Spacer(1, 3 * mm),
    ]

    if differentials:
        diff_rows = [["Evaluated Condition", "Risk Tier", "Probability", "Clinical Biomarker Evidence"]]
        for d in differentials:
            diff_rows.append(
                [
                    Paragraph(_safe(d.get("condition")), styles["BodySmall"]),
                    Paragraph(_safe(d.get("risk_level")), styles["BodySmall"]),
                    Paragraph(f"{d.get('probability_percent', 0)}%", styles["BodySmall"]),
                    Paragraph(_safe(d.get("evidence")), styles["BodySmall"]),
                ]
            )
        diff_table = Table(diff_rows, colWidths=[48 * mm, 22 * mm, 22 * mm, 78 * mm], repeatRows=1)
        diff_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("GRID", (0, 0), (-1, -1), 0.3, LINE),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        items.extend([diff_table, Spacer(1, 3 * mm)])

    return items


def _quality_table(checks, styles, general=False):
    rows = [["Capture check", "Measured value", "Result"]]
    for check in checks:
        status = ("Pass" if check.get("ok") else "Review") if general else check["status"]
        rows.append(
            [
                Paragraph(_safe(check["name"]), styles["BodySmall"]),
                Paragraph(f"{check['value']:.1f} {_safe(check['unit'])}", styles["BodySmall"]),
                Paragraph(_safe(status), styles["BodySmall"]),
            ]
        )
    table = Table(rows, colWidths=[70 * mm, 55 * mm, 45 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAF9")]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _clinician_section(payload, styles):
    """Signed clinician review, when one has been recorded for the report."""
    review = payload.get("clinician_review") or {}
    if review.get("status") != "reviewed":
        # Unsigned patient reports stay free of clinician-facing content.
        return []
    rows = [
        ["Reviewed by", _safe(review.get("reviewer") or "Clinician")],
        ["Reviewed at", _safe(review.get("reviewed_at"))],
    ]
    for label, key in (
        ("Clinical impression", "impression"),
        ("Recommended next step", "recommendation"),
        ("Note", "note"),
    ):
        if review.get(key):
            rows.append([label, Paragraph(_safe(review[key]), styles["BodySmall"])])
    table = Table(rows, colWidths=[42 * mm, 128 * mm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.3, LINE),
                ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
                ("BACKGROUND", (0, 0), (-1, -1), PALE_TEAL),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return [KeepTogether([Paragraph("Clinician review", styles["Section"]), table])]


def retinal_report_as_pdf(payload, original_image=None, result_image=None):
    styles = _styles()
    measures = payload["vessel_measures"]
    outcome = payload["review_outcome"]
    english_outcomes = {
        "ready": "Retinal vessel map completed.",
        "review": "Some vessel regions were flagged as uncertain.",
        "retake": "A clearer retinal image is needed before vessel mapping.",
    }
    outcome_text = english_outcomes.get(outcome.get("level"), outcome.get("title", "Review required."))

    story = [
        Paragraph("ProbStrip Retinal Vessel Report", styles["ReportTitle"]),
        Paragraph(f"Report reference: {_safe(payload['case_id'])}<br/>Created: {_safe(payload['created_at'])}", styles["Muted"]),
        Spacer(1, 4 * mm),
    ]
    story.extend(_diagnosis_section(payload, styles))
    story.extend([
        Paragraph("Result summary", styles["Section"]),
        Paragraph(f"<b>{_safe(outcome_text)}</b>", styles["BodySmall"]),
        Spacer(1, 2 * mm),
        Paragraph(
            "The values below describe supporting vessel measurements. "
            + _safe(payload.get("diagnosis_message", "No automated diagnosis was generated.")),
            styles["BodySmall"],
        ),
    ])

    metric_rows = [
        ["Visible vessel coverage", "Area needing review"],
        [
            f"{measures['visible_vessel_coverage_percent']:.2f}%",
            f"{measures['low_confidence_area_percent']:.2f}%",
        ],
    ]
    metrics = Table(metric_rows, colWidths=[85 * mm] * 2)
    metrics.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE_TEAL),
                ("BOX", (0, 0), (-1, -1), 0.5, TEAL),
                ("INNERGRID", (0, 0), (-1, -1), 0.3, LINE),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTSIZE", (0, 1), (-1, 1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([Spacer(1, 4 * mm), metrics, Spacer(1, 3 * mm)])

    original = _image(original_image) if original_image is not None else None
    result = _image(result_image) if result_image is not None else None
    if original is not None and result is not None:
        image_table = Table(
            [
                [original, result],
                ["Original image", "Reviewed vessel overlay"],
            ],
            colWidths=[85 * mm, 85 * mm],
        )
        image_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 1), (-1, 1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(KeepTogether([Paragraph("Images", styles["Section"]), image_table]))

    story.extend(_clinician_section(payload, styles))
    story.extend([
        Spacer(1, 3 * mm),
        _notice(payload["safety_notice"], styles),
        Paragraph("Safety reminder", styles["Section"]),
        Paragraph(
            "Seek prompt professional care for sudden vision loss, severe eye pain, new flashes, or many new floaters. Do not wait for this report.",
            styles["BodySmall"],
        ),
    ])
    return _document(story)


def general_report_as_pdf(payload, original_image=None, result_image=None):
    styles = _styles()
    story = [
        Paragraph(f"ProbStrip {_safe(payload['imaging_type'])} Report", styles["ReportTitle"]),
        Paragraph(f"Report reference: {_safe(payload['case_id'])}<br/>Created: {_safe(payload['created_at'])}", styles["Muted"]),
        Spacer(1, 4 * mm),
    ]
    diagnosis_section = _diagnosis_section(payload, styles)
    if diagnosis_section:
        story.extend(diagnosis_section)
    else:
        story.extend(
            [
                Paragraph("Detection result", styles["Section"]),
                Paragraph(
                    "No disease-specific detection model was used for this imaging category.",
                    styles["BodySmall"],
                ),
            ]
        )

    original = _image(original_image) if original_image is not None else None
    result = _image(result_image) if result_image is not None else None
    if original is not None and result is not None:
        images = Table(
            [[original, result], ["Original image", "Detected finding overlay"]],
            colWidths=[85 * mm, 85 * mm],
        )
        images.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"), ("FONTSIZE", (0, 1), (-1, 1), 8)]))
        story.append(KeepTogether([Paragraph("Images", styles["Section"]), images]))
    story.extend(_clinician_section(payload, styles))
    story.extend([
        Spacer(1, 3 * mm),
        _notice(payload["safety_notice"], styles),
        Paragraph("Report limitation", styles["Section"]),
        Paragraph(
            "AI-assisted views must be interpreted with the original image, patient history, and clinical examination.",
            styles["BodySmall"],
        ),
    ])
    return _document(story)
