"""Validated clinical scores for patients and clinicians.

Each calculator is a pure function plus a field schema, so the web client can
render the form generically and the scoring logic stays testable here. These
are decision-support tools: they summarise published scoring rules and never
replace clinical judgement or local guidelines.

References
----------
BMI: WHO; Asian cut-offs from the WHO expert consultation (Lancet 2004).
FINDRISC: Lindström & Tuomilehto, Diabetes Care 2003.
CURB-65 / CRB-65: Lim et al., Thorax 2003; BTS community-acquired pneumonia guideline.
NEWS2: Royal College of Physicians, 2017.
qSOFA: Seymour et al., JAMA 2016 (Sepsis-3).
CHA2DS2-VASc / CHA2DS2-VA: Lip et al., Chest 2010; ESC atrial fibrillation guideline 2024.
eGFR: CKD-EPI 2021 race-free creatinine equation (Inker et al., NEJM 2021); KDIGO G stages.
"""

from __future__ import annotations

import math


class CalculatorError(ValueError):
    """Raised when calculator inputs are missing or outside a plausible range."""


def _number(inputs, name, low, high, *, required=True):
    value = inputs.get(name)
    if value in (None, ""):
        if required:
            raise CalculatorError(f"Enter a value for {name.replace('_', ' ')}.")
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CalculatorError(f"{name.replace('_', ' ').capitalize()} must be a number.") from exc
    if not math.isfinite(number) or not low <= number <= high:
        raise CalculatorError(
            f"{name.replace('_', ' ').capitalize()} must be between {low:g} and {high:g}."
        )
    return number


def _flag(inputs, name):
    value = inputs.get(name, False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _choice(inputs, name, options):
    value = inputs.get(name)
    if value not in options:
        raise CalculatorError(f"Choose one option for {name.replace('_', ' ')}.")
    return value


# --------------------------------------------------------------------------- BMI


def bmi(inputs):
    weight = _number(inputs, "weight_kg", 2, 400)
    height_cm = _number(inputs, "height_cm", 40, 250)
    population = inputs.get("population", "standard")
    value = weight / (height_cm / 100) ** 2
    if population == "asian":
        bands = [(18.5, "Underweight", "low"), (23, "Healthy range", "ok"),
                 (25, "Overweight (increased risk)", "moderate"), (math.inf, "Obesity", "high")]
    else:
        bands = [(18.5, "Underweight", "low"), (25, "Healthy range", "ok"),
                 (30, "Overweight", "moderate"), (35, "Obesity class I", "high"),
                 (40, "Obesity class II", "high"), (math.inf, "Obesity class III", "high")]
    category, level = next((label, lvl) for limit, label, lvl in bands if value < limit)
    healthy_upper = 22.9 if population == "asian" else 24.9
    meters = height_cm / 100
    return {
        "score": round(value, 1),
        "unit": "kg/m²",
        "category": category,
        "level": level,
        "interpretation": (
            f"A healthy weight for your height is about {18.5 * meters ** 2:.0f}"
            f"–{healthy_upper * meters ** 2:.0f} kg. BMI does not measure body fat directly "
            "and can mislead for very muscular people, older adults, and during pregnancy."
        ),
        "components": [],
    }


# ---------------------------------------------------------------------- FINDRISC


def findrisc(inputs):
    age = _number(inputs, "age", 18, 120)
    bmi_value = _number(inputs, "bmi", 10, 80)
    waist = _number(inputs, "waist_cm", 40, 200)
    sex = _choice(inputs, "sex", {"female", "male"})
    family = _choice(inputs, "family_history", {"none", "second_degree", "first_degree"})

    points = []
    points.append(("Age", 0 if age < 45 else 2 if age < 55 else 3 if age <= 64 else 4))
    points.append(("BMI", 0 if bmi_value < 25 else 1 if bmi_value <= 30 else 3))
    if sex == "male":
        waist_points = 0 if waist < 94 else 3 if waist <= 102 else 4
    else:
        waist_points = 0 if waist < 80 else 3 if waist <= 88 else 4
    points.append(("Waist circumference", waist_points))
    points.append(("Less than 30 minutes of activity daily", 0 if _flag(inputs, "active_daily") else 2))
    points.append(("Vegetables or fruit not eaten every day", 0 if _flag(inputs, "vegetables_daily") else 1))
    points.append(("Takes blood-pressure medicine", 2 if _flag(inputs, "bp_medication") else 0))
    points.append(("High blood sugar found before", 5 if _flag(inputs, "high_glucose_history") else 0))
    points.append(("Family history of diabetes", {"none": 0, "second_degree": 3, "first_degree": 5}[family]))

    total = sum(p for _, p in points)
    if total < 7:
        category, level, odds = "Low risk", "ok", "about 1 in 100"
    elif total <= 11:
        category, level, odds = "Slightly elevated risk", "low", "about 1 in 25"
    elif total <= 14:
        category, level, odds = "Moderate risk", "moderate", "about 1 in 6"
    elif total <= 20:
        category, level, odds = "High risk", "high", "about 1 in 3"
    else:
        category, level, odds = "Very high risk", "high", "about 1 in 2"
    advice = (
        "Keep up regular activity and a vegetable-rich diet."
        if total < 12
        else "Ask a doctor about a blood sugar test (fasting glucose or HbA1c)."
    )
    return {
        "score": total,
        "unit": "points of 26",
        "category": category,
        "level": level,
        "interpretation": f"Estimated chance of developing type 2 diabetes within 10 years: {odds}. {advice}",
        "components": [{"label": label, "points": p} for label, p in points],
    }


# ----------------------------------------------------------------------- CURB-65


def curb65(inputs):
    age = _number(inputs, "age", 0, 120)
    respiratory_rate = _number(inputs, "respiratory_rate", 0, 80)
    systolic = _number(inputs, "systolic_bp", 30, 300)
    diastolic = _number(inputs, "diastolic_bp", 10, 200)
    urea = _number(inputs, "urea_mmol_l", 0, 100, required=False)

    components = [
        ("Confusion (new)", 1 if _flag(inputs, "confusion") else 0),
        ("Respiratory rate ≥ 30/min", 1 if respiratory_rate >= 30 else 0),
        ("Systolic < 90 or diastolic ≤ 60 mmHg", 1 if systolic < 90 or diastolic <= 60 else 0),
        ("Age ≥ 65", 1 if age >= 65 else 0),
    ]
    if urea is not None:
        components.insert(1, ("Urea > 7 mmol/L", 1 if urea > 7 else 0))
    total = sum(p for _, p in components)

    if urea is None:
        name, maximum = "CRB-65", 4
        if total == 0:
            category, level, advice = "Low severity", "ok", "Likely suitable for treatment at home, with safety-net advice."
        elif total <= 2:
            category, level, advice = "Intermediate severity", "moderate", "Consider hospital referral and assessment."
        else:
            category, level, advice = "High severity", "high", "Urgent hospital admission is indicated."
    else:
        name, maximum = "CURB-65", 5
        if total <= 1:
            category, level, advice = "Low severity", "ok", "Consider treatment at home if clinically appropriate."
        elif total == 2:
            category, level, advice = "Moderate severity", "moderate", "Consider a short inpatient stay or closely supervised outpatient care."
        else:
            category, level, advice = "High severity", "high", "Manage in hospital; assess for critical care, especially with a score of 4–5."
    return {
        "score": total,
        "unit": f"{name}, of {maximum}",
        "category": category,
        "level": level,
        "interpretation": f"{advice} Without a urea result the shorter CRB-65 rule is used.",
        "components": [{"label": label, "points": p} for label, p in components],
    }


# ------------------------------------------------------------------------- NEWS2


def _band(value, bands):
    for upper, points in bands:
        if value <= upper:
            return points
    return bands[-1][1]


def news2(inputs):
    respiratory_rate = _number(inputs, "respiratory_rate", 0, 80)
    spo2 = _number(inputs, "spo2", 50, 100)
    systolic = _number(inputs, "systolic_bp", 30, 300)
    pulse = _number(inputs, "pulse", 20, 250)
    temperature = _number(inputs, "temperature_c", 25, 45)
    on_oxygen = _flag(inputs, "on_oxygen")
    hypercapnic = _flag(inputs, "hypercapnic_scale")
    alert = _choice(inputs, "consciousness", {"alert", "cvpu"}) == "alert"

    rr_points = _band(respiratory_rate, [(8, 3), (11, 1), (20, 0), (24, 2), (math.inf, 3)])
    if hypercapnic:
        if spo2 <= 83:
            spo2_points = 3
        elif spo2 <= 85:
            spo2_points = 2
        elif spo2 <= 87:
            spo2_points = 1
        elif spo2 <= 92 or not on_oxygen:
            spo2_points = 0
        elif spo2 <= 94:
            spo2_points = 1
        elif spo2 <= 96:
            spo2_points = 2
        else:
            spo2_points = 3
    else:
        spo2_points = _band(spo2, [(91, 3), (93, 2), (95, 1), (math.inf, 0)])
    components = [
        ("Respiration rate", rr_points),
        ("SpO₂" + (" (scale 2)" if hypercapnic else ""), spo2_points),
        ("Supplemental oxygen", 2 if on_oxygen else 0),
        ("Systolic blood pressure", _band(systolic, [(90, 3), (100, 2), (110, 1), (219, 0), (math.inf, 3)])),
        ("Pulse", _band(pulse, [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (math.inf, 3)])),
        ("Consciousness", 0 if alert else 3),
        ("Temperature", _band(temperature, [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (math.inf, 2)])),
    ]
    total = sum(p for _, p in components)
    single_red = any(p == 3 for _, p in components)
    if total >= 7:
        category, level, response = "High clinical risk", "high", "Emergency response: continuous monitoring and immediate senior or critical-care review."
    elif total >= 5:
        category, level, response = "Medium clinical risk", "moderate", "Urgent response: at least hourly observations and urgent clinician review."
    elif single_red:
        category, level, response = "Low–medium clinical risk", "moderate", "A single parameter scored 3: urgent ward-based review and at least hourly observations."
    elif total >= 1:
        category, level, response = "Low clinical risk", "low", "Observations at least every 4–6 hours; registered nurse to assess."
    else:
        category, level, response = "Low clinical risk", "ok", "Continue routine observations at least every 12 hours."
    return {
        "score": total,
        "unit": "NEWS2 points",
        "category": category,
        "level": level,
        "interpretation": response,
        "components": [{"label": label, "points": p} for label, p in components],
    }


# ------------------------------------------------------------------------- qSOFA


def qsofa(inputs):
    respiratory_rate = _number(inputs, "respiratory_rate", 0, 80)
    systolic = _number(inputs, "systolic_bp", 30, 300)
    components = [
        ("Respiratory rate ≥ 22/min", 1 if respiratory_rate >= 22 else 0),
        ("Altered mentation (GCS < 15)", 1 if _flag(inputs, "altered_mentation") else 0),
        ("Systolic blood pressure ≤ 100 mmHg", 1 if systolic <= 100 else 0),
    ]
    total = sum(p for _, p in components)
    high = total >= 2
    return {
        "score": total,
        "unit": "of 3",
        "category": "Higher risk of poor outcome" if high else "Not high risk by qSOFA",
        "level": "high" if high else "ok",
        "interpretation": (
            "With suspected infection, a score of 2 or more is linked to higher mortality: assess for sepsis and organ dysfunction now."
            if high
            else "A low qSOFA does not rule out sepsis. Keep reassessing if infection is suspected."
        ),
        "components": [{"label": label, "points": p} for label, p in components],
    }


# ----------------------------------------------------------------- CHA2DS2-VASc


def cha2ds2vasc(inputs):
    age = _number(inputs, "age", 18, 120)
    sex = _choice(inputs, "sex", {"female", "male"})
    components = [
        ("Congestive heart failure", 1 if _flag(inputs, "heart_failure") else 0),
        ("Hypertension", 1 if _flag(inputs, "hypertension") else 0),
        ("Age ≥ 75", 2 if age >= 75 else 0),
        ("Diabetes", 1 if _flag(inputs, "diabetes") else 0),
        ("Prior stroke, TIA, or thromboembolism", 2 if _flag(inputs, "stroke_history") else 0),
        ("Vascular disease (MI, PAD, aortic plaque)", 1 if _flag(inputs, "vascular_disease") else 0),
        ("Age 65–74", 1 if 65 <= age < 75 else 0),
    ]
    va_score = sum(p for _, p in components)
    sex_point = 1 if sex == "female" else 0
    components.append(("Female sex (CHA₂DS₂-VASc only)", sex_point))
    vasc_score = va_score + sex_point
    if va_score >= 2:
        category, level, advice = "Anticoagulation recommended", "high", "Oral anticoagulation is recommended unless contraindicated."
    elif va_score == 1:
        category, level, advice = "Consider anticoagulation", "moderate", "Oral anticoagulation should be considered, weighing bleeding risk and patient preference."
    else:
        category, level, advice = "Low stroke risk", "ok", "Anticoagulation is not recommended for stroke prevention on this score alone."
    return {
        "score": va_score,
        "unit": f"CHA₂DS₂-VA (CHA₂DS₂-VASc {vasc_score})",
        "category": category,
        "level": level,
        "interpretation": (
            f"{advice} Interpretation follows the 2024 ESC CHA₂DS₂-VA rule, which drops the sex point. "
            "Assess bleeding risk and follow local guidance."
        ),
        "components": [{"label": label, "points": p} for label, p in components],
    }


# ------------------------------------------------------------------------ eGFR


def egfr(inputs):
    age = _number(inputs, "age", 18, 120)
    sex = _choice(inputs, "sex", {"female", "male"})
    unit = inputs.get("creatinine_unit", "mg/dL")
    creatinine = _number(inputs, "creatinine", 0.1, 2000)
    scr = creatinine / 88.4 if unit == "umol/L" else creatinine
    if not 0.1 <= scr <= 25:
        raise CalculatorError("Creatinine looks implausible. Check the value and unit.")
    kappa, alpha = (0.7, -0.241) if sex == "female" else (0.9, -0.302)
    value = (
        142
        * min(scr / kappa, 1) ** alpha
        * max(scr / kappa, 1) ** -1.200
        * 0.9938 ** age
        * (1.012 if sex == "female" else 1.0)
    )
    stages = [
        (90, "G1: normal or high", "ok"),
        (60, "G2: mildly decreased", "low"),
        (45, "G3a: mildly to moderately decreased", "moderate"),
        (30, "G3b: moderately to severely decreased", "moderate"),
        (15, "G4: severely decreased", "high"),
        (0, "G5: kidney failure range", "high"),
    ]
    category, level = next((label, lvl) for lower, label, lvl in stages if value >= lower)
    return {
        "score": round(value),
        "unit": "mL/min/1.73 m²",
        "category": category,
        "level": level,
        "interpretation": (
            "CKD-EPI 2021 race-free equation. G1–G2 indicate chronic kidney disease only with other "
            "markers of kidney damage, such as albuminuria. Confirm with a repeat test after 3 months."
        ),
        "components": [],
    }


YES_NO = "boolean"

CALCULATORS = {
    "bmi": {
        "title": "Body mass index",
        "audience": "patient",
        "summary": "Check whether your weight is in a healthy range for your height.",
        "fn": bmi,
        "fields": [
            {"name": "weight_kg", "label": "Weight", "type": "number", "unit": "kg", "min": 2, "max": 400, "step": 0.1},
            {"name": "height_cm", "label": "Height", "type": "number", "unit": "cm", "min": 40, "max": 250, "step": 0.5},
            {"name": "population", "label": "Cut-offs", "type": "select", "options": [
                {"value": "standard", "label": "WHO standard"},
                {"value": "asian", "label": "South and East Asian (lower thresholds)"},
            ]},
        ],
    },
    "findrisc": {
        "title": "Type 2 diabetes risk (FINDRISC)",
        "audience": "patient",
        "summary": "Eight questions that estimate your chance of developing type 2 diabetes in 10 years.",
        "fn": findrisc,
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "unit": "years", "min": 18, "max": 120},
            {"name": "sex", "label": "Sex", "type": "select", "options": [
                {"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}]},
            {"name": "bmi", "label": "BMI", "type": "number", "unit": "kg/m²", "min": 10, "max": 80, "step": 0.1,
             "help": "Use the BMI calculator if you don't know it."},
            {"name": "waist_cm", "label": "Waist, measured at the navel", "type": "number", "unit": "cm", "min": 40, "max": 200},
            {"name": "active_daily", "label": "At least 30 minutes of physical activity most days", "type": YES_NO},
            {"name": "vegetables_daily", "label": "Eat vegetables, fruit, or berries every day", "type": YES_NO},
            {"name": "bp_medication", "label": "Ever taken blood-pressure medicine regularly", "type": YES_NO},
            {"name": "high_glucose_history", "label": "Ever told your blood sugar was high (including in pregnancy)", "type": YES_NO},
            {"name": "family_history", "label": "Family members with diabetes", "type": "select", "options": [
                {"value": "none", "label": "None"},
                {"value": "second_degree", "label": "Grandparent, aunt, uncle, or first cousin"},
                {"value": "first_degree", "label": "Parent, brother, sister, or child"},
            ]},
        ],
    },
    "news2": {
        "title": "NEWS2 early warning score",
        "audience": "clinician",
        "summary": "Aggregate physiological score to detect acute deterioration in adults.",
        "fn": news2,
        "fields": [
            {"name": "respiratory_rate", "label": "Respiration rate", "type": "number", "unit": "/min", "min": 0, "max": 80},
            {"name": "spo2", "label": "SpO₂", "type": "number", "unit": "%", "min": 50, "max": 100},
            {"name": "hypercapnic_scale", "label": "Use SpO₂ scale 2 (target 88–92%, hypercapnic failure)", "type": YES_NO},
            {"name": "on_oxygen", "label": "On supplemental oxygen", "type": YES_NO},
            {"name": "systolic_bp", "label": "Systolic blood pressure", "type": "number", "unit": "mmHg", "min": 30, "max": 300},
            {"name": "pulse", "label": "Pulse", "type": "number", "unit": "/min", "min": 20, "max": 250},
            {"name": "consciousness", "label": "Consciousness", "type": "select", "options": [
                {"value": "alert", "label": "Alert"},
                {"value": "cvpu", "label": "New confusion, or responds to voice, pain, or unresponsive"},
            ]},
            {"name": "temperature_c", "label": "Temperature", "type": "number", "unit": "°C", "min": 25, "max": 45, "step": 0.1},
        ],
    },
    "curb65": {
        "title": "CURB-65 pneumonia severity",
        "audience": "clinician",
        "summary": "Severity of community-acquired pneumonia to guide place of care. Leave urea blank for CRB-65.",
        "fn": curb65,
        "fields": [
            {"name": "confusion", "label": "New confusion", "type": YES_NO},
            {"name": "urea_mmol_l", "label": "Urea (optional)", "type": "number", "unit": "mmol/L", "min": 0, "max": 100, "step": 0.1, "optional": True},
            {"name": "respiratory_rate", "label": "Respiration rate", "type": "number", "unit": "/min", "min": 0, "max": 80},
            {"name": "systolic_bp", "label": "Systolic blood pressure", "type": "number", "unit": "mmHg", "min": 30, "max": 300},
            {"name": "diastolic_bp", "label": "Diastolic blood pressure", "type": "number", "unit": "mmHg", "min": 10, "max": 200},
            {"name": "age", "label": "Age", "type": "number", "unit": "years", "min": 0, "max": 120},
        ],
    },
    "qsofa": {
        "title": "qSOFA sepsis screen",
        "audience": "clinician",
        "summary": "Bedside prompt for patients with suspected infection at risk of poor outcome.",
        "fn": qsofa,
        "fields": [
            {"name": "respiratory_rate", "label": "Respiration rate", "type": "number", "unit": "/min", "min": 0, "max": 80},
            {"name": "systolic_bp", "label": "Systolic blood pressure", "type": "number", "unit": "mmHg", "min": 30, "max": 300},
            {"name": "altered_mentation", "label": "Altered mentation (GCS below 15)", "type": YES_NO},
        ],
    },
    "cha2ds2vasc": {
        "title": "CHA₂DS₂-VA stroke risk in AF",
        "audience": "clinician",
        "summary": "Stroke risk in atrial fibrillation to inform anticoagulation decisions.",
        "fn": cha2ds2vasc,
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "unit": "years", "min": 18, "max": 120},
            {"name": "sex", "label": "Sex", "type": "select", "options": [
                {"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}]},
            {"name": "heart_failure", "label": "Congestive heart failure or LV dysfunction", "type": YES_NO},
            {"name": "hypertension", "label": "Hypertension", "type": YES_NO},
            {"name": "diabetes", "label": "Diabetes", "type": YES_NO},
            {"name": "stroke_history", "label": "Prior stroke, TIA, or thromboembolism", "type": YES_NO},
            {"name": "vascular_disease", "label": "Vascular disease (prior MI, PAD, aortic plaque)", "type": YES_NO},
        ],
    },
    "egfr": {
        "title": "eGFR (CKD-EPI 2021)",
        "audience": "clinician",
        "summary": "Estimated kidney filtration from serum creatinine, with KDIGO stage.",
        "fn": egfr,
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "unit": "years", "min": 18, "max": 120},
            {"name": "sex", "label": "Sex", "type": "select", "options": [
                {"value": "female", "label": "Female"}, {"value": "male", "label": "Male"}]},
            {"name": "creatinine", "label": "Serum creatinine", "type": "number", "min": 0.1, "max": 2000, "step": 0.01},
            {"name": "creatinine_unit", "label": "Creatinine unit", "type": "select", "options": [
                {"value": "mg/dL", "label": "mg/dL"}, {"value": "umol/L", "label": "µmol/L"}]},
        ],
    },
}


def calculator_catalog():
    return [
        {"id": key, **{k: v for k, v in spec.items() if k != "fn"}}
        for key, spec in CALCULATORS.items()
    ]


def run_calculator(calculator_id, inputs):
    spec = CALCULATORS.get(calculator_id)
    if spec is None:
        raise CalculatorError(f"Unknown calculator '{calculator_id}'.")
    return {"id": calculator_id, "title": spec["title"], **spec["fn"](inputs or {})}
