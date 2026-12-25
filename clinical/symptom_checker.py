"""Rule-based symptom triage with transparent reasoning.

This is an educational triage aid, not a diagnostic model. It ranks conditions
whose typical symptom pattern overlaps the reported symptoms, explains which
symptoms matched and which usually accompany the condition, and sets a care
level. Emergency warning signs always override the ranking.

Scoring is a weighted overlap: *coverage* is how much of a condition's typical
pattern is present (weighted by how characteristic each symptom is), and
*fit* is how many of the reported symptoms that condition explains. The match
strength combines both, so a single shared symptom never produces a strong match.
"""

from __future__ import annotations

TRIAGE_LEVELS = {
    "self_care": {
        "rank": 0,
        "label": "Self-care",
        "action": "Manage at home and watch for changes. See a doctor if you get worse or don't improve.",
    },
    "soon": {
        "rank": 1,
        "label": "See a doctor in the next few days",
        "action": "Book an appointment with a doctor or clinic within the next few days.",
    },
    "urgent": {
        "rank": 2,
        "label": "See a doctor today",
        "action": "Get medical advice today, from your doctor, an urgent-care clinic, or a hospital.",
    },
    "emergency": {
        "rank": 3,
        "label": "Emergency: get help now",
        "action": "Call your local emergency number now (112 in India and Europe, 911 in the US) or go to the nearest emergency department.",
    },
}

SYMPTOM_GROUPS = [
    ("general", "Whole body"),
    ("head", "Head, eyes, ears, and throat"),
    ("chest", "Chest, breathing, and heart"),
    ("abdomen", "Stomach and digestion"),
    ("urinary", "Urine and thirst"),
    ("skin", "Skin and breast"),
    ("bones", "Bones, joints, and muscles"),
    ("mind", "Brain, nerves, and mood"),
]

# id: (label, group, emergency warning sign?)
SYMPTOMS = {
    "fever": ("Fever or feeling hot", "general", False),
    "high_fever": ("Very high fever, above 39.5 °C", "general", False),
    "chills": ("Chills or shivering", "general", False),
    "fatigue": ("Tiredness or low energy", "general", False),
    "body_aches": ("Body or muscle aches", "general", False),
    "weight_loss": ("Losing weight without trying", "general", False),
    "weight_gain": ("Gaining weight without a clear reason", "general", False),
    "night_sweats": ("Heavy sweating at night", "general", False),
    "loss_appetite": ("Loss of appetite", "general", False),
    "swollen_glands": ("Swollen glands in the neck", "general", False),
    "pale_skin": ("Pale skin, lips, or inner eyelids", "general", False),
    "feeling_cold": ("Feeling cold when others are not", "general", False),
    "cold_sweat": ("Cold, clammy sweat", "general", False),
    "headache": ("Headache", "head", False),
    "severe_sudden_headache": ("Sudden, severe headache, the worst ever", "head", True),
    "stiff_neck": ("Stiff neck, painful to bend forward", "head", False),
    "light_sensitivity": ("Light hurts the eyes", "head", False),
    "blurred_vision": ("Blurred vision", "head", False),
    "sudden_vision_loss": ("Sudden loss of vision", "head", True),
    "floaters_flashes": ("New floaters or flashes of light", "head", False),
    "eye_pain": ("Eye pain or pain behind the eyes", "head", False),
    "red_eye": ("Red eye", "head", False),
    "eye_discharge": ("Sticky discharge from the eye", "head", False),
    "sore_throat": ("Sore throat", "head", False),
    "runny_nose": ("Runny or blocked nose", "head", False),
    "sneezing": ("Sneezing", "head", False),
    "ear_pain": ("Ear pain", "head", False),
    "loss_smell_taste": ("Loss of smell or taste", "head", False),
    "facial_pain": ("Pain or pressure in the cheeks or forehead", "head", False),
    "cough": ("Cough", "chest", False),
    "cough_phlegm": ("Cough with phlegm", "chest", False),
    "persistent_cough": ("Cough lasting more than 2 weeks", "chest", False),
    "cough_blood": ("Coughing up blood", "chest", True),
    "shortness_breath": ("Short of breath", "chest", False),
    "severe_breathlessness": ("Struggling to breathe or speak", "chest", True),
    "wheezing": ("Wheezing", "chest", False),
    "fast_breathing": ("Breathing fast", "chest", False),
    "chest_pain": ("Chest pain or tightness", "chest", False),
    "crushing_chest_pain": ("Crushing chest pain spreading to arm, jaw, or back", "chest", True),
    "palpitations": ("Racing or pounding heartbeat", "chest", False),
    "leg_swelling": ("Swollen ankles or legs", "chest", False),
    "calf_pain_swelling": ("Painful, swollen calf in one leg", "chest", False),
    "nausea": ("Nausea", "abdomen", False),
    "vomiting": ("Vomiting", "abdomen", False),
    "diarrhea": ("Diarrhoea", "abdomen", False),
    "abdominal_pain": ("Stomach pain", "abdomen", False),
    "lower_right_pain": ("Pain in the lower right of the stomach", "abdomen", False),
    "heartburn": ("Heartburn or acid taste", "abdomen", False),
    "blood_in_stool": ("Blood in stool or black stool", "abdomen", False),
    "frequent_urination": ("Passing urine often", "urinary", False),
    "burning_urination": ("Burning when passing urine", "urinary", False),
    "excessive_thirst": ("Very thirsty all the time", "urinary", False),
    "flank_pain": ("Severe pain in the side or back, below the ribs", "urinary", False),
    "blood_in_urine": ("Blood in urine", "urinary", False),
    "rash": ("Rash", "skin", False),
    "itchy_skin": ("Itchy skin", "skin", False),
    "changing_mole": ("A mole that is changing in size, shape, or colour", "skin", False),
    "new_skin_spot": ("A new or unusual skin spot", "skin", False),
    "bleeding_spot": ("A skin spot that bleeds or won't heal", "skin", False),
    "red_warm_skin": ("Red, warm, painful patch of skin", "skin", False),
    "easy_bruising": ("Bruising or bleeding easily", "skin", False),
    "breast_lump": ("A lump in the breast or armpit", "skin", False),
    "nipple_discharge": ("Nipple discharge", "skin", False),
    "breast_skin_change": ("Dimpling or skin change on the breast", "skin", False),
    "pain_after_injury": ("Pain in a bone or joint after an injury", "bones", False),
    "deformity_after_injury": ("A limb looks bent or out of shape after an injury", "bones", False),
    "cannot_bear_weight": ("Can't put weight on it or use it", "bones", False),
    "joint_pain": ("Joint pain", "bones", False),
    "joint_swelling": ("Swollen joints", "bones", False),
    "morning_stiffness": ("Stiff joints for more than 30 minutes in the morning", "bones", False),
    "back_pain": ("Back pain", "bones", False),
    "dizziness": ("Dizziness or light-headedness", "mind", False),
    "fainting": ("Fainting or passing out", "mind", True),
    "confusion": ("New confusion or unusual drowsiness", "mind", True),
    "stroke_signs": ("Face drooping, arm weakness, or slurred speech", "mind", True),
    "seizure": ("A seizure or fit", "mind", True),
    "numbness_tingling": ("Numbness or tingling", "mind", False),
    "low_mood": ("Low mood or loss of interest most days", "mind", False),
    "anxiety": ("Constant worry or anxiety", "mind", False),
    "sleep_problems": ("Trouble sleeping", "mind", False),
    "self_harm_thoughts": ("Thoughts of harming yourself", "mind", True),
}

RED_FLAG_ADVICE = {
    "severe_sudden_headache": "A sudden, severe headache can signal bleeding in the brain.",
    "sudden_vision_loss": "Sudden vision loss can be a stroke or a retinal emergency.",
    "cough_blood": "Coughing up blood needs same-day emergency assessment.",
    "severe_breathlessness": "Struggling to breathe is a medical emergency.",
    "crushing_chest_pain": "Crushing chest pain that spreads can be a heart attack.",
    "fainting": "Fainting can be caused by heart rhythm problems or blood loss.",
    "confusion": "New confusion can be caused by serious infection, low oxygen, or stroke.",
    "stroke_signs": "Face drooping, arm weakness, or slurred speech are stroke signs. Note the time they started.",
    "seizure": "A first seizure, or one lasting over 5 minutes, needs emergency care.",
    "self_harm_thoughts": (
        "You deserve support right now. In India call Tele-MANAS on 14416, or call your local "
        "emergency number. Tell someone you trust how you are feeling."
    ),
}

# Each condition: weights say how characteristic a symptom is (1 = sometimes, 5 = hallmark).
CONDITIONS = [
    {"id": "common_cold", "name": "Common cold", "triage": "self_care",
     "about": "A viral infection of the nose and throat that usually clears in 7–10 days.",
     "symptoms": {"runny_nose": 4, "sneezing": 3, "sore_throat": 3, "cough": 2, "headache": 1, "fatigue": 1, "fever": 1},
     "care": "Rest, fluids, and paracetamol for discomfort if suitable for you."},
    {"id": "influenza", "name": "Influenza (flu)", "triage": "self_care",
     "about": "A viral infection that comes on suddenly with fever and aches.",
     "symptoms": {"fever": 3, "high_fever": 2, "body_aches": 4, "chills": 3, "fatigue": 2, "cough": 2, "headache": 2, "sore_throat": 1},
     "care": "Rest and fluids. Older adults, pregnant people, and those with long-term conditions should contact a doctor early."},
    {"id": "covid19", "name": "COVID-19", "triage": "self_care",
     "about": "A viral respiratory infection; loss of smell or taste is a characteristic sign.",
     "symptoms": {"loss_smell_taste": 5, "fever": 2, "cough": 3, "fatigue": 2, "shortness_breath": 2, "sore_throat": 1, "body_aches": 1, "headache": 1},
     "care": "Test if you can, rest, and avoid close contact with vulnerable people."},
    {"id": "pneumonia", "name": "Pneumonia", "triage": "urgent", "imaging": "chest",
     "about": "An infection that inflames the air sacs of the lungs.",
     "symptoms": {"fever": 3, "cough_phlegm": 3, "cough": 2, "shortness_breath": 4, "fast_breathing": 3, "chest_pain": 2, "chills": 2, "fatigue": 1, "confusion": 1},
     "care": "A doctor should listen to your chest and check your oxygen level today.",
     "tests": "Chest examination, oxygen saturation, and often a chest X-ray."},
    {"id": "bronchitis", "name": "Acute bronchitis", "triage": "self_care",
     "about": "Inflammation of the airways, usually after a cold, causing a cough for up to 3 weeks.",
     "symptoms": {"cough": 3, "cough_phlegm": 4, "wheezing": 1, "chest_pain": 1, "fatigue": 1, "sore_throat": 1, "fever": 1},
     "care": "Rest and fluids. See a doctor if the cough lasts over 3 weeks or you become breathless."},
    {"id": "asthma", "name": "Asthma flare-up", "triage": "soon",
     "about": "Narrowing of the airways that causes wheeze, cough, and breathlessness.",
     "symptoms": {"wheezing": 5, "shortness_breath": 4, "cough": 2, "chest_pain": 1},
     "care": "Use your reliever inhaler as prescribed. Get urgent help if it isn't helping."},
    {"id": "tuberculosis", "name": "Tuberculosis (TB)", "triage": "soon", "imaging": "chest",
     "about": "A bacterial lung infection that causes a long-lasting cough, weight loss, and night sweats.",
     "symptoms": {"persistent_cough": 5, "weight_loss": 3, "night_sweats": 3, "fever": 2, "cough_blood": 2, "fatigue": 1, "loss_appetite": 2},
     "care": "TB is curable with a full course of treatment. In India, testing and treatment are free at government centres.",
     "tests": "Sputum test and chest X-ray."},
    {"id": "heart_attack", "name": "Heart attack", "triage": "emergency",
     "about": "Blocked blood flow to the heart muscle.",
     "symptoms": {"crushing_chest_pain": 5, "chest_pain": 3, "cold_sweat": 3, "shortness_breath": 2, "nausea": 1, "dizziness": 1},
     "care": "Call emergency services. Do not drive yourself."},
    {"id": "stroke", "name": "Stroke", "triage": "emergency",
     "about": "Interrupted blood supply to part of the brain. Every minute counts.",
     "symptoms": {"stroke_signs": 5, "confusion": 2, "sudden_vision_loss": 2, "severe_sudden_headache": 2, "numbness_tingling": 2, "dizziness": 1},
     "care": "Call emergency services and note the time symptoms started."},
    {"id": "migraine", "name": "Migraine", "triage": "self_care",
     "about": "Recurring headaches, often one-sided and throbbing, with nausea or light sensitivity.",
     "symptoms": {"headache": 4, "light_sensitivity": 3, "nausea": 2, "vomiting": 1, "blurred_vision": 1},
     "care": "Rest in a dark, quiet room. See a doctor if headaches are new, frequent, or changing."},
    {"id": "meningitis", "name": "Meningitis", "triage": "emergency",
     "about": "Infection of the lining of the brain and spinal cord.",
     "symptoms": {"stiff_neck": 5, "high_fever": 3, "severe_sudden_headache": 3, "headache": 2, "light_sensitivity": 2, "confusion": 2, "rash": 2, "vomiting": 1},
     "care": "This needs emergency treatment. Don't wait for a rash to appear."},
    {"id": "gastroenteritis", "name": "Gastroenteritis (stomach bug)", "triage": "self_care",
     "about": "An infection of the gut causing diarrhoea and vomiting, usually for a few days.",
     "symptoms": {"diarrhea": 4, "vomiting": 3, "nausea": 3, "abdominal_pain": 2, "fever": 1},
     "care": "Sip fluids or oral rehydration solution often. Seek help for signs of dehydration or blood in stool."},
    {"id": "appendicitis", "name": "Appendicitis", "triage": "urgent",
     "about": "Inflammation of the appendix, which can burst if not treated.",
     "symptoms": {"lower_right_pain": 5, "abdominal_pain": 2, "fever": 2, "nausea": 2, "vomiting": 2, "loss_appetite": 2},
     "care": "Don't eat or drink until a doctor has seen you."},
    {"id": "gerd", "name": "Acid reflux (GERD)", "triage": "self_care",
     "about": "Stomach acid flowing back into the food pipe.",
     "symptoms": {"heartburn": 5, "chest_pain": 1, "cough": 1, "nausea": 1, "sore_throat": 1},
     "care": "Smaller meals, avoid eating late, and raise the head of the bed. Chest pain should be checked by a doctor."},
    {"id": "uti", "name": "Urinary tract infection", "triage": "soon",
     "about": "A bacterial infection of the bladder or urinary tract.",
     "symptoms": {"burning_urination": 5, "frequent_urination": 4, "abdominal_pain": 1, "fever": 1, "blood_in_urine": 1},
     "care": "Drink plenty of water. A doctor can test your urine and prescribe treatment if needed."},
    {"id": "kidney_stone", "name": "Kidney stone", "triage": "urgent",
     "about": "A hard deposit in the kidney or ureter that causes severe pain as it moves.",
     "symptoms": {"flank_pain": 5, "blood_in_urine": 3, "nausea": 2, "vomiting": 1},
     "care": "Get assessed today, especially with fever or vomiting."},
    {"id": "diabetes", "name": "Type 2 diabetes", "triage": "soon", "imaging": "retina", "tool": "findrisc",
     "about": "High blood sugar that builds slowly and can damage eyes, kidneys, and nerves.",
     "symptoms": {"excessive_thirst": 4, "frequent_urination": 4, "fatigue": 2, "blurred_vision": 2, "weight_loss": 2, "numbness_tingling": 1},
     "care": "Ask for a blood sugar test (fasting glucose or HbA1c).",
     "tests": "Fasting glucose or HbA1c; people with diabetes need a yearly retinal check."},
    {"id": "anaemia", "name": "Iron-deficiency anaemia", "triage": "soon", "imaging": "blood",
     "about": "Too few healthy red blood cells, often from low iron.",
     "symptoms": {"pale_skin": 4, "fatigue": 3, "dizziness": 2, "shortness_breath": 1, "palpitations": 1},
     "care": "A doctor can confirm with a blood test before you take iron supplements.",
     "tests": "Full blood count and iron studies."},
    {"id": "dengue", "name": "Dengue fever", "triage": "urgent",
     "about": "A mosquito-borne viral infection common in tropical regions.",
     "symptoms": {"high_fever": 4, "eye_pain": 3, "body_aches": 3, "headache": 2, "rash": 2, "easy_bruising": 2, "nausea": 1},
     "care": "Rest and fluids. Avoid ibuprofen and aspirin. Seek care for bleeding, vomiting, or stomach pain.",
     "tests": "Blood test for platelet count and dengue NS1 antigen."},
    {"id": "malaria", "name": "Malaria", "triage": "urgent",
     "about": "A parasite infection spread by mosquitoes, causing cycles of fever and chills.",
     "symptoms": {"chills": 4, "fever": 3, "night_sweats": 2, "headache": 2, "body_aches": 2, "nausea": 1, "vomiting": 1, "fatigue": 1},
     "care": "Get a malaria test today if you live in or have visited a malaria area.",
     "tests": "Rapid malaria antigen test or blood smear examined by a lab."},
    {"id": "fracture", "name": "Broken bone (fracture)", "triage": "urgent", "imaging": "bone",
     "about": "A crack or break in a bone, usually after a fall or impact.",
     "symptoms": {"deformity_after_injury": 5, "cannot_bear_weight": 4, "pain_after_injury": 4, "joint_swelling": 2, "easy_bruising": 1},
     "care": "Keep the limb still and supported, and apply a cold pack wrapped in cloth.",
     "tests": "X-ray of the injured area."},
    {"id": "sprain", "name": "Sprain or strain", "triage": "self_care", "imaging": "bone",
     "about": "A stretched or torn ligament or muscle.",
     "symptoms": {"pain_after_injury": 3, "joint_swelling": 3, "joint_pain": 2, "easy_bruising": 1},
     "care": "Rest, ice, compression, and elevation. Get an X-ray if you can't bear weight."},
    {"id": "osteoarthritis", "name": "Osteoarthritis", "triage": "soon",
     "about": "Wear of joint cartilage, common with age, causing pain and stiffness.",
     "symptoms": {"joint_pain": 4, "morning_stiffness": 1, "joint_swelling": 1, "back_pain": 1},
     "care": "Regular gentle exercise and weight management help most people."},
    {"id": "rheumatoid", "name": "Rheumatoid arthritis", "triage": "soon",
     "about": "An autoimmune condition that inflames joints, often in the hands and feet.",
     "symptoms": {"morning_stiffness": 4, "joint_swelling": 4, "joint_pain": 3, "fatigue": 2},
     "care": "Early treatment protects joints. Ask a doctor about blood tests and a rheumatology referral."},
    {"id": "melanoma", "name": "Suspicious mole (possible skin cancer)", "triage": "soon", "imaging": "skin",
     "about": "A changing or unusual mole should be checked to rule out melanoma.",
     "symptoms": {"changing_mole": 5, "bleeding_spot": 3, "new_skin_spot": 3, "itchy_skin": 1},
     "care": "See a doctor within 2 weeks. Photograph the spot with a ruler next to it to track changes."},
    {"id": "eczema", "name": "Eczema or dermatitis", "triage": "self_care",
     "about": "Dry, itchy, inflamed skin, often in flares.",
     "symptoms": {"itchy_skin": 4, "rash": 3, "red_warm_skin": 1},
     "care": "Moisturise often and avoid soaps and triggers that irritate your skin."},
    {"id": "cellulitis", "name": "Cellulitis (skin infection)", "triage": "urgent",
     "about": "A bacterial infection of the deeper skin layers that can spread quickly.",
     "symptoms": {"red_warm_skin": 5, "fever": 2, "chills": 1, "rash": 1},
     "care": "Mark the edge of the redness with a pen and see a doctor today."},
    {"id": "breast_lump", "name": "Breast lump needing assessment", "triage": "soon", "imaging": "breast",
     "about": "Most breast lumps are benign, but every new lump should be examined.",
     "symptoms": {"breast_lump": 5, "breast_skin_change": 3, "nipple_discharge": 2},
     "care": "See a doctor within 2 weeks for an examination.",
     "tests": "Clinical breast examination, then ultrasound or mammogram depending on age."},
    {"id": "retinal_detachment", "name": "Retinal detachment", "triage": "emergency",
     "about": "The retina pulling away from the back of the eye. It can cause permanent vision loss.",
     "symptoms": {"floaters_flashes": 5, "sudden_vision_loss": 3, "blurred_vision": 2},
     "care": "Go to an eye emergency service today."},
    {"id": "acute_glaucoma", "name": "Acute angle-closure glaucoma", "triage": "emergency",
     "about": "A sudden rise in eye pressure.",
     "symptoms": {"eye_pain": 4, "red_eye": 2, "blurred_vision": 3, "headache": 2, "nausea": 2, "vomiting": 1},
     "care": "Go to an eye emergency service now."},
    {"id": "conjunctivitis", "name": "Conjunctivitis (pink eye)", "triage": "self_care",
     "about": "Inflammation of the thin layer covering the eye.",
     "symptoms": {"red_eye": 4, "eye_discharge": 4, "itchy_skin": 1},
     "care": "Clean the eyelids with cooled boiled water. See a doctor for pain, light sensitivity, or vision change."},
    {"id": "sinusitis", "name": "Sinusitis", "triage": "self_care",
     "about": "Inflamed sinuses, usually after a cold.",
     "symptoms": {"facial_pain": 4, "runny_nose": 3, "headache": 2, "loss_smell_taste": 1, "fever": 1},
     "care": "Steam inhalation and saline rinses. See a doctor if it lasts over 10 days."},
    {"id": "tonsillitis", "name": "Tonsillitis or strep throat", "triage": "soon",
     "about": "Infection of the tonsils, sometimes bacterial.",
     "symptoms": {"sore_throat": 4, "fever": 3, "swollen_glands": 3, "headache": 1},
     "care": "See a doctor if you can't swallow fluids or symptoms last over 4 days."},
    {"id": "ear_infection", "name": "Ear infection", "triage": "soon",
     "about": "Infection of the middle or outer ear.",
     "symptoms": {"ear_pain": 5, "fever": 2},
     "care": "Pain relief if suitable. See a doctor if it lasts more than 3 days or there's discharge."},
    {"id": "hypothyroidism", "name": "Underactive thyroid", "triage": "soon",
     "about": "The thyroid gland makes too little hormone, slowing the body down.",
     "symptoms": {"fatigue": 3, "weight_gain": 3, "feeling_cold": 3, "low_mood": 1},
     "care": "A simple blood test (TSH) can check your thyroid."},
    {"id": "heart_failure", "name": "Heart failure", "triage": "urgent",
     "about": "The heart not pumping as well as it should, causing fluid build-up.",
     "symptoms": {"leg_swelling": 4, "shortness_breath": 3, "fatigue": 2, "palpitations": 1},
     "care": "See a doctor today, especially if breathlessness is worse lying flat."},
    {"id": "dvt", "name": "Deep vein thrombosis (blood clot)", "triage": "urgent",
     "about": "A clot in a deep leg vein that can travel to the lungs.",
     "symptoms": {"calf_pain_swelling": 5, "red_warm_skin": 1},
     "care": "Get assessed today. Call emergency services if you become breathless or have chest pain."},
    {"id": "anxiety", "name": "Anxiety", "triage": "soon",
     "about": "Persistent worry that affects daily life, often with physical symptoms.",
     "symptoms": {"anxiety": 5, "palpitations": 2, "sleep_problems": 2, "dizziness": 1, "chest_pain": 1, "fatigue": 1},
     "care": "Talking therapies help. Chest pain should still be checked by a doctor."},
    {"id": "depression", "name": "Depression", "triage": "soon",
     "about": "Low mood or loss of interest lasting two weeks or more.",
     "symptoms": {"low_mood": 5, "sleep_problems": 2, "fatigue": 2, "loss_appetite": 1},
     "care": "Depression is treatable. A doctor can discuss talking therapy and other options."},
]

CONDITIONS_BY_ID = {condition["id"]: condition for condition in CONDITIONS}


class SymptomInputError(ValueError):
    """Raised when the symptom request cannot be assessed."""


def symptom_catalog():
    return {
        "groups": [
            {
                "id": group_id,
                "label": label,
                "symptoms": [
                    {"id": sid, "label": text, "red_flag": flag}
                    for sid, (text, group, flag) in SYMPTOMS.items()
                    if group == group_id
                ],
            }
            for group_id, label in SYMPTOM_GROUPS
        ],
        "triage_levels": TRIAGE_LEVELS,
    }


def _strength(score):
    if score >= 0.55:
        return "Strong match"
    if score >= 0.35:
        return "Possible match"
    return "Weak match"


LEVEL_ORDER = ["self_care", "soon", "urgent", "emergency"]


def _raise_one_step(level):
    """Raise a non-emergency level by one step, never escalating past 'urgent'."""
    return LEVEL_ORDER[min(LEVEL_ORDER.index(level) + 1, 2)]


def _highest(levels, default):
    return max(levels, key=LEVEL_ORDER.index, default=default)


def assess_symptoms(symptoms, age=None, severity="moderate", duration_days=None, limit=6):
    """Rank conditions and set a triage level for the reported symptoms."""
    reported = [s for s in dict.fromkeys(symptoms or []) if s in SYMPTOMS]
    unknown = [s for s in (symptoms or []) if s not in SYMPTOMS]
    if unknown:
        raise SymptomInputError(f"Unknown symptom ids: {', '.join(sorted(set(unknown)))}.")
    if not reported:
        raise SymptomInputError("Choose at least one symptom.")
    if severity not in {"mild", "moderate", "severe"}:
        raise SymptomInputError("Severity must be mild, moderate, or severe.")
    if age is not None and not 0 <= float(age) <= 120:
        raise SymptomInputError("Age must be between 0 and 120.")
    present = set(reported)

    matches = []
    for condition in CONDITIONS:
        weights = condition["symptoms"]
        matched = [s for s in weights if s in present]
        if not matched:
            continue
        coverage = sum(weights[s] for s in matched) / sum(weights.values())
        fit = len(matched) / len(present)
        score = 2 * coverage * fit / (coverage + fit)
        if max(weights[s] for s in matched) < 3 and score < 0.5:
            continue  # only minor, non-specific overlap
        missing = sorted(
            (s for s in weights if s not in present and weights[s] >= 3),
            key=lambda s: -weights[s],
        )
        matches.append(
            {
                "id": condition["id"],
                "name": condition["name"],
                "about": condition["about"],
                "score": round(score * 100),
                "strength": _strength(score),
                "triage": condition["triage"],
                "triage_label": TRIAGE_LEVELS[condition["triage"]]["label"],
                "matched": [SYMPTOMS[s][0] for s in sorted(matched, key=lambda s: -weights[s])],
                "usually_also": [SYMPTOMS[s][0] for s in missing[:3]],
                "care": condition["care"],
                "tests": condition.get("tests"),
                "imaging": condition.get("imaging"),
                "tool": condition.get("tool"),
            }
        )
    matches.sort(key=lambda m: (-m["score"], -TRIAGE_LEVELS[m["triage"]]["rank"]))
    matches = [m for m in matches if m["score"] >= 20][:limit]

    red_flags = [
        {"symptom": SYMPTOMS[s][0], "advice": RED_FLAG_ADVICE.get(s, "")}
        for s in reported
        if SYMPTOMS[s][2]
    ]
    reasons = []
    if red_flags:
        level = "emergency"
        reasons.append("You reported an emergency warning sign.")
    else:
        strong = [m for m in matches if m["strength"] == "Strong match"]
        possible = [m for m in matches if m["strength"] == "Possible match"]
        if strong:
            level = _highest((m["triage"] for m in strong), "soon")
            reasons.append(f"The closest match suggests: {TRIAGE_LEVELS[level]['label'].lower()}.")
            if any(m["triage"] == "emergency" for m in possible) and LEVEL_ORDER.index(level) < 2:
                level = "urgent"
                reasons.append("A more serious condition can't be ruled out from symptoms alone.")
        elif possible:
            level = _highest((m["triage"] for m in possible), "soon")
            reasons.append(f"The possible matches suggest: {TRIAGE_LEVELS[level]['label'].lower()}.")
        else:
            level = "soon"
            reasons.append("Your symptoms don't closely match the conditions this tool knows.")
        if severity == "severe" and level != "emergency":
            level = _raise_one_step(level)
            reasons.append("Severe symptoms raise the care level.")
        if duration_days is not None and float(duration_days) >= 14 and level == "self_care":
            level = "soon"
            reasons.append("Symptoms lasting two weeks or more should be checked by a doctor.")
        if age is not None and (float(age) < 2 or float(age) >= 75) and level == "self_care":
            level = "soon"
            reasons.append("Babies and older adults should be checked by a doctor sooner.")

    return {
        "triage": {"level": level, **TRIAGE_LEVELS[level]},
        "reasons": reasons,
        "red_flags": red_flags,
        "conditions": matches,
        "reported": [SYMPTOMS[s][0] for s in reported],
        "disclaimer": (
            "This tool compares your symptoms with common patterns. It cannot examine you and "
            "is not a diagnosis. If you feel very unwell or are worried, get medical help."
        ),
    }
