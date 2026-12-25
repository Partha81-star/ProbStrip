import pytest

from clinical.symptom_checker import (
    CONDITIONS,
    SYMPTOMS,
    SymptomInputError,
    assess_symptoms,
    symptom_catalog,
)


def test_every_condition_references_known_symptoms():
    for condition in CONDITIONS:
        unknown = set(condition["symptoms"]) - set(SYMPTOMS)
        assert not unknown, f"{condition['id']} uses unknown symptoms {unknown}"
        assert any(weight >= 3 for weight in condition["symptoms"].values())


def test_emergency_warning_sign_overrides_everything():
    result = assess_symptoms(["crushing_chest_pain", "cold_sweat"], severity="mild")

    assert result["triage"]["level"] == "emergency"
    assert result["red_flags"]
    assert result["conditions"][0]["id"] == "heart_attack"


def test_pneumonia_pattern_ranks_first_and_links_chest_xray():
    result = assess_symptoms(["fever", "cough_phlegm", "shortness_breath", "fast_breathing"])
    top = result["conditions"][0]

    assert top["id"] == "pneumonia"
    assert top["strength"] == "Strong match"
    assert top["imaging"] == "chest"
    assert result["triage"]["level"] == "urgent"


def test_cold_symptoms_stay_self_care_despite_weaker_matches():
    result = assess_symptoms(["runny_nose", "sneezing", "sore_throat"])

    assert result["conditions"][0]["id"] == "common_cold"
    assert result["triage"]["level"] == "self_care"


def test_possible_emergency_raises_a_mild_strong_match():
    result = assess_symptoms(["headache", "light_sensitivity", "nausea", "stiff_neck"])
    names = [m["id"] for m in result["conditions"]]

    assert "meningitis" in names
    assert result["triage"]["level"] in {"urgent", "emergency"}


def test_explanations_show_matched_and_usual_symptoms():
    result = assess_symptoms(["excessive_thirst"])
    diabetes = next(m for m in result["conditions"] if m["id"] == "diabetes")

    assert diabetes["matched"] == ["Very thirsty all the time"]
    assert "Passing urine often" in diabetes["usually_also"]
    assert diabetes["tool"] == "findrisc"


def test_modifiers_raise_self_care_for_duration_age_and_severity():
    base = ["runny_nose", "sneezing", "sore_throat"]

    assert assess_symptoms(base, duration_days=21)["triage"]["level"] == "soon"
    assert assess_symptoms(base, age=80)["triage"]["level"] == "soon"
    assert assess_symptoms(base, severity="severe")["triage"]["level"] == "soon"


def test_self_harm_thoughts_return_support_information():
    result = assess_symptoms(["self_harm_thoughts", "low_mood"])

    assert result["triage"]["level"] == "emergency"
    assert "14416" in result["red_flags"][0]["advice"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"symptoms": []}, "at least one"),
        ({"symptoms": ["telepathy"]}, "Unknown symptom"),
        ({"symptoms": ["cough"], "severity": "extreme"}, "Severity"),
    ],
)
def test_invalid_requests_are_rejected(kwargs, message):
    with pytest.raises(SymptomInputError, match=message):
        assess_symptoms(**kwargs)


def test_catalog_groups_cover_every_symptom():
    catalog = symptom_catalog()
    listed = [s["id"] for group in catalog["groups"] for s in group["symptoms"]]

    assert sorted(listed) == sorted(SYMPTOMS)
    assert set(catalog["triage_levels"]) == {"self_care", "soon", "urgent", "emergency"}
