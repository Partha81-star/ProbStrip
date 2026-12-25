import pytest

from clinical.risk_calculators import (
    CALCULATORS,
    CalculatorError,
    calculator_catalog,
    run_calculator,
)


def test_bmi_uses_population_specific_cut_offs():
    standard = run_calculator("bmi", {"weight_kg": 75, "height_cm": 175})
    asian = run_calculator("bmi", {"weight_kg": 75, "height_cm": 175, "population": "asian"})

    assert standard["score"] == 24.5
    assert standard["category"] == "Healthy range"
    assert asian["category"] == "Overweight (increased risk)"


def test_findrisc_sums_published_points():
    result = run_calculator(
        "findrisc",
        {
            "age": 50, "sex": "male", "bmi": 27, "waist_cm": 100,
            "active_daily": False, "vegetables_daily": True, "bp_medication": True,
            "high_glucose_history": False, "family_history": "first_degree",
        },
    )

    # age 2 + BMI 1 + waist 3 + inactivity 2 + BP medicine 2 + first-degree family 5
    assert result["score"] == 15
    assert result["category"] == "High risk"
    assert "1 in 3" in result["interpretation"]


def test_curb65_full_and_crb65_without_urea():
    severe = run_calculator(
        "curb65",
        {"confusion": True, "urea_mmol_l": 8, "respiratory_rate": 32,
         "systolic_bp": 85, "diastolic_bp": 50, "age": 70},
    )
    mild = run_calculator(
        "curb65",
        {"respiratory_rate": 18, "systolic_bp": 120, "diastolic_bp": 80, "age": 30},
    )

    assert severe["score"] == 5 and severe["unit"] == "CURB-65, of 5"
    assert severe["category"] == "High severity"
    assert mild["score"] == 0 and mild["unit"] == "CRB-65, of 4"


HEALTHY_VITALS = {
    "respiratory_rate": 16, "spo2": 98, "on_oxygen": False, "systolic_bp": 120,
    "pulse": 70, "consciousness": "alert", "temperature_c": 37.0,
}


def test_news2_bands_and_single_red_parameter():
    assert run_calculator("news2", HEALTHY_VITALS)["score"] == 0

    sick = run_calculator(
        "news2",
        {"respiratory_rate": 26, "spo2": 90, "on_oxygen": True, "systolic_bp": 95,
         "pulse": 120, "consciousness": "cvpu", "temperature_c": 39.5},
    )
    assert sick["score"] == 3 + 3 + 2 + 2 + 2 + 3 + 2
    assert sick["category"] == "High clinical risk"

    single = run_calculator("news2", {**HEALTHY_VITALS, "respiratory_rate": 26})
    assert single["score"] == 3
    assert single["category"] == "Low–medium clinical risk"


def test_news2_spo2_scale_two_for_hypercapnic_patients():
    on_air = run_calculator("news2", {**HEALTHY_VITALS, "spo2": 89, "hypercapnic_scale": True})
    over_oxygenated = run_calculator(
        "news2", {**HEALTHY_VITALS, "spo2": 97, "on_oxygen": True, "hypercapnic_scale": True}
    )

    assert on_air["score"] == 0
    assert over_oxygenated["score"] == 3 + 2


def test_qsofa_flags_two_or_more():
    result = run_calculator(
        "qsofa", {"respiratory_rate": 24, "systolic_bp": 95, "altered_mentation": True}
    )
    assert result["score"] == 3
    assert result["level"] == "high"


def test_cha2ds2_va_drops_sex_point_but_reports_vasc():
    result = run_calculator("cha2ds2vasc", {"age": 70, "sex": "female", "hypertension": True})
    low = run_calculator("cha2ds2vasc", {"age": 50, "sex": "male"})

    assert result["score"] == 2
    assert "CHA₂DS₂-VASc 3" in result["unit"]
    assert result["category"] == "Anticoagulation recommended"
    assert low["score"] == 0 and low["category"] == "Low stroke risk"


def test_egfr_matches_ckd_epi_2021_reference_values():
    female = run_calculator("egfr", {"age": 50, "sex": "female", "creatinine": 0.7})
    male = run_calculator("egfr", {"age": 60, "sex": "male", "creatinine": 1.2})
    male_si = run_calculator(
        "egfr", {"age": 60, "sex": "male", "creatinine": 106.08, "creatinine_unit": "umol/L"}
    )

    assert female["score"] == 105 and female["category"].startswith("G1")
    assert male["score"] == 69 and male["category"].startswith("G2")
    assert male_si["score"] == male["score"]


@pytest.mark.parametrize(
    "calculator, inputs, message",
    [
        ("bmi", {"weight_kg": 70}, "height cm"),
        ("bmi", {"weight_kg": -3, "height_cm": 170}, "between"),
        ("findrisc", {"age": 40, "bmi": 22, "waist_cm": 80, "family_history": "none"}, "sex"),
        ("egfr", {"age": 40, "sex": "male", "creatinine": "abc"}, "must be a number"),
    ],
)
def test_invalid_inputs_explain_what_to_fix(calculator, inputs, message):
    with pytest.raises(CalculatorError, match=message):
        run_calculator(calculator, inputs)


def test_catalog_exposes_fields_but_not_functions():
    catalog = calculator_catalog()

    assert {entry["id"] for entry in catalog} == set(CALCULATORS)
    assert all("fn" not in entry and entry["fields"] for entry in catalog)
    assert {entry["audience"] for entry in catalog} == {"patient", "clinician"}
