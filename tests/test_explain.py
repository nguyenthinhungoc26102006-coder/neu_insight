"""SPEC_XAI Phase 1: SHAP for the expected grade, on the synthetic demo data."""
from pathlib import Path
import numpy as np
import pytest
from app.config import SETTINGS
from app.engine import read_grade_csv, clean_grades, add_prior_features, add_history_status, add_weights
from app.modeling import out_of_time_predictions
from app.explain import explain_predictions, SHAP_COLUMNS, _source_variable, group_of

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def explained():
    d, _ = clean_grades(read_grade_csv((BASE / "sample" / "demo_synthetic.csv").read_bytes()))
    d, _ = add_weights(d, SETTINGS)
    d = add_history_status(add_prior_features(d))
    predicted, _ = out_of_time_predictions(d)
    return explain_predictions(predicted)


def test_shap_sums_to_expected(explained):
    v = explained[explained.expected.notna()]
    assert len(v) > 0
    assert np.abs(v[SHAP_COLUMNS].sum(axis=1) - v.expected).max() < 1e-6
    assert explained.loc[explained.expected.isna(), SHAP_COLUMNS].isna().all().all()


def test_rebuilt_model_matches_original_prediction(explained):
    checks = explained.attrs["shap"]
    assert {c["model"] for c in checks} == {"RIDGE", "CATBOOST"}   # both explainers exercised
    assert all(c["max_refit_error"] < 1e-6 for c in checks)


def test_baseline_is_the_model_average_within_a_year(explained):
    # Exact SHAP: without [0,10] clipping the remainder is the same constant for every row.
    v = explained[explained.expected.between(0, 10, inclusive="neither")]
    assert v.groupby("year_start").shap_baseline.std().max() < 1e-6


def test_ability_factor_tracks_prior_grades(explained):
    v = explained[explained.expected.notna() & explained.prior_mean.notna()]
    assert v[["shap_ability", "prior_mean"]].corr().iloc[0, 1] > 0.5


def test_feature_names_map_to_groups():
    assert _source_variable("cat__course_DEMO-M001") == "course"
    assert _source_variable("cat__cohort_infrequent_sklearn") == "cohort"
    assert _source_variable("num__prior_mean") == "prior_mean"
    assert group_of("prior_mean") == "ability" and group_of("prior_count") == "experience"
    assert "shap_assessment" not in SHAP_COLUMNS and "shap_calibration" not in SHAP_COLUMNS
    with pytest.raises(ValueError):
        _source_variable("cat__unknownvar_x")


# ---------------------------------------------------------------------------------------------
# Phase 5: injected scenarios, one class each (year >= 2022), through the full pipeline.
# ---------------------------------------------------------------------------------------------
import pandas as pd
from app.pipeline import analyze
from app.explain import ABILITY_GROUPS, CLASS_PARTS

HP = "Điểm HP (thang 10)"
EXAM_SEC, CONT_SEC, OFF_SEC, ABLE_SEC = "D221021", "D232071", "D241021", "D232041"


def _scenarios():
    raw = pd.read_csv(BASE / "sample" / "demo_synthetic.csv", dtype=str, encoding="utf-8-sig")
    for c in ["CC", "KTTX1", "KTTX (TB)", "Thi", HP]:
        raw[c] = pd.to_numeric(raw[c])
    sec = raw["Mã lớp học phần"]
    def hp(d):
        # HP from the weights written in the row's own data column (CC/KTTX/Thi, %).
        w = d["Cơ cấu trọng số suy ra (CC/KTTX/Thi, %)"].str.split("/", expand=True).astype(float) / 100
        return (w[0] * d.CC + w[1] * d["KTTX (TB)"] + w[2] * d.Thi).clip(0, 10).round(1)
    # EXAM_SEC: make_demo already injects +2.5 only into Thi there (HP recomputed from the class's
    # own weights). Extra injections on top of that class were pushed to SUSPICIOUS_DISTRIBUTION by the
    # ceiling, so this scenario uses the demo class as is.
    # +2.0 only in KTTX.
    m = sec == CONT_SEC
    raw.loc[m, ["KTTX1", "KTTX (TB)"]] = (raw.loc[m, ["KTTX1", "KTTX (TB)"]] + 2.0).clip(0, 10)
    raw.loc[m, HP] = hp(raw[m])
    # +2.0 straight onto HP, components untouched.
    m = sec == OFF_SEC
    raw.loc[m, HP] = (raw.loc[m, HP] + 2.0).clip(0, 10)
    # The class of the 30 strongest students: each contributes a row of their own (course 5, no
    # course effect) relabelled into the target class; no score is edited.
    target = raw[sec == ABLE_SEC].iloc[0]
    top = raw.groupby("Mã SV")[HP].mean().nlargest(30).index
    pool = raw[(raw["Mã môn"] == "DEMO-M005") & raw["Mã SV"].isin(top) & (sec != "D242051")]
    rows = pool.drop_duplicates("Mã SV").copy()
    for col in ["Năm học", "Học kỳ", "Mã môn", "Nhóm môn", "Mã lớp học phần", "Lớp mang mã EP", "Số TC"]:
        rows[col] = target[col]
    raw = pd.concat([raw[sec != ABLE_SEC], rows])
    return raw.to_csv(index=False).encode("utf-8")


@pytest.fixture(scope="module")
def scenario():
    return analyze(_scenarios())


def _row(r, sec):
    return r.sections.set_index("section").loc[sec]


@pytest.mark.slow
def test_injected_exam_and_continuous_are_attributed(scenario):
    assert _row(scenario, EXAM_SEC).main_cause == "exam"
    assert _row(scenario, CONT_SEC).main_cause == "continuous"


@pytest.mark.slow
def test_injected_hp_only_is_off_formula_and_never_adjusted(scenario):
    s = _row(scenario, OFF_SEC)
    assert s.main_cause == "off_formula"
    assert s.adjustment_status != "ADJUSTMENT_PROPOSED" and s.applied_shift == 0
    # Phase 3b: the edited rows are flagged with the formula score (about the HP before the +2.0)
    # for reference only; adjusted_score keeps the original.
    g = scenario.grades[(scenario.grades.section == OFF_SEC) & (scenario.grades.score > 0)]
    fixed = g[g.record_status == "DATA_CORRECTION_PROPOSED"]
    assert len(fixed) >= 0.8 * len(g)
    assert abs((fixed.score - fixed.corrected_score).median() - 2.0) < 0.15
    assert (fixed.adjusted_score == fixed.score).all()


@pytest.mark.slow
def test_injected_exam_is_shifted_by_its_exam_part(scenario):
    s = _row(scenario, EXAM_SEC)
    assert s.adjustment_status == "ADJUSTMENT_PROPOSED"
    grading = s.class_exam + s.class_continuous + s.class_attendance
    expected = np.clip(s.eb_shift * grading / s.class_part, -SETTINGS.max_adjustment, SETTINGS.max_adjustment)
    assert np.isclose(s.applied_shift, expected) and s.applied_shift > 0
    assert s.shift_from_exam > 0.5 * s.applied_shift


@pytest.mark.slow
def test_strongest_students_class_is_ability(scenario):
    assert _row(scenario, ABLE_SEC).main_cause in ("ABILITY", "NONE")


@pytest.mark.slow
def test_decomposition_identities_hold(scenario):
    s = scenario.sections[scenario.sections.explain_status == "MODEL_DECOMPOSITION"]
    assert len(s) > 100
    assert np.abs(s.ability_part + s.class_part - s.gap).max() < 1e-6
    assert np.abs(s[[f"ability_{g}" for g in ABILITY_GROUPS]].sum(axis=1) - s.ability_part).max() < 1e-6
    split = s.dropna(subset=["class_off_formula"])
    assert len(split) > 100
    assert np.abs(split[CLASS_PARTS].sum(axis=1) - split.class_part).max() < 1e-6
    v = scenario.grades[scenario.grades.expected.notna()]
    assert np.abs(v[SHAP_COLUMNS].sum(axis=1) - v.expected).max() < 1e-6


@pytest.mark.slow
def test_adjusted_classes_obey_guardrails(scenario):
    p, g = SETTINGS.pass_threshold, scenario.grades
    prop = scenario.sections[scenario.sections.adjustment_status == "ADJUSTMENT_PROPOSED"]
    assert not prop.main_cause.isin(["ABILITY", "NONE", "structure", "CLASS_UNSPLIT"]).any()
    assert (prop.max_distance_error == 0).all() and prop.order_preserved.all()
    parts = ["exam", "continuous", "attendance"]
    assert np.allclose(prop[[f"shift_from_{k}" for k in parts]].sum(axis=1), prop.applied_shift)
    nz = g[g.score > 0]
    assert ((nz.score >= p) == (nz.adjusted_score >= p)).all()
    assert (g.loc[g.score == 0, "adjusted_score"] == 0).all()


@pytest.mark.slow
def test_explain_endpoint(scenario):
    from fastapi.testclient import TestClient
    from app.main import app
    app.state.result = scenario
    try:
        r = TestClient(app).get(f"/api/sections/{EXAM_SEC}/explain")
        assert r.status_code == 200
        d = r.json()
        assert d["main_cause"] == "exam" and {"gap", "ability_part", "class_exam", "shift_from_exam",
                                               "xai_explanation", "recommended_action"} <= set(d)
        assert TestClient(app).get("/api/sections/NOPE/explain").status_code == 404
    finally:
        app.state.result = None
