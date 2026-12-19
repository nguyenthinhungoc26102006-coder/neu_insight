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
    assert group_of(_source_variable("num__missingindicator_prior_std")) == "experience"
    assert group_of(_source_variable("num__missingindicator_w_exam")) == "assessment"
    assert group_of("w_continuous") == "assessment" and group_of("prior_mean") == "ability"
    with pytest.raises(ValueError):
        _source_variable("cat__unknownvar_x")
