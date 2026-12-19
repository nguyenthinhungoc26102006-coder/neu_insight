"""Phase 0: students without grade history (SPEC_XAI.md)."""
import numpy as np
import pandas as pd
from app.config import SETTINGS
from app.engine import add_history_status, history_summary
from app.remediation import adjust_grades


def _rows():
    return pd.DataFrame({
        "student": ["a", "b", "c", "d", "e", "f"],
        "cohort": ["K61", "K61", "K60", "UNKNOWN", "K62", "K62"],
        "year_start": [2019, 2020, 2019, 2020, 2020, 2021],
        "prior_count": [0, 0, 0, 0, 3, 0],
    })


def test_history_status_rules():
    x = add_history_status(_rows(), SETTINGS.cohort_entry_offset).set_index("student")
    assert x.loc["a", "history_status"] == "NEW_STUDENT"        # first year of K61
    assert x.loc["b", "history_status"] == "CENSORED_HISTORY"   # K61 already studied in 2019
    assert x.loc["c", "history_status"] == "CENSORED_HISTORY"   # entered before the data starts
    assert x.loc["d", "history_status"] == "CENSORED_HISTORY"   # unparseable cohort
    assert x.loc["e", "history_status"] == "HAS_HISTORY"
    assert x.loc["c", "history_truncated"] and not x.loc["a", "history_truncated"]
    assert x.is_new_student.sum() == 1 and x.is_censored_history.sum() == 4


def test_cohort_entry_check_reports_mismatch():
    x = add_history_status(_rows(), SETTINGS.cohort_entry_offset)
    check = history_summary(x)["cohort_entry_check"]
    # K61 -> 2019 and K62 -> 2020 both match their earliest year; K60 entered before the data.
    assert check["checked_cohorts"] == 2 and check["mismatches"] == []
    shifted = x.assign(year_start=x.year_start + 1)
    # K61 now starts before the data (not checked); K62 first appears in 2021, not 2020.
    assert [m["cohort"] for m in history_summary(shifted)["cohort_entry_check"]["mismatches"]] == ["K62"]


def _section(name, censored, new):
    return {"section": name, "anomaly_label": "HIGH_INFLATION", "delta_method": "MODEL_RESIDUAL",
            "n_prediction": 30, "peer_sections": 4, "evidence_quality": "HIGH",
            "eb_shift": 1.2, "eb_posterior_sd": 0.2, "censored_fraction": censored,
            "new_student_fraction": new, "main_cause": "exam", "explain_status": "MODEL_DECOMPOSITION", "class_part": 1.2, "class_exam": 1.2}


def test_censored_history_does_not_block_adjustment():
    # Phase R: history status is information only; detection/remediation are the original ones.
    rng = np.random.default_rng(0)
    secs = pd.DataFrame([_section("CENS", .8, 0.), _section("NEW", 0., 1.)])
    grades = pd.DataFrame({"section": np.repeat(secs.section, 60).to_numpy(), "group": "N1",
                           "score": rng.uniform(5, 9, 120).round(1), "expected": 6.0,
                           "prior_count": np.tile([0, 2], 60)})
    g, s, m = adjust_grades(grades, secs, SETTINGS)
    assert (s.adjustment_status == "ADJUSTMENT_PROPOSED").all()
    # Original conformal radius: per course group (>= 100 rows), else global.
    assert set(g.pi_group) == {"GROUP:N1"}
