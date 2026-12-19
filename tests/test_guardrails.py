"""Phase 3 (cause condition) and Phase 4 (guardrails) on hand-made rows."""
import numpy as np
import pandas as pd
from app.config import SETTINGS
from app.remediation import adjust_grades


def _sec(name, action="ADJUST_ALLOWED", cause="exam"):
    return {"section": name, "anomaly_label": "HIGH_INFLATION", "delta_method": "MODEL_RESIDUAL",
            "n_prediction": 30, "peer_sections": 4, "evidence_quality": "HIGH", "eb_shift": 1.2,
            "eb_posterior_sd": 0.2, "censored_fraction": 0.0, "project": "Không",
            "weight_source": "DECLARED", "recommended_action": action, "main_cause": cause,
            "class_part": 1.2, "class_exam": 0.9, "class_continuous": 0.1, "class_attendance": 0.0,
            "class_structure": 0.0, "class_off_formula": 0.2}


def _grades(sec, scores):
    return pd.DataFrame({"section": sec, "group": "N1", "score": scores, "expected": 6.0, "prior_count": 1})


def test_only_adjust_allowed_is_proposed_and_shift_is_split():
    secs = pd.DataFrame([_sec("A"), _sec("B", "REVIEW_ONLY", "off_formula")])
    g = pd.concat([_grades("A", np.linspace(5.5, 9.0, 20)), _grades("B", np.linspace(5.5, 9.0, 20))])
    _, s, _ = adjust_grades(g, secs, SETTINGS)
    s = s.set_index("section")
    assert s.loc["A", "adjustment_status"] == "ADJUSTMENT_PROPOSED"
    assert s.loc["B", "adjustment_status"] == "REVIEW_REQUIRED"
    assert s.loc["B", "adjustment_note"].startswith("Nguyên nhân chính không phải thành phần chấm điểm hợp lệ")
    parts = ["exam", "continuous", "attendance", "structure", "off_formula"]
    assert np.isclose(sum(s.loc["A", f"shift_from_{k}"] for k in parts), s.loc["A", "applied_shift"])
    assert s.loc["B", "applied_shift"] == 0 and s.loc["B", "shift_from_exam"] == 0


def test_guardrails_threshold_boundary_zero_and_conservation():
    scores = [0.0, 4.6, 4.4, 5.0, 6.0, 7.0, 8.0, 9.5, 10.0, 6.5, 7.5, 8.5]
    secs = pd.DataFrame([_sec("A")])
    g, s, m = adjust_grades(_grades("A", scores), secs, SETTINGS)
    assert s.loc[0, "applied_shift"] > 0
    by = g.set_index("score").guardrail
    assert by[0.0] == "ZERO_KEPT"
    assert by[4.6] == "PASS_THRESHOLD_EXCEPTION"        # 4.6 - 1.2 = 3.4 would fail the course
    assert (g.loc[g.guardrail == "PASS_THRESHOLD_EXCEPTION", "adjusted_score"]
            == g.loc[g.guardrail == "PASS_THRESHOLD_EXCEPTION", "score"]).all()
    assert (g.loc[g.guardrail == "PASS_THRESHOLD_EXCEPTION", "record_status"] == "THRESHOLD_EXCEPTION").all()
    # No student changes pass/fail status.
    p = SETTINGS.pass_threshold
    assert ((g.score >= p) == (g.adjusted_score >= p))[g.score > 0].all()
    assert s.loc[0, "max_distance_error"] == 0 and bool(s.loc[0, "order_preserved"])
    assert s.loc[0, "guardrail_exceptions"] == m["threshold_exceptions"] >= 1


def test_peer_scheme_mixed_alone_does_not_block():
    # Phase R: the flag is explanatory only; the cause condition decides.
    secs = pd.DataFrame([{**_sec("M"), "peer_scheme_mixed": True},
                         {**_sec("S", "REVIEW_ONLY", "structure"), "peer_scheme_mixed": True}])
    g = pd.concat([_grades("M", np.linspace(5.5, 9.0, 20)), _grades("S", np.linspace(5.5, 9.0, 20))])
    _, s, _ = adjust_grades(g, secs, SETTINGS)
    s = s.set_index("section")
    assert s.loc["M", "adjustment_status"] == "ADJUSTMENT_PROPOSED"
    assert s.loc["S", "adjustment_status"] == "REVIEW_REQUIRED" and s.loc["S", "applied_shift"] == 0
