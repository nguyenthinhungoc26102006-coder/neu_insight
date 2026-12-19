"""Phase 3b (shift by part, data-check flag) and Phase 4 (guardrails) on hand-made rows."""
import numpy as np
import pandas as pd
from app.config import SETTINGS
from app.remediation import adjust_grades, data_corrections, SHIFT_PARTS


def _sec(name, cause="exam", **extra):
    row = {"section": name, "anomaly_label": "HIGH_INFLATION", "delta_method": "MODEL_RESIDUAL",
           "n_prediction": 30, "peer_sections": 4, "evidence_quality": "HIGH", "eb_shift": 1.2,
           "eb_posterior_sd": 0.2, "censored_fraction": 0.0, "project": "Không",
           "weight_source": "DECLARED", "main_cause": cause, "explain_status": "MODEL_DECOMPOSITION",
           "explain_coverage": 0.9, "class_part": 1.2, "class_exam": 0.9, "class_continuous": 0.1,
           "class_attendance": 0.0, "class_structure": 0.0, "class_off_formula": 0.2}
    row.update(extra)
    return row


def _grades(sec, scores):
    return pd.DataFrame({"section": sec, "group": "N1", "score": scores, "expected": 6.0, "prior_count": 1})


def _status(secs, n=20):
    g = pd.concat([_grades(s["section"], np.linspace(5.5, 9.0, n)) for s in secs])
    _, s, m = adjust_grades(g, pd.DataFrame(secs), SETTINGS)
    return s.set_index("section"), m


def test_only_the_grading_part_is_shifted():
    s, _ = _status([_sec("A")])
    a = s.loc["A"]
    assert a.adjustment_status == "ADJUSTMENT_PROPOSED"
    assert np.isclose(a.applied_shift, 1.2 * 1.0 / 1.2)            # delta * grading / class_part
    assert np.isclose(sum(a[f"shift_from_{k}"] for k in SHIFT_PARTS), a.applied_shift)
    assert np.isclose(a.shift_from_exam, a.applied_shift * 0.9 / 1.0)
    assert "Đề xuất giảm" in a.adjustment_note and "Không dịch phần ngoài công thức" in a.adjustment_note


def test_off_formula_ability_reversed_and_small_parts_are_review_only():
    s, m = _status([
        _sec("HP", "off_formula", class_part=1.5, class_exam=0.05, class_continuous=0.0, class_off_formula=1.45),
        _sec("AB", "ABILITY", class_part=0.3),
        _sec("REV", "exam", class_part=-0.8, class_exam=-0.8, class_continuous=0.0, class_off_formula=0.0),
        _sec("SM", "exam", class_part=0.1, class_exam=0.1, class_continuous=0.0, class_off_formula=0.0,
             explain_coverage=0.42),
        _sec("ST", "structure", peer_scheme_mixed=True),
        _sec("PRJ", project="Có"),
        _sec("MIS", "CLASS_UNSPLIT", weight_source="MISSING"),
        _sec("RAW", explain_status="RAW_COMPONENTS_ONLY"),
    ])
    assert (s.adjustment_status == "REVIEW_REQUIRED").all()
    assert (s.applied_shift == 0).all() and (s[[f"shift_from_{k}" for k in SHIFT_PARTS]] == 0).all().all()
    assert "ngoài các thành phần chấm" in s.loc["HP", "review_reason"]
    assert "năng lực SV" in s.loc["AB", "review_reason"]
    assert "ngược chiều" in s.loc["REV", "review_reason"]
    assert "độ phủ 42%" in s.loc["SM", "review_reason"]
    assert "cơ cấu trọng số" in s.loc["ST", "review_reason"]
    assert "đồ án" in s.loc["PRJ", "review_reason"]
    assert "thiếu cơ cấu trọng số" in s.loc["MIS", "review_reason"]
    assert sum(m["sections_review_by_reason"].values()) == 8


def test_attendance_part_is_shifted_too():
    # Phase 3b: CC is a grading component (inconsistent grading criteria), so it may be shifted.
    s, _ = _status([_sec("CC", "attendance", class_part=0.8, class_exam=0.0, class_continuous=0.1,
                         class_attendance=0.7, class_off_formula=0.0, eb_shift=0.8)])
    a = s.loc["CC"]
    assert a.adjustment_status == "ADJUSTMENT_PROPOSED"
    assert np.isclose(a.applied_shift, 0.8) and np.isclose(a.shift_from_attendance, 0.7)


def test_shift_is_capped():
    s, _ = _status([_sec("BIG", eb_shift=1.4, class_part=0.5, class_exam=0.9, class_continuous=0.0,
                         class_off_formula=-0.4)])
    assert np.isclose(s.loc["BIG", "applied_shift"], SETTINGS.max_adjustment)


def test_guardrails_threshold_boundary_zero_and_conservation():
    scores = [0.0, 4.6, 4.4, 5.0, 6.0, 7.0, 8.0, 9.5, 10.0, 6.5, 7.5, 8.5]
    secs = pd.DataFrame([_sec("A", class_off_formula=0.0, class_continuous=0.3)])   # shift = 1.2
    g, s, m = adjust_grades(_grades("A", scores), secs, SETTINGS)
    assert np.isclose(s.loc[0, "applied_shift"], 1.2)
    by = g.set_index("score").guardrail
    assert by[0.0] == "ZERO_KEPT"
    assert by[4.6] == "PASS_THRESHOLD_EXCEPTION"        # 4.6 - 1.2 = 3.4 would fail the course
    assert (g.loc[g.guardrail == "PASS_THRESHOLD_EXCEPTION", "adjusted_score"]
            == g.loc[g.guardrail == "PASS_THRESHOLD_EXCEPTION", "score"]).all()
    assert (g.loc[g.guardrail == "PASS_THRESHOLD_EXCEPTION", "record_status"] == "THRESHOLD_EXCEPTION").all()
    p = SETTINGS.pass_threshold
    assert ((g.score >= p) == (g.adjusted_score >= p))[g.score > 0].all()
    assert s.loc[0, "max_distance_error"] == 0 and bool(s.loc[0, "order_preserved"])
    assert s.loc[0, "guardrail_exceptions"] == m["threshold_exceptions"] >= 1


def _component_rows(sec, source="DECLARED", project="Không"):
    # 10/40/50 scheme; HP matches the formula except the rows edited below.
    cc = np.full(8, 8.0); kt = np.linspace(5, 9, 8); thi = np.linspace(5, 9, 8)
    hp = np.floor((0.1 * cc + 0.4 * kt + 0.5 * thi) * 10 + 0.5) / 10
    d = pd.DataFrame({"section": sec, "group": "N1", "attendance": cc, "continuous": kt, "exam": thi,
                      "score": hp, "expected": 6.0, "prior_count": 1, "w_attendance": 0.1,
                      "w_continuous": 0.4, "w_exam": 0.5, "weight_source": source, "project": project})
    return d


def test_data_flag_gives_the_formula_score_for_reference():
    d = _component_rows("C")
    truth = d.score.copy()
    d.loc[[5, 6, 7], "score"] += 1.0              # HP edited, components kept
    d.loc[7, "exam"] = np.nan                      # blank component: never guessed
    d.loc[0, "score"] = 0.0                        # zero kept
    fixed = data_corrections(d, SETTINGS)
    assert fixed.notna().tolist() == [False] * 5 + [True, True, False]
    assert np.allclose(fixed[[5, 6]], truth[[5, 6]])
    for src, prj in [("SINGLE_SCORE", "Không"), ("MISSING", "Không"), ("DECLARED", "Có")]:
        e = _component_rows("X", src, prj)
        e.loc[5, "score"] += 1.0
        assert data_corrections(e, SETTINGS).isna().all()


def test_flag_never_changes_adjusted_score_and_counts_separately():
    d = _component_rows("A")
    truth = d.score.copy()
    d.loc[[6, 7], "score"] += 1.0
    secs = pd.DataFrame([_sec("A", class_off_formula=0.0, class_continuous=0.3, eb_shift=0.5),
                         _sec("B", "NONE", anomaly_label="NORMAL")])
    g, s, m = adjust_grades(pd.concat([d, _component_rows("B")], ignore_index=True), secs, SETTINGS)
    a = g[g.section == "A"].reset_index(drop=True)
    shift = s.set_index("section").loc["A", "applied_shift"]
    assert np.isclose(shift, 0.5)
    assert (a.loc[[6, 7], "record_status"] == "DATA_CORRECTION_PROPOSED").all()
    assert np.allclose(a.loc[[6, 7], "corrected_score"], truth[[6, 7]])           # reference only
    assert np.allclose(a.adjusted_score, a.score - shift)                         # only the class shift
    assert "lệch 1,0 điểm" in a.loc[6, "correction_reason"] and "phúc khảo" in a.loc[6, "correction_reason"]
    assert s.set_index("section").loc["A", "max_distance_error"] == 0
    assert m["data_flag_rows"] == 2 and m["data_flag_sections"] == 1
    assert (g.loc[g.section == "B", "adjusted_score"] == g.loc[g.section == "B", "score"]).all()
