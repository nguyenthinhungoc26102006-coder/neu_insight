"""SPEC_XAI Phase 1b: weight schemes per class, same-scheme references, review-only rules."""
from dataclasses import replace
import numpy as np
import pandas as pd
from app.config import SETTINGS
from app.engine import WEIGHT_COL, add_weights, normalize_scheme
from app.detection import ReferenceIndex
from app.remediation import adjust_grades


def test_normalize_scheme():
    assert normalize_scheme("10/20/70") == "10/20/70"
    assert normalize_scheme(" 1 / 2 / 7 ") == "10/20/70"
    assert normalize_scheme("10/20") is None and normalize_scheme("a/b/c") is None
    assert normalize_scheme(np.nan) is None


def _section(name, course, scheme, declared, comps=("attendance", "continuous", "exam"), n=20, seed=0):
    rng = np.random.default_rng(seed)
    a, c, e = (rng.uniform(4, 10, n).round(1) for _ in range(3))
    frame = pd.DataFrame({"section": name, "course": course, "year": "2022-2023", "semester": 1,
                          "project": "Không", "student": [f"{name}{i}" for i in range(n)],
                          "attendance": a, "continuous": c, "exam": e})
    for k in ("attendance", "continuous", "exam"):
        if k not in comps:
            frame[k] = np.nan
    w = np.array([float(x) for x in scheme.split("/")]) / 100
    frame["score"] = (frame[["attendance", "continuous", "exam"]].fillna(0).to_numpy() @ w).round(1)
    frame[WEIGHT_COL] = scheme if declared else np.nan
    return frame


def _frame():
    return pd.concat([
        _section("A", "C1", "10/40/50", True),
        _section("B", "C1", "10/40/50", False, seed=1),          # same course+term as A
        _section("C", "C2", "0/0/100", False, comps=("exam",), seed=2),
        _section("D", "C3", "100/0/0", False, comps=("attendance",), seed=3),
        _section("E", "C4", "10/40/50", False, seed=4),          # declared elsewhere this year
        _section("F", "C5", "10/20/70", False, seed=5),          # never declared this year
        _section("G", "C1", "10/20/70", False, seed=6),          # course+term scheme does not fit
    ], ignore_index=True)


def test_weight_sources():
    rows, audit = add_weights(_frame(), SETTINGS)
    src = audit.set_index("section").weight_source.to_dict()
    assert src == {"A": "DECLARED", "B": "COURSE_TERM_FILLED", "C": "SINGLE_SCORE", "D": "SINGLE_SCORE",
                   "E": "VERIFIED_MATCH", "F": "MISSING", "G": "MISSING"}
    sch = audit.set_index("section").weight_scheme
    assert sch["C"] == "0/0/100" and sch["D"] == "100/0/0" and sch["E"] == "10/40/50"
    assert audit.set_index("section").loc[["A", "B", "E"], "weight_match_rate"].eq(1).all()
    assert rows.loc[rows.section == "F", ["w_attendance", "w_continuous", "w_exam"]].isna().all().all()
    ok = rows.weight_source != "MISSING"
    assert np.allclose(rows.loc[ok, ["w_attendance", "w_continuous", "w_exam"]].sum(axis=1), 1)


def test_declared_only_skips_inference_from_scores():
    _, audit = add_weights(_frame(), replace(SETTINGS, weight_inference="declared_only"))
    src = audit.set_index("section").weight_source
    assert src["B"] == "COURSE_TERM_FILLED"
    assert (src[["C", "D", "E", "F", "G"]] == "MISSING").all()


def _peer_table():
    base = dict(course="C1", group="N1", year_start=2022, semester=1, ep="Không", project="Không",
                n_grade=30, weight_source="DECLARED")
    rows = [("T", "10/40/50"), ("P1", "10/40/50"), ("P2", "10/40/50"), ("P3", "10/20/70"),
            ("Z", "0/50/50"), ("M", None)]
    out = pd.DataFrame([{**base, "section": s, "weight_scheme": w} for s, w in rows])
    out.loc[out.section == "M", "weight_source"] = "MISSING"
    # Same course, other year: tier 2 only.
    out = pd.concat([out, pd.DataFrame([{**base, "section": f"Y{i}", "year_start": 2021,
                                         "weight_scheme": "10/20/70"} for i in range(2)])])
    return out.reset_index(drop=True)


def test_reference_ignores_scheme_and_flags_mixed():
    # Phase R: the original 4 tiers, never constrained by weight scheme; the flag is explanatory.
    t = _peer_table()
    index = ReferenceIndex(t)
    peers, level, mixed = index.lookup(t[t.section == "T"].iloc[0])
    assert level == "CÙNG MÔN · CÙNG KỲ" and set(peers.section) == {"P1", "P2", "P3", "Z", "M"}
    assert mixed                                  # P3, Z and M do not share 10/40/50
    m = t[t.section == "M"].iloc[0]
    peers, level, mixed = index.lookup(m)
    assert not mixed and level == "CÙNG MÔN · CÙNG KỲ"   # no scheme -> never mixed
    lonely = t[t.section.isin(["M", "Y0", "Y1"])].copy()
    peers, level, _ = ReferenceIndex(lonely).lookup(lonely.iloc[0])
    assert set(peers.section) == {"Y0", "Y1"} and level == "CÙNG MÔN · GẦN NĂM"
    same = t[t.section.isin(["T", "P1", "P2"])].copy()
    assert not ReferenceIndex(same).lookup(same.iloc[0])[2]


def _remediation_row(name, **extra):
    row = {"section": name, "anomaly_label": "HIGH_INFLATION", "delta_method": "MODEL_RESIDUAL",
           "n_prediction": 30, "peer_sections": 4, "evidence_quality": "HIGH", "eb_shift": 1.2,
           "eb_posterior_sd": 0.2, "censored_fraction": 0.0, "project": "Không",
           "weight_source": "DECLARED", "main_cause": "exam", "explain_status": "MODEL_DECOMPOSITION", "class_part": 1.2, "class_exam": 1.2}
    row.update(extra)
    return row


def test_project_and_missing_weight_are_review_only():
    # Their decomposition is CLASS_UNSPLIT: never shifted (Phase 3b).
    secs = pd.DataFrame([_remediation_row("OK"),
                         _remediation_row("PRJ", project="Có", main_cause="CLASS_UNSPLIT"),
                         _remediation_row("NOW", weight_source="MISSING", main_cause="CLASS_UNSPLIT")])
    grades = pd.DataFrame({"section": np.repeat(secs.section, 20).to_numpy(), "group": "N1",
                           "score": 7.0, "expected": 6.0, "prior_count": 1})
    _, s, _ = adjust_grades(grades, secs, SETTINGS)
    s = s.set_index("section")
    assert s.loc["OK", "adjustment_status"] == "ADJUSTMENT_PROPOSED"
    assert s.loc["PRJ", "adjustment_status"] == "REVIEW_REQUIRED"
    assert s.loc["NOW", "adjustment_status"] == "REVIEW_REQUIRED"
    assert "thiếu cơ cấu trọng số" in s.loc["NOW", "adjustment_note"]
    assert "đồ án" in s.loc["PRJ", "adjustment_note"]
