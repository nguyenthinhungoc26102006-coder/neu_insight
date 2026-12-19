"""SPEC_XAI Phase 2: section gap decomposition, on the synthetic demo data."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from app.config import SETTINGS
from app.engine import read_grade_csv, clean_grades, add_prior_features, add_history_status, add_weights, WEIGHT_COL
from app.modeling import out_of_time_predictions
from app.detection import detect_sections
from app.explain import explain, ABILITY_GROUPS, CLASS_PARTS, COMPONENTS, SHAP_GROUPS, _cause_and_action, _data_stats
from app.detection import ReferenceIndex

BASE = Path(__file__).resolve().parents[1]
HP = "Điểm HP (thang 10)"
# Demo classes use 10/20/70 (before 2021-22 semester 2) or 10/40/50 (after). Two classes get
# another scheme, HP recomputed, no injection. 10/20/70 vs 10/40/50 is only ~0.2 (KTTX - Thi
# ~ 1 point); 10/80/10 makes it ~+0.4.
RESCHEMED = {"D221062": "10/20/70", "D241071": "10/80/10"}


def _rescheme(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    for section, scheme in RESCHEMED.items():
        rows = out["Mã lớp học phần"] == section
        assert rows.sum() >= 20, section
        w = np.array([float(p) for p in scheme.split("/")]) / 100
        comps = out.loc[rows, ["CC", "KTTX (TB)", "Thi"]].fillna(0).to_numpy()
        out.loc[rows, HP] = (comps @ w).round(1)
        out.loc[rows, WEIGHT_COL] = scheme
    return out


@pytest.fixture(scope="module")
def result():
    raw = pd.read_csv(BASE / "sample" / "demo_synthetic.csv", dtype=str, encoding="utf-8-sig")
    for c in ["CC", "KTTX (TB)", "Thi", HP]:
        raw[c] = pd.to_numeric(raw[c])
    data = _rescheme(raw).to_csv(index=False).encode("utf-8")
    d, _ = clean_grades(read_grade_csv(data))
    d, _ = add_weights(d, SETTINGS)
    d = add_history_status(add_prior_features(d), SETTINGS.cohort_entry_offset)
    predicted, _ = out_of_time_predictions(d, SETTINGS)
    return explain(predicted, detect_sections(predicted, SETTINGS), SETTINGS)


def test_parts_add_up(result):
    _, sec = result
    m = sec[sec.explain_status != "NO_REFERENCE"]
    assert len(m) > 100
    model = m[m.explain_status == "MODEL_DECOMPOSITION"]
    assert (np.abs(model.ability_part + model.class_part - model.gap) < 1e-6).all()
    ability = model[[f"ability_{g}" for g in ABILITY_GROUPS]].sum(axis=1)
    assert (np.abs(ability - model.ability_part) < 1e-6).all()
    split = m[m.class_off_formula.notna()]
    assert len(split) > 100
    assert (np.abs(split[CLASS_PARTS].sum(axis=1) - split.class_part) < 1e-6).all()
    raw = m[m.explain_status == "RAW_COMPONENTS_ONLY"]
    assert raw.ability_part.isna().all() and (np.abs(raw.class_part - raw.gap) < 1e-6).all()


def test_component_models_exist_from_second_year(result):
    rows, _ = result
    later = rows[(rows.year_start >= 2021) & rows.score.notna()]
    for k in COMPONENTS:
        assert later[f"exp_{k}"].notna().mean() > 0.95
        assert (rows[f"exp_{k}"].dropna().between(0, 10)).all()


def test_injected_hp_only_is_off_formula_and_never_adjustable(result):
    _, sec = result
    for name in ["D231041", "D232062"]:      # +/-2.0 added to HP only (make_demo kind hp_direct)
        r = sec.set_index("section").loc[name]
        assert r.main_cause == "off_formula" and r.recommended_action == "REVIEW_ONLY"
        assert abs(r.class_off_formula) > 1.0 and r.n_formula_mismatch > 10


def test_other_scheme_is_structure_not_off_formula(result):
    _, sec = result
    by = sec.set_index("section")
    for name in RESCHEMED:
        r = by.loc[name]
        assert bool(r.peer_scheme_mixed)
        assert r.main_cause in ("structure", "ABILITY", "NONE"), (name, r.main_cause)
        assert r.n_formula_mismatch == 0
    strong = by.loc["D241071"]
    assert strong.main_cause == "structure" and strong.recommended_action == "REVIEW_ONLY"
    assert strong.class_structure > 0.25 and abs(strong.class_off_formula) < 0.25
    assert "cơ cấu trọng số" in strong.xai_explanation
    # Classes compared with their own scheme carry no structure term.
    assert (sec.loc[~sec.peer_scheme_mixed.astype(bool), "class_structure"].fillna(0) == 0).all()


def test_explanation_sentence(result):
    _, sec = result
    r = sec.set_index("section").loc["D231041"]
    assert r.xai_explanation.startswith("Lớp lệch +")
    assert "do bản thân SV" in r.xai_explanation and "ngoài công thức" in r.xai_explanation


def _r(**kw):
    base = {"explain_status": "MODEL_DECOMPOSITION", "gap": 1.4, "ability_part": 0.3, "class_part": 1.1,
            "class_exam": 0.85, "class_continuous": 0.2, "class_attendance": 0.03,
            "class_structure": 0.0, "class_off_formula": 0.02}
    return {**base, **kw}


def test_cause_rules():
    c = SETTINGS
    assert _cause_and_action(_r(), "HIGH_INFLATION", True, False, False, c) == ("exam", "ADJUST_ALLOWED")
    assert _cause_and_action(_r(class_continuous=0.9, class_exam=0.1), "NORMAL", True, False, False, c) \
        == ("continuous", "ADJUST_ALLOWED")
    assert _cause_and_action(_r(class_attendance=1.0, class_exam=0.0, class_continuous=0.0), "NORMAL",
                             True, False, False, c) == ("attendance", "ADJUST_ALLOWED")    # Phase 3b
    assert _cause_and_action(_r(gap=0.2), "NORMAL", True, False, False, c) == ("NONE", "NO_ADJUSTMENT")
    assert _cause_and_action(_r(ability_part=1.0, class_part=0.4), "NORMAL", True, False, False, c)[0] == "ABILITY"
    assert _cause_and_action(_r(class_part=0.2), "NORMAL", True, False, False, c)[0] == "ABILITY"
    # Project classes and classes without weights: never adjustable.
    assert _cause_and_action(_r(), "HIGH_INFLATION", False, True, False, c) == ("CLASS_UNSPLIT", "REVIEW_ONLY")
    assert _cause_and_action(_r(), "HIGH_INFLATION", False, False, True, c) == ("CLASS_UNSPLIT", "REVIEW_ONLY")
    # Raw mode on a flagged class: no model to separate the students' part.
    raw = _r(explain_status="RAW_COMPONENTS_ONLY", ability_part=np.nan, class_part=1.4)
    assert _cause_and_action(raw, "HIGH_INFLATION", True, False, False, c) == ("NO_MODEL", "REVIEW_ONLY")
    assert _cause_and_action(raw, "NORMAL", True, False, False, c)[0] == "exam"
    assert _cause_and_action(_r(class_off_formula=2.0, explain_status="RAW_COMPONENTS_ONLY",
                                ability_part=np.nan), "HIGH_INFLATION", True, False, False, c)[0] == "off_formula"
    assert _cause_and_action(_r(class_structure=1.0, class_exam=0.1), "NORMAL", True, False, False, c) \
        == ("structure", "REVIEW_ONLY")
    assert _cause_and_action(_r(explain_status="NO_REFERENCE"), "INSUFFICIENT_EVIDENCE", True, False, False, c)[0] \
        == "NO_REFERENCE"


def test_data_identity_split(result):
    """Phase 2b: with a shared scheme, off_formula is exactly the gap in mean formula residual,
    and the component SHAP groups add up to each component forecast."""
    rows, sec = result
    for k in COMPONENTS:
        v = rows[rows[f"exp_{k}"].notna()]
        total = v[[f"shapc_{k}_{g}" for g in list(SHAP_GROUPS) + ["baseline"]]].sum(axis=1)
        assert np.abs(total - v[f"exp_{k}"]).max() < 1e-9
    stats, index = _data_stats(rows), ReferenceIndex(sec)
    same = sec[~sec.peer_scheme_mixed.astype(bool) & (sec.explain_status == "MODEL_DECOMPOSITION")
               & sec.class_off_formula.notna()]
    assert len(same) > 20      # the 2021-22 scheme change makes many reference groups mixed
    for _, s in same.iterrows():
        peers, _, _ = index.lookup(s)
        ref = stats.loc[[p for p in peers.section if p in stats.index]]
        ref = ref[ref.n_model > 0]
        assert abs(s.class_off_formula - (stats.loc[s.section, "fr_model"] - ref.fr_model.mean())) < 1e-9
    declared = sec[(sec.weight_source == "DECLARED") & sec.class_off_formula.notna()]
    assert declared.class_off_formula.abs().median() < 0.05
