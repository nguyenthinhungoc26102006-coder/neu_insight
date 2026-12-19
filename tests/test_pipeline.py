from pathlib import Path
import numpy as np
import pandas as pd
from app.pipeline import analyze
from app.engine import read_grade_csv,clean_grades,add_prior_features
from app.tci import grade_point,label_tci
from app.config import SETTINGS
from app.detection import ReferenceIndex

BASE=Path(__file__).resolve().parents[1]

def test_grade_point_and_ranges():
    assert grade_point(4.4,SETTINGS)==0
    assert grade_point(4.5,SETTINGS)==1
    assert grade_point(9,SETTINGS)==4
    assert label_tci(3.6)=="ADVANCED"
    assert label_tci(3.2)=="PROFICIENT"
    assert label_tci(2.5)=="INTERMEDIATE"
    assert label_tci(2.49)=="AT_RISK"

def test_strict_previous_semester_no_same_term_leakage():
    d,_=clean_grades(read_grade_csv((BASE/"sample"/"demo_synthetic.csv").read_bytes()))
    x=add_prior_features(d)
    for (st,term),sub in x.groupby(["student","term"]):
        old=x[(x.student==st)&(x.term<term)&x.score.notna()]
        assert all(sub.prior_count==len(old))
        if len(old):assert np.allclose(sub.prior_mean,old.score.mean())

def test_complete_synthetic_pipeline():
    r=analyze((BASE/"sample"/"demo_synthetic.csv").read_bytes())
    sec=r.sections.set_index("section")
    assert sec.loc["D231031","anomaly_label"]=="HIGH_INFLATION"
    assert sec.loc["D232062","anomaly_label"]=="UNUSUALLY_STEEP"
    assert sec.loc["D242051","anomaly_label"]=="SUSPICIOUS_DISTRIBUTION"
    assert sec.loc["D242051","adjustment_status"]=="REVIEW_REQUIRED"
    assert r.grades.adjusted_score.between(0,10).all()
    assert (r.grades.loc[r.grades.section_status!="ADJUSTMENT_PROPOSED","score"]==r.grades.loc[r.grades.section_status!="ADJUSTMENT_PROPOSED","adjusted_score"]).all()
    x=r.grades.groupby("student").tci_contribution.sum()
    s=r.students.set_index("student")
    assert np.allclose(x.loc[s.index].values,s.delta_tci.values,atol=.0002)
    assert r.summary["dataset"]["valid_grade_rows"]==5760
    # Phase 3: the demo injects anomalies into HP only (off_formula), so none may be adjusted.
    proposed=r.sections[r.sections.adjustment_status=="ADJUSTMENT_PROPOSED"]
    assert r.summary["proposed_sections"]==len(proposed)
    assert proposed.recommended_action.eq("ADJUST_ALLOWED").all()
    assert not r.sections.loc[~r.sections.main_cause.isin(["exam","continuous"]),"adjustment_status"].eq("ADJUSTMENT_PROPOSED").any()
    assert r.sections.loc[r.sections.main_cause=="off_formula","adjustment_status"].ne("ADJUSTMENT_PROPOSED").all()
    # Phase 4: adjusted classes keep distances; nobody flips between pass and fail.
    assert (proposed.max_distance_error.fillna(0)==0).all()
    adj=r.grades[r.grades.score>0]
    assert ((adj.score>=SETTINGS.pass_threshold)==(adj.adjusted_score>=SETTINGS.pass_threshold)).all()
    assert {"threshold_exceptions","boundary_clipped","xai_causes"}<=set(r.summary)
    # Phase 0: a class with more than half censored history is never adjusted.
    blocked=r.sections.censored_fraction>SETTINGS.max_censored_fraction_for_adjustment
    assert not (r.sections.loc[blocked,"adjustment_status"]=="ADJUSTMENT_PROPOSED").any()
    assert {"history_status","pi_group"}<=set(r.grades.columns)
    # Phase 1b: without peer_scheme_mixed every reference class shares the weight scheme.
    index=ReferenceIndex(r.sections)
    for _,row in r.sections.iterrows():
        peers,_,mixed=index.lookup(row)
        assert mixed==row.peer_scheme_mixed
        if isinstance(row.weight_scheme,str) and not mixed and len(peers):
            assert (peers.weight_scheme==row.weight_scheme).all()
    assert sum(r.summary["weights"]["sections_by_source"].values())==192
    assert {"weight_scheme","weight_source","weight_match_rate"}<=set(r.sections.columns)
