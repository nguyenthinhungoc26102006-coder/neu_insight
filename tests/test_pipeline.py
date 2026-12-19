from pathlib import Path
import pytest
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

@pytest.mark.slow
def test_complete_synthetic_pipeline():
    r=analyze((BASE/"sample"/"demo_synthetic.csv").read_bytes())
    sec=r.sections.set_index("section")
    assert sec.loc["D221021","anomaly_label"]=="HIGH_INFLATION"          # +2.5 in Thi, HP recomputed
    assert sec.loc["D231071","anomaly_label"] in ("HIGH_INFLATION","SUSPICIOUS_DISTRIBUTION")
    assert sec.loc["D231041","anomaly_label"]=="HIGH_INFLATION"          # +2.0 straight onto HP
    assert sec.loc["D232062","anomaly_label"]=="UNUSUALLY_STEEP"
    assert sec.loc["D242051","anomaly_label"]=="SUSPICIOUS_DISTRIBUTION"
    assert sec.loc["D242051","adjustment_status"]=="REVIEW_REQUIRED"
    assert r.grades.adjusted_score.between(0,10).all()
    kept=r.grades.section_status!="ADJUSTMENT_PROPOSED"
    assert (r.grades.loc[kept,"score"]==r.grades.loc[kept,"adjusted_score"]).all()
    x=r.grades.groupby("student").tci_contribution.sum()
    s=r.students.set_index("student")
    assert np.allclose(x.loc[s.index].values,s.delta_tci.values,atol=.0002)
    assert r.summary["dataset"]["valid_grade_rows"]==5760
    # Injected through Thi (2 classes): shifted by their exam part, formula intact.
    assert sec.loc["D221021","adjustment_status"]=="ADJUSTMENT_PROPOSED"
    assert sec.loc["D221021","main_cause"]=="exam" and sec.loc["D231071","main_cause"]=="exam"
    assert sec.loc["D241031","main_cause"]=="continuous"                # KTTX +4.0: attributed to KTTX
    # Phase 3b: HP-only injections (off the formula) are never shifted, and the edited rows are
    # only flagged (adjusted_score stays the original) (about the pre-injection HP).
    proposed=r.sections[r.sections.adjustment_status=="ADJUSTMENT_PROPOSED"]
    assert r.summary["proposed_sections"]==len(proposed)
    assert not proposed.main_cause.isin(["ABILITY","NONE","structure","CLASS_UNSPLIT"]).any()
    assert np.allclose(proposed[[f"shift_from_{k}" for k in ("exam","continuous","attendance")]].sum(axis=1),proposed.applied_shift)
    for name in ["D231041","D232062"]:
        assert sec.loc[name,"adjustment_status"]!="ADJUSTMENT_PROPOSED"
        rows=r.grades[(r.grades.section==name)&(r.grades.score>0)]
        fixed=rows[rows.record_status=="DATA_CORRECTION_PROPOSED"]
        assert len(fixed)>=0.8*len(rows)
        assert (fixed.corrected_score-fixed.score).abs().median()>1.5      # the +/-2.0 injection
        assert (fixed.adjusted_score==fixed.score).all()
    assert r.summary["data_flag_rows"]>0 and r.summary["data_flag_sections"]>=2
    # Phase 4: adjusted classes keep distances; nobody flips between pass and fail.
    assert (proposed.max_distance_error.fillna(0)==0).all()
    adj=r.grades[r.grades.score>0]
    assert ((adj.score>=SETTINGS.pass_threshold)==(adj.adjusted_score>=SETTINGS.pass_threshold)).all()
    assert {"threshold_exceptions","boundary_clipped","xai_causes"}<=set(r.summary)
    assert {"history_status","pi_group"}<=set(r.grades.columns)
    # Phase R: peer_scheme_mixed only flags reference groups that contain another scheme.
    index=ReferenceIndex(r.sections)
    for _,row in r.sections.iterrows():
        peers,_,mixed=index.lookup(row)
        assert mixed==row.peer_scheme_mixed
        if isinstance(row.weight_scheme,str) and len(peers):
            assert mixed==(peers.weight_scheme!=row.weight_scheme).any()
    assert sum(r.summary["weights"]["sections_by_source"].values())==192
    assert {"weight_scheme","weight_source","weight_match_rate"}<=set(r.sections.columns)
