"""Empirical-Bayes location shift, with abstention and split-style conformal residual bands."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import Settings
from .engine import is_project

DIRECTIONAL={"HIGH_INFLATION","UNUSUALLY_STEEP"}

def _quantile_higher(a,frac):
    a=np.sort(np.asarray(a,dtype=float))
    if not len(a):return np.nan
    # Finite-sample conformal quantile: ceil((n+1)*coverage) / n.
    j=int(np.ceil((len(a)+1)*frac))-1
    return float(a[max(0,min(j,len(a)-1))])

def adjust_grades(df:pd.DataFrame,secs:pd.DataFrame,config:Settings)->tuple[pd.DataFrame,pd.DataFrame,dict]:
    sections=secs.copy()
    decisions=[];shifts=[];explanations=[]
    for _,s in sections.iterrows():
        is_directional=s.anomaly_label in DIRECTIONAL
        enough=(s.delta_method=="MODEL_RESIDUAL" and s.n_prediction>=config.min_predicted_rows
             and s.peer_sections>=config.min_peer_sections and s.evidence_quality in ("MEDIUM","HIGH"))
        shift=float(s.eb_shift) if pd.notna(s.eb_shift) else 0.0
        post_sd=float(s.eb_posterior_sd) if pd.notna(s.eb_posterior_sd) else float('inf')
        # Show proposals only if directional, sufficiently evidenced, and posterior shift discernible.
        supported=(is_directional and enough and abs(shift)>0.35 and abs(shift)>1.645*post_sd)
        # Phase 0: a class whose history mostly lies outside the data is review-only.
        # All-new-student classes are not blocked: their peers are new students too.
        censored=float(s.get("censored_fraction",np.nan))
        too_censored=np.isfinite(censored) and censored>config.max_censored_fraction_for_adjustment
        # Phase 1b: project-type classes and classes without a weight scheme are review-only.
        project=bool(is_project(pd.Series([s.get("project","")])).iloc[0])
        no_weights=s.get("weight_source")=="MISSING"
        if supported and too_censored:
            approved_shift=0.0; state="REVIEW_REQUIRED"
            note=("Hơn nửa lớp thiếu lịch sử điểm trong dữ liệu "
                  f"(tỷ lệ {censored:.0%}): chỉ rà soát, không đề xuất dịch điểm.")
        elif supported and project:
            approved_shift=0.0; state="REVIEW_REQUIRED"
            note="Đồ án/thực tập/khóa luận chấm theo từng sinh viên: chỉ rà soát, không đề xuất dịch điểm."
        elif no_weights and (supported or is_directional or s.anomaly_label in ("SUSPICIOUS_DISTRIBUTION","DATA_QUALITY_REVIEW")):
            approved_shift=0.0; state="REVIEW_REQUIRED"
            note="Lớp thiếu cơ cấu trọng số: chỉ rà soát, không đề xuất dịch điểm."
        elif supported:
            approved_shift=float(np.clip(shift,-config.max_adjustment,config.max_adjustment))
            state="ADJUSTMENT_PROPOSED"
            note="EB: dịch điểm ở cấp lớp; không thay đổi điểm học vụ chính thức. Cần người có thẩm quyền thẩm định."
        elif is_directional or s.anomaly_label in ("SUSPICIOUS_DISTRIBUTION","DATA_QUALITY_REVIEW"):
            approved_shift=0.0; state="REVIEW_REQUIRED"
            note="Có tín hiệu đáng xem xét nhưng chưa đủ căn cứ để áp dụng phép dịch điểm."
        else:
            approved_shift=0.0;state="NO_ADJUSTMENT"
            note="Không phát hiện tín hiệu đủ điều kiện hoặc không có nhóm tham chiếu."
        decisions.append(state);shifts.append(approved_shift);explanations.append(note)
    sections["adjustment_status"]=decisions
    sections["applied_shift"]=shifts
    sections["adjustment_note"]=explanations
    lookup=sections.set_index("section")
    grades=df.copy()
    grades["section_status"]=grades.section.map(lookup.adjustment_status)
    grades["section_shift"]=grades.section.map(lookup.applied_shift).fillna(0.0)
    grades["raw_score"]=grades.score
    # Zero may mean absent; never silently correct it. Missing score remains missing.
    grades["adjusted_score"]=grades.score
    eligible=grades.score.notna() & (grades.score>0) & (grades.section_status=="ADJUSTMENT_PROPOSED")
    grades.loc[eligible,"adjusted_score"]=(grades.loc[eligible,"score"]-grades.loc[eligible,"section_shift"]).clip(0,10)
    grades["grade_change"]=grades.adjusted_score-grades.score
    # Calibration uses OOT predictions only, on relatively unflagged sections.
    calib_sections=set(sections.loc[sections.anomaly_label=="NORMAL","section"])
    cal=grades.loc[grades.section.isin(calib_sections)&grades.expected.notna()&grades.score.notna()].copy()
    if len(cal)<100:
        cal=grades.loc[grades.expected.notna()&grades.score.notna()].copy()
    global_abs=(cal.score-cal.expected).abs().to_numpy()
    global_radius=_quantile_higher(global_abs,.95)
    if not np.isfinite(global_radius):global_radius=np.nan
    # Radius per (course group x has_history), falling back to has_history, then global.
    min_cal=config.min_conformal_calibration
    hist_of=lambda d:(d.prior_count.fillna(0)>0).astype(int)
    cal["has_history"]=hist_of(cal)
    grades["has_history"]=hist_of(grades)
    radii={};hist_radii={}
    for key,part in cal.groupby(["group","has_history"]):
        if len(part)>=min_cal:
            radii[key]=_quantile_higher((part.score-part.expected).abs().to_numpy(),.95)
    for key,part in cal.groupby("has_history"):
        if len(part)>=min_cal:
            hist_radii[key]=_quantile_higher((part.score-part.expected).abs().to_numpy(),.95)
    radius=[];source=[]
    for g,h in zip(grades.group,grades.has_history):
        if (g,h) in radii:
            radius.append(radii[(g,h)]);source.append(f"GROUP_HISTORY:{g}|{h}")
        elif h in hist_radii:
            radius.append(hist_radii[h]);source.append(f"HISTORY:{h}")
        else:
            radius.append(global_radius);source.append("GLOBAL")
    grades["pi_radius"]=radius
    grades["pi_group"]=source
    grades["pi_low"]=(grades.expected-grades.pi_radius).clip(0,10)
    grades["pi_high"]=(grades.expected+grades.pi_radius).clip(0,10)
    grades["individual_review"]=(grades.score.notna() & grades.expected.notna() &
        ((grades.score<grades.pi_low)|(grades.score>grades.pi_high)))
    grades.loc[grades.score==0,"individual_review"]=False
    grades["record_status"]=np.where(grades.score.isna(),"MISSING_GRADE",
        np.where(grades.score==0,"ZERO_SCORE_UNRESOLVED",
        np.where(grades.individual_review,"REVIEW_REQUIRED",grades.section_status)))
    metrics={"total_adjusted_records":int(eligible.sum()),
        "sections_proposed":int((sections.adjustment_status=="ADJUSTMENT_PROPOSED").sum()),
        "sections_for_review":int((sections.adjustment_status=="REVIEW_REQUIRED").sum()),
        "individual_review":int(grades.individual_review.sum()),
        "conformal_radius_global":round(float(global_radius),4) if np.isfinite(global_radius) else None,
        "conformal_calibration_count":int(len(cal)),
        "conformal_radius_by_history":{str(k):round(float(v),4) for k,v in hist_radii.items()},
        "sections_blocked_censored":int(sections.adjustment_note.str.startswith("Hơn nửa lớp thiếu lịch sử").sum()),
        "note":"Khoảng dự báo dùng OOT residual trên lớp tương đối bình thường; mức phủ 95% mang tính ước lượng, không phải bảo đảm cho từng nhóm."}
    return grades,sections,metrics
