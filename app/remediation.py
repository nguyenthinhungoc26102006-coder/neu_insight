"""Empirical-Bayes location shift, with abstention and split-style conformal residual bands.

SPEC_XAI Phase 3b: a statistically supported class is shifted only by the share of its class
part that comes from the grading components (Thi, KTTX, CC); the off-formula and structure
parts are never shifted. Independently, a row whose HP does not match the class formula is flagged
DATA_CORRECTION_PROPOSED (corrected_score = formula, reference only; never applied). Phase 4 guardrails act on the final score.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import Settings
from .engine import COMPONENTS, is_project

DIRECTIONAL={"HIGH_INFLATION","UNUSUALLY_STEEP"}
SHIFT_PARTS=("exam","continuous","attendance")
_LABELS={"exam":"Thi","continuous":"KTTX","attendance":"CC"}

def _quantile_higher(a,frac):
    a=np.sort(np.asarray(a,dtype=float))
    if not len(a):return np.nan
    # Finite-sample conformal quantile: ceil((n+1)*coverage) / n.
    j=int(np.ceil((len(a)+1)*frac))-1
    return float(a[max(0,min(j,len(a)-1))])

def _num(v)->float:
    try:
        v=float(v)
    except (TypeError,ValueError):
        return float("nan")
    return v

def _fmt(v:float)->str:
    return f"{abs(v):.2f}".replace(".",",")

def _signed(v:float)->str:
    return f"{v:+.2f}".replace(".",",")

def _split_shift(s:pd.Series,shift:float,config:Settings)->tuple[float,dict,str,str|None]:
    """Phase 3b decision for a statistically supported class.

    Returns (applied_shift, shift_from_<k>, note, review_reason). review_reason is None when
    the class is shifted; otherwise it says why the class only goes to review.
    """
    zero={k:0.0 for k in SHIFT_PARTS}
    if bool(is_project(pd.Series([s.get("project","")])).iloc[0]):
        return 0.0,zero,"","đồ án/thực tập/khóa luận chấm theo từng sinh viên"
    if s.get("weight_source")=="MISSING" or s.get("main_cause")=="CLASS_UNSPLIT":
        return 0.0,zero,"","lớp thiếu cơ cấu trọng số"
    cause=s.get("main_cause")
    if cause=="ABILITY":
        return 0.0,zero,"","mô hình giải thích cho thấy chênh lệch chủ yếu do năng lực SV"
    if cause=="structure":
        return 0.0,zero,"","chênh lệch chủ yếu do khác cơ cấu trọng số so với lớp tham chiếu"
    class_part=_num(s.get("class_part"))
    parts={k:_num(s.get(f"class_{k}")) for k in SHIFT_PARTS}
    if s.get("explain_status")!="MODEL_DECOMPOSITION" or not np.isfinite(class_part):
        return 0.0,zero,"","chưa đủ dự báo điểm thành phần để tách phần do lớp"
    coverage=_num(s.get("explain_coverage"))
    cover=f"{coverage*100:.0f}%".replace(".",",") if np.isfinite(coverage) else "không rõ"
    if cause=="NONE" or abs(class_part)<config.shift_min_part:
        return 0.0,zero,"",f"phân rã trên các dòng đủ thành phần không xác nhận độ lệch (độ phủ {cover})"
    grading=sum(v for v in parts.values() if np.isfinite(v))
    if np.sign(class_part)!=np.sign(shift) or np.sign(grading)!=np.sign(shift):
        return 0.0,zero,"","phần do lớp ngược chiều với độ lệch phát hiện"
    if abs(grading)<config.shift_min_part:
        return 0.0,zero,"",("phần do lớp chủ yếu nằm ngoài các thành phần chấm (ngoài công thức/khác cơ cấu); "
                            "không dịch phần này")
    applied=float(np.clip(shift*grading/class_part,-config.max_adjustment,config.max_adjustment))
    split={k:(applied*v/grading if np.isfinite(v) else 0.0) for k,v in parts.items()}
    direction="giảm" if applied>0 else "tăng"
    items="; ".join(f"{_LABELS[k]} {_fmt(split[k])}" for k in SHIFT_PARTS)
    kept=[f"phần ngoài công thức ({_signed(_num(s.get('class_off_formula')))})"]
    structure=_num(s.get("class_structure"))
    if np.isfinite(structure) and structure!=0:
        kept.append(f"phần khác cơ cấu ({_signed(structure)})")
    else:
        kept.append("phần khác cơ cấu")
    note=(f"Đề xuất {direction} {_fmt(applied)} điểm (từ {items}). Không dịch {' và '.join(kept)}. "
          "EB: dịch điểm ở cấp lớp; không thay đổi điểm học vụ chính thức. Cần người có thẩm quyền thẩm định.")
    return applied,split,note,None

def data_corrections(df:pd.DataFrame,config:Settings)->pd.Series:
    """Reference-only corrected_score for rows whose HP is off the class formula (Phase 3b, item 2); else NaN.

    Only classes with a full BTC scheme (config.correction_weight_sources), never project classes;
    every weighted component must be present (a blank is never guessed) and HP must be > 0.
    """
    out=pd.Series(np.nan,index=df.index)
    w_cols=[f"w_{k}" for k in COMPONENTS]
    if not set(w_cols+["weight_source"])<=set(df.columns):
        return out
    w=df[w_cols].to_numpy(dtype=float)
    comp=df[list(COMPONENTS)].to_numpy(dtype=float)
    complete=(~np.isnan(w)).all(axis=1)&((w==0)|~np.isnan(comp)).all(axis=1)
    formula=(np.nan_to_num(w)*np.nan_to_num(comp)).sum(axis=1)
    project=is_project(df["project"]).to_numpy() if "project" in df else np.zeros(len(df),bool)
    score=df.score.to_numpy(dtype=float)
    hit=(df.weight_source.isin(config.correction_weight_sources).to_numpy()&~project&complete
         &(score>0)&(np.abs(score-formula)>config.weight_match_tolerance+1e-9))
    # Round half up to one decimal, as HP is reported.
    out[hit]=np.floor(np.clip(formula[hit],0,10)*10+0.5)/10
    return out

def adjust_grades(df:pd.DataFrame,secs:pd.DataFrame,config:Settings)->tuple[pd.DataFrame,pd.DataFrame,dict]:
    sections=secs.copy()
    decisions=[];shifts=[];explanations=[];splits=[];reasons=[]
    for _,s in sections.iterrows():
        is_directional=s.anomaly_label in DIRECTIONAL
        enough=(s.delta_method=="MODEL_RESIDUAL" and s.n_prediction>=config.min_predicted_rows
             and s.peer_sections>=config.min_peer_sections and s.evidence_quality in ("MEDIUM","HIGH"))
        shift=float(s.eb_shift) if pd.notna(s.eb_shift) else 0.0
        post_sd=float(s.eb_posterior_sd) if pd.notna(s.eb_posterior_sd) else float('inf')
        # Show proposals only if directional, sufficiently evidenced, and posterior shift discernible.
        supported=(is_directional and enough and abs(shift)>0.35 and abs(shift)>1.645*post_sd)
        split={k:0.0 for k in SHIFT_PARTS};reason=None
        if supported:
            # Phase 3b: shift only the grading-component share of the class part.
            approved_shift,split,note,reason=_split_shift(s,shift,config)
            if reason is None:
                state="ADJUSTMENT_PROPOSED"
            else:
                state="REVIEW_REQUIRED"
                note=f"Đủ căn cứ thống kê nhưng không dịch điểm: {reason}. Chỉ rà soát."
        elif is_directional or s.anomaly_label in ("SUSPICIOUS_DISTRIBUTION","DATA_QUALITY_REVIEW"):
            approved_shift=0.0; state="REVIEW_REQUIRED"
            note="Có tín hiệu đáng xem xét nhưng chưa đủ căn cứ để áp dụng phép dịch điểm."
        else:
            approved_shift=0.0;state="NO_ADJUSTMENT"
            note="Không phát hiện tín hiệu đủ điều kiện hoặc không có nhóm tham chiếu."
        decisions.append(state);shifts.append(approved_shift);explanations.append(note)
        splits.append(split);reasons.append(reason or "")
    sections["adjustment_status"]=decisions
    sections["applied_shift"]=shifts
    sections["adjustment_note"]=explanations
    sections["review_reason"]=reasons
    for k in SHIFT_PARTS:
        sections[f"shift_from_{k}"]=[sp[k] for sp in splits]
    lookup=sections.set_index("section")
    grades=df.copy()
    grades["section_status"]=grades.section.map(lookup.adjustment_status)
    grades["section_shift"]=grades.section.map(lookup.applied_shift).fillna(0.0)
    grades["raw_score"]=grades.score
    # Phase 3b data check: a reconciliation FLAG only. corrected_score is kept for reference;
    # adjusted_score never uses it (HP may include bonus points / re-grading).
    grades["corrected_score"]=data_corrections(grades,config)
    corrected=grades.corrected_score.notna()
    diff=(grades.score-grades.corrected_score).abs()
    grades["correction_reason"]=np.where(corrected,
        "Điểm HP không khớp công thức CC/KTTX/Thi (lệch "+diff.round(2).astype(str).str.replace(".",",",regex=False)
        +" điểm) – cần đối chiếu, có thể do điểm cộng/phúc khảo","")
    # Zero may mean absent; never silently correct it. Missing score remains missing.
    grades["adjusted_score"]=grades.score
    eligible=grades.score.notna() & (grades.score>0) & (grades.section_status=="ADJUSTMENT_PROPOSED")
    shifted=grades.loc[eligible,"score"]-grades.loc[eligible,"section_shift"]
    grades.loc[eligible,"adjusted_score"]=shifted.clip(0,10)
    # Phase 4 guardrails on the final score. Zero scores in an adjusted class stay zero.
    grades["guardrail"]=""
    p=config.pass_threshold
    in_adjusted=(grades.section_status=="ADJUSTMENT_PROPOSED")&grades.score.notna()
    grades.loc[in_adjusted&(grades.score==0),"guardrail"]="ZERO_KEPT"
    clipped=eligible&((shifted.reindex(grades.index)<0)|(shifted.reindex(grades.index)>10))
    grades.loc[clipped,"guardrail"]="BOUNDARY_CLIPPED"
    crossing=eligible&(((grades.score>=p)&(grades.adjusted_score<p))|((grades.score<p)&(grades.adjusted_score>=p)))
    grades.loc[crossing,"adjusted_score"]=grades.loc[crossing,"score"]
    grades.loc[crossing,"guardrail"]="PASS_THRESHOLD_EXCEPTION"
    grades["grade_change"]=grades.adjusted_score-grades.score
    # Calibration uses OOT predictions only, on relatively unflagged sections.
    calib_sections=set(sections.loc[sections.anomaly_label=="NORMAL","section"])
    cal=grades.loc[grades.section.isin(calib_sections)&grades.expected.notna()&grades.score.notna()].copy()
    if len(cal)<100:
        cal=grades.loc[grades.expected.notna()&grades.score.notna()].copy()
    global_abs=(cal.score-cal.expected).abs().to_numpy()
    global_radius=_quantile_higher(global_abs,.95)
    if not np.isfinite(global_radius):global_radius=np.nan
    radii={}
    for group,part in cal.groupby("group"):
        if len(part)>=100:
            radii[group]=_quantile_higher((part.score-part.expected).abs().to_numpy(),.95)
    grades["pi_radius"]=grades.group.map(radii).fillna(global_radius)
    grades["pi_group"]=np.where(grades.group.isin(list(radii)),"GROUP:"+grades.group.astype(str),"GLOBAL")
    grades["pi_low"]=(grades.expected-grades.pi_radius).clip(0,10)
    grades["pi_high"]=(grades.expected+grades.pi_radius).clip(0,10)
    grades["individual_review"]=(grades.score.notna() & grades.expected.notna() &
        ((grades.score<grades.pi_low)|(grades.score>grades.pi_high)))
    grades.loc[grades.score==0,"individual_review"]=False
    grades["record_status"]=np.where(grades.score.isna(),"MISSING_GRADE",
        np.where(grades.score==0,"ZERO_SCORE_UNRESOLVED",
        np.where(crossing,"THRESHOLD_EXCEPTION",
        np.where(corrected,"DATA_CORRECTION_PROPOSED",
        np.where(grades.individual_review,"REVIEW_REQUIRED",grades.section_status)))))
    # Conservation check per adjusted class, on rows outside the guardrail exceptions.
    ok=eligible&~crossing&~clipped
    order={};dist={};exc=crossing.groupby(grades.section).sum()
    for sec,part in grades[ok].groupby("section"):
        d=part.adjusted_score-part.score
        dist[sec]=round(float(d.max()-d.min()),9)
        order[sec]=bool(part.score.nunique()<2 or abs(part.score.corr(part.adjusted_score,method="spearman")-1)<1e-9)
    sections["order_preserved"]=sections.section.map(order)
    sections["max_distance_error"]=sections.section.map(dist)
    sections["guardrail_exceptions"]=sections.section.map(exc).fillna(0).astype(int)
    kept=corrected
    sections["data_corrections"]=sections.section.map(kept.groupby(grades.section).sum()).fillna(0).astype(int)
    review=sections[sections.review_reason!=""]
    metrics={"total_adjusted_records":int(eligible.sum()),
        "sections_proposed":int((sections.adjustment_status=="ADJUSTMENT_PROPOSED").sum()),
        "threshold_exceptions":int(crossing.sum()),
        "boundary_clipped":int(clipped.sum()),
        "sections_for_review":int((sections.adjustment_status=="REVIEW_REQUIRED").sum()),
        "sections_review_by_reason":{str(k):int(v) for k,v in review.review_reason.value_counts().items()},
        "data_flag_rows":int(kept.sum()),
        "data_flag_sections":int((sections.data_corrections>0).sum()),
        "individual_review":int(grades.individual_review.sum()),
        "conformal_radius_global":round(float(global_radius),4) if np.isfinite(global_radius) else None,
        "conformal_calibration_count":int(len(cal)),
        "note":"Khoảng dự báo dùng OOT residual trên lớp tương đối bình thường; mức phủ 95% mang tính ước lượng, không phải bảo đảm cho từng nhóm."}
    return grades,sections,metrics
