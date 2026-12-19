"""Aggregate-only check of Phase 3b on a grades CSV (SPEC_XAI Phase 3b).

Compares with the original detection stored in reports/phase_r_check_phase2b.csv (labels and
statuses of commit 11ade88), then writes reports/phase3b_summary.json (counts only) and
reports/phase3b_sections.csv (per class, local only). Prints the summary.
Usage: python scripts/phase3b_report.py path/to/grades.csv
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.pipeline import analyze
from app.config import SETTINGS


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t = time.perf_counter()
    r = analyze(Path(sys.argv[1]).read_bytes())
    s, g = r.sections.copy(), r.grades
    orig = pd.read_csv(ROOT / "reports" / "phase_r_check_phase2b.csv", encoding="utf-8-sig").set_index("section")
    s = s.join(orig[["anomaly_label_orig", "adjustment_status_orig", "eb_lambda_orig"]], on="section")
    was = s[s.adjustment_status_orig == "ADJUSTMENT_PROPOSED"]
    m = SETTINGS.max_adjustment
    now = s[s.adjustment_status == "ADJUSTMENT_PROPOSED"]
    orig_shift = now.eb_shift.clip(-m, m)
    p = SETTINGS.pass_threshold
    nz = g[g.score > 0]
    fixed = g[g.record_status == "DATA_CORRECTION_PROPOSED"]
    st = r.students
    changed = set(st.loc[st.delta_tci.abs() > 1e-12, "student"])
    shifted_students = set(g.loc[(g.adjusted_score != g.score) & g.score.notna(), "student"])
    flag_students = set(fixed.student)
    out = {
        "pipeline_seconds": round(time.perf_counter() - t, 1),
        "labels_identical": int((s.anomaly_label == s.anomaly_label_orig).sum()),
        "sections": int(len(s)),
        "proposed_original": int(len(was)),
        "proposed_now": int(len(now)),
        "proposed_new_vs_original": int((now.adjustment_status_orig != "ADJUSTMENT_PROPOSED").sum()),
        "mean_applied_shift": round(float(now.applied_shift.abs().mean()), 3) if len(now) else None,
        "mean_original_shift": round(float(orig_shift.abs().mean()), 3) if len(now) else None,
        "mean_ratio_applied_to_original": round(float((now.applied_shift / orig_shift).mean()), 3) if len(now) else None,
        "min_max_ratio": [round(float((now.applied_shift / orig_shift).min()), 3),
                          round(float((now.applied_shift / orig_shift).max()), 3)] if len(now) else None,
        "mean_shift_parts": {k: round(float(now[f"shift_from_{k}"].mean()), 3) for k in ("exam", "continuous", "attendance")},
        "review_by_reason": r.summary["review_by_reason"],
        "original_proposed_now_review_by_reason":
            {k: int(v) for k, v in was[was.adjustment_status != "ADJUSTMENT_PROPOSED"].review_reason.value_counts().items()},
        "data_flag_rows": r.summary["data_flag_rows"],
        "data_flag_sections": r.summary["data_flag_sections"],
        "data_flag_rows_by_source": {k: int(v) for k, v in fixed.weight_source.value_counts().items()},
        "data_flag_mean_abs_diff": round(float((fixed.corrected_score - fixed.score).abs().mean()), 3) if len(fixed) else None,
        "data_flag_in_shifted_sections": int(fixed.section_status.eq("ADJUSTMENT_PROPOSED").sum()),
        "threshold_exceptions": r.summary["threshold_exceptions"],
        "boundary_clipped": r.summary["boundary_clipped"],
        "proposed_max_distance_error_max": float(now.max_distance_error.fillna(0).max()) if len(now) else 0.0,
        "proposed_order_preserved_all": bool(now.order_preserved.dropna().all()),
        "students_tci_changed": int((st.delta_tci.abs() > 1e-12).sum()),
        "students_with_shifted_row": int(len(shifted_students)),
        "students_tci_changed_without_shifted_row": int(len(changed - shifted_students)),
        "students_with_flag_only": int(len(flag_students - shifted_students)),
        "students_flag_only_tci_changed": int(len((flag_students - shifted_students) & changed)),
        "pass_status_flips": int(((nz.score >= p) != (nz.adjusted_score >= p)).sum()),
        "main_cause_all": {k: int(v) for k, v in s.main_cause.value_counts().items()},
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "phase3b_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["section", "anomaly_label", "anomaly_label_orig", "adjustment_status_orig", "adjustment_status",
            "eb_shift", "applied_shift", "shift_from_exam", "shift_from_continuous", "shift_from_attendance",
            "class_part", "class_exam", "class_continuous", "class_attendance", "class_structure",
            "class_off_formula", "explain_coverage", "main_cause", "review_reason", "data_corrections", "weight_source"]
    s[cols].to_csv(ROOT / "reports" / "phase3b_sections.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(out, ensure_ascii=False, indent=1))


main()
