"""Aggregate-only check of Phases 3-4 on a grades CSV (SPEC_XAI Phase 3/4).

Runs the full pipeline locally and writes counts to reports/phase34_summary.json:
sections by label / adjustment status / main_cause, guardrail counts, conservation checks.
Usage: python scripts/phase34_report.py path/to/grades.csv
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.pipeline import analyze


def main():
    r = analyze(Path(sys.argv[1]).read_bytes())
    s, g = r.sections, r.grades
    prop = s[s.adjustment_status == "ADJUSTMENT_PROPOSED"]
    p = r.summary["settings"]["pass_threshold"]
    adj = g[g.score > 0]
    out = {
        "label_counts": r.summary["label_counts"],
        "adjustment_status": {k: int(v) for k, v in s.adjustment_status.value_counts().items()},
        "xai_causes_non_normal": r.summary["xai_causes"],
        "proposed_by_cause": {k: int(v) for k, v in prop.main_cause.value_counts().items()},
        "blocked_by_cause_condition": int(s.adjustment_note.str.startswith("Nguyên nhân chính không phải").sum()),
        "threshold_exceptions": r.summary["threshold_exceptions"],
        "boundary_clipped": r.summary["boundary_clipped"],
        "proposed_max_distance_error_max": float(prop.max_distance_error.fillna(0).max()) if len(prop) else 0.0,
        "proposed_order_preserved_all": bool(prop.order_preserved.fillna(True).all()),
        "pass_status_flips": int(((adj.score >= p) != (adj.adjusted_score >= p)).sum()),
        "adjusted_records": r.summary["proposed_grades"],
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "phase34_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


main()
