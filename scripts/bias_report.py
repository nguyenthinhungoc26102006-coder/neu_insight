"""MAE and bias of the selected out-of-time model by year x history status (SPEC_XAI Phase 1b).

Runs locally and writes the detailed table to reports/bias_by_year.csv; nothing leaves the machine.
Example: python scripts/bias_report.py demo=sample/demo_synthetic.csv real=path/to/grades.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import SETTINGS
from app.engine import read_grade_csv, clean_grades, add_prior_features, add_history_status, add_weights
from app.modeling import out_of_time_predictions


def bias_table(csv_bytes: bytes, label: str) -> pd.DataFrame:
    d, _ = clean_grades(read_grade_csv(csv_bytes))
    d, _ = add_weights(d, SETTINGS)
    d = add_history_status(add_prior_features(d), SETTINGS.cohort_entry_offset)
    p, _ = out_of_time_predictions(d)
    v = p[p.score.notna() & p.expected.notna()].copy()
    v["abs_error"] = (v.score - v.expected).abs()
    v["residual"] = v.score - v.expected
    parts = [v.groupby(["year_start", "history_status"]),
             v.assign(history_status="ALL").groupby(["year_start", "history_status"])]
    rows = pd.concat([g.agg(n=("abs_error", "size"), mae=("abs_error", "mean"), bias=("residual", "mean"))
                      for g in parts]).reset_index().rename(columns={"year_start": "year"})
    rows.insert(0, "dataset", label)
    return rows.sort_values(["year", "history_status"]).round(4)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: bias_report.py label=path [label=path ...]")
    tables = []
    for arg in sys.argv[1:]:
        label, _, path = arg.partition("=")
        tables.append(bias_table(Path(path).read_bytes(), label))
    out = pd.concat(tables, ignore_index=True)
    target = ROOT / "reports"
    target.mkdir(exist_ok=True)
    out.to_csv(target / "bias_by_year.csv", index=False)
    print(f"Wrote {target / 'bias_by_year.csv'} ({len(out)} rows)")


if __name__ == "__main__":
    main()
