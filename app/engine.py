"""Input cleaning and time-safe features from the files supplied by the organisers."""
from __future__ import annotations
import io
import numpy as np
import pandas as pd

REQUIRED = ["Năm học", "Học kỳ", "Mã môn", "Nhóm môn", "Số TC",
            "Là đồ án/thực tập/khóa luận", "Lớp mang mã EP", "Mã lớp học phần",
            "Mã SV", "Khóa SV", "Khoa của SV", "CC", "KTTX (TB)",
            "Thi", "Điểm HP (thang 10)"]
SCORE_COLS = ["CC", "KTTX (TB)", "Thi", "Điểm HP (thang 10)"]
CATEGORIES = ["course", "group", "faculty", "cohort", "ep", "project"]


def read_grade_csv(data: bytes) -> pd.DataFrame:
    try:
        frame = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        frame = pd.read_csv(io.BytesIO(data), encoding="cp1258", low_memory=False)
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError("Thiếu các cột BTC bắt buộc: " + ", ".join(missing))
    if len(frame) > 1_000_000:
        raise ValueError("Giới hạn mỗi lần phân tích là 1.000.000 bản ghi.")
    return frame


def clean_grades(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    df = df.rename(columns={
        "Năm học":"year", "Học kỳ":"semester", "Mã môn":"course",
        "Nhóm môn":"group", "Số TC":"credits",
        "Là đồ án/thực tập/khóa luận":"project", "Lớp mang mã EP":"ep",
        "Mã lớp học phần":"section", "Mã SV":"student", "Khóa SV":"cohort",
        "Khoa của SV":"faculty", "CC":"attendance", "KTTX (TB)":"continuous",
        "Thi":"exam", "Điểm HP (thang 10)":"score"
    })
    original_count = len(df)
    for col in ["year","course","group","section","student","cohort","faculty","ep","project"]:
        df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip()
        df.loc[df[col].isin(["", "nan", "None"]), col] = "UNKNOWN"
    for col in ["attendance", "continuous", "exam", "score", "credits", "semester"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    invalid_scores = {}
    for col in SCORE_COLS:
        mapped = {"CC":"attendance", "KTTX (TB)":"continuous", "Thi":"exam", "Điểm HP (thang 10)":"score"}[col]
        invalid = df[mapped].notna() & ~df[mapped].between(0,10)
        invalid_scores[mapped] = int(invalid.sum())
        df.loc[invalid,mapped] = np.nan
    # Historical term key, no same-semester information in prior features.
    yr = df["year"].str.extract(r"^(\d{4})")[0]
    df["year_start"] = pd.to_numeric(yr,errors="coerce")
    df["semester"] = df["semester"].fillna(0).astype(int)
    df["term"] = df["year_start"].fillna(-1).astype(int)*10 + df["semester"]
    df["credits"] = df["credits"].fillna(0).clip(lower=0,upper=30)
    # Duplicates refer to same student in the same section; never count twice.
    duplic = int(df.duplicated(["student","section"]).sum())
    df = df.drop_duplicates(["student","section"],keep="first").reset_index(drop=True)
    missing_key = (df["student"]=="UNKNOWN")|(df["section"]=="UNKNOWN")
    bad_keys = int(missing_key.sum())
    df = df[~missing_key].copy().reset_index(drop=True)
    # Only claim valid score rows for analysis. Keep score missing for quality reporting.
    for c in CATEGORIES:
        df[c] = df[c].astype(str).fillna("UNKNOWN")
    summary = {
        "raw_rows":original_count, "rows":len(df), "duplicate_rows_removed":duplic,
        "missing_id_rows_removed":bad_keys, "valid_grade_rows":int(df.score.notna().sum()),
        "missing_grade_rows":int(df.score.isna().sum()), "invalid_grade_cells":invalid_scores,
        "missing_components":{c:int(df[c].isna().sum()) for c in ["attendance","continuous","exam"]},
        "course_count":int(df.course.nunique()), "section_count":int(df.section.nunique()),
        "student_count":int(df.student.nunique()), "years":sorted(df.year.unique().tolist())
    }
    return df,summary


def add_prior_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strict semester-before-only history, does not use the current class or future grades."""
    out = df.copy()
    for col in ["prior_count", "prior_mean", "prior_std", "prior_group_mean", "prior_group_count", "prior_credits"]:
        out[col] = np.nan if col in ("prior_mean","prior_std","prior_group_mean") else 0.0
    # Iterate over times; commit current grades to memory only AFTER features are generated.
    history: dict[str,list] = {}
    group_history: dict[tuple,list] = {}
    for term in sorted(out.term.unique()):
        ids = out.index[out.term==term]
        # Fast lookup of prior state; one iteration per unique term, no cross-student leaks.
        sub = out.loc[ids,["student","group"]]
        out.loc[ids,"prior_count"] = [len(history.get(s,[])) for s in sub.student]
        out.loc[ids,"prior_mean"] = [np.mean(history[s]) if history.get(s) else np.nan for s in sub.student]
        out.loc[ids,"prior_std"] = [np.std(history[s],ddof=1) if len(history.get(s,[]))>1 else np.nan for s in sub.student]
        out.loc[ids,"prior_group_count"] = [len(group_history.get((s,g),[])) for s,g in zip(sub.student,sub.group)]
        out.loc[ids,"prior_group_mean"] = [np.mean(group_history[(s,g)]) if group_history.get((s,g)) else np.nan for s,g in zip(sub.student,sub.group)]
        # Aggregate credits through a separate accumulator, prior terms only.
        for row in out.loc[ids,["student","group","score"]].itertuples(index=False):
            if pd.notna(row.score):
                history.setdefault(row.student,[]).append(float(row.score))
                group_history.setdefault((row.student,row.group),[]).append(float(row.score))
    # Independent cumulative credit calculation, excludes current term and future terms.
    temp = out[out.score.notna()][["student","term","credits"]].groupby(["student","term"],as_index=False).credits.sum()
    temp = temp.sort_values(["student","term"])
    temp["prev_credits"] = temp.groupby("student").credits.cumsum() - temp.credits
    # For no-score terms, merge_asof would be needed; use explicit lookup by prior-term index.
    lookup = {}
    for st, part in temp.groupby("student",sort=False):
        lookup[st] = (part.term.to_numpy(),part.credits.cumsum().to_numpy())
    prior_credits=[]
    for st,tm in zip(out.student,out.term):
        z=lookup.get(st)
        if z is None: prior_credits.append(0.0);continue
        loc=np.searchsorted(z[0],tm,side="left")-1
        prior_credits.append(float(z[1][loc]) if loc>=0 else 0.0)
    out["prior_credits"] = prior_credits
    return out


WEIGHT_COL = "Cơ cấu trọng số suy ra (CC/KTTX/Thi, %)"
COMPONENTS = ["attendance", "continuous", "exam"]
WEIGHT_SOURCES = ["DECLARED", "COURSE_TERM_FILLED", "SINGLE_SCORE", "VERIFIED_MATCH", "MISSING"]
_PROJECT_YES = {"có", "co", "yes", "true", "1", "x"}


def is_project(values: pd.Series) -> pd.Series:
    """'Là đồ án/thực tập/khóa luận' flag as boolean."""
    return values.astype(str).str.strip().str.lower().isin(_PROJECT_YES)


def normalize_scheme(text) -> str | None:
    """'10/20/70' (CC/KTTX/Thi, %) -> canonical '10/20/70', rescaled to sum 100; None if invalid."""
    if not isinstance(text, str):
        return None
    parts = text.replace(",", ".").replace(" ", "").split("/")
    try:
        vals = np.array([float(p) for p in parts], dtype=float)
    except ValueError:
        return None
    if len(vals) != 3 or (vals < 0).any() or vals.sum() <= 0:
        return None
    vals = vals / vals.sum() * 100
    return "/".join(f"{round(v, 2):g}" for v in vals)


def scheme_weights(scheme: str) -> np.ndarray:
    return np.array([float(p) for p in scheme.split("/")]) / 100.0


def _mismatch_rate(part: pd.DataFrame, scheme: str, tol: float) -> float:
    """Share of graded rows with |HP - sum(w*comp)| > tol; a blank component counts as 0."""
    if not len(part):
        return np.nan
    w = scheme_weights(scheme)
    formula = part[COMPONENTS].fillna(0).to_numpy() @ w
    return float((np.abs(part["score"].to_numpy() - formula) > tol + 1e-9).mean())


def add_weights(df: pd.DataFrame, config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Class-level weight scheme from the BTC column (Phase 1b); never a free estimate.

    Order for a class with a blank cell: same course+year+semester single declared scheme
    (COURSE_TERM_FILLED, must pass the match check) -> single-score class (SINGLE_SCORE)
    -> best declared scheme of the same academic year (VERIFIED_MATCH) -> MISSING.
    Returns the rows with w_attendance/w_continuous/w_exam, weight_scheme, weight_source,
    weight_match_rate, weight_scheme_count, and a per-class audit table.
    """
    out = df.copy()
    declared = (out[WEIGHT_COL].map(normalize_scheme) if WEIGHT_COL in out
                else pd.Series(None, index=out.index, dtype=object))
    out["_declared"] = declared
    tol, max_rate = config.weight_match_tolerance, config.weight_max_mismatch_rate
    verified = config.weight_inference == "verified"
    graded = out[out.score.notna()]
    graded_by_section = {s: p for s, p in graded.groupby("section", sort=False)}
    info = out.groupby("section", sort=False).agg(
        year=("year", "first"), semester=("semester", "first"), course=("course", "first"),
        project=("project", "first"), weight_scheme_count=("_declared", "nunique"),
        declared=("_declared", lambda x: x.mode().iloc[0] if x.notna().any() else None))
    known = info[info.declared.notna()]
    course_term = known.groupby(["course", "year", "semester"]).declared.unique().to_dict()
    year_schemes = known.groupby("year").declared.unique().to_dict()
    empty = graded.iloc[:0]
    schemes, sources = [], []
    for sec, r in info.iterrows():
        part = graded_by_section.get(sec, empty)
        scheme, source = None, "MISSING"
        if r.declared is not None:
            scheme, source = r.declared, "DECLARED"
        else:
            options = course_term.get((r.course, r.year, r.semester), [])
            if len(options) == 1 and _mismatch_rate(part, options[0], tol) <= max_rate:
                scheme, source = options[0], "COURSE_TERM_FILLED"
            elif verified and len(part):
                present = {c: part[c].notna().any() for c in COMPONENTS}
                single = [c for c in ("exam", "attendance") if present[c] and sum(present.values()) == 1]
                if single:
                    c = single[0]
                    hit = ((part.score - part[c]).abs() <= config.single_score_tolerance + 1e-9).mean()
                    if hit >= config.single_score_min_match:
                        scheme, source = ("0/0/100" if c == "exam" else "100/0/0"), "SINGLE_SCORE"
                elif all(present.values()):
                    rates = {s: _mismatch_rate(part, s, tol) for s in year_schemes.get(r.year, [])}
                    if rates:
                        best = min(rates, key=lambda s: (rates[s], s))
                        if rates[best] <= max_rate:
                            scheme, source = best, "VERIFIED_MATCH"
        schemes.append(scheme)
        sources.append(source)
    info["weight_scheme"] = schemes
    info["weight_source"] = sources
    info["weight_match_rate"] = [
        1 - _mismatch_rate(graded_by_section.get(s, empty), sc, tol) if sc else np.nan
        for s, sc in zip(info.index, info.weight_scheme)]
    for col in ["weight_scheme", "weight_source", "weight_match_rate", "weight_scheme_count"]:
        out[col] = out.section.map(info[col])
    # Rows keep their own declared scheme (relevant only if a class mixes schemes).
    row_scheme = out["_declared"].where(out["_declared"].notna(), out["weight_scheme"])
    w = np.full((len(out), 3), np.nan)
    ok = row_scheme.notna().to_numpy()
    if ok.any():
        w[ok] = np.vstack([scheme_weights(s) for s in row_scheme[ok]])
    for i, c in enumerate(COMPONENTS):
        out[f"w_{c}"] = w[:, i]
    audit = info.reset_index()[["section", "year", "semester", "course", "project", "weight_scheme",
                                "weight_source", "weight_match_rate", "weight_scheme_count"]]
    return out.drop(columns="_declared"), audit


def weight_summary(audit: pd.DataFrame) -> dict:
    return {"sections_by_source": {s: int((audit.weight_source == s).sum()) for s in WEIGHT_SOURCES},
            "sections_with_multiple_schemes": int((audit.weight_scheme_count > 1).sum()),
            "schemes": {str(k): int(v) for k, v in audit.weight_scheme.value_counts().items()}}


HISTORY_STATUSES = ["HAS_HISTORY", "NEW_STUDENT", "CENSORED_HISTORY"]


def _entry_year(cohort: pd.Series, offset: int) -> pd.Series:
    num = cohort.astype(str).str.extract(r"^\s*[Kk]?\s*(\d{1,3})\s*$")[0]
    return pd.to_numeric(num, errors="coerce") + offset


def add_history_status(df: pd.DataFrame, offset: int = 1958) -> pd.DataFrame:
    """Why a row has no prior grades: a genuine new student, or history outside the data.

    Requires add_prior_features first. An unparseable cohort is treated as CENSORED_HISTORY.
    """
    out = df.copy()
    out["entry_year"] = _entry_year(out["cohort"], offset)
    first_year = out["year_start"].min()
    no_prior = out["prior_count"].fillna(0) == 0
    new = no_prior & (out["year_start"] == out["entry_year"])
    out["history_status"] = np.where(~no_prior, "HAS_HISTORY",
                                     np.where(new, "NEW_STUDENT", "CENSORED_HISTORY"))
    out["history_truncated"] = (out["entry_year"] < first_year).fillna(False).astype(bool)
    out["is_new_student"] = (out["history_status"] == "NEW_STUDENT").astype(float)
    out["is_censored_history"] = (out["history_status"] == "CENSORED_HISTORY").astype(float)
    return out


def history_summary(df: pd.DataFrame) -> dict:
    """Counts per history status plus a data check of the cohort -> entry-year rule.

    For every cohort whose computed entry year lies inside the data range, its earliest
    observed year must equal the entry year; mismatches are reported, never corrected.
    """
    first_year = df["year_start"].min()
    known = df[df["entry_year"].notna()]
    earliest = known.groupby("cohort").agg(entry_year=("entry_year", "first"),
                                           first_seen=("year_start", "min"))
    checked = earliest[earliest.entry_year >= first_year]
    bad = checked[checked.entry_year != checked.first_seen]
    return {
        "status_counts": {s: int((df.history_status == s).sum()) for s in HISTORY_STATUSES},
        "history_truncated_rows": int(df.history_truncated.sum()),
        "unparsed_cohort_rows": int(df["entry_year"].isna().sum()),
        "cohort_entry_check": {
            "checked_cohorts": int(len(checked)),
            "mismatches": [{"cohort": str(c), "entry_year": int(r.entry_year),
                            "first_seen": int(r.first_seen)} for c, r in bad.iterrows()],
        },
    }


def read_schedule(data:bytes|None) -> dict:
    if not data:
        return {"available": False, "note":"Không tải thời khóa biểu. Không ghép mã TKB với bảng điểm."}
    df = pd.read_csv(io.BytesIO(data),encoding="utf-8-sig",low_memory=False)
    return {
        "available":True, "rows":int(len(df)),
        "distinct_sections":int(df["Mã LHP"].nunique()) if "Mã LHP" in df else None,
        "schedule_types":{str(k):int(v) for k,v in df["Dạng lịch"].value_counts(dropna=False).items()} if "Dạng lịch" in df else {},
        "note":"Mã HP/Mã LHP trong TKB không trùng Mã môn/Mã lớp trong bảng điểm; chỉ thống kê độc lập."
    }
