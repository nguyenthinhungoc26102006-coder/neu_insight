"""XAI for the expected grade (SPEC_XAI Phase 1): SHAP values grouped into readable factors.

For each forecast year Y the selected model is rebuilt exactly as in modeling.py (same
features, same training rows = years before Y, same parameters), then explained:
- Ridge: exact linear SHAP, phi = (Xt - mean(Xt_train)) * coef on the preprocessed features,
  one-hot / indicator columns summed back to their source variable;
- CatBoost: the model's own TreeSHAP (get_feature_importance type="ShapValues").
shap_calibration = the Phase 1c offset (year x history status), added after the model.
shap_baseline = expected - sum(shap_*): the intercept/average prediction plus any [0,10]
clipping, so baseline + factors always equals `expected`.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .modeling import CAT, NUM, _feature_table, _ridge, _catboost, _split

SHAP_GROUPS = {
    "ability": ["prior_mean", "prior_std", "prior_group_mean"],
    "experience": ["prior_count", "prior_group_count", "prior_credits", "is_new_student",
                   "is_censored_history"],
    "course": ["course", "group", "credits", "ep", "project"],
    "cohort": ["cohort", "faculty"],
    "time": ["year_start", "semester"],
}
# Vietnamese labels for user-facing explanations (Phase 2).
SHAP_GROUP_LABELS = {"ability": "Năng lực nền", "experience": "Kinh nghiệm học tập",
                     "course": "Đặc điểm học phần", "cohort": "Khóa/khoa", "time": "Thời gian",
                     "calibration": "Hiệu chỉnh theo năm và nhóm SV", "baseline": "Mức nền"}
# `calibration` is not a model feature: it is the Phase 1c offset added to the model output.
SHAP_COLUMNS = [f"shap_{g}" for g in SHAP_GROUPS] + ["shap_calibration", "shap_baseline"]
_VAR_TO_GROUP = {v: g for g, vs in SHAP_GROUPS.items() for v in vs}
assert set(CAT + NUM) <= set(_VAR_TO_GROUP), "every model feature needs a SHAP group"
_INDICATOR = "missingindicator_"


def group_of(variable: str) -> str:
    """SHAP group of a model variable; every missing indicator (Phase 0) joins `experience`."""
    return "experience" if variable.startswith(_INDICATOR) else _VAR_TO_GROUP[variable]


def _source_variable(name: str) -> str:
    """Map a ColumnTransformer output name back to the model variable it came from."""
    kind, _, rest = name.partition("__")
    if kind == "cat":
        # Longest match, so a category value never decides the variable.
        matches = [v for v in CAT if rest.startswith(v + "_")]
        if matches:
            return max(matches, key=len)
    elif kind == "num":
        return rest
    raise ValueError(f"Không xác định được biến gốc của đặc trưng '{name}'")


def _dense(m):
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def _ridge_shap(x_train, y_train, x_test):
    model = _ridge().fit(x_train, y_train)
    pre, reg = model.named_steps["features"], model.named_steps["reg"]
    xt_test = _dense(pre.transform(x_test))
    mu = _dense(pre.transform(x_train)).mean(axis=0)
    phi = (xt_test - mu) * reg.coef_
    variables = [_source_variable(n) for n in pre.get_feature_names_out()]
    return phi, variables, model.predict(x_test)


def _catboost_shap(x_train, y_train, x_test):
    from catboost import Pool
    model = _catboost()
    model.fit(x_train, y_train, cat_features=CAT)
    values = model.get_feature_importance(Pool(x_test, cat_features=CAT), type="ShapValues")
    return values[:, :-1], list(x_test.columns), model.predict(x_test)


def explain_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Add shap_<group> and shap_baseline to every row that has `expected`.

    df is the output of modeling.out_of_time_predictions. A refit-vs-original check is
    stored in out.attrs["shap"] (max |refit prediction - expected| per year).
    """
    out = df.copy()
    for col in SHAP_COLUMNS:
        out[col] = np.nan
    x = _feature_table(out)
    checks = []
    has_expected = out.expected.notna() & out.year_start.notna()
    for year in sorted(out.loc[has_expected, "year_start"].astype(int).unique()):
        training, testing = _split(out, year)
        rows = testing & has_expected
        names = out.loc[rows, "model_name"].unique()
        if len(names) != 1 or names[0] not in ("RIDGE", "CATBOOST"):
            raise ValueError(f"Năm {year}: không xác định được mô hình đã chọn ({list(names)})")
        explain = _catboost_shap if names[0] == "CATBOOST" else _ridge_shap
        phi, variables, raw = explain(x.loc[training], out.loc[training, "score"], x.loc[rows])
        expected = out.loc[rows, "expected"].to_numpy(dtype=float)
        raw_expected = out.loc[rows, "expected_raw"].to_numpy(dtype=float) if "expected_raw" in out else expected
        offset = out.loc[rows, "calib_offset"].fillna(0).to_numpy(dtype=float) if "calib_offset" in out else np.zeros(len(expected))
        groups = np.array([group_of(v) for v in variables])
        total = np.zeros(len(expected))
        for g in SHAP_GROUPS:
            part = phi[:, groups == g].sum(axis=1)
            out.loc[rows, f"shap_{g}"] = part
            total += part
        out.loc[rows, "shap_calibration"] = offset
        out.loc[rows, "shap_baseline"] = expected - total - offset
        checks.append({"year": int(year), "model": names[0], "rows": int(rows.sum()),
                       "max_refit_error": float(np.max(np.abs(np.clip(raw, 0, 10) - raw_expected)))})
    out.attrs["shap"] = checks
    return out


# ---------------------------------------------------------------------------------------------
# Phase 2: decomposition of a section's gap to its reference group.
#
#   gap          = mean(score)_s - mean(score)_g
#   ability_part = mean(expected)_s - mean(expected)_g = sum over SHAP groups of ability_<group>
#   class_part   = gap - ability_part
#                = sum_k class_<k> + class_structure + class_off_formula
# The reference value of every statistic is the plain average over the peer sections of their
# section-level means, so every part adds up exactly.
# ---------------------------------------------------------------------------------------------
from .config import SETTINGS, Settings
from .engine import COMPONENTS, is_project
from .modeling import calibrate_bias
from .detection import ReferenceIndex

COMPONENT_LABELS = {"attendance": "CC", "continuous": "KTTX", "exam": "Thi"}
ABILITY_GROUPS = list(SHAP_GROUPS) + ["calibration", "baseline"]
CLASS_PARTS = [f"class_{k}" for k in COMPONENTS] + ["class_structure", "class_off_formula"]
DECOMPOSITION_COLUMNS = (["explain_status", "explain_peers", "gap", "ability_part", "class_part"]
                         + [f"ability_{g}" for g in ABILITY_GROUPS] + CLASS_PARTS
                         + ["n_formula_mismatch", "main_cause", "recommended_action", "xai_explanation"])
_CAUSE_LABELS = {"exam": "THI", "continuous": "KTTX", "attendance": "CC",
                 "structure": "cơ cấu trọng số", "off_formula": "phần ngoài công thức"}
_RECOMMEND = {
    "exam": "Đề xuất: rà soát đề thi/hình thức thi và đáp án.",
    "continuous": "Đề xuất: rà soát tiêu chí chấm quá trình của giảng viên.",
    "attendance": "Đề xuất: rà soát cách tính điểm chuyên cần; chỉ rà soát, không hiệu chỉnh.",
    "off_formula": ("Đề xuất: kiểm tra cách tổng hợp điểm HP từ điểm thành phần "
                    "(điểm HP lệch khỏi công thức trọng số); chỉ rà soát, không hiệu chỉnh."),
    "structure": ("Chênh lệch chủ yếu do khác cơ cấu trọng số so với lớp tham chiếu; "
                  "không phải lỗi chấm, không hiệu chỉnh."),
    "ABILITY": "Chênh lệch chủ yếu do đặc điểm sinh viên; không đề xuất hiệu chỉnh.",
    "NONE": "Không có chênh lệch đáng kể so với nhóm tham chiếu.",
    "NO_MODEL": "Chưa đủ dự báo để tách phần do sinh viên; chỉ rà soát.",
    "NO_REFERENCE": "Không đủ lớp tham chiếu để phân rã chênh lệch.",
    "CLASS_UNSPLIT": "Đề xuất: rà soát điểm của lớp; không tách được theo thành phần.",
}


def component_predictions(df: pd.DataFrame, config: Settings = SETTINGS) -> pd.DataFrame:
    """exp_<k> and resid_<k> = comp - exp_<k> for k in CC/KTTX/Thi.

    Each component gets a Ridge model built exactly like the HP model: same features, year Y
    trained only on years < Y (rows where the component exists), at least
    `component_min_train` training rows, then the same Phase 1c (year x history status)
    leave-one-class-out offset, so component residuals and class_part share the same level.
    """
    out = df.copy()
    x = _feature_table(out)
    has_year = out.year_start.notna()
    years = sorted(out.loc[has_year, "year_start"].astype(int).unique())
    for k in COMPONENTS:
        raw = pd.Series(np.nan, index=out.index)
        present = out[k].notna() & has_year
        for year in years:
            training = present & (out.year_start < year)
            testing = present & (out.year_start == year)
            if training.sum() < config.component_min_train or not testing.any():
                continue
            model = _ridge().fit(x.loc[training], out.loc[training, k])
            raw[testing] = np.clip(model.predict(x.loc[testing]), 0, 10)
        tmp = pd.DataFrame({"section": out.section, "year_start": out.year_start,
                            "history_status": out.get("history_status"),
                            "expected": raw, "score": out[k]})
        out[f"exp_{k}"] = calibrate_bias(tmp, config)["expected"]
        out[f"resid_{k}"] = out[k] - out[f"exp_{k}"]
    return out


def _section_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Section-level means for the model (score & expected) and raw (score) row sets."""
    scored = df[df.score.notna()]
    model = scored[scored.expected.notna()]
    comp0 = {f"c0_{k}": scored[k].fillna(0) for k in COMPONENTS}   # blank component = 0
    raw = scored.assign(**comp0).groupby("section", observed=True).agg(
        n_raw=("score", "size"), score_raw=("score", "mean"),
        **{f"comp_raw_{k}": (f"c0_{k}", "mean") for k in COMPONENTS})
    agg = {"n_model": ("score", "size"), "score_model": ("score", "mean"),
           "exp_model": ("expected", "mean"),
           **{f"shap_{g}": (f"shap_{g}", "mean") for g in ABILITY_GROUPS},
           **{f"resid_{k}": (f"resid_{k}", "mean") for k in COMPONENTS}}
    m = model.assign(**{f"c0_{k}": model[k].fillna(0) for k in COMPONENTS})
    agg.update({f"comp_model_{k}": (f"c0_{k}", "mean") for k in COMPONENTS})
    stats = raw.join(m.groupby("section", observed=True).agg(**agg), how="left")
    stats["n_model"] = stats.n_model.fillna(0).astype(int)
    return stats


def _fmt(v: float) -> str:
    return f"{v:+.2f}".replace(".", ",")


def _sentence(r: dict, s: pd.Series, project: bool) -> str:
    if r["explain_status"] == "NO_REFERENCE":
        return _RECOMMEND["NO_REFERENCE"]
    parts = [f"Lớp lệch {_fmt(r['gap'])} điểm so với TB nhóm tham chiếu."]
    if np.isfinite(r["ability_part"]):
        parts.append(f"Trong đó {_fmt(r['ability_part'])} do bản thân SV và {_fmt(r['class_part'])} do lớp.")
        factors = {g: r[f"ability_{g}"] for g in list(SHAP_GROUPS) + ["calibration"]
                   if np.isfinite(r[f"ability_{g}"])}
        if factors:
            top = max(factors, key=lambda g: abs(factors[g]))
            parts.append(f"Yếu tố SV lớn nhất: {SHAP_GROUP_LABELS[top]} {_fmt(factors[top])}.")
    else:
        parts.append("Chưa đủ dự báo để tách phần do bản thân SV; toàn bộ chênh lệch tính cho lớp.")
    if np.isfinite(r["class_off_formula"]):
        items = [f"{COMPONENT_LABELS[k]} {_fmt(r[f'class_{k}'])}" for k in ("exam", "continuous", "attendance")]
        if s.get("peer_scheme_mixed"):
            items.append(f"khác cơ cấu trọng số {_fmt(r['class_structure'])}")
        items.append(f"ngoài công thức {_fmt(r['class_off_formula'])}")
        parts.append("Phần do lớp: " + "; ".join(items) + ".")
    elif project:
        parts.append("Đồ án/thực tập/khóa luận chấm theo từng SV: không tách theo thành phần.")
    else:
        parts.append("Lớp thiếu cơ cấu trọng số: không tách theo thành phần.")
    cause = r["main_cause"]
    if cause in _CAUSE_LABELS:
        parts.append(f"Lệch chủ yếu ở {_CAUSE_LABELS[cause]}.")
    if project and r["recommended_action"] == "REVIEW_ONLY" and cause not in ("NONE", "ABILITY"):
        parts.append("Đề xuất: rà soát cách chấm của giảng viên hướng dẫn; chỉ rà soát, không hiệu chỉnh.")
    else:
        parts.append(_RECOMMEND.get(cause, ""))
    return " ".join(p for p in parts if p)


def _cause_and_action(r: dict, label: str, splittable: bool, project: bool, missing: bool,
                      config: Settings) -> tuple[str, str]:
    if r["explain_status"] == "NO_REFERENCE":
        cause = "NO_REFERENCE"
    elif abs(r["gap"]) < config.explain_min_gap:
        cause = "NONE"
    elif np.isfinite(r["ability_part"]) and (abs(r["class_part"]) < config.explain_min_gap or
            abs(r["ability_part"]) >= config.explain_ability_ratio * abs(r["class_part"])):
        cause = "ABILITY"
    elif not splittable:
        cause = "NO_MODEL" if r["explain_status"] == "RAW_COMPONENTS_ONLY" and label != "NORMAL" else "CLASS_UNSPLIT"
    else:
        candidates = {"exam": r["class_exam"], "continuous": r["class_continuous"],
                      "attendance": r["class_attendance"], "structure": r["class_structure"],
                      "off_formula": r["class_off_formula"]}
        cause = max(candidates, key=lambda c: abs(candidates[c]))
        if r["explain_status"] == "RAW_COMPONENTS_ONLY" and label != "NORMAL" and cause != "off_formula":
            cause = "NO_MODEL"
    if project or missing:
        action = "REVIEW_ONLY"
    elif cause in ("ABILITY", "NONE", "NO_REFERENCE"):
        action = "NO_ADJUSTMENT"
    elif cause in ("exam", "continuous"):
        action = "ADJUST_ALLOWED"
    else:
        action = "REVIEW_ONLY"
    return cause, action


def decompose_sections(df: pd.DataFrame, sections: pd.DataFrame,
                       config: Settings = SETTINGS) -> pd.DataFrame:
    """Add the Phase 2 decomposition columns to `sections` (output of detect_sections).

    df must carry shap_* (explain_predictions) and resid_<k> (component_predictions).
    """
    stats = _section_stats(df)
    index = ReferenceIndex(sections)
    nan = float("nan")
    tol = config.weight_match_tolerance
    scored = df[df.score.notna()]
    by_id = sections.set_index("section")
    w_cols = [f"w_{k}" for k in COMPONENTS]
    w_rows = scored[w_cols].to_numpy(dtype=float) if set(w_cols) <= set(scored.columns) else None
    if w_rows is not None:
        formula = (scored[list(COMPONENTS)].fillna(0).to_numpy() * w_rows).sum(axis=1)
        off = pd.Series((np.abs(scored.score.to_numpy() - formula) > tol + 1e-9).astype(float), index=scored.index)
        off[np.isnan(w_rows).any(axis=1)] = np.nan
        mismatches = off.groupby(scored.section, observed=True).sum(min_count=1)
    else:
        mismatches = pd.Series(dtype=float)
    records = []
    for _, s in sections.iterrows():
        sec = s.section
        r = {c: nan for c in DECOMPOSITION_COLUMNS}
        r["n_formula_mismatch"] = mismatches.get(sec, nan)
        peers, _, _ = index.lookup(s)
        peer_ids = [p for p in (peers.section if len(peers) else []) if p in stats.index]
        st = stats.loc[sec] if sec in stats.index else None
        g = stats.loc[peer_ids]
        g_model = g[g.n_model > 0]
        if st is None or len(g) < 2:
            r["explain_status"], r["explain_peers"] = "NO_REFERENCE", len(g)
            mode = None
        elif st.n_model >= config.min_predicted_rows and len(g_model) >= 2:
            mode, ref = "MODEL_DECOMPOSITION", g_model
        else:
            mode, ref = "RAW_COMPONENTS_ONLY", g
        project = bool(is_project(pd.Series([s.get("project", "")])).iloc[0])
        missing = s.get("weight_source") == "MISSING" or not isinstance(s.get("weight_scheme"), str)
        splittable = (not project and not missing
                      and s.get("weight_source") in config.decomposition_weight_sources)
        if mode:
            r["explain_status"], r["explain_peers"] = mode, len(ref)
            w_s = np.array([s.get(f"w_{k}", nan) for k in COMPONENTS], dtype=float)
            w_g = (by_id.reindex(ref.index)[w_cols].mean().to_numpy(dtype=float)
                   if set(w_cols) <= set(by_id.columns) else np.full(3, nan))
            if mode == "MODEL_DECOMPOSITION":
                r["gap"] = st.score_model - ref.score_model.mean()
                r["ability_part"] = st.exp_model - ref.exp_model.mean()
                for gname in ABILITY_GROUPS:
                    r[f"ability_{gname}"] = st[f"shap_{gname}"] - ref[f"shap_{gname}"].mean()
                comp_g = np.array([ref[f"comp_model_{k}"].mean() for k in COMPONENTS])
            else:
                r["gap"] = st.score_raw - ref.score_raw.mean()
                comp_g = np.array([ref[f"comp_raw_{k}"].mean() for k in COMPONENTS])
            r["class_part"] = r["gap"] - (r["ability_part"] if mode == "MODEL_DECOMPOSITION" else 0.0)
            if splittable:
                for i, k in enumerate(COMPONENTS):
                    if w_s[i] == 0:
                        diff = 0.0
                    elif mode == "MODEL_DECOMPOSITION":
                        diff = st[f"resid_{k}"] - ref[f"resid_{k}"].mean()   # NaN-skipping peer mean
                    else:
                        diff = st[f"comp_raw_{k}"] - ref[f"comp_raw_{k}"].mean()
                    # A component without a usable model/value is left to off_formula.
                    r[f"class_{k}"] = float(w_s[i] * diff) if np.isfinite(diff) else 0.0
                mixed = bool(s.get("peer_scheme_mixed")) and np.isfinite(w_g).all()
                r["class_structure"] = float(np.sum((w_s - w_g) * comp_g)) if mixed else 0.0
                r["class_off_formula"] = (r["class_part"] - sum(r[f"class_{k}"] for k in COMPONENTS)
                                          - r["class_structure"])
        r["main_cause"], r["recommended_action"] = _cause_and_action(
            r, s.get("anomaly_label", "NORMAL"), splittable, project, missing, config)
        r["xai_explanation"] = _sentence(r, s, project)
        records.append(r)
    out = sections.copy()
    for c in DECOMPOSITION_COLUMNS:
        out[c] = [rec[c] for rec in records]
    return out


def explain(df: pd.DataFrame, sections: pd.DataFrame, config: Settings = SETTINGS
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phase 1 + 2: row-level SHAP and component residuals, then section decomposition."""
    rows = component_predictions(explain_predictions(df), config)
    return rows, decompose_sections(rows, sections, config)
