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
