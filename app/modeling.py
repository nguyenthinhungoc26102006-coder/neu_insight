"""Prospective out-of-year prediction. No target section appears in model training."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import SETTINGS, Settings
from sklearn.metrics import mean_absolute_error, mean_squared_error
try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

CAT = ["course","group","faculty","cohort","ep","project"]
NUM = ["credits","semester","year_start","prior_count","prior_mean","prior_std",
       "prior_group_mean","prior_group_count","prior_credits",
       "is_new_student","is_censored_history"]
# Class weights (w_*) are deliberately NOT features: tried in Phase 1b, they worsened
# out-of-time MAE in 5 of 6 years because the scheme changes over time.


def _feature_table(df:pd.DataFrame)->pd.DataFrame:
    x=df[CAT+NUM].copy()
    for col in CAT:
        x[col]=x[col].fillna("UNKNOWN").astype(str)
    for col in NUM:
        x[col]=pd.to_numeric(x[col],errors="coerce")
    return x


def _ridge():
    preprocess=ColumnTransformer([
        ("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=3), CAT),
        # Missing history is not a grade of 0: median fill plus explicit missing indicators.
        ("num",Pipeline([("imp",SimpleImputer(strategy="median",add_indicator=True)),
                         ("std",StandardScaler())]),NUM)
    ])
    return Pipeline([("features",preprocess),("reg",Ridge(alpha=30.0,solver="lsqr"))])


def _catboost():
    return CatBoostRegressor(iterations=140,depth=5,learning_rate=0.075,
        l2_leaf_reg=5,loss_function="RMSE",random_seed=2026,
        verbose=False,thread_count=2,allow_writing_files=False)


def _split(out:pd.DataFrame,year:int)->tuple[pd.Series,pd.Series]:
    """Training = scored rows of years before `year`; testing = scored rows of `year`."""
    observed=out.score.notna() & out.year_start.notna()
    return observed & (out.year_start<year), observed & (out.year_start==year)


def calibrate_bias(out:pd.DataFrame,config:Settings=SETTINGS)->pd.DataFrame:
    """Phase 1c: shift `expected` by the mean raw residual of the same (year x history status)
    cell, computed WITHOUT the row's own section (leave-one-class-out), so an injected section
    cannot pull its own offset. Cells with fewer than `bias_offset_min_rows` other rows get 0.
    Keeps the model forecast in `expected_raw`; writes `calib_offset` and the new `expected`."""
    out=out.copy()
    out["expected_raw"]=out["expected"]
    status=out["history_status"] if "history_status" in out else pd.Series("ALL",index=out.index)
    key=pd.DataFrame({"year":out.year_start,"h":status.fillna("CENSORED_HISTORY"),"section":out.section})
    scored=out.expected_raw.notna()&out.score.notna()&out.year_start.notna()
    r=(out.score-out.expected_raw)[scored]
    cell=r.groupby([key.year[scored],key.h[scored]]).agg(["sum","size"])
    sec=r.groupby([key.year[scored],key.h[scored],key.section[scored]]).agg(["sum","size"])
    target=key[out.expected_raw.notna()]
    c=cell.reindex(pd.MultiIndex.from_frame(target[["year","h"]])).fillna(0).to_numpy()
    o=sec.reindex(pd.MultiIndex.from_frame(target[["year","h","section"]])).fillna(0).to_numpy()
    n=c[:,1]-o[:,1]
    with np.errstate(invalid="ignore",divide="ignore"):
        off=np.where(n>=config.bias_offset_min_rows,(c[:,0]-o[:,0])/np.maximum(n,1),0.0)
    out["calib_offset"]=np.nan
    out.loc[target.index,"calib_offset"]=np.clip(off,-config.bias_offset_max,config.bias_offset_max)
    out["expected"]=(out.expected_raw+out.calib_offset).clip(0,10)
    out["residual"]=out.score-out.expected
    return out


def out_of_time_predictions(df:pd.DataFrame,config:Settings=SETTINGS)->tuple[pd.DataFrame,dict]:
    out=df.copy()
    out["pred_ridge"]=np.nan
    out["pred_catboost"]=np.nan
    out["expected"]=np.nan
    out["model_name"]="NOT_AVAILABLE"
    observed=out.score.notna() & out.year_start.notna()
    years=sorted(out.loc[observed,"year_start"].astype(int).unique().tolist())
    x=_feature_table(out)
    results=[]
    accumulated=[]
    for year in years:
        training,testing=_split(out,year)
        if training.sum()<200 or testing.sum()==0:
            results.append({"year":int(year),"train":int(training.sum()),"test":int(testing.sum()),"chosen":"NOT_AVAILABLE"})
            continue
        ridge=_ridge()
        ridge.fit(x.loc[training],out.loc[training,"score"])
        pred_ridge=np.clip(ridge.predict(x.loc[testing]),0,10)
        out.loc[testing,"pred_ridge"]=pred_ridge
        pred_cat=None
        if CatBoostRegressor is not None:
            # CatBoost accepts category strings + numeric NaN. Entire holdout year is excluded.
            model=_catboost()
            model.fit(x.loc[training],out.loc[training,"score"],cat_features=CAT)
            pred_cat=np.clip(model.predict(x.loc[testing]),0,10)
            out.loc[testing,"pred_catboost"]=pred_cat
        # Select from PREVIOUS heldout years only (not from today's labels).
        if not accumulated or pred_cat is None:
            chosen="RIDGE"
        else:
            prior_cat=[a for a in accumulated if a[1] is not None]
            if not prior_cat:
                chosen="RIDGE"
            else:
                ridge_err=np.mean([a[0] for a in prior_cat])
                cat_err=np.mean([a[1] for a in prior_cat])
                chosen="CATBOOST" if cat_err < ridge_err*0.99 else "RIDGE"
        selected=pred_cat if chosen=="CATBOOST" and pred_cat is not None else pred_ridge
        out.loc[testing,"expected"]=selected
        out.loc[testing,"model_name"]=chosen
        actual=out.loc[testing,"score"].to_numpy()
        ridge_mae=float(mean_absolute_error(actual,pred_ridge))
        cat_mae=float(mean_absolute_error(actual,pred_cat)) if pred_cat is not None else None
        accumulated.append((ridge_mae,cat_mae))
        results.append({"year":int(year),"train":int(training.sum()),"test":int(testing.sum()),
            "chosen":chosen,"ridge_mae":round(ridge_mae,4),
            "catboost_mae":round(cat_mae,4) if cat_mae is not None else None,
            "selected_mae":round(float(mean_absolute_error(actual,selected)),4)})
    out=calibrate_bias(out,config)
    valid=out.score.notna() & out.expected.notna()
    raw_mae=float(mean_absolute_error(out.loc[valid,"score"],out.loc[valid,"expected_raw"])) if valid.any() else None
    metrics={"per_year":results,"available":int(valid.sum()),
             "total":int(out.score.notna().sum()),
             "uncalibrated_mae":round(raw_mae,4) if raw_mae is not None else None,
             "selected_mae":round(float(mean_absolute_error(out.loc[valid,"score"],out.loc[valid,"expected"])),4) if valid.any() else None,
             "selected_rmse":round(float(np.sqrt(mean_squared_error(out.loc[valid,"score"],out.loc[valid,"expected"]))),4) if valid.any() else None,
             "caveat":"Dự báo năm Y chỉ dùng điểm những năm trước Y; năm đầu thiếu lịch sử được đánh dấu chưa đủ bằng chứng dự báo."}
    return out,metrics
