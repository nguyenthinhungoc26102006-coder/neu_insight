"""SPEC_XAI Phase 1c: leave-one-class-out bias offset per (year x history status)."""
import numpy as np
import pandas as pd
from app.config import Settings
from app.modeling import calibrate_bias


def _frame(n_sections=12, per=20, bias=0.8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sections):
        for _ in range(per):
            e = rng.uniform(4, 8)
            rows.append({"section": f"S{s}", "year_start": 2022, "history_status": "NEW_STUDENT",
                         "expected": e, "score": e + bias + rng.normal(0, 0.5)})
    return pd.DataFrame(rows)


def test_offset_removes_cell_bias_and_keeps_raw_forecast():
    d = calibrate_bias(_frame(), Settings())
    assert np.allclose(d.expected_raw + d.calib_offset, d.expected)
    assert abs(d.calib_offset.mean() - 0.8) < 0.1
    assert abs((d.score - d.expected).mean()) < 0.05
    assert np.allclose(d.residual, d.score - d.expected)


def test_injected_section_does_not_pull_its_own_offset():
    base = _frame()
    injected = base.copy()
    injected.loc[injected.section == "S0", "score"] += 2.0
    before = calibrate_bias(base, Settings())
    after = calibrate_bias(injected, Settings())
    own = lambda d: d.loc[d.section == "S0", "calib_offset"]
    assert np.allclose(own(before), own(after))          # its offset ignores its own rows
    # So the injected +2.0 stays visible in its residual.
    gain = after.loc[after.section == "S0", "residual"].mean() - before.loc[before.section == "S0", "residual"].mean()
    assert abs(gain - 2.0) < 1e-9


def test_small_cells_get_no_offset_and_offset_is_capped():
    small = calibrate_bias(_frame(n_sections=4, per=20), Settings())   # 60 other rows < 100
    assert (small.calib_offset == 0).all()
    capped = calibrate_bias(_frame(bias=5.0), Settings(bias_offset_max=3.0))
    assert np.isclose(capped.calib_offset.max(), 3.0)


def test_rows_without_score_get_the_cell_offset_and_no_forecast_gets_none():
    d = _frame()
    d.loc[0, "score"] = np.nan
    d.loc[1, "expected"] = np.nan
    out = calibrate_bias(d, Settings())
    assert out.loc[0, "calib_offset"] > 0.5 and np.isnan(out.loc[0, "residual"])
    assert np.isnan(out.loc[1, "calib_offset"]) and np.isnan(out.loc[1, "expected"])
