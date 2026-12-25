"""Known denominators and paired trajectories on artificial rows."""

# ruff: noqa: E402
from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from aldock.study.metrics import model_summary
from aldock.study.outcomes import (
    curves,
    hac_adjusted,
    prediction_metrics,
    q90,
    threshold_curves,
    trajectory,
)


def measured(sizes, values):
    n = len(sizes)
    return pd.DataFrame(
        {
            "CID": list(map(str, range(n))),
            "heavy": sizes,
            "status": "scored",
            "CNNaffinity": values,
            "vina_min": -np.array(values),
            "passes": True,
            "mu": np.array(values) * 0.7 + 0.5,
            "sigma": np.linspace(0.1, 0.5, n),
            "cycle": 1 + np.arange(n) // 3,
            "pool_spread": 0.3,
            "alpha": 0.8,
            "training": 5,
            "available": 120,
            "in_training": True,
        }
    )


def test_q90_small_and_tied():
    assert q90([0, 0, 1]) == 1
    assert q90([1, 1, 1, 1]) == 1
    assert q90(range(11)) == 9
    assert q90(range(20)) == 18
    with pytest.raises(ValueError):
        q90([])
    with pytest.raises(ValueError):
        q90([1, np.nan])


def test_hac_nonoverlap_and_reference_weighting():
    ref = measured([18, 20, 21, 22], [1, 5, 1, 1])
    test = measured([19, 20, 18, 23, 40], [1, 5, 6, 1, 5])
    s, bins = hac_adjusted(ref, test)
    assert s["coverage"] == 0.8 and s["expected"] == 0.375 and s["selected_in_support"] == 0.5
    assert np.isclose(s["enrichment"], 4 / 3)
    assert bins.supported.tolist() == [True, True, False]
    assert bins.lower.tolist() == [18, 21, 39] and bins.weight.sum() == 1
    assert s["selected_rate"] == 0.6
    q, _ = hac_adjusted(ref, measured([39, 40], [5, 5]))
    assert q["coverage"] == 0 and np.isnan(q["enrichment"])
    w = measured([18, 21], [8, 10])
    q, _ = hac_adjusted(ref, w, "vina_min")
    assert q["threshold"] == -9.0 and q["selected_rate"] == 0.5 and np.isnan(q["enrichment"])


def test_curves_keep_missing_attempts_and_high_ties():
    ref = measured([18, 20, 21, 22], [1, 5, 1, 1])
    query = measured([19, 20, 18, 23, 40, 41], [1, 5, 6, 1, 6, 8])
    query.loc[1, "passes"] = False
    query.loc[5, ["status", "CNNaffinity", "vina_min", "passes"]] = [
        "timeout",
        np.nan,
        np.nan,
        False,
    ]
    d, summary = curves(ref, query)
    assert summary.n_missing.tolist() == [0, 1]
    assert summary.high_total.tolist() == [2, 3]
    assert summary.valid_high_total.tolist() == [1, 2]
    assert summary.own_cumulative.tolist() == [0.5, 1.0]
    assert summary.high_rate_per_request.iloc[-1] == 0.5
    assert d.operational.sum() == 4
    q, s = curves(ref, query, censored=False)
    assert q.operational.sum() == 5
    tb = threshold_curves(
        pd.concat([q.assign(arm="ungated", seed=1), d.assign(arm="weighted", seed=1)])
    )
    assert tb.loc[tb.arm == "weighted", "n"].sum() == 5
    assert tb[tb.lower == 5].rejection.eq(1.0).all()
    assert tb.loc[tb.n == 0, "rejection"].isna().all()
    assert set(tb[tb.lower == 5].operational_above) == {2, 3}
    m = prediction_metrics(query, ref)
    assert m["n"] == 5 and m["requested"] == 6 and m["missing"] == 1 and m["n_failed_gate"] == 1
    assert np.isclose(m["range_1_99_pct"], 70.0)
    invalid = query.copy()
    invalid.loc[2, "CNNaffinity"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        curves(ref, invalid)


def test_percentile_width_uses_both_limits():
    t = np.arange(200, dtype=float)
    p = t * 0.5
    p[-1] = 10000
    d = pd.DataFrame(dict(CID=np.arange(200), y=t, predicted=p))
    m = model_summary(d)
    assert m["range_pct"] > 500 and np.isclose(m["range_1_99_pct"], 50)
    assert np.isclose(m["slope"], 0.5)
    assert m["n_found"] == 10 and m["recall_5"] == 1.0


def test_pca_shared_anchors():
    d = pd.DataFrame(
        dict(
            CID=list("ABCDEF"),
            key=list("ABCDEF"),
            SMILES=["CO", "CC", "CCN", "CCO", "CNC", "CCCN"],
            cycle=[1, 1, 1, 2, 2, 2],
            seed=1,
        )
    )
    table = pd.concat([d.assign(arm="weighted"), d.iloc[::-1].assign(arm="greedy")])
    coords, report = trajectory(table, 1)
    assert len(coords) == 12 and report.n_unique_fit.eq(6).all()
    assert coords.groupby("CID").PC1.nunique().eq(1).all()
    assert coords.groupby("CID").PC2.nunique().eq(1).all()
