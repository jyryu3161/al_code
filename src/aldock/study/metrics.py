"""Surrogate evaluation on held-out predictions from matched folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, r2_score


def rho(y, pred):
    x = np.asarray(y)
    yhat = np.asarray(pred)
    if len(x) < 2 or not np.ptp(x) or not np.ptp(yhat):
        return np.nan
    return float(spearmanr(x, yhat).statistic)


def sen_fit(x, y):
    """All-pairs median slope, excluding zero denominators. Joint median intercept."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) != len(y) or x.ndim != 1 or y.ndim != 1:
        raise ValueError("Expected two corresponding vectors")
    if len(x) < 2 or np.ptp(x) == 0:
        return np.nan, np.nan
    values = np.empty(len(x) * (len(x) - 1) // 2, dtype=float)
    offset = 0
    for i in range(1, len(x)):
        dx = x[i] - x[:i]
        ok = dx != 0
        slopes = (y[i] - y[:i])[ok] / dx[ok]
        values[offset : offset + len(slopes)] = slopes
        offset += len(slopes)
    slope = float(np.median(values[:offset], overwrite_input=True))
    return slope, float(np.median(y - slope * x))


def model_summary(df, *, objective="maximize"):
    """Top-k retrieval uses one observed tie-inclusive cutoff and fixed prediction count."""
    if objective not in ("maximize", "minimize"):
        raise ValueError("Specify the score direction")
    x = df.y.to_numpy(dtype=float)
    p = df.predicted.to_numpy(dtype=float)
    if not len(x) or not (np.isfinite(x).all() and np.isfinite(p).all()) or not df.CID.is_unique:
        raise ValueError("One finite prediction per ID is required")
    orient = 1.0 if objective == "maximize" else -1.0
    k = int(np.ceil(0.05 * len(x)))
    cutoff = float(np.sort(orient * x)[-k])
    observed = orient * x >= cutoff
    best = np.lexsort((df.CID.to_numpy(dtype=str), -orient * p))[:k]
    found = int(observed[best].sum())
    slope, intercept = sen_fit(x, p)
    err = np.abs(x - p)
    width = np.ptp(np.percentile(x, [1, 99]))
    predicted_width = np.ptp(np.percentile(p, [1, 99]))
    s = dict(
        n=len(df),
        mae=float(err.mean()),
        rmse=float(np.sqrt(np.mean(err**2))),
        rho=rho(x, p),
        r2=float(r2_score(x, p)) if len(x) > 1 and np.ptp(x) else np.nan,
        slope=slope,
        intercept=intercept,
        range_pct=100 * np.ptp(p) / np.ptp(x) if np.ptp(x) else np.nan,
        range_1_99_pct=100 * predicted_width / width if width else np.nan,
        top_5_threshold=orient * cutoff,
        n_target=int(observed.sum()),
        k=k,
        n_found=found,
        recall_5=found / observed.sum(),
        precision_5=found / k,
        average_precision=float(average_precision_score(observed, orient * p)),
    )
    if "spread" in df:
        sd = df.spread.to_numpy(dtype=float)
        s.update(spread_error_rho=rho(sd, err) if np.isfinite(sd).all() else np.nan)
    return s


def quintiles(df):
    if not df.CID.is_unique or not np.isfinite(df.spread).all() or len(df) < 5:
        raise ValueError("One spread value per compound is required")
    ordered = df.sort_values(["spread", "CID"])
    rows = []
    for j, indices in enumerate(np.array_split(np.arange(len(ordered)), 5), 1):
        d = ordered.iloc[indices]
        err = (d.y - d.predicted).abs()
        rows.append(
            dict(
                quintile=j,
                n=len(d),
                spread_min=d.spread.min(),
                spread_max=d.spread.max(),
                spread_mean=d.spread.mean(),
                mae=err.mean(),
                median_error=err.median(),
            )
        )
    return pd.DataFrame(rows)


def score_groups(oof, *, objective="maximize", keys=("target", "split", "model")):
    rows = []
    for vals, g in oof.groupby(list(keys), sort=False):
        rows.append({**dict(zip(keys, vals, strict=True)), **model_summary(g, objective=objective)})
    return pd.DataFrame(rows)


def compare_scaffolds(oof, *, n_iter=2000, seed=99154, baseline="mc_dropout"):
    """Resample shared framework groups on fixed predictions with replacement.

    A descriptive paired percentile interval. Training is not repeated inside
    each resample. Acyclic molecules have the same empty scaffold label.
    """
    if n_iter < 1 or oof.scaffold.isna().any():
        raise ValueError("Missing scaffold identity or invalid resample count")
    truth = oof[["CID", "y", "scaffold"]].drop_duplicates().set_index("CID").sort_index()
    matrix = oof.pivot(index="CID", columns="model", values="predicted").reindex(truth.index)
    if (
        not truth.index.is_unique
        or len(truth) < 3
        or baseline not in matrix
        or not np.isfinite(matrix.to_numpy()).all()
        or not np.isfinite(truth.y).all()
    ):
        raise ValueError("Incomplete or conflicting model predictions")
    values = matrix.to_numpy()
    base = matrix.columns.get_loc(baseline)
    y = truth.y.to_numpy()
    err = np.abs(values - y[:, None])
    groups = list(truth.groupby("scaffold", sort=True).indices.values())
    if len(groups) < 2:
        raise ValueError("Scaffold resampling needs multiple groups")
    rng = np.random.default_rng(seed)
    deltas = np.full((n_iter + 1, len(matrix.columns), 2), np.nan)
    for k in range(n_iter + 1):
        ix = (
            np.arange(len(y))
            if not k
            else np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        )
        mae = err[ix].mean(axis=0)
        ranks = rankdata(np.column_stack([y[ix], values[ix]]), axis=0)
        ranks -= ranks.mean(axis=0)
        norm = np.sqrt(np.sum(ranks**2, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.sum(ranks[:, [0]] * ranks[:, 1:], axis=0) / (norm[0] * norm[1:])
        deltas[k, :, 0] = mae[base] - mae
        deltas[k, :, 1] = r[base] - r
    low, high = np.nanquantile(deltas[1:], [0.025, 0.975], axis=0)
    rows = []
    for j, name in enumerate(matrix.columns):
        if j == base:
            continue
        for k, key in enumerate(["MAE", "rho"]):
            rows.append(
                dict(
                    baseline=baseline,
                    comparator=name,
                    metric=key,
                    delta=deltas[0, j, k],
                    lo=low[j, k],
                    hi=high[j, k],
                    n_groups=len(groups),
                    seed=seed,
                    draws=n_iter,
                    valid=int(np.isfinite(deltas[1:, j, k]).sum()),
                )
            )
    return pd.DataFrame(rows)
