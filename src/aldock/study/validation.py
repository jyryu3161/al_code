"""Reconstruct matched out-of-fold predictions and paired scaffold comparisons."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aldock.config import ModelSpec
from aldock.models import split_indices
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.metrics import compare_scaffolds, quintiles, score_groups
from aldock.study.shortlist import emit
from aldock.study.surrogates import FOLDS, MODELS, SEED, Panel, splits

METRICS = [
    "mae",
    "rmse",
    "rho",
    "r2",
    "recall_5",
    "precision_5",
    "slope",
    "range_pct",
    "range_1_99_pct",
]


def collect(panel_path, base, target, *, scaffold_only=False):
    design = json.loads((base / "design.json").read_text())
    endpoint = design["endpoint"]
    if (
        design["input_sha256"] != file_hash(panel_path)
        or design["seed"] != SEED
        or design["folds"] != FOLDS
        or design["models"] != list(MODELS)
        or design["dmpnn_members"] != 5
        or design["trees"] != 100
        or design["max_depth"] != 10
        or design["xgb_bootstraps"] != 15
        or design["device"] not in {"cpu", "cuda"}
    ):
        raise ValueError("Benchmark design mismatch")
    panel = Panel(panel_path, endpoint)
    if panel.n != design["n"]:
        raise ValueError("Panel size mismatch")
    records = []
    digests = {}
    for scheme, fold, tr, te in splits(panel):
        if scaffold_only and scheme != "scaffold":
            continue
        validation = {}
        _, expected = split_indices(
            len(tr), ModelSpec(validation_split=scheme), SEED + fold - 1, groups=panel.scaffold[tr]
        )
        outer_shared = len(set(panel.scaffold[tr]) & set(panel.scaffold[te]))
        for model in MODELS:
            file = base / f"{scheme}_{fold}_{model}.parquet"
            manifest = file.with_suffix(".json")
            checks = json.loads(manifest.read_text())
            inner = file.with_suffix(".inner.txt")
            if file_hash(file) != checks["table"] or file_hash(inner) != checks["validation"]:
                raise ValueError("Changed benchmark artifact")
            digests[manifest.name] = file_hash(manifest)
            data = pd.read_parquet(file)
            ix = data.row_index.to_numpy()
            val = (
                np.loadtxt(inner, dtype=int, ndmin=1)
                if inner.stat().st_size
                else np.array([], dtype=int)
            )
            if (
                not np.array_equal(ix, te)
                or not set(val) <= set(tr)
                or len(np.unique(val)) != len(val)
                or not np.array_equal(panel.ids[ix], data.CID)
                or not np.array_equal(panel.y[ix], data.y)
                or not data.model.eq(model).all()
                or not data.fold.eq(fold).all()
                or not data.split.eq(scheme).all()
                or not np.isfinite(data.predicted.to_numpy(float)).all()
                or not data.n_scaffolds_overlap.eq(outer_shared).all()
                or not data.n_inner_overlap.eq(
                    len(set(panel.scaffold[np.setdiff1d(tr, val)]) & set(panel.scaffold[val]))
                ).all()
                or not data.n_outer_train.eq(len(tr)).all()
                or not data.n_inner_validation.eq(len(val)).all()
            ):
                raise ValueError("Benchmark observations or fold assignments differ")
            if model == "ridge":
                if not data.spread.isna().all():
                    raise ValueError("Point-only comparator with unexpected uncertainty")
            elif not (np.isfinite(data.spread).all() and data.spread.ge(0).all()):
                raise ValueError("Invalid predictive spread")
            if model in {"chemprop", "mc_dropout"}:
                if not len(val) or not np.array_equal(val, tr[expected]):
                    raise ValueError("Validation rows do not match design")
                validation[model] = set(val)
            elif len(val):
                raise ValueError("Unexpected validation rows")
            if model == "chemprop":
                v = data[[f"member_{i}" for i in range(5)]].to_numpy(dtype=float)
                if (
                    not np.isfinite(v).all()
                    or not np.allclose(data.predicted, v.mean(1), rtol=0, atol=1e-12)
                    or not np.allclose(data.spread, v.std(1), rtol=0, atol=1e-12)
                ):
                    raise ValueError("Incorrect ensemble moments")
            if scheme == "scaffold" and (
                set(panel.scaffold[ix]) & set(panel.scaffold[tr])
                or set(panel.scaffold[val]) & set(panel.scaffold[np.setdiff1d(tr, val)])
            ):
                raise ValueError("Overlapping scaffold")
            data["scaffold"] = panel.scaffold[ix]
            data["target"] = target
            data["endpoint"] = endpoint
            records.append(data)
        if validation["mc_dropout"] != validation["chemprop"]:
            raise ValueError("The neural networks used different validation rows")
    frame = pd.concat(records, ignore_index=True)
    n = panel.n * (1 if scaffold_only else 2) * len(MODELS)
    if len(frame) != n or frame.duplicated(["model", "split", "row_index"]).any():
        raise ValueError("Duplicate or missing held-out prediction")
    return frame, digests


def summaries(oof, *, bootstrap=2000):
    if oof.endpoint.nunique() != 1 or oof.target.nunique() != 1:
        raise ValueError("One target and endpoint per summary")
    objective = "minimize" if oof.endpoint.iloc[0] == "vina_min" else "maximize"
    pooled = score_groups(oof, objective=objective)
    byfold = score_groups(oof, objective=objective, keys=("target", "split", "model", "fold"))
    means = byfold.groupby(["target", "split", "model"])[METRICS].agg(["mean", "std"])
    means.columns = ["_".join(c) for c in means.columns]
    tables = {"pooled": pooled, "folds": byfold, "fivefold": means.reset_index()}
    if bootstrap is not None:
        rows = []
        for scheme, d in oof.groupby("split"):
            rows.append(
                compare_scaffolds(d, baseline="chemprop", n_iter=bootstrap).assign(split=scheme)
            )
        tables["paired"] = pd.concat(rows, ignore_index=True)
    uncertainty = []
    for (scheme, model), d in oof.groupby(["split", "model"]):
        if np.isfinite(d.spread).all():
            uncertainty.append(quintiles(d).assign(split=scheme, model=model))
    tables["spread"] = pd.concat(uncertainty, ignore_index=True)
    return tables


def evaluate(panel_path, models, output, target):
    oof, digests = collect(panel_path, models, target)
    tables = summaries(oof)
    output.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name, tab in tables.items():
        path = output / f"{name}.csv"
        emit(path, tab.to_csv(index=False).encode())
        hashes[path.name] = file_hash(path)
    emit(output / "oof.csv.gz", gzip.compress(oof.to_csv(index=False).encode(), mtime=0))
    hashes["oof.csv.gz"] = file_hash(output / "oof.csv.gz")
    lock_design(
        output / "summary.json",
        dict(
            target=target,
            cohort=file_hash(panel_path),
            design=file_hash(models / "design.json"),
            predictions=digests,
            outputs=hashes,
            replicates=2000,
            unit="scaffold",
            delta="chemprop minus comparator",
        ),
    )
    return tables


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--target", required=True)
    args = p.parse_args(argv)
    print(
        evaluate(args.panel, args.models, args.output, args.target)["fivefold"].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
