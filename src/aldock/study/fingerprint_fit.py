"""Prospective fingerprint comparators with training-only parameter search.

Every cycle reuses the same label definition and requests the same number of
new observations as the graph models. Each stored block contains raw draws.
The policy sees only the point prediction and population standard deviation.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from time import monotonic

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ParameterSampler

from aldock.config import ModelSpec
from aldock.models import fit_model, initialize
from aldock.study.design import atomic_table, verified_parts
from aldock.study.dock_batch import file_hash, lock_design

INDEX = ["pool_index", "row", "CID"]


def unpack(packed):
    """RDKit serializes each group of eight bits starting with the lowest bit."""
    if not all(len(x) == 128 for x in packed):
        raise ValueError("Expected packed 1024-bit fingerprints")
    raw = np.frombuffer(b"".join(packed), dtype=np.uint8).reshape(len(packed), 128)
    return np.unpackbits(raw, axis=1, bitorder="little").astype(np.float32)


def _tree(name, params, seed):
    if name == "forest":
        return RandomForestRegressor(**params, random_state=seed, n_jobs=1, bootstrap=True)
    if name == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(
            **params,
            n_estimators=100,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
        )
    raise ValueError("Unknown tree method")


def search(x, y, name, seed, iterations):
    # Explicit training-only folds also work with older XGBoost sklearn adapters.
    if name == "forest":
        space = dict(
            n_estimators=randint(50, 201),
            max_depth=randint(5, 21),
            min_samples_split=randint(2, 11),
        )
    elif name == "xgb":
        space = dict(
            learning_rate=uniform(0.01, 0.29), max_depth=randint(3, 16), subsample=uniform(0.6, 0.4)
        )
    else:
        raise ValueError("No tree search for this method")
    folds = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(x))
    records = []
    for values in ParameterSampler(space, n_iter=iterations, random_state=seed):
        values = {k: v.item() if isinstance(v, np.generic) else v for k, v in values.items()}
        mae = []
        for j, (fit, test) in enumerate(folds):
            learner = _tree(name, values, seed + j).fit(x[fit], y[fit])
            predicted = learner.predict(x[test])
            mae.append(float(np.abs(y[test] - predicted).mean()))
        if not np.isfinite(mae).all():
            raise FloatingPointError("Non-finite search error")
        records.append(dict(params=values, fold_mae=mae, mean_mae=float(np.mean(mae))))
    winner = min(range(len(records)), key=lambda i: records[i]["mean_mae"])
    return records[winner]["params"], dict(
        folds=[b.tolist() for _, b in folds],
        trials=records,
        selected=winner,
        metric="mean fold MAE",
    )


def fit(x, y, plan, seed):
    initialize(seed)
    name = plan.surrogate
    n = len(y)
    if n < 3 or len(x) != n or not np.isfinite(y).all():
        raise ValueError("Need at least three finite observations")
    meta = dict(method=name, seed=seed, n=n, ddof=0, center="mean", validation=[])
    if name in ("forest", "xgb"):
        best, meta["search"] = search(x, y, name, seed, plan.search_iterations)
        if name == "forest":
            estimator = _tree(name, best, seed).fit(x, y)
            meta["draws"] = len(estimator.estimators_)
            meta["spread"] = "trees"
            return estimator.estimators_, meta
    if name in ("xgb", "ridge"):
        rng = np.random.default_rng(seed)
        models = []
        if name == "ridge":
            meta.update(center="full_fit", alpha=1.0, solver="lsqr")
            models.append(Ridge(alpha=1.0, solver="lsqr").fit(x, y))
        for j in range(plan.bootstrap):
            index = rng.integers(0, n, n)
            learner = (
                _tree(name, best, seed + j) if name == "xgb" else Ridge(alpha=1.0, solver="lsqr")
            )
            models.append(learner.fit(x[index], y[index]))
        meta.update(draws=plan.bootstrap, spread="bootstrap")
        return models, meta
    if name == "mc_dropout":
        spec = ModelSpec(name=name, device=plan.device)
        trained = fit_model(x, y, spec, seed)
        meta.update(
            validation=trained.validation.tolist(),
            model=spec.model_dump(),
            fit=trained.summary,
            draws=spec.mc_samples,
            spread="dropout",
            mask_seed=trained.seed + 1,
        )
        return trained, meta
    raise ValueError("Expected a fingerprint comparator")


@torch.inference_mode()
def raw_predictions(learners, meta, x):
    if meta["method"] == "mc_dropout":
        model = learners.model.eval()
        t = torch.as_tensor(x, dtype=torch.float32, device=learners.spec.device)
        raw = model.draw(t, meta["draws"], meta["mask_seed"]).cpu().numpy()
        predictions = raw * learners.scale + learners.center
    else:
        predictions = np.stack([a.predict(x) for a in learners], axis=1)
    expected = meta["draws"] + int(meta["center"] == "full_fit")
    if predictions.shape != (len(x), expected) or not np.isfinite(predictions).all():
        raise ValueError("Malformed individual predictions")
    return predictions


def collapse(data, meta):
    """Use a separate, full-training point estimate for the Ridge comparator."""
    a = np.ascontiguousarray(data, dtype=np.float64)
    if meta["center"] == "full_fit":
        return a[:, 0], a[:, 1:].std(axis=1, ddof=0)
    return a.mean(axis=1), a.std(axis=1, ddof=0)


def fit_predict(working, catalogue, observations, plan, seed):
    from aldock.study.campaign import _save_or_check

    tr = observations.loc[
        observations.in_training, ["CID", "key", "SMILES", "CNNaffinity", "cycle"]
    ].reset_index(drop=True)
    if not len(tr) or not tr.key.is_unique:
        raise ValueError("No usable or unique training observations")
    train_path = working / "training.parquet"
    _save_or_check(tr, train_path)
    software = ["scikit-learn", "numpy", "rdkit", "torch"]
    if plan.surrogate == "xgb":
        software.append("xgboost")
    lock_design(
        working / "model.json",
        dict(
            training_sha256=file_hash(train_path),
            radius=2,
            bits=1024,
            seed=seed,
            surrogate=plan.surrogate,
            software={k: version(k) for k in software},
        ),
    )
    gen = GetMorganGenerator(radius=2, fpSize=1024)
    x = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in tr.SMILES]).astype(
        np.float32
    )
    y = tr.CNNaffinity.to_numpy(dtype=np.float64)
    learners, meta = fit(x, y, plan, seed)
    lock_design(working / "fit.json", meta)
    if plan.surrogate == "mc_dropout":
        weights = working / "mlp.pt"
        if weights.exists():
            state = torch.load(weights, weights_only=True, map_location="cpu")["state"]
            for key, array in learners.model.state_dict().items():
                if not torch.equal(array.cpu(), state[key]):
                    raise ValueError("Inconsistent MLP checkpoint")
        else:
            temporary = weights.with_suffix(".part")
            learners.save(temporary)
            temporary.replace(weights)
    total = json.loads((catalogue / "catalogue.json").read_text())["counts"]["eligible"]
    exclude = np.zeros(total, dtype=bool)
    exclude[observations.loc[observations.pool_index.ge(0), "pool_index"].to_numpy(dtype=int)] = (
        True
    )
    chunks = working / "draws"
    chunks.mkdir(exist_ok=True)
    blocks = {}
    result = []
    start = monotonic()
    for i, part in enumerate(verified_parts(catalogue)):
        block = pd.read_parquet(part, columns=[*INDEX, "fp"])
        block = block.loc[~exclude[block.pool_index.to_numpy()]].reset_index(drop=True)
        if block.empty:
            continue
        dest = chunks / part.name
        record = dest.with_suffix(".json")
        if record.exists():
            if file_hash(dest) != json.loads(record.read_text())["sha256"]:
                raise ValueError("Changed raw draws")
            prior = pd.read_parquet(dest)
            np.testing.assert_array_equal(prior.pool_index, block.pool_index)
            a = prior.iloc[:, 1:].to_numpy()
        else:
            a = raw_predictions(learners, meta, unpack(block.fp.tolist()))
            table = pd.DataFrame(a, columns=[f"prediction_{j}" for j in range(a.shape[1])])
            table.insert(0, "pool_index", block.pool_index)
            atomic_table(table, dest)
            lock_design(record, dict(sha256=file_hash(dest), n=len(table)))
        blocks[part.name] = file_hash(dest)
        summary = block[INDEX].copy()
        summary["mu"], summary["sigma"] = collapse(a, meta)
        result.append(summary)
        if i % 20 == 0:
            print(plan.surrogate, "block", i, "seconds", round(monotonic() - start, 2), flush=True)
    if not result:
        raise ValueError("No eligible candidate remains")
    scores = pd.concat(result, ignore_index=True)
    np.testing.assert_array_equal(scores.pool_index, np.flatnonzero(~exclude))
    lock_design(
        working / "committee.json",
        dict(
            fit_sha256=file_hash(working / "fit.json"),
            spec_sha256=file_hash(working / "model.json"),
            blocks=blocks,
            weights_sha256=file_hash(working / "mlp.pt")
            if plan.surrogate == "mc_dropout"
            else None,
        ),
    )
    return scores


def verify_draws(working, plan, predictions):
    committee = json.loads((working / "committee.json").read_text())
    for name, field in [("fit.json", "fit_sha256"), ("model.json", "spec_sha256")]:
        if file_hash(working / name) != committee[field]:
            raise ValueError("Changed fitting records")
    spec = json.loads((working / "model.json").read_text())
    if file_hash(working / "training.parquet") != spec["training_sha256"]:
        raise ValueError("Changed training rows")
    meta = json.loads((working / "fit.json").read_text())
    if meta["method"] != plan.surrogate or meta["ddof"] != 0:
        raise ValueError("Comparator mismatch")
    if (
        meta["method"] == "mc_dropout"
        and file_hash(working / "mlp.pt") != committee["weights_sha256"]
    ):
        raise ValueError("Modified neural checkpoint")
    width = meta["draws"] + int(plan.surrogate == "ridge")
    estimates = []
    spreads = []
    offset = 0
    for name, sha in sorted(committee["blocks"].items()):
        dest = working / "draws" / name
        if file_hash(dest) != sha:
            raise ValueError("Modified raw predictions")
        rows = pd.read_parquet(dest)
        indices = predictions.pool_index.iloc[offset : offset + len(rows)]
        np.testing.assert_array_equal(indices, rows.pool_index)
        if rows.columns.tolist() != ["pool_index", *[f"prediction_{j}" for j in range(width)]]:
            raise ValueError("Incorrect ensemble size or order")
        v = np.array(rows.iloc[:, 1:], dtype=np.float64, order="C")
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite raw predictions")
        if plan.surrogate == "ridge":
            estimates.append(v[:, 0])
            v = v[:, 1:]
        else:
            estimates.append(v.sum(axis=1) / v.shape[1])
        spreads.append(np.sqrt(np.mean((v - v.mean(axis=1, keepdims=True)) ** 2, axis=1)))
        offset += len(rows)
    if offset != len(predictions):
        raise ValueError("Missing raw predictions")
    return np.concatenate(estimates), np.concatenate(spreads)
