"""Five fixed surrogate configurations for the common affinity endpoint.

All models receive exactly the same labelled outer-training rows. Neural models
use a matched inner split for early stopping. There is no outer-fold search.
"""

from __future__ import annotations

import argparse
from functools import cached_property
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

from aldock.config import ModelSpec
from aldock.models import fit_model, initialize
from aldock.study.dock_batch import file_hash, lock_design

SEED = 32719
MODELS = ("forest", "xgb", "ridge", "mc_dropout", "chemprop")
FOLDS = 5


class Panel:
    def __init__(self, path, endpoint="CNNaffinity"):
        d = pd.read_csv(path, dtype={"CID": str})
        if not d.CID.is_unique or d.CID.isna().any() or (d.CID.str.strip() == "").any():
            raise ValueError("The panel must have unique IDs")
        self.ids = d.CID.to_numpy(dtype=str)
        self.smiles = d.SMILES.tolist()
        mols = [Chem.MolFromSmiles(s) for s in self.smiles]
        if any(m is None for m in mols):
            raise ValueError("Invalid molecular graph")
        keys = [Chem.MolToSmiles(m, isomericSmiles=False) for m in mols]
        if len(set(keys)) != len(keys):
            raise ValueError("Repeated molecular identity")
        self.keys = np.asarray(keys)
        gen = GetMorganGenerator(radius=2, fpSize=1024)
        self.fps = [gen.GetFingerprint(m) for m in mols]
        self.x = np.stack([gen.GetFingerprintAsNumPy(m) for m in mols])
        self.scaffold = np.array([MurckoScaffoldSmiles(mol=m) for m in mols])
        self.hac = np.array([m.GetNumHeavyAtoms() for m in mols])
        if endpoint not in {"CNNaffinity", "vina_min"}:
            raise ValueError("Invalid endpoint")
        self.y = d[endpoint].to_numpy(dtype=float)
        self.energy = d.vina_min.to_numpy(dtype=float)
        if not (np.isfinite(self.y).all() and np.isfinite(self.energy).all()):
            raise ValueError("Use scored records only")
        self.n = len(d)
        self.origins = d["origin"].to_numpy() if "origin" in d else np.repeat("initial", self.n)

    @cached_property
    def graphs(self):
        from aldock.study.chemprop_fit import Graphs

        return Graphs(self.smiles)


def ensemble(x, y, test, model, seed):
    if model == "forest":
        forest = RandomForestRegressor(
            n_estimators=100, max_depth=10, bootstrap=True, n_jobs=1, random_state=seed
        ).fit(x, y)
        members = np.vstack([tree.predict(test) for tree in forest.estimators_])
    elif model == "xgb":
        from xgboost import XGBRegressor

        rng = np.random.default_rng(seed)
        outputs = []
        for j in range(15):
            ix = rng.integers(len(y), size=len(y))
            booster = XGBRegressor(
                n_estimators=100,
                max_depth=10,
                learning_rate=0.1,
                tree_method="hist",
                objective="reg:squarederror",
                n_jobs=1,
                random_state=seed + j,
            )
            outputs.append(booster.fit(x[ix], y[ix]).predict(test))
        members = np.vstack(outputs)
    else:
        raise ValueError("Unknown tree ensemble")
    return members.mean(0), members.std(0, ddof=0)


def learn(
    data,
    train,
    test,
    name,
    seed,
    device,
    split="random",
    label="CNNaffinity",
    members=5,
    audit=None,
):
    if not len(test) or not len(train) or len(np.intersect1d(train, test)):
        raise ValueError("The split must comprise disjoint, nonempty sets")
    if label not in {"CNNaffinity", "vina_min"}:
        raise ValueError("Specify a supported objective")
    y = (data.y if label == "CNNaffinity" else data.energy)[train]
    x = data.x
    groups = data.scaffold[train]
    val = np.array([], dtype=int)
    epoch = 0
    spread = np.full(len(test), np.nan)
    if name in {"forest", "xgb"}:
        pred, spread = ensemble(x[train], y, x[test], name, seed)
    elif name in {"mc_dropout", "ridge"}:
        spec = ModelSpec(device=device, name=name, validation_split=split)
        model = fit_model(x[train], y, spec, seed, groups=groups)
        pred, sd = model.predict(x[test])
        if name == "mc_dropout":
            spread = sd
        epoch = model.summary.get("restored_epoch", 0)
        val = train[model.validation]
    elif name == "chemprop":
        from aldock.study.chemprop_fit import fit_committee

        spec = ModelSpec(device=device, validation_split=split)
        committee = fit_committee(data.graphs, train, y, spec, seed, groups, members=members)
        draws = np.vstack([m.predict(data.graphs, test) for m in committee]).astype(float)
        pred = draws.mean(0)
        spread = draws.std(0, ddof=0)
        val = train[committee[0].validation]
        epoch = int(np.median([m.epoch for m in committee]))
        if not all(np.array_equal(val, train[m.validation]) for m in committee):
            raise ValueError("Inconsistent inner split")
        if audit is not None:
            audit.update({f"member_{i}": v for i, v in enumerate(draws)})
            audit.update({f"epoch_{i}": m.epoch for i, m in enumerate(committee)})
    else:
        raise ValueError("Unexpected method")
    if not np.isfinite(pred).all() or len(pred) != len(test):
        raise ValueError("Malformed predictions")
    return pred, spread, val, epoch


def splits(data):
    if not np.all(data.origins == "initial"):
        raise ValueError("Comparisons require the initial random sample")
    for name, partition in [
        ("scaffold", GroupKFold(FOLDS).split(data.x, groups=data.scaffold)),
        ("random", KFold(FOLDS, shuffle=True, random_state=SEED).split(data.x)),
    ]:
        for fold, (tr, te) in enumerate(partition, 1):
            yield name, fold, tr, te


def run_cv(path: Path, out: Path, device, models, *, endpoint="CNNaffinity", members=5):
    initialize(SEED)
    data = Panel(path, endpoint)
    out.mkdir(parents=True, exist_ok=True)
    lock_design(
        out / "design.json",
        dict(
            input_sha256=file_hash(path),
            endpoint=endpoint,
            dmpnn_members=members,
            n=data.n,
            folds=FOLDS,
            seed=SEED,
            device=device,
            models=list(MODELS),
            xgb_bootstraps=15,
            trees=100,
            max_depth=10,
        ),
    )
    for scheme, fold, tr, te in splits(data):
        out_overlap = len(set(data.scaffold[tr]) & set(data.scaffold[te]))
        if scheme == "scaffold" and out_overlap:
            raise ValueError("Scaffold leakage across outer folds")
        for name in models:
            file = out / f"{scheme}_{fold}_{name}.parquet"
            manifest = file.with_suffix(".json")
            if file.exists() and manifest.exists():
                lock_design(
                    manifest,
                    dict(
                        table=file_hash(file), validation=file_hash(file.with_suffix(".inner.txt"))
                    ),
                )
                continue
            start = monotonic()
            additional = {}
            pred, sd, val, epoch = learn(
                data,
                tr,
                te,
                name,
                SEED + fold - 1,
                device,
                scheme,
                label=endpoint,
                members=members,
                audit=additional,
            )
            fit = np.setdiff1d(tr, val)
            inner_overlap = len(set(data.scaffold[fit]) & set(data.scaffold[val]))
            if (scheme == "scaffold" and inner_overlap) or not set(val) <= set(tr):
                raise ValueError("Invalid inner validation")
            # The test scores are joined only after predictions are frozen.
            frame = pd.DataFrame(
                dict(
                    split=scheme,
                    fold=fold,
                    model=name,
                    row_index=te,
                    CID=data.ids[te],
                    y=data.y[te],
                    predicted=pred,
                    spread=sd,
                    n_outer_train=len(tr),
                    n_inner_validation=len(val),
                    n_scaffolds_overlap=out_overlap,
                    n_inner_overlap=inner_overlap,
                    restored_epoch=epoch,
                    **additional,
                )
            )
            np.savetxt(file.with_suffix(".inner.txt"), val, fmt="%d")
            tmp = file.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            tmp.replace(file)
            lock_design(
                manifest,
                dict(table=file_hash(file), validation=file_hash(file.with_suffix(".inner.txt"))),
            )
            print(
                scheme,
                fold,
                name,
                len(te),
                round(abs(pred - data.y[te]).mean(), 4),
                round(monotonic() - start, 2),
                flush=True,
            )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    ap.add_argument("--endpoint", choices=["CNNaffinity", "vina_min"], default="CNNaffinity")
    args = ap.parse_args(argv)
    run_cv(args.input, args.directory, args.device, args.models, endpoint=args.endpoint)


if __name__ == "__main__":
    main()
