"""Paired acquisition and template sensitivity on a fully labelled random cohort.

These are finite-population replays. Only revealed labels update the models.
The starting sample, held-out set and available population are matched by seed.
The retrospective scores are used for evaluation after each decision is frozen.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aldock.acquisition import linear_weight, top_indices, utilities
from aldock.models import initialize
from aldock.study.design import atomic_table
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.metrics import rho
from aldock.study.surrogates import Panel, learn

ARMS = ("weighted", "greedy", "ungated", "random", "size")


@dataclass(frozen=True)
class Contrast:
    initial: int = 1024
    cycles: int = 15
    test_fraction: float = 0.1
    batch_fraction: float = 0.01
    members: int = 5
    active_top_fraction: float = 0.10

    def __post_init__(self):
        if min(self.initial, self.cycles) < 1 or self.members < 2:
            raise ValueError("Invalid replay dimensions")
        for v in [self.test_fraction, self.batch_fraction, self.active_top_fraction]:
            if not 0 < v < 1:
                raise ValueError("Invalid proportion")

    def partition(self, n, seed):
        order = np.random.default_rng(seed).permutation(n)
        n_test = int(np.ceil(self.test_fraction * n))
        b = round(self.batch_fraction * n)
        n_start = n_test + self.initial
        if b < 1 or n_test < 2 or n_start + 2 * b * self.cycles > n:
            raise ValueError("Incomplete cohort for the specified contrast")
        return order[:n_test], order[n_test:n_start], np.sort(order[n_start:]), b


class Cohort(Panel):
    def __init__(self, file, endpoint):
        super().__init__(file, endpoint)
        metadata = pd.read_csv(file, dtype={"CID": str})
        if not np.all(self.origins == "initial") or "passes" not in metadata:
            raise ValueError("Use uniformly sampled records with template flags")
        if not pd.api.types.is_bool_dtype(metadata.passes) or metadata.passes.isna().any():
            raise ValueError("Explicit Boolean template outcomes are required")
        self.passes = metadata.passes.to_numpy()
        self.label = endpoint
        self.sign = -1 if endpoint == "vina_min" else 1


def select_decision(cohort, train, pool, test, seed, k, arm, design, device):
    if arm not in ARMS:
        raise ValueError("Unknown policy")
    joined = np.concatenate([pool, test])
    if len(np.unique(np.r_[train, joined])) != len(train) + len(joined):
        raise ValueError("Overlap between acquisition, evaluation and training")
    ids = cohort.ids[pool]
    alpha = 0.0 if arm == "greedy" else linear_weight(k, design.cycles)
    if arm in {"random", "size"}:
        sd = mu = np.full(len(pool), np.nan)
        score = (
            cohort.hac[pool].astype(float)
            if arm == "size"
            else np.random.default_rng(seed * 100 + k).random(len(pool))
        )
        report = dict(
            heldout_mae=None,
            heldout_rho=None,
            pool_spread=None,
            heldout_spread=None,
            alpha=None,
            n_inner=0,
            median_epoch=0,
        )
        held = None
    else:
        forecast, uncertainty, val, epoch = learn(
            cohort,
            train,
            joined,
            "chemprop",
            seed * 100 + k,
            device,
            label=cohort.label,
            members=design.members,
        )
        mu, sd = forecast[: len(pool)], uncertainty[: len(pool)]
        # The response defines the objective. Policies change the weight or gate.
        objective = "minimize" if cohort.label == "vina_min" else "maximize"
        score = utilities(mu, sd, objective=objective, alpha=alpha).acquisition
        if np.intersect1d(val, joined).size:
            raise ValueError("Internal validation overlaps with external test")
        # External predictions are read only by the evaluator. They do not enter the ranking.
        held = pd.DataFrame(
            dict(row=test, predicted=forecast[len(pool) :], sd=uncertainty[len(pool) :])
        )
        report = dict(
            pool_spread=float(sd.mean()),
            alpha=float(alpha),
            n_inner=len(val),
            median_epoch=int(epoch),
        )
    pred = pd.DataFrame(dict(row=pool, CID=ids, predicted=mu, sd=sd, score=score))
    return pred, held, report


def nominate(pred, batch):
    loc = top_indices(pred.score, pred.CID, 2 * batch)
    if len(loc) != 2 * batch:
        raise ValueError("Incomplete replay batch")
    return pred.iloc[loc].reset_index(drop=True)


def reveal(d, indices, gate, batch):
    valid = indices[d.passes[indices]] if gate else indices
    order = np.lexsort((d.ids[valid], -d.sign * d.y[valid]))
    return valid[order[:batch]]


def path(d, folder, seed, arm, design, device):
    if arm not in ARMS:
        raise ValueError("Unknown policy")
    test, first, pool, b = design.partition(d.n, seed)
    gate = arm != "ungated"
    train = first[d.passes[first]] if gate else first.copy()
    work = folder / arm / str(seed)
    work.mkdir(parents=True, exist_ok=True)
    known = {
        "initial": first.tolist(),
        "test": test.tolist(),
        "eligible": pool.tolist(),
        "batch": b,
    }
    lock_design(work / "split.json", known)
    results = []
    reports = []
    for k in range(1, design.cycles + 1):
        sub = work / f"round_{k:02d}"
        sub.mkdir(exist_ok=True)
        lock_design(
            sub / "training.json", dict(indices=train.tolist(), arm=arm, seed=seed, cycle=k)
        )
        cache = sub / "predictions.parquet"
        log = sub / "decision.json"
        data = sub / "heldout.parquet"
        if log.exists():
            record = json.loads(log.read_text())
            if (
                file_hash(cache) != record["predictions"]
                or file_hash(sub / "training.json") != record["inputs"]
            ):
                raise ValueError("Changed replay records")
            pred = pd.read_parquet(cache)
            if not np.array_equal(pool, pred.row) or not np.array_equal(pred.CID, d.ids[pool]):
                raise ValueError("Inconsistent replay population")
            info = record["metrics"]
        else:
            pred, held, info = select_decision(d, train, pool, test, seed, k, arm, design, device)
            atomic_table(pred, cache)
            if held is not None:
                atomic_table(held, data)
                info.update(
                    heldout_mae=float(np.mean(abs(d.y[test] - held.predicted))),
                    heldout_rho=float(rho(d.y[test], held.predicted)),
                    heldout_spread=float(held.sd.mean()),
                )
            record = dict(
                predictions=file_hash(cache),
                inputs=file_hash(sub / "training.json"),
                heldout=file_hash(data) if held is not None else None,
                metrics=info,
            )
            lock_design(log, record)
        if record["heldout"] is not None and file_hash(data) != record["heldout"]:
            raise ValueError("Changed test outputs")
        picked = nominate(pred, b)
        query = picked.row.to_numpy()
        lock_design(sub / "picks.json", dict(ids=picked.CID.tolist()))
        keep = reveal(d, query, gate, b)
        picked["accepted"] = np.isin(query, keep)
        picked["cycle"] = k
        picked["order"] = np.arange(1, len(picked) + 1)
        picked["seed"] = seed
        picked["arm"] = arm
        results.append(picked)
        reports.append(
            dict(
                seed=seed,
                cycle=k,
                arm=arm,
                n_initial=len(first),
                n_heldout=len(test),
                n_seen=len(train),
                n_available=len(pool),
                n_added=len(keep),
                **info,
            )
        )
        pool = pool[~np.isin(pool, query)]
        train = np.r_[train, keep]
        print(seed, arm, k, "n", len(train), "remaining", len(pool), flush=True)
    selections = pd.concat(results, ignore_index=True)
    if not selections.row.is_unique or np.intersect1d(selections.row, np.r_[first, test]).size:
        raise ValueError("Incorrect replay selection")
    return selections, pd.DataFrame(reports)


def evaluate(d, records, reports, seed, design):
    """Use a single availability-based threshold per paired split, including ties."""
    test, start, available, b = design.partition(d.n, seed)
    if not np.array_equal(records.cycle, np.repeat(np.arange(1, design.cycles + 1), 2 * b)):
        raise ValueError("Wrong query sizes")
    if not set(records.row) <= set(available) or not records.row.is_unique:
        raise ValueError("Queries overlap earlier or held-out records")
    values = d.sign * d.y[available]
    threshold = float(np.sort(values)[-int(np.ceil(design.active_top_fraction * len(available)))])
    truth = d.sign * d.y >= threshold
    denom = int(truth[available].sum())
    gate_denom = int((truth & d.passes)[available].sum())
    selected = records.copy()
    indices = selected.row.to_numpy()
    selected["value"] = d.y[indices]
    selected["passes"] = d.passes[indices]
    selected["high"] = truth[indices]
    selected["valid_high"] = selected.high & selected.passes
    selected["heavy"] = d.hac[indices]
    selected["scaffold"] = d.scaffold[indices]
    bycycle = []
    for k, sub in selected.groupby("cycle"):
        seen = selected[selected.cycle <= k]
        bycycle.append(
            dict(
                cycle=k,
                n_requested=len(seen),
                n_valid=int(sub.passes.sum()),
                n_frameworks=seen.scaffold.nunique(),
                n_high=int(sub.high.sum()),
                high_total=int(seen.high.sum()),
                valid_total=int(seen.passes.sum()),
                valid_high_total=int(seen.valid_high.sum()),
                selected_sd=sub.sd.mean(),
                selected_score=sub.value.mean(),
                hit_recall=float(seen.high.sum() / denom),
                valid_hit_recall=seen.valid_high.sum() / gate_denom if gate_denom else np.nan,
                high_threshold=d.sign * threshold,
                n_high_population=denom,
                n_valid_high_population=gate_denom,
                n_population=len(available),
                mean_heavy=sub.heavy.mean(),
            )
        )
    return selected, reports.merge(pd.DataFrame(bycycle), on="cycle", validate="one_to_one")


def run(file, folder, arms, seeds, device, design=None, endpoint="CNNaffinity"):
    arms = tuple(arms)
    if not arms or not set(arms).issubset(ARMS):
        raise ValueError("Unknown policy")
    design = Contrast() if design is None else design
    initialize(42)
    folder.mkdir(exist_ok=True, parents=True)
    d = Cohort(file, endpoint)
    lock_design(
        folder / "study.json",
        dict(
            input=file_hash(file),
            endpoint=endpoint,
            device=device,
            direction=d.sign,
            model="Chemprop D-MPNN",
            design=asdict(design),
            sample=d.n,
        ),
    )
    for seed in seeds:
        for arm in arms:
            dst = folder / arm / str(seed)
            done = dst / "complete.json"
            if done.exists():
                status = json.loads(done.read_text())
                for name, key in [("choices", "choices"), ("metrics", "metrics")]:
                    if file_hash(dst / f"{name}.parquet") != status[key]:
                        raise ValueError("Replay checksum mismatch")
                continue
            result, report = path(d, folder, seed, arm, design, device)
            picks, metrics = evaluate(d, result, report, seed, design)
            atomic_table(picks, dst / "choices.parquet")
            atomic_table(metrics, dst / "metrics.parquet")
            lock_design(
                done,
                dict(
                    seed=seed,
                    arm=arm,
                    queries=len(picks),
                    choices=file_hash(dst / "choices.parquet"),
                    metrics=file_hash(dst / "metrics.parquet"),
                ),
            )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=[73001, 73002, 73003])
    args = p.parse_args(argv)
    run(args.panel, args.output, args.arms, args.seeds, args.device)


if __name__ == "__main__":
    main()
