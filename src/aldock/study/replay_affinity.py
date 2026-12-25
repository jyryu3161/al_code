"""Paired finite-pool replays of affinity acquisition.

Exposure is restricted to the training indices. Evaluation thresholds never
enter the model. Higher CNNaffinity and lower Vina energy have priority.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from aldock.acquisition import linear_weight, top_indices, utilities
from aldock.models import initialize
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.surrogates import Panel, learn

PRIMARY = ("weighted", "greedy", "random")
DIAGNOSTICS = ("uncertainty", "constant", "energy", "size")
COMPARISONS = ("ridge", "forest", "xgb", "mc_dropout")
SUPPLEMENT = ("with_reference", "greedy_reference")
POLICIES = PRIMARY + DIAGNOSTICS + COMPARISONS + SUPPLEMENT
SEEDS = tuple(range(73001, 73021))


@dataclass(frozen=True)
class Budget:
    initial: int
    holdout: int
    rounds: int
    batch: int

    def __post_init__(self):
        if min(self.initial, self.holdout, self.rounds, self.batch) < 1:
            raise ValueError("Supply explicit positive replay sizes")


def partitions(data, seed, budget):
    random = np.flatnonzero(data.origins == "initial")
    refs = np.flatnonzero(data.origins == "reference")
    if len(random) + len(refs) != data.n:
        raise ValueError("Unexpected cohort in replay")
    if len(random) < budget.initial + budget.holdout + budget.rounds * budget.batch:
        raise ValueError("The fully labelled panel is too small")
    order = np.random.default_rng(seed).permutation(random)
    initial = order[: budget.initial]
    end = budget.initial + budget.holdout
    return initial, order[budget.initial : end], np.sort(order[end:]), refs


def priority(arm, mu, sd, hac, alpha, rng):
    if arm == "random":
        return rng.random(len(hac))
    if arm == "size":
        return hac.astype(float)
    if arm == "uncertainty":
        return sd
    if arm in ("greedy", "greedy_reference", *COMPARISONS):
        return mu
    if arm == "constant":
        alpha = 0.5
    if arm not in ("weighted", "constant", "energy", "with_reference"):
        raise ValueError("Unexpected policy")
    goal = "minimize" if arm == "energy" else "maximize"
    return utilities(mu, sd, alpha=alpha, objective=goal).acquisition


def _rho(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def replay(data, arm, seed, device, budget):
    if arm not in POLICIES:
        raise ValueError("Unexpected policy")
    rng = np.random.default_rng(seed + 13579)
    start, test, pool, refs = partitions(data, seed, budget)
    if arm in SUPPLEMENT and len(refs) == 0:
        raise ValueError("Reference arm requires reference scores")
    train = np.r_[start, refs] if arm in SUPPLEMENT else start.copy()
    model = arm if arm in COMPARISONS else "chemprop"
    endpoint = "vina_min" if arm == "energy" else "CNNaffinity"
    selections = []
    evaluation = []
    for k in range(1, budget.rounds + 2):
        joint = np.r_[pool, test] if k <= budget.rounds else test
        if set(train) & set(joint) or len(np.unique(joint)) != len(joint):
            raise ValueError("Repeated acquisition or holdout overlap")
        pred, spread, val, epoch = learn(
            data, train, joint, model, seed * 100 + k, device, label=endpoint
        )
        # A fixed test set is never included in min-max normalization.
        y = (data.energy if arm == "energy" else data.y)[test]
        phat = pred[-len(test) :]
        test_sd = spread[-len(test) :]
        evaluation.append(
            dict(
                seed=seed,
                arm=arm,
                after_round=k - 1,
                n_training=len(train),
                label=endpoint,
                n_validation=len(val),
                restored_epoch=epoch,
                test_mae=np.abs(y - phat).mean(),
                test_rho=_rho(y, phat),
                test_n=len(test),
                test_affinity_rho=_rho(data.y[test], -phat if arm == "energy" else phat),
                test_spread=test_sd.mean(),
            )
        )
        if k > budget.rounds:
            break
        mu, sd = pred[: len(pool)], spread[: len(pool)]
        alpha = linear_weight(k, budget.rounds)
        utility = priority(arm, mu, sd, data.hac[pool], alpha, rng)
        loc = top_indices(utility, data.ids[pool], budget.batch)
        picked = pool[loc]
        selections.append(
            pd.DataFrame(
                dict(
                    seed=seed,
                    arm=arm,
                    cycle=k,
                    row_index=picked,
                    position=np.arange(len(picked)) + 1,
                    selection_value=utility[loc],
                    mean=mu[loc],
                    spread=sd[loc],
                    forecast=endpoint,
                    alpha=alpha
                    if arm in {"weighted", "energy", "with_reference"}
                    else (0.5 if arm == "constant" else np.nan),
                )
            )
        )
        # Reveal the selection only after ranking. Random and size use the fitted
        # model only for reporting independent errors and predictive spread.
        train = np.r_[train, picked]
        pool = np.delete(pool, loc)
    selected = pd.concat(selections, ignore_index=True)
    if not selected.row_index.is_unique:
        raise ValueError("Repeated query")
    return selected, pd.DataFrame(evaluation)


def cutoff(scores, fraction):
    if not 0 < fraction < 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid score distribution")
    k = int(np.ceil(len(scores) * fraction))
    return float(np.sort(scores)[-k])


def evaluate(data, selected, budget):
    seed = int(selected.seed.iloc[0])
    arm = selected.arm.iloc[0]
    initial, test, available, _ = partitions(data, seed, budget)
    ix = selected.row_index.to_numpy(dtype=int)
    if (
        not selected.seed.eq(seed).all()
        or not selected.arm.eq(arm).all()
        or not np.array_equal(
            selected.cycle, np.repeat(np.arange(1, budget.rounds + 1), budget.batch)
        )
        or not set(ix) <= set(available)
        or len(set(ix)) != budget.rounds * budget.batch
    ):
        raise ValueError("Invalid selection ledger")
    thresholds = {p: cutoff(data.y[available], p / 100) for p in [1, 5, 10]}
    stats = []
    for k, b in selected.groupby("cycle"):
        rows = b.row_index.to_numpy(dtype=int)
        y = data.y[rows]
        pred = b["mean"].to_numpy()
        # Optionally compute an energy error for the energy surrogate.
        observed = data.energy[rows] if arm == "energy" else y
        result = dict(
            seed=seed,
            arm=arm,
            cycle=k,
            n_available_start=len(available),
            batch=len(b),
            mean_affinity=y.mean(),
            mean_energy=data.energy[rows].mean(),
            mean_size=data.hac[rows].mean(),
            mean_spread=b.spread.mean(),
            mean_prediction=pred.mean(),
            selected_mae=np.abs(pred - observed).mean(),
            selected_rho=_rho(pred, observed),
            n_scaffolds=len(set(data.scaffold[rows])),
            n_unique_scaffolds=len(set(data.scaffold[ix[: k * budget.batch]])),
        )
        for p, q in thresholds.items():
            result[f"cutoff_{p}"] = q
            result[f"eligible_{p}"] = int((data.y[available] >= q).sum())
            result[f"found_{p}"] = int((y >= q).sum())
        stats.append(result)
    curve = pd.DataFrame(stats)
    for p in thresholds:
        curve[f"total_{p}"] = curve[f"found_{p}"].cumsum()
        curve[f"recall_{p}"] = curve[f"total_{p}"] / curve[f"eligible_{p}"]
    return curve


def run(path: Path, out: Path, device, arms, seeds, budget):
    arms = tuple(arms)
    if not arms or not set(arms).issubset(POLICIES):
        raise ValueError("Unexpected policy")
    initialize(42)
    data = Panel(path)
    out.mkdir(parents=True, exist_ok=True)
    design = dict(
        input_sha256=file_hash(path),
        device=device,
        authority="retrospective labelled-pool replay",
        model="Chemprop D-MPNN",
        members=5,
        n=data.n,
        seed_grid=list(SEEDS),
        budget=asdict(budget),
        endpoint="CNNaffinity",
    )
    lock_design(out / "design.json", design)
    for seed in seeds:
        for arm in arms:
            stem = out / f"{arm}_{seed}"
            files = [stem.with_suffix(f".{k}.parquet") for k in ("selections", "test", "curves")]
            if all(p.exists() for p in files):
                continue
            t = monotonic()
            selected, probes = replay(data, arm, seed, device, budget)
            curves = evaluate(data, selected, budget)
            for d, file in zip((selected, probes, curves), files, strict=True):
                temp = file.with_suffix(".tmp")
                d.to_parquet(temp, index=False)
                temp.replace(file)
            print(seed, arm, int(curves.total_5.iat[-1]), round(monotonic() - t, 2), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument(
        "--arms",
        choices=POLICIES,
        nargs="+",
        default=PRIMARY,
    )
    ap.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    for key in ("initial", "holdout", "rounds", "batch"):
        ap.add_argument("--" + key, required=True, type=int)
    a = ap.parse_args(argv)
    run(a.input, a.out, a.device, a.arms, a.seeds, Budget(a.initial, a.holdout, a.rounds, a.batch))


if __name__ == "__main__":
    main()
