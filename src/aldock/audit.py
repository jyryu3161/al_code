"""Read-only verification of finished campaigns against the per-round records."""

from __future__ import annotations

import csv
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from .acquisition import linear_weight, top_indices, utilities
from .config import Run
from .library import Pool, initial_indices
from .oracles import seed_for
from .run import EVENT_FIELDS, _pipeline_files, _verify, digest


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check(condition, message: str):
    if not condition:
        raise ValueError(message)


def _table(path: Path, expected: list[dict]):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        _check(reader.fieldnames == EVENT_FIELDS, f"Incorrect columns in {path.name}")
        for row, record in zip(reader, expected, strict=True):
            fields = {key: "" if v is None else str(v) for key, v in record.items()}
            _check(row == fields, f"Inconsistent row in {path.name}")


def _check_fit(folder: Path, train: list[int]):
    info = _read(folder / "fit.json")
    valid = info["validation_indices"]
    _check(
        info["training_indices"] == train
        and len(train) == info["n_fit"] + info["n_validation"]
        and set(valid) <= set(train)
        and len(set(valid)) == info["n_validation"],
        f"Training history mismatch in {folder.name}",
    )


def _priorities(
    cfg: Run, folder: Path, pool: Pool, remaining: np.ndarray, cycle: int, rows: list[dict]
):
    """Recreate utilities from pre-query predictions. No score labels enter this function."""
    p = cfg.acquisition
    alpha = linear_weight(cycle, cfg.cycles, p.start, p.end)
    rng = np.random.default_rng(seed_for(cfg.seed, str(cycle), "acquisition"))
    with np.load(folder / "predictions.npz", allow_pickle=False) as arr:
        idx = np.flatnonzero(remaining)
        _check(np.array_equal(idx, arr["indices"]), f"Incorrect remaining pool in {folder.name}")
        mu, sd = arr["mean"], arr["spread"]
        if p.name == "random":
            _check(mu.size == sd.size == 0, "Random selection cannot have fitted predictions")
            mu = sd = np.zeros(len(idx))
        _check(len(mu) == len(idx), "Length mismatch in predictions")
        u = utilities(
            mu, sd, policy=p.name, objective=cfg.oracle.objective, alpha=alpha, beta=p.beta, rng=rng
        )
        _check(
            np.allclose(u.acquisition, arr["utility"], rtol=1e-12, atol=1e-12),
            f"Utility mismatch in {folder.name}",
        )
        choice = top_indices(u.acquisition, pool.ids[idx], len(rows))
        for row, j in zip(rows, choice, strict=True):
            _check(
                row["index"] == idx[j]
                and np.isclose(row["utility"], u.acquisition[j], rtol=1e-12, atol=1e-12),
                f"Selection mismatch in {folder.name}",
            )
            if p.name != "random":
                _check(
                    np.allclose(
                        [row[k] for k in ("mean", "spread", "exploitation", "exploration")],
                        [mu[j], sd[j], u.exploitation[j], u.exploration[j]],
                        rtol=1e-12,
                        atol=1e-12,
                    ),
                    f"Selected component mismatch in {folder.name}",
                )


def verify(folder: Path) -> dict:
    """Check internal consistency. Local checksums do not authenticate the data provider."""
    cfg = Run.model_validate(_read(folder / "manifest.json")["config"])
    summary = _read(folder / "summary.json")
    hashes = _read(folder / "outputs.json")
    names = {
        "observations.csv",
        "training.csv",
        "ranked.csv",
        "cycles.csv",
        "summary.json",
        "manifest.json",
    }
    _check(
        names == set(hashes) and all(hashes[k] == digest(folder / k) for k in names),
        "Summary files or manifest have changed",
    )
    library = folder / "library"
    _check(
        _pipeline_files(library) == _read(library / "statistics.json")["hashes"],
        "Library cache changed",
    )
    records = []
    train = []
    checked = 0
    with closing(Pool(library, cfg.library)) as pool:
        available = np.ones(len(pool.ids), bool)
        _check(summary["pool"] == len(pool.ids), "Incorrect pool count")
        last = summary["completed_cycles"]
        _check(0 <= last <= cfg.cycles, "Invalid number of completed rounds")
        for cycle in range(last + 1):
            sub = folder / f"cycle_{cycle:03}"
            _verify(sub)
            rows = _read(sub / "events.json")
            choices = _read(sub / "selection.json")
            expected = (
                cfg.initial_size
                if not cycle
                else min(
                    cfg.batch_size * cfg.oversample, cfg.budget - len(records), int(available.sum())
                )
            )
            _check(
                len(rows) == len(choices) == expected and expected > 0,
                "Incorrect number of queries",
            )
            if cycle == 0:
                initial = initial_indices(len(pool.ids), pool.initial, cfg.initial_size, cfg.seed)
                _check([r["index"] for r in rows] == initial.tolist(), "Incorrect initial sample")
            else:
                if cfg.acquisition.name != "random":
                    _check_fit(sub, train)
                if cfg.save_pool_predictions:
                    _priorities(cfg, sub, pool, available, cycle, rows)
                    checked += 1
            eligible = sorted((r for r in rows if r["eligible"]), key=cfg.rank_key)
            updates = {r["index"] for r in (eligible[: cfg.batch_size] if cycle else eligible)}
            for j, (r, choice) in enumerate(zip(rows, choices, strict=True), 1):
                idx = r["index"]
                _check(
                    set(r) == set(EVENT_FIELDS)
                    and all(r[k] == v for k, v in choice.items())
                    and r["cycle"] == cycle
                    and r["position"] == j
                    and 0 <= idx < len(available)
                    and available[idx]
                    and pool.ids[idx] == r["cid"]
                    and r["smiles"] == pool.structure(idx),
                    f"Duplicate or invalid query in {sub.name}",
                )
                ok = cfg.accepts(r["score"])
                if cfg.pose.mode == "filter":
                    ok = ok and bool(r["pose_passed"])
                _check(
                    ok == r["eligible"] and (idx in updates) == r["in_update"],
                    "Eligibility mismatch",
                )
                available[idx] = False
                if r["in_update"]:
                    train.append(idx)
            records.extend(rows)
        _check(
            last == cfg.cycles or len(records) == min(len(pool.ids), cfg.budget), "Premature stop"
        )
    ranked = sorted((r for r in records if r["eligible"]), key=cfg.rank_key)
    _table(folder / "observations.csv", records)
    _table(folder / "training.csv", [r for r in records if r["in_update"]])
    _table(folder / "ranked.csv", ranked)
    if cfg.refit_final and cfg.acquisition.name != "random":
        _verify(folder / "final")
        _check_fit(folder / "final", train)
    _check(
        summary["objective"] == cfg.oracle.objective
        and summary["attempts"] == len(records) <= cfg.budget
        and summary["in_training"] == len(train)
        and summary["eligible"] == len(ranked)
        and summary["scored"] == sum(r["score"] is not None for r in records)
        and summary["best_cid"] == ranked[0]["cid"],
        "Incorrect summary counts",
    )
    return {
        "verified": True,
        "attempts": len(records),
        "rounds": last,
        "rounds_with_priorities_checked": checked,
        "training_labels": len(train),
    }
