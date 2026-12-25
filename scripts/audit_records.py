"""Check saved study records, restore trusted model weights and rebuild nominations offline.

Requires the optional per-target run records and the joint frozen assignment list.
No engines, catalogue, full prediction matrices, retraining or network access.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from aldock.config import ModelSpec
from aldock.models import split_indices
from aldock.study.assays import frozen
from aldock.study.checks import ledger, mode_check, pick, require
from aldock.study.chemprop_fit import Graphs, Member
from aldock.study.design import read_plan
from aldock.study.dock_batch import file_hash
from aldock.study.parameters import settings
from aldock.study.prioritize import export
from aldock.study.protocol import read_protocol
from aldock.study.shortlist import freeze, representatives


def read(path):
    return json.loads(path.read_text())


def committee(root, cycle, plan, observations, size):
    folder = root / f"selection_{cycle:02d}"
    record = read(folder / "record.json")
    require(
        file_hash(folder / "record.json") == read(folder / "verified.json")["record_sha256"],
        "Unverified selection",
    )
    for name, field in (
        ("top.parquet", "selection"),
        ("inputs.json", "inputs"),
        ("committee.json", "committee"),
    ):
        require(file_hash(folder / name) == record[f"{field}_sha256"], f"Changed {name}")
    seed = plan.seed + 1009 * cycle
    meta = read(folder / "inputs.json")
    audits = [file_hash(root / f"scores_{i:02d}/audit.json") for i in range(cycle)]
    require(
        meta["plan"] == asdict(plan)
        and meta["rng_seed"] == seed
        and meta["earlier_rounds"] == audits,
        "Changed training history",
    )
    previous = observations[observations.cycle < cycle]
    tr = previous.loc[
        previous.in_training, ["CID", "key", "SMILES", "CNNaffinity", "cycle"]
    ].reset_index(drop=True)
    source = folder / "training.parquet"
    model = read(folder / "model.json")
    require(file_hash(source) == model["training_sha256"], "Changed training table")
    pd.testing.assert_frame_equal(tr, pd.read_parquet(source), check_exact=True)
    info = read(folder / "committee.json")
    require(
        len(tr) == record["n_training"] == info["n_training"]
        and len(previous) == record["n_attempted_previously"],
        "History size changed",
    )
    net = settings(plan).network
    spec = ModelSpec(
        device="cpu",
        validation_fraction=net.validation_fraction,
        validation_split=net.validation_split,
    )
    groups = None
    if spec.validation_split == "scaffold":
        from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

        groups = [MurckoScaffoldSmiles(smiles=s, includeChirality=False) for s in tr.SMILES]
    fit, val = split_indices(len(tr), spec, seed, groups)
    np.testing.assert_array_equal(val, info["validation_indices"])
    require(
        len(val) == info["n_validation"] and not np.intersect1d(fit, val).size,
        "Invalid validation split",
    )
    y = tr.CNNaffinity.to_numpy(dtype=float)[fit]
    query = pd.read_parquet(root / f"queue_{cycle:02d}.parquet")
    top = pd.read_parquet(folder / "top.parquet")
    require(
        len(query) == len(top) == 2 * plan.batch and set(query.key).isdisjoint(set(previous.key)),
        "Query leakage",
    )
    cols = ["row", "pool_index", "CID"]
    pd.testing.assert_frame_equal(query[cols], top[cols], check_exact=True)
    idx = np.linspace(0, len(query) - 1, num=min(len(query), size), dtype=int)
    graphs = Graphs(query.SMILES.iloc[idx])
    points = 0
    largest = 0.0
    require(len(info["members"]) == plan.members, "Committee size changed")
    for j, meta in enumerate(info["members"]):
        path = folder / f"member_{j}.pt"
        require(
            meta["file"] == path.name and file_hash(path) == meta["sha256"],
            "Checkpoint identity mismatch",
        )
        m = Member.load(path, "cpu")
        require(
            m.split_seed == seed
            and m.seed == meta["seed"] == seed + 100003 * j
            and m.options == net,
            "Wrong model configuration",
        )
        require(
            m.epoch == meta["epoch"] and m.best_loss == meta["validation_mse"],
            "Validation record mismatch",
        )
        np.testing.assert_array_equal(m.validation, val)
        np.testing.assert_allclose(
            [m.center, m.scale], [y.mean(), y.std() or 1.0], rtol=0, atol=1e-12
        )
        pred = m.predict(graphs, np.arange(len(idx)))
        saved = top[f"member_{j}"].to_numpy()[idx]
        np.testing.assert_allclose(pred, saved, rtol=0, atol=1e-4)
        largest = max(largest, float(np.abs(pred - saved).max()))
        points += len(idx)
    return dict(
        cycle=cycle,
        training=len(tr),
        validation=len(val),
        checkpoints=plan.members,
        checked_predictions=points,
        max_abs_error=largest,
    )


def rebuild(source, destination, protocol, name, sample):
    root = source / name
    plan = read_plan(root)
    require(protocol.plan(name) == plan, "Protocol differs from recorded plan")
    n = protocol.design.acquisitions
    observations = ledger(root, n)
    histories = []
    for i in range(n + 1):
        info = mode_check(root, i, verify_poses=False)
        record = read(root / f"scores_{i:02d}/audit.json")
        require(all(record[k] == v for k, v in info.items()), "Changed mode summary")
        obs = observations[observations.cycle == i].reset_index(drop=True)
        require(np.array_equal(pick(obs, i, plan), obs.in_training), "Changed admission rule")
        if i:
            histories.append(committee(root, i, plan, observations, sample))
            print(name, i, histories[-1]["checked_predictions"], "verified predictions", flush=True)
    # Write only to a new folder. Expose precisely the read-only inputs needed by ledger().
    target = destination / name
    target.mkdir()
    for path in [
        root / "design.json",
        root / "initial.json",
        *root.glob("queue_*.parquet"),
        *root.glob("selection_*"),
        *root.glob("scores_*"),
    ]:
        (target / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
    representatives(target, replace(plan, cycles=n))
    return dict(requested=len(observations), rounds=histories)


def audit(runs, protocol, output, sample):
    if not 1 <= sample <= 4096:
        raise ValueError("Choose 1 to 4096 prediction checks per member")
    prefix = "frozen_" + "_".join(sorted(protocol.targets))
    reference = runs / prefix
    original = frozen(reference)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        dest = Path(temp)
        results = {t: rebuild(runs, dest, protocol, t, sample) for t in protocol.targets}
        locked = output / prefix
        freeze({t: dest / t for t in protocol.targets}, locked, protocol.design.clusters)
        for path in locked.iterdir():
            require(
                file_hash(path) == file_hash(reference / path.name),
                f"Different rebuilt file {path.name}",
            )
        pd.testing.assert_frame_equal(original, frozen(locked), check_exact=True)
    tier = export(locked, output / "priority", protocol.design.priority_per_target)
    summary = dict(
        targets=results,
        order_sha256=tier["order_sha256"],
        priority_products=tier["priority_products"],
        fits_repeated=False,
        docking_repeated=False,
        status="passed",
    )
    (output / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/primary.yml"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--sample", type=int, default=16, help="Evenly spaced acquired products per network"
    )
    args = p.parse_args()
    print(json.dumps(audit(args.runs, read_protocol(args.config), args.out, args.sample), indent=2))
