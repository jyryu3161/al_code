"""Full-library acquisition with independent verification at the cutoff.

One row is retained for every remaining eligible compound, including each
ensemble member's prediction. Normalization happens only after concatenation.
Neither a reference activity nor a future docking score occurs in these tables.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import pandas as pd
import torch

from aldock.acquisition import linear_weight, utilities
from aldock.config import ModelSpec
from aldock.study.checks import ledger
from aldock.study.chemprop_fit import Graphs, Member, fit_committee
from aldock.study.design import Plan, atomic_table, verified_parts, write_queue
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.graph_store import batches, decode
from aldock.study.parameters import DEFAULT, settings


def priority_indices(scores, ids, count):
    """Find the exact global top k including deterministic tie-breaking."""
    x = np.asarray(scores, dtype=np.float64)
    keys = np.asarray(ids)
    if keys.dtype.kind not in {"O", "U"}:
        keys = keys.astype(str)
    if (
        x.ndim != 1
        or keys.shape != x.shape
        or not 0 < count <= len(keys)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid ranking inputs")
    if pd.isna(keys).any() or not pd.Index(keys).is_unique or np.any(keys == ""):
        raise ValueError("Expected distinct nonempty IDs")
    cutoff = np.partition(x, len(x) - count)[len(x) - count]
    above = np.flatnonzero(x > cutoff)
    tied = np.flatnonzero(x == cutoff)
    tied = tied[np.argsort(keys[tied], kind="stable")[: count - len(above)]]
    top = np.concatenate([above, tied])
    return top[np.lexsort((keys[top], -x[top]))]


def _save_or_check(frame, path):
    if path.exists():
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path), check_exact=True)
    else:
        atomic_table(frame, path)


def train(working, obs, plan, seed):
    tr = obs.loc[obs.in_training, ["CID", "key", "SMILES", "CNNaffinity", "cycle"]].reset_index(
        drop=True
    )
    if not len(tr) or not tr.key.is_unique:
        raise ValueError("No usable training data or repeated graph")
    training = working / "training.parquet"
    _save_or_check(tr, training)
    net = settings(plan).network
    spec = ModelSpec(
        device=plan.device,
        validation_split=net.validation_split,
        validation_fraction=net.validation_fraction,
    )
    groups = None
    if spec.validation_split == "scaffold":
        from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

        groups = [MurckoScaffoldSmiles(smiles=s, includeChirality=False) for s in tr.SMILES]
    lock_design(
        working / "model.json",
        dict(
            training_sha256=file_hash(training),
            name="Chemprop MoleculeModel",
            graph="directed bond",
            chemprop=version("chemprop"),
            torch=str(torch.__version__),
            rdkit=version("rdkit"),
            seed=seed,
            split=spec.validation_split,
            validation=spec.validation_fraction,
            members=plan.members,
            aggregation="mean",
            sd_ddof=0,
            **({"options": net.model_dump()} if net != DEFAULT.network else {}),
        ),
    )
    done = working / "committee.json"
    if not done.exists():
        graphs = Graphs(tr.SMILES)
        committee = fit_committee(
            graphs,
            np.arange(len(tr)),
            tr.CNNaffinity.to_numpy(),
            spec,
            seed,
            groups=groups,
            members=plan.members,
            options=net,
        )
        records = []
        for i, m in enumerate(committee):
            path = working / f"member_{i}.pt"
            m.save(path)
            check = Member.load(path, plan.device)
            test = np.arange(min(len(tr), 64))
            np.testing.assert_array_equal(m.predict(graphs, test), check.predict(graphs, test))
            records.append(
                dict(
                    file=path.name,
                    sha256=file_hash(path),
                    seed=m.seed,
                    epoch=m.epoch,
                    validation_mse=m.best_loss,
                )
            )
        lock_design(
            done,
            dict(
                n_training=len(tr),
                n_validation=len(committee[0].validation),
                validation_indices=committee[0].validation.tolist(),
                members=records,
            ),
        )
    meta = json.loads(done.read_text())
    members = []
    for entry in meta["members"]:
        file = working / entry["file"]
        if file_hash(file) != entry["sha256"]:
            raise ValueError("Changed model checkpoint")
        m = Member.load(file, plan.device)
        if m.options != net:
            raise ValueError("Checkpoint settings differ from the study")
        if m.split_seed != seed or m.validation.tolist() != meta["validation_indices"]:
            raise ValueError("Mismatched ensemble split")
        members.append(m)
    if len(set(m.seed for m in members)) != plan.members or len(members) != plan.members:
        raise ValueError("Incomplete ensemble")
    return members


def predict_graphs(graph, models, device):
    """Use the public Chemprop forward function for all ensemble members."""
    rows = []
    predictions = []
    with torch.inference_mode():
        for indices, fields in batches(graph):
            batch = decode(fields, device)
            values = torch.stack([m.predict_batch(batch) for m in models], dim=1)
            pred = values.cpu().numpy()
            if pred.shape != (len(indices), len(models)) or not np.isfinite(pred).all():
                raise ValueError("Malformed graph prediction")
            rows.append(indices)
            predictions.append(pred)
    return np.concatenate(rows), np.concatenate(predictions)


def verify_graph_cache(catalogue):
    graphs = catalogue.parent / "graphs"
    features = catalogue.parent / "features"
    design = json.loads((graphs / "design.json").read_text())
    if design["inputs"] != file_hash(features / "design.json") or design["chemprop"] != version(
        "chemprop"
    ):
        raise ValueError("Graph cache and library disagree")
    if (
        json.loads((features / "design.json").read_text())
        != json.loads((catalogue / "catalogue.json").read_text())["design"]
    ):
        raise ValueError("Design mismatch")
    complete = json.loads((graphs / "complete.json").read_text())
    for name, h in complete["checksums"].items():
        if file_hash(graphs / name) != h:
            raise ValueError("Modified graph cache")
    return complete


def _pending(block, excluded):
    if not len(block):
        return np.array([], dtype=bool)
    idx = block.pool_index.to_numpy()
    if idx.min() < 0 or idx.max() >= len(excluded):
        raise ValueError("Invalid library index")
    return ~excluded[idx]


def predict_pool(working, catalogue, obs, models, device):
    graphs = catalogue.parent / "graphs"
    complete = verify_graph_cache(catalogue)
    size = json.loads((catalogue / "catalogue.json").read_text())["counts"]["eligible"]
    used = obs[obs.pool_index.ge(0)]
    excluded = np.zeros(size, dtype=bool)
    excluded[used.pool_index.to_numpy(dtype=int)] = True
    if int(excluded.sum()) != len(used):
        raise ValueError("Repeated pool entry")
    member_cols = [f"member_{i}" for i in range(len(models))]
    out = working / "blocks"
    out.mkdir(exist_ok=True)
    lock_design(
        out / "design.json",
        dict(
            ensemble=file_hash(working / "committee.json"),
            library=file_hash(catalogue / "catalogue.json"),
            cache=file_hash(graphs / "complete.json"),
            training=file_hash(working / "training.parquet"),
            history=file_hash(working / "inputs.json"),
        ),
    )
    frames = []
    start = monotonic()
    offset = 0
    for k, part in enumerate(verified_parts(catalogue), 1):
        stem = part.stem
        block = pd.read_parquet(part, columns=["row", "pool_index", "CID"])
        if not np.array_equal(block.pool_index, np.arange(offset, offset + len(block))):
            raise ValueError("Inconsistent library enumeration")
        offset += len(block)
        available = block.loc[_pending(block, excluded)].reset_index(drop=True)
        if not len(available):
            continue
        graph = graphs / f"{stem}.npz"
        if f"{stem}.json" not in complete["checksums"]:
            raise ValueError("Missing graph record")
        source = json.loads((catalogue.parent / "features" / f"{stem}.json").read_text())["sha256"]
        if json.loads(graph.with_suffix(".json").read_text())["source"] != source:
            raise ValueError("Graph provenance error")
        file = out / part.name
        record = file.with_suffix(".json")
        if record.exists():
            if file_hash(file) != json.loads(record.read_text())["sha256"]:
                raise ValueError("Changed predictions")
            data = pd.read_parquet(file)
            pd.testing.assert_frame_equal(available, data[available.columns], check_exact=True)
        else:
            rows, pred = predict_graphs(graph, models, device)
            if (np.diff(rows) <= 0).any():
                raise ValueError("Invalid graph order")
            idx = np.searchsorted(rows, available.row)
            if np.any(idx >= len(rows)) or not np.array_equal(rows[idx], available.row):
                raise ValueError("A supplier entry has no matching graph")
            data = available.copy()
            data[member_cols] = pred[idx]
            atomic_table(data, file)
            lock_design(record, dict(sha256=file_hash(file), n=len(data)))
        frames.append(data)
        if k % 10 == 0:
            print(
                "Scored blocks", k, complete["n_files"], round(monotonic() - start, 2), flush=True
            )
    if offset != size or not frames:
        raise ValueError("Insufficient candidates")
    scores = pd.concat(frames, ignore_index=True)
    if not np.array_equal(scores.pool_index, np.flatnonzero(~excluded)):
        raise ValueError("Incomplete scoring of eligible pool")
    members = scores[member_cols].to_numpy(dtype=np.float64)
    scores["mu"] = members.mean(1)
    scores["sigma"] = members.std(1, ddof=0)
    return scores


def choose(scores, plan, cycle):
    params = settings(plan)
    weight = (
        linear_weight(cycle, plan.cycles, params.exploration_start, params.exploration_end)
        if plan.policy == "weighted"
        else 0.0
    )
    values = utilities(
        scores["mu"],
        scores.sigma,
        objective="maximize",
        alpha=weight,
        policy="random" if plan.policy == "random" else "weighted",
        rng=np.random.default_rng(plan.seed + cycle),
    )
    scores["utility"] = values.exploitation
    scores["uncertainty"] = values.exploration
    scores["acquisition"] = values.acquisition
    loc = priority_indices(values.acquisition, scores.CID, 2 * plan.batch)
    return loc, weight


def materialize(catalogue, selected):
    # Read only the structural blocks represented in this exact selection.
    rows = []
    for part, subset in selected.groupby((selected.row // 10000) * 10000):
        source = catalogue / "catalogue_parts" / f"{part:08d}.parquet"
        data = pd.read_parquet(source)
        rows.append(data.loc[data.pool_index.isin(subset.pool_index)])
    full = pd.concat(rows).set_index("pool_index").loc[selected.pool_index].reset_index()
    if not np.array_equal(full.CID, selected.CID) or not np.array_equal(full.row, selected.row):
        raise ValueError("Selection identity mismatch")
    full["origin"] = "active"
    full["index"] = full.pool_index
    return full


def select(root: Path, catalogue: Path, cycle: int, plan: Plan):
    if not 1 <= cycle <= plan.cycles:
        raise ValueError("Invalid cycle")
    work = root / f"selection_{cycle:02d}"
    work.mkdir(parents=True, exist_ok=True)
    obs = ledger(root, cycle - 1)
    seed = plan.seed + cycle * 1009
    previous = [file_hash(root / f"scores_{i:02d}/audit.json") for i in range(cycle)]
    lock_design(
        work / "inputs.json",
        dict(
            plan=asdict(plan),
            cycle=cycle,
            rng_seed=seed,
            earlier_rounds=previous,
            catalogue=file_hash(catalogue / "catalogue.json"),
        ),
    )
    began = monotonic()
    cpu = process_time()
    resumed = (work / "committee.json").exists() or (work / "model.json").exists()
    if getattr(plan, "surrogate", "chemprop") == "chemprop":
        net = train(work, obs, plan, seed)
        scores = predict_pool(work, catalogue, obs, net, plan.device)
    else:
        from aldock.study.fingerprint_fit import fit_predict

        scores = fit_predict(work, catalogue, obs, plan, seed)
    predicted_at = monotonic()
    loc, weight = choose(scores, plan, cycle)
    selected = scores.iloc[loc].reset_index(drop=True)
    path = work / "predictions.parquet"
    _save_or_check(scores, path)
    _save_or_check(selected, work / "top.parquet")
    rows = materialize(catalogue, selected)
    if set(rows.key) & set(obs.key) or set(rows.CID) & set(obs.CID):
        raise ValueError("Repeated query")
    digest = write_queue(rows, root, cycle)
    record = dict(
        cycle=cycle,
        alpha=weight,
        policy=plan.policy,
        objective="maximize",
        n_attempted_previously=len(obs),
        n_training=int(obs.in_training.sum()),
        pool=len(scores),
        n_selected=len(selected),
        cutoff=float(selected.acquisition.min()),
        limits={
            name: [float(scores[name].min()), float(scores[name].max())] for name in ["mu", "sigma"]
        },
        inputs_sha256=file_hash(work / "inputs.json"),
        committee_sha256=file_hash(work / "committee.json"),
        predictions_sha256=file_hash(path),
        selection_sha256=file_hash(work / "top.parquet"),
        queue_sha256=digest,
    )
    lock_design(work / "record.json", record)
    verify_selection(root, cycle, plan)
    if not (work / "timing.json").exists():
        lock_design(
            work / "timing.json",
            dict(
                resumed=resumed,
                cycle=cycle,
                fit_and_predict_s=predicted_at - began,
                select_and_verify_s=monotonic() - predicted_at,
                elapsed_s=monotonic() - began,
                process_cpu_s=process_time() - cpu,
                scope="surrogate, full-pool inference, acquisition, write and verification",
            ),
        )
    print(root.name, record, flush=True)
    return rows


def verify_selection(root, cycle, plan, *, readonly=False):
    """An independent full sort checks the sign, scope and ties, without the ranking helper."""
    work = root / f"selection_{cycle:02d}"
    record = json.loads((work / "record.json").read_text())
    for filename, key in [
        ("inputs.json", "inputs"),
        ("committee.json", "committee"),
        ("predictions.parquet", "predictions"),
        ("top.parquet", "selection"),
    ]:
        if file_hash(work / filename) != record[f"{key}_sha256"]:
            raise ValueError("Modified selection artifact")
    q = root / f"queue_{cycle:02d}.parquet"
    if file_hash(q) != record["queue_sha256"]:
        raise ValueError("Modified queue")
    queue = pd.read_parquet(q)
    predicted = pd.read_parquet(work / "predictions.parquet")
    observed = ledger(root, cycle - 1)
    prior = observed.loc[observed.pool_index.ge(0), "pool_index"].to_numpy()
    n = json.loads((root / "initial.json").read_text())["size"]
    eligible = np.ones(n, dtype=bool)
    eligible[prior] = False
    if not np.array_equal(predicted.pool_index, np.flatnonzero(eligible)):
        raise ValueError("Omitted, repeated or previously evaluated candidate")
    if not predicted.CID.is_unique or not predicted.row.is_unique:
        raise ValueError("Duplicate candidate")
    tr = observed.loc[
        observed.in_training, ["CID", "key", "SMILES", "CNNaffinity", "cycle"]
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(tr, pd.read_parquet(work / "training.parquet"), check_exact=True)
    if getattr(plan, "surrogate", "chemprop") == "chemprop":
        v = np.stack([predicted[f"member_{j}"] for j in range(plan.members)]).astype(np.float64)
        mu = v.mean(0)
        sd = v.std(0, ddof=0)
    else:
        from aldock.study.fingerprint_fit import verify_draws

        mu, sd = verify_draws(work, plan, predicted)

    def scale(a):
        return (a - np.min(a)) / (np.ptp(a) or 1.0)

    params = settings(plan)
    step = (cycle - 1) / max(plan.cycles - 1, 1)
    weight = (
        (params.exploration_start * (1 - step) + params.exploration_end * step)
        if plan.policy == "weighted"
        else 0.0
    )
    if not np.isclose(weight, record["alpha"], rtol=0, atol=1e-15):
        raise ValueError("Wrong exploration schedule")
    ref = (1 - record["alpha"]) * scale(mu) + record["alpha"] * scale(sd)
    if plan.policy == "random":
        ref = np.random.default_rng(plan.seed + cycle).random(len(mu))
    for column, value in [
        ("mu", mu),
        ("sigma", sd),
        ("utility", scale(mu)),
        ("uncertainty", scale(sd)),
        ("acquisition", ref),
    ]:
        np.testing.assert_allclose(predicted[column], value, rtol=0, atol=1e-12)
    order = np.lexsort((predicted.CID.to_numpy(), -ref))[: plan.batch * 2]
    best = predicted.iloc[order].reset_index(drop=True)
    pd.testing.assert_frame_equal(best, pd.read_parquet(work / "top.parquet"), check_exact=True)
    pd.testing.assert_frame_equal(
        best[["pool_index", "row", "CID"]], queue[["pool_index", "row", "CID"]], check_exact=True
    )
    if set(queue.key) & set(observed.key):
        raise ValueError("Prior graph resubmitted")
    if readonly and not (work / "verified.json").is_file():
        raise ValueError("Missing verification record")
    lock_design(
        work / "verified.json",
        dict(
            choices=len(queue),
            pool=len(predicted),
            maximized=True,
            record_sha256=file_hash(work / "record.json"),
        ),
    )
    return True
