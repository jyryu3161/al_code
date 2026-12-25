"""Independently audit selected IDs, objective direction, eligibility and scored modes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aldock.study.design import atomic_table
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.parameters import settings
from aldock.study.template import Gate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mode_check(root: Path, cycle: int, verify_poses=True):
    ledger = observations(root, cycle)
    folder = root / f"scores_{cycle:02d}"
    modes = pd.read_parquet(folder / "modes.parquet")
    q = ledger[ledger.status == "scored"].copy()
    require(ledger.CID.is_unique and ledger["index"].is_unique, "Duplicate query")
    require(
        len(modes) > 0 and not modes.duplicated(["index", "pose"]).any(),
        "Missing or duplicate modes",
    )
    require(set(modes["index"]) == set(q["index"]), "Missing or extra scored structures")
    require(
        np.isfinite(
            modes[
                [
                    "CNNaffinity",
                    "CNNscore",
                    "vina_energy",
                    "coordinate_error_A",
                    "CNNaffinity_variance",
                ]
            ].to_numpy()
        ).all(),
        "Non-finite mode information",
    )
    require(modes.coordinate_error_A.between(0, 0.002).all(), "Displaced heavy atoms")
    require(modes.CNNscore.between(0, 1).all(), "CNNscore out of range")
    require(modes.CNNaffinity_variance.ge(0).all(), "Negative variance")
    names = [f"m{i:08d}p{j:03d}" for i, j in zip(modes["index"], modes.pose, strict=True)]
    require(names == modes.name.tolist(), "Wrong molecule / pose identifier")
    ranked = modes.sort_values(["index", "CNNaffinity", "pose"], ascending=[True, False, True])
    top = ranked.drop_duplicates("index").set_index("index").sort_index()
    s = q.set_index("index").sort_index()
    for name in ("CNNaffinity", "CNNscore", "vina_energy", "pose", "CNNaffinity_variance"):
        require(np.array_equal(top[name], s[name]), f"Wrong best pose or score in {name}")
    by_id = modes.groupby("index", sort=True)
    require(np.array_equal(by_id.vina_energy.min(), s.vina_min), "Wrong minimum energy")
    require(np.array_equal(by_id.size(), s.n_modes), "Mode counts disagree")
    require(
        (by_id.pose.min() == 1).all() and (by_id.pose.max() == by_id.size()).all(),
        "Missing mode number",
    )
    first = modes[modes.pose.eq(1)].set_index("index").sort_index()
    require(np.array_equal(first.CNNaffinity, s.affinity_pose1), "Incorrect first-pose comparison")
    require(np.array_equal(first.vina_energy, s.vina_min), "First mode is not a Vina minimum")
    if verify_poses:
        for i, digest in zip(s.index, s.best_sha256, strict=True):
            require(file_hash(folder / f"{i}.sdf.gz") == digest, "Changed pose file")
    return dict(
        cycle=cycle,
        requested=len(ledger),
        scored=len(q),
        modes=len(modes),
        max_displacement_A=float(modes.coordinate_error_A.max()),
        different_from_vina=int((s.pose != 1).sum()),
        ledger_sha256=file_hash(folder / "results.parquet"),
        modes_sha256=file_hash(folder / "modes.parquet"),
    )


def observations(root, k):
    score = root / f"scores_{k:02d}"
    queue = root / f"queue_{k:02d}.parquet"
    design = json.loads((score / "design.json").read_text())
    if file_hash(queue) != design["docking"]["queue"]:
        raise ValueError("Queue identity changed")
    d = pd.read_parquet(score / "results.parquet")
    q = pd.read_parquet(queue)
    pd.testing.assert_frame_equal(q.drop(columns="fp"), d[q.columns.drop("fp")])
    return d


def pick(d, cycle, plan):
    """Pass the initial set or the highest-affinity valid update up to the cap."""
    valid = d.status.eq("scored")
    if plan.template:
        valid &= d.passes.eq(True)
    ids = d.loc[valid].sort_values(["CNNaffinity", "CID"], ascending=[False, True]).index
    if cycle:
        ids = ids[: plan.batch]
    return d.index.isin(ids)


def evaluate(root, cycle, ref, receptor, plan):
    report = mode_check(root, cycle)
    inspect = Gate(receptor, ref, settings(plan).thresholds)
    d = observations(root, cycle)
    if not d.cycle.eq(cycle).all() or len(d) != (2 * plan.batch if cycle else plan.initial):
        raise ValueError("Incorrect query count or round")
    if cycle and not (d.origin.eq("active").all() and d.pool_index.ge(0).all()):
        raise ValueError("Acquired structures must come from the screening library")
    results = [
        inspect.record(root, cycle, row)
        for row in d.loc[d.status.eq("scored")].itertuples(index=False)
    ]
    details = pd.DataFrame(results)
    data = d.merge(details, how="left", on="index", validate="one_to_one")
    data["in_training"] = pick(data, cycle, plan)
    folder = root / f"scores_{cycle:02d}"
    path = folder / "evaluated.parquet"
    if path.exists():
        pd.testing.assert_frame_equal(data, pd.read_parquet(path), check_exact=True)
    else:
        atomic_table(data, path)
    report.update(
        evaluated_sha256=file_hash(path),
        reference_bonds=inspect.contacts.reference,
        reference_residues=sorted(inspect.contacts.residues),
        passes=int(details.passes.sum()),
        fixed_passes=int(details.fixed_passes.sum()),
        underdetermined=int(details.underdetermined.sum()),
        timeouts=int(details.mcs_status.eq("timeout").sum()),
        added=int(data.in_training.sum()),
        poses_with_hbond_match=int(details.direction_ok.sum()),
        fit_within_2A=int(details.fitted_rmsd.le(2.0).sum()),
        no_template_filter=not plan.template,
        queue_sha256=file_hash(root / f"queue_{cycle:02d}.parquet"),
    )
    lock_design(folder / "audit.json", report)
    print(root.name, cycle, len(d), report["scored"], report["passes"], report["added"], flush=True)
    return data


def ledger(root, last):
    """Join only closed rounds. Failed attempts also permanently leave the pool."""
    if last < 0:
        raise ValueError("Initialization required")
    parts = []
    for cycle in range(last + 1):
        folder = root / f"scores_{cycle:02d}"
        report = json.loads((folder / "audit.json").read_text())
        q = root / f"queue_{cycle:02d}.parquet"
        path = folder / "evaluated.parquet"
        if file_hash(q) != report["queue_sha256"] or file_hash(path) != report["evaluated_sha256"]:
            raise ValueError("Modified observations or queue")
        if cycle:
            expected = json.loads((root / f"selection_{cycle:02d}/record.json").read_text())[
                "queue_sha256"
            ]
        else:
            expected = json.loads((root / "initial.json").read_text())["queue_sha256"]
        if report["queue_sha256"] != expected:
            raise ValueError("Wrong original requests")
        x = pd.read_parquet(path)
        if (
            not x.cycle.eq(cycle).all()
            or x.in_training.sum() != report["added"]
            or len(x) != report["requested"]
        ):
            raise ValueError("Invalid training count")
        parts.append(x)
    allrows = pd.concat(parts, ignore_index=True)
    if not all(allrows[k].is_unique for k in ("CID", "key", "index")):
        raise ValueError("A previously requested molecule was queried again")
    if not np.isfinite(allrows.loc[allrows.in_training, "CNNaffinity"]).all():
        raise ValueError("Training includes unscored data")
    return allrows
