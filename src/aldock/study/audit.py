"""Read-only consistency checks of complete rounds and a pending docking queue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aldock.study.checks import ledger, mode_check, pick
from aldock.study.design import read_plan
from aldock.study.dock_batch import file_hash
from aldock.study.parameters import settings
from aldock.study.workflow import Study


def verify_attempts(root, cycle, queue, *, deep=False):
    folder = root / f"poses_{cycle:02d}"
    design = folder / "design.json"
    if not design.exists():
        return {"attempted": 0, "docked": 0, "statuses": {}}
    spec = json.loads(design.read_text())
    if spec["queue"] != file_hash(root / f"queue_{cycle:02d}.parquet") or spec[
        "n_requested"
    ] != len(queue):
        raise ValueError("Docking queue changed")
    summary = {}
    for item in queue.itertuples(index=False):
        file = folder / f"{item.index}.json"
        if not file.exists():
            continue
        result = json.loads(file.read_text())
        if (
            result["index"] != item.index
            or result["CID"] != item.CID
            or result["target"] != spec["target"]
        ):
            raise ValueError("Incorrect docking record")
        status = result["status"]
        if status not in {"docked", "invalid_ligand_or_pose", "timeout", "engine_failed"}:
            raise ValueError("Unknown docking status")
        if deep and status == "docked":
            for suffix in ["sdf", "pdbqt"]:
                if file_hash(folder / f"{item.index}.{suffix}.gz") != result[f"{suffix}_sha256"]:
                    raise ValueError("Docking file digest mismatch")
        summary[status] = summary.get(status, 0) + 1
    return dict(attempted=sum(summary.values()), docked=summary.get("docked", 0), statuses=summary)


def verify_queue(d, ref, threshold=None):
    from aldock.study.screen_library import MIN_SIM, describe, reference

    fp = reference(ref)
    for item in d.itertuples(index=False):
        row = describe(item.row, item.CID, item.SMILES, [fp])
        if (
            row is None
            or row[3] != item.key
            or row[6] != item.fp
            or row[7] != item.similarity
            or row[-1]
            or row[7] < (MIN_SIM if threshold is None else threshold)
        ):
            raise ValueError("Incorrect structural eligibility or fingerprint")


def inspect(study, name, *, deep=False):
    study.verify(name)
    root = study.runs / name
    plan = read_plan(root)
    params = settings(plan)
    target = study.inputs[name][-1].name
    rounds = []
    completed = -1
    pending = False
    endpoint = study.last_round(name)
    for cycle in range(endpoint + 1):
        queue = root / f"queue_{cycle:02d}.parquet"
        if not queue.exists():
            if (root / f"scores_{cycle:02d}/audit.json").exists():
                raise ValueError("Missing original queue")
            pending = True
            continue
        if pending:
            raise ValueError("Subsequent round created before prior rounds closed")
        frame = pd.read_parquet(queue)
        if (
            not frame.CID.is_unique
            or not frame["index"].is_unique
            or not frame.key.is_unique
            or len(frame) != (plan.initial if cycle == 0 else plan.batch * 2)
            or not frame.cycle.eq(cycle).all()
        ):
            raise ValueError("Invalid query ledger")
        if deep:
            verify_queue(frame, study.inputs[name][1], params.similarity_min)
        if cycle:
            from aldock.study.campaign import verify_selection

            verify_selection(root, cycle, plan, readonly=True)
        stats = verify_attempts(root, cycle, frame, deep=deep)
        current = dict(cycle=cycle, requests=len(frame), **stats)
        audit = root / f"scores_{cycle:02d}/audit.json"
        if audit.is_file():
            recorded = json.loads(audit.read_text())
            actual = mode_check(root, cycle, verify_poses=deep)
            if any(recorded[k] != v for k, v in actual.items()) or stats["attempted"] != len(frame):
                raise ValueError("Score audit failed")
            e = pd.read_parquet(audit.parent / "evaluated.parquet")
            if not np.array_equal(pick(e, cycle, plan), e.in_training):
                raise ValueError("Invalid training subset")
            valid = e[e.status == "scored"]
            if not np.array_equal(
                valid.passes,
                valid.fitted_rmsd.le(params.thresholds.rmsd_angstrom)
                & valid.direction_jaccard.ge(params.thresholds.residue_jaccard),
            ):
                raise ValueError("Incorrect template rule")
            if file_hash(audit.parent / "evaluated.parquet") != recorded["evaluated_sha256"]:
                raise ValueError("Changed pose validation")
            completed = cycle
            current.update(
                accepted=int(e.in_training.sum()),
                scored=actual["scored"],
                template_passed=recorded["passes"],
            )
        else:
            pending = True
        rounds.append(current)
    if completed >= 0:
        closed = ledger(root, completed)
        if not closed.key.is_unique:
            raise ValueError("Repeated graph")
    return dict(
        run=name,
        target=target,
        closed_through=completed,
        schedule_cycles=plan.cycles,
        expected_final=endpoint,
        finished=completed == endpoint,
        rounds=rounds,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--names", nargs="+")
    p.add_argument(
        "--deep",
        action="store_true",
        help="Recompute fingerprints and hash the archived pose files.",
    )
    a = p.parse_args(argv)
    study = Study(a.config, a.names)
    print(json.dumps([inspect(study, n, deep=a.deep) for n in study.inputs], indent=2))


if __name__ == "__main__":
    main()
