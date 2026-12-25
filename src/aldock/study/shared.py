"""Reuse matched initial measurements within a new prospective comparison.

The donor is the weighted, random-initialization ablation for the same seed.
No files from a previous screen or from post-initial acquisition are accepted.
Only identical input queues, or whole rescoring blocks at their start, qualify.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

from aldock.study.dock_batch import file_hash, lock_design, pending
from aldock.study.workflow import Study
from aldock.vina_gnina import atomic_write, seed_for


def load(path):
    return json.loads(path.read_text())


def matched(donor, recipient):
    if donor.resolve() == recipient.resolve():
        raise ValueError("Select two distinct runs")
    original = load(donor / "design.json")
    other = load(recipient / "design.json")
    for key in (
        "catalogue_sha256",
        "reference_sha256",
        "receptor_sha256",
        "target",
        "label",
        "objective",
        "center",
        "version",
    ):
        if original[key] != other[key]:
            raise ValueError(f"Study mismatch for {key}")
    if any(
        spec["prior_outcomes_used"] or spec["panel_sha256"] is not None
        for spec in (original, other)
    ):
        raise ValueError("Matched initialization must be random and fresh")
    if load(donor / "engines.json") != load(recipient / "engines.json"):
        raise ValueError("Changed engines")
    a, b = original["plan"], other["plan"]
    if a["policy"] != "weighted" or not a["template"] or "surrogate" in a:
        raise ValueError("The donor must be the template-guided ablation")
    if donor.name != f"{original['target']}_weighted_{a['seed']}":
        raise ValueError("Invalid donor run name")
    for k in (
        "seed",
        "exhaustiveness",
        "modes",
        "energy_range",
        "box",
        "timeout_s",
        "cnn_seed",
        "cnn_chunk",
        "vina_seed",
    ):
        if a[k] != b[k]:
            raise ValueError(f"Different initial settings for {k}")
    n = b["initial"]
    if (
        n > a["initial"]
        or (n != a["initial"] and n % a["cnn_chunk"])
        or b.get("draw_total", n) != a["initial"]
    ):
        raise ValueError("A nested sample must span complete score packets")
    frames = []
    for folder, spec in [(donor, a), (recipient, b)]:
        path = folder / "queue_00.parquet"
        if file_hash(path) != load(folder / "initial.json")["queue_sha256"]:
            raise ValueError("Changed initial queue")
        df = pd.read_parquet(path)
        if (
            len(df) != spec["initial"]
            or not df.cycle.eq(0).all()
            or not df.origin.eq("screen").all()
            or not df.CID.is_unique
            or not df.key.is_unique
            or not df.pool_index.ge(0).all()
        ):
            raise ValueError("Invalid initial sample")
        frames.append(df)
    pd.testing.assert_frame_equal(frames[0].head(n), frames[1], check_exact=True)
    return frames[1]


def transfer(donor, recipient, *, dry_run=False):
    queue = matched(donor, recipient)
    if dry_run:
        return dict(checked=len(queue))
    poses = donor / "poses_00"
    dest = recipient / "poses_00"
    before, after = [load(x / "design.json") for x in (poses, dest)]
    skip = {"queue", "target", "n_requested"}
    if {k: v for k, v in before.items() if k not in skip} != {
        k: v for k, v in after.items() if k not in skip
    }:
        raise ValueError("Different pose generation settings")
    for spec, folder in [(before, donor), (after, recipient)]:
        if (
            spec["queue"] != file_hash(folder / "queue_00.parquet")
            or spec["target"] != folder.name
            or spec["n_requested"] != load(folder / "design.json")["plan"]["initial"]
        ):
            raise ValueError("Docking ledger inconsistent with planned run")
    src_scores = donor / "scores_00"
    dst_scores = recipient / "scores_00"
    settings = load(src_scores / "design.json")
    parameters = load(donor / "design.json")["plan"]
    engines = load(donor / "engines.json")
    expected = dict(
        command_sha256=engines["gnina"],
        binary_sha256=engines["binary"],
        docking=before,
        seed=parameters["cnn_seed"],
        device=engines["device"],
        chunk=parameters["cnn_chunk"],
        mode="score_only",
        selection="max CNNaffinity, then minimum pose index",
    )
    if settings != expected:
        raise ValueError("Scoring provenance does not match run settings")
    dst_scores.mkdir(exist_ok=True)
    lock_design(dst_scores / "design.json", dict(settings, docking=after))
    packets = {}
    chunk = settings["chunk"]
    for i, start in enumerate(range(0, len(queue), chunk)):
        name = f"batch_{i:04d}.json.gz"
        source = src_scores / name
        packet = json.loads(gzip.decompress(source.read_bytes()))
        portion = queue.iloc[start : start + chunk]
        modified = []
        for row, obs in zip(portion.itertuples(index=False), packet["docked"], strict=True):
            key = row.index
            if (
                obs != load(poses / f"{key}.json")
                or obs["target"] != donor.name
                or obs["index"] != key
                or obs["CID"] != row.CID
            ):
                raise ValueError("Incorrect packet identity")
            if obs["status"] == "docked":
                if obs["embed_seed"] != seed_for(before["seed"], row.CID, "embed") or obs[
                    "vina_seed"
                ] != seed_for(before["seed"], row.CID, "vina"):
                    raise ValueError("Vina seeds differ")
                for ext in ("sdf", "pdbqt"):
                    path = poses / f"{key}.{ext}.gz"
                    out = dest / path.name
                    if file_hash(path) != obs[f"{ext}_sha256"]:
                        raise ValueError("Changed source poses")
                    if out.is_file() and file_hash(out) != obs[f"{ext}_sha256"]:
                        raise ValueError("Conflicting poses")
                    if not out.is_file():
                        atomic_write(out, path.read_bytes())
            elif obs["status"] not in ("timeout", "engine_failed", "invalid_ligand_or_pose"):
                raise ValueError("Unknown docking status")
            entry = dict(obs, target=recipient.name)
            lock_design(dest / f"{key}.json", entry)
            modified.append(entry)
        adjusted = dict(packet, docked=modified)
        out = dst_scores / name
        if out.is_file():
            if json.loads(gzip.decompress(out.read_bytes())) != adjusted:
                raise ValueError("Conflicting predictions")
        else:
            atomic_write(
                out, gzip.compress(json.dumps(adjusted, allow_nan=False).encode(), mtime=0)
            )
        packets[name] = dict(source=file_hash(source), destination=file_hash(out))
    metadata = dict(
        donor=donor.name,
        recipient=recipient.name,
        source_queue=before["queue"],
        destination_queue=after["queue"],
        initial=len(queue),
        packets=packets,
    )
    lock_design(recipient / "shared_initial.json", metadata)
    return dict(shared=len(queue), packets=len(packets))


def share(source, destination, *, names=None, dry_run=False):
    tasks = Study(destination, names)
    if dry_run:
        for name in tasks.inputs:
            tasks.verify(name)
    else:
        tasks.start()
    sources = {
        name: f"{data[-1].name}_weighted_{data[0].seed}" for name, data in tasks.inputs.items()
    }
    donors = Study(source, list(dict.fromkeys(sources.values())))
    for name in donors.inputs:
        donors.verify(name)
    for job in tasks.jobs(0):
        name = job[0]
        first = donors.runs / sources[name]
        target = tasks.runs / name
        if first == target:
            continue
        if not dry_run:
            pending(*job)
        print(name, transfer(first, target, dry_run=dry_run), flush=True)
    if not dry_run:
        # Assemble separate study ledgers and apply each arm's template rule independently.
        # The immutable packets already exist. There is no second call to a CNN.
        for name in list(tasks.inputs):
            if donors.runs / sources[name] == tasks.runs / name:
                del tasks.inputs[name]
        if tasks.inputs:
            tasks.score(0)
            tasks.check(0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Full-catalogue ablation configuration")
    p.add_argument("destination", type=Path, help="Ablation or model comparison configuration")
    p.add_argument("--names", nargs="+")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify matched structures before transferring any measurement.",
    )
    a = p.parse_args(argv)
    share(a.source, a.destination, names=a.names, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
