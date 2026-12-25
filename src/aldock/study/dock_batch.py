"""Sample an immutable queue with one deterministic Vina job per ligand.

Jobs can be interleaved over multiple targets. A complete record, not a
partially written pose file, is the unit of recovery.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import zip_longest
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import pandas as pd
from filelock import FileLock

from aldock.vina_gnina import Sampling, atomic_write, sample_poses


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        while data := f.read(1048576):
            h.update(data)
    return h.hexdigest()


def lock_design(path, settings):
    record = json.loads(json.dumps(settings))
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Design mismatch in {path}")
    else:
        atomic_write(path, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode())


def run_one(job):
    cfg, target, out, cid, smi, idx = job
    then = monotonic()
    dest = out / f"{idx}.json"
    status = dict(target=target, CID=cid, index=idx)
    try:
        result = sample_poses(cfg, idx, cid, smi, out)
        status.update(
            result,
            status="docked",
            sdf_sha256=file_hash(out / f"{idx}.sdf.gz"),
            pdbqt_sha256=file_hash(out / f"{idx}.pdbqt.gz"),
        )
    except subprocess.TimeoutExpired:
        status.update(status="timeout")
    except subprocess.CalledProcessError as e:
        status.update(status="engine_failed", detail=(e.stderr or e.stdout or str(e))[-800:])
    except (RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError) as e:
        status.update(status="invalid_ligand_or_pose", detail=str(e)[:500])
    elapsed = round(monotonic() - then, 3)
    atomic_write(dest, (json.dumps(status, sort_keys=True) + "\n").encode())
    return status, elapsed


def validate_shard(shard: tuple[int, int]) -> None:
    """Accept zero-based positions and a positive total number of partitions."""
    if len(shard) != 2 or any(type(x) is not int for x in shard) or not 0 <= shard[0] < shard[1]:
        raise ValueError("Expected a shard index in [0, count) and a positive shard count")


def pending(
    target: str,
    cfg: Sampling,
    queue: Path,
    folder: Path,
    *,
    shard: tuple[int, int] | None = None,
):
    """Partition by original queue position, even when earlier jobs have finished."""
    if shard is not None:
        validate_shard(shard)
    d = pd.read_parquet(queue)
    if not (d.CID.is_unique and d["index"].is_unique and len(d)):
        raise ValueError("Invalid queue")
    folder.mkdir(exist_ok=True, parents=True)
    settings = asdict(cfg)
    for k in ("engine", "receptor"):
        settings[k] = file_hash(settings[k])
    settings.update(
        target=target,
        queue=file_hash(queue),
        n_requested=len(d),
        versions={k: version(k) for k in ("rdkit", "meeko", "numpy")},
    )
    if shard is None:
        lock_design(folder / "design.json", settings)
    else:
        with FileLock(str(folder / ".queue.lock")):
            lock_design(folder / "design.json", settings)
        part, count = shard
        d = d.iloc[part::count]
    jobs = []
    for cid, smiles, idx in zip(d.CID, d.SMILES, d["index"], strict=True):
        record = folder / f"{idx}.json"
        if record.exists():
            data = json.loads(record.read_text())
            if data["index"] != idx or data["CID"] != cid or data["target"] != target:
                raise ValueError("Observation and queue disagree")
            if data["status"] not in {
                "docked",
                "engine_failed",
                "timeout",
                "invalid_ligand_or_pose",
            }:
                raise ValueError("Unrecognized docking status")
            if data["status"] == "docked":
                for ext in ["sdf", "pdbqt"]:
                    if file_hash(folder / f"{idx}.{ext}.gz") != data[f"{ext}_sha256"]:
                        raise ValueError(f"Pose hash mismatch for {cid}")
            continue
        jobs.append((cfg, target, folder, cid, smiles, int(idx)))
    return jobs


def execute(batches, workers, *, shard: tuple[int, int] | None = None):
    if workers < 1:
        raise ValueError("Positive worker count required")
    if shard is not None:
        validate_shard(shard)
        print("Shard", *shard, flush=True)
    tasks = [
        j
        for group in zip_longest(*(pending(*b, shard=shard) for b in batches))
        for j in group
        if j is not None
    ]
    print("To dock", len(tasks), flush=True)
    if not tasks:
        return
    begin = monotonic()
    with get_context("spawn").Pool(min(len(tasks), workers), maxtasksperchild=200) as pool:
        for k, (status, elapsed) in enumerate(pool.imap_unordered(run_one, tasks), 1):
            print(
                k,
                len(tasks),
                status["target"],
                status["index"],
                status["status"],
                status.get("n_modes", 0),
                elapsed,
                round(monotonic() - begin, 1),
                flush=True,
            )
