"""Reconstruct the unmodified screening population before sampling.

All per-row observations are structural. Global connectivity deduplication
takes place BEFORE filter counts, in supplier order. Charge, number of heavy
atoms, rotatable bonds and previous assay history never determine admission.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from rdkit import rdBase

from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.screen_library import FIELDS, MIN_SIM, UNSUPPORTED, chunks, describe, reference


def compute(job):
    start, raw, refs, cache = job
    file = cache / f"{start:08d}.parquet"
    record = file.with_suffix(".json")
    if file.exists() and record.exists():
        meta = json.loads(record.read_text())
        if meta["n"] != len(raw) or meta["sha256"] != file_hash(file):
            raise ValueError("Changed catalogue block")
        return len(raw)
    keep = []
    for i, (cid, smiles) in enumerate(raw, start):
        value = describe(i, cid, smiles, refs)
        if value is not None:
            keep.append(value)
    data = pd.DataFrame(
        keep, columns=[*FIELDS, *[f"sim_{j}" for j in range(len(refs))], "incompatible"]
    )
    tmp = file.with_suffix(".part")
    data.to_parquet(tmp, index=False)
    tmp.replace(file)
    lock_design(record, dict(n=len(raw), valid=len(data), sha256=file_hash(file)))
    return len(raw)


def catalogue(source, targets, root, jobs=1, *, similarity_min=MIN_SIM):
    if type(similarity_min) not in (int, float) or not 0 <= similarity_min <= 1:
        raise ValueError("Similarity threshold must be between zero and one")
    if jobs < 1:
        raise ValueError("Worker count must be positive")
    cache = root / "features"
    cache.mkdir(parents=True, exist_ok=True)
    info = dict(
        input_sha256=file_hash(source),
        rdkit=rdBase.rdkitVersion,
        targets=list(targets),
        references=[file_hash(f) for f in targets.values()],
        threshold=similarity_min,
        excluded_elements=sorted(UNSUPPORTED),
        version=2,
    )
    lock_design(cache / "design.json", info)
    refs = [reference(f) for f in targets.values()]
    start = monotonic()
    work = ((off, block, refs, cache) for off, block in chunks(source))
    n = 0
    with get_context("spawn").Pool(jobs) as pool:
        for i, size in enumerate(pool.imap(compute, work, chunksize=1), 1):
            n += size
            if i % 20 == 0:
                print("Parsed", n, round(monotonic() - start, 1), "s", flush=True)
    lock_design(cache / "processed.json", dict(raw_rows=n))
    return n


def assemble(root):
    cache = root / "features"
    n = json.loads((cache / "processed.json").read_text())["raw_rows"]
    plan = json.loads((cache / "design.json").read_text())
    seen = set()
    targets = plan["targets"]
    counts = {t: Counter(raw=n) for t in targets}
    for t in targets:
        (root / t).mkdir(exist_ok=True)
        (root / t / "catalogue_parts").mkdir(exist_ok=True)
    for off in range(0, n, 10000):
        path = cache / f"{off:08d}.parquet"
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["sha256"] != file_hash(path) or meta["n"] != min(n - off, 10000):
            raise ValueError("Inconsistent feature cache")
        valid = pd.read_parquet(path)
        retain = np.ones(len(valid), dtype=bool)
        for i, key in enumerate(valid.key):
            if key in seen:
                retain[i] = False
            else:
                seen.add(key)
        unique = valid.loc[retain]
        for j, t in enumerate(targets):
            c = counts[t]
            c["valid"] += len(valid)
            c["unique"] += len(unique)
            key = f"sim_{j}"
            eligible = unique.loc[unique[key] >= plan["threshold"]]
            c["similarity_pass"] += len(eligible)
            final = eligible.loc[~eligible.incompatible.astype(bool), [*FIELDS, key]].copy()
            final.rename(columns={key: "similarity"}, inplace=True)
            final["pool_index"] = np.arange(len(final), dtype=np.int64) + c["eligible"]
            c["eligible"] += len(final)
            c["multicomponent"] += int(final.SMILES.str.contains(".", regex=False).sum())
            c["heavy_outside_pilot"] += int((~final.heavy.between(18, 34)).sum())
            c["rotors_outside_pilot"] += int((final.rotatable > 7).sum())
            dest = root / t / "catalogue_parts" / path.name
            tmp = dest.with_suffix(".part")
            final.to_parquet(tmp, index=False)
            tmp.replace(dest)
    for t in targets:
        c = counts[t]
        c.update(
            invalid=n - c["valid"],
            duplicate=c["valid"] - c["unique"],
            low_similarity=c["unique"] - c["similarity_pass"],
            incompatible_element=c["similarity_pass"] - c["eligible"],
        )
        if n != sum(
            c[i]
            for i in ("invalid", "duplicate", "low_similarity", "incompatible_element", "eligible")
        ):
            raise ValueError("Count inconsistency")
        spec = dict(target=t, counts=dict(c), design=plan, uses_historical_filter=False)
        files = sorted((root / t / "catalogue_parts").glob("*.parquet"))
        spec["blocks"] = {p.name: file_hash(p) for p in files}
        lock_design(root / t / "catalogue.json", spec)
        print(t, c, flush=True)
    return counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", nargs=2, action="append", metavar=("NAME", "SDF"), required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--similarity-min", type=float, default=MIN_SIM)
    a = p.parse_args(argv)
    targets = {k: Path(v) for k, v in a.reference}
    if len(targets) != len(a.reference) or not all(t.replace("_", "").isalnum() for t in targets):
        p.error("Use distinct alphanumeric target labels.")
    catalogue(a.source, targets, a.output, a.jobs, similarity_min=a.similarity_min)
    assemble(a.output)


if __name__ == "__main__":
    main()
