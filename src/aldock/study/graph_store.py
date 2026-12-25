"""Lossless packing of native Chemprop BatchMolGraph inputs for a large catalogue.

No network layers are defined here. A block contains only structural features,
row numbers and graph incidence arrays. Scores and assay metadata are never read.
"""

from __future__ import annotations

import argparse
import copy
import json
from functools import lru_cache
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from rdkit import rdBase

from aldock.study.dock_batch import file_hash, lock_design


@lru_cache(maxsize=1)
def _skeleton():
    from chemprop.features import BatchMolGraph, MolGraph

    return BatchMolGraph([MolGraph("C")])


def _compress_binary(x):
    if not ((x == 0) | (x == 1)).all():
        raise ValueError("A nominally binary Chemprop feature is not binary")
    return np.packbits(x.astype(np.uint8), axis=1, bitorder="little")


def encode(native, rows):
    fa, fb, a2b, b2a, rev, a_scope, b_scope = native.get_components()
    if (
        fa.shape[1] != 133
        or fb.shape[1] != 147
        or len(rows) != len(a_scope)
        or not torch.equal(fb[:, :133], fa[b2a])
    ):
        raise ValueError("Expected standard Chemprop 1.6.1 atom and directed bond features")
    return dict(
        row=np.asarray(rows, dtype=np.int64),
        atom=_compress_binary(fa[:, :-1].numpy()),
        mass=fa[:, -1].numpy().copy(),
        bond=_compress_binary(fb[:, 133:].numpy()),
        a2b=a2b.numpy().astype(np.int32),
        b2a=b2a.numpy().astype(np.int32),
        reverse=rev.numpy().astype(np.int32),
        atom_scope=np.asarray(a_scope, dtype=np.int32),
        bond_scope=np.asarray(b_scope, dtype=np.int32),
    )


def _unpack(block, bits, device):
    if str(device) == "cpu":
        a = np.unpackbits(block, axis=1, bitorder="little", count=bits).astype(np.float32)
        return torch.from_numpy(a)
    data = torch.as_tensor(block, device=device)
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    return ((data[:, :, None] >> shifts) & 1).flatten(1)[:, :bits].float()


def decode(fields, device="cpu"):
    """Restore the native object's standard input tensors. No pickle deserialization."""
    g = copy.copy(_skeleton())
    g.mol_graphs = []
    g.a_scope = [tuple(x) for x in fields["atom_scope"].tolist()]
    g.b_scope = [tuple(x) for x in fields["bond_scope"].tolist()]
    g.n_atoms = len(fields["atom"])
    g.n_bonds = len(fields["bond"])
    g.max_num_bonds = fields["a2b"].shape[1]
    g.a2b = torch.as_tensor(fields["a2b"], dtype=torch.long, device=device)
    g.b2a = torch.as_tensor(fields["b2a"], dtype=torch.long, device=device)
    g.b2revb = torch.as_tensor(fields["reverse"], dtype=torch.long, device=device)
    g.b2b = g.a2a = g.b2br = None
    mass = torch.as_tensor(fields["mass"], device=device)[:, None]
    g.f_atoms = torch.cat((_unpack(fields["atom"], 132, device), mass), 1)
    g.f_bonds = torch.cat((g.f_atoms[g.b2a], _unpack(fields["bond"], 14, device)), 1)
    return g


def verify_native(graph, fields, device="cpu"):
    restored = decode(fields, device)
    for x, y in zip(graph.get_components(), restored.get_components(), strict=True):
        if torch.is_tensor(x):
            torch.testing.assert_close(x, y.cpu(), rtol=0, atol=0)
        elif x != y:
            raise ValueError("Lost Chemprop graph scopes")
    return True


def block(source: Path, out: Path, batch_size: int):
    from chemprop.features import BatchMolGraph, MolGraph

    target = out / (source.stem + ".npz")
    record = target.with_suffix(".json")
    fingerprint = file_hash(source)
    if target.exists() and record.exists():
        data = json.loads(record.read_text())
        if data["source"] != fingerprint or data["cache"] != file_hash(target):
            raise ValueError("Inconsistent cached graph file")
        return data["n"]
    src = pd.read_parquet(source, columns=["row", "SMILES"])
    arrays = {}
    for i, offset in enumerate(range(0, len(src), batch_size)):
        df = src.iloc[offset : offset + batch_size]
        g = BatchMolGraph([MolGraph(m) for m in df.SMILES])
        fields = encode(g, df.row.to_numpy())
        verify_native(g, fields)
        arrays.update({f"{i}_{key}": v for key, v in fields.items()})
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(target)
    lock_design(
        record,
        dict(
            source=fingerprint,
            cache=file_hash(target),
            n=len(src),
            batches=(len(src) + batch_size - 1) // batch_size,
            verified_exact=True,
        ),
    )
    return len(src)


def _process(args):
    torch.set_num_threads(1)
    return block(*args)


def build(root: Path, jobs: int = 1, batch_size: int = 512, *, partial=False):
    if min(jobs, batch_size) < 1:
        raise ValueError("Job count and batch size must be positive")
    if version("chemprop") != "1.6.1":
        raise ValueError("Install the pinned Chemprop release")
    folder = root / "features"
    out = root / "graphs"
    out.mkdir(exist_ok=True, parents=True)
    lock_design(
        out / "design.json",
        dict(
            inputs=file_hash(folder / "design.json"),
            format=1,
            chemprop=version("chemprop"),
            rdkit=rdBase.rdkitVersion,
            batch_size=batch_size,
        ),
    )
    sources = [f for f in sorted(folder.glob("*.parquet")) if f.with_suffix(".json").is_file()]
    if not partial:
        total = json.loads((folder / "processed.json").read_text())["raw_rows"]
        if len(sources) != (total + 9999) // 10000:
            raise ValueError("Expected complete structural features")
    for f in sources:
        if file_hash(f) != json.loads(f.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Unverified source table")
    start = monotonic()
    n = 0
    work = [(p, out, batch_size) for p in sources]
    with get_context("spawn").Pool(jobs) as pool:
        for i, v in enumerate(pool.imap(_process, work, chunksize=1), 1):
            n += v
            if i % 5 == 0 or i == len(work):
                print(
                    "Graph blocks",
                    i,
                    len(work),
                    "molecules",
                    n,
                    round(monotonic() - start, 1),
                    flush=True,
                )
    if not partial:
        lock_design(
            out / "complete.json",
            dict(
                cached=n,
                n_files=len(work),
                source_rows=total,
                checksums={
                    f.name: file_hash(f)
                    for f in sorted(out.glob("*.json"))
                    if f.name != "complete.json"
                },
            ),
        )
    return n


def batches(path: Path):
    record = json.loads(path.with_suffix(".json").read_text())
    if not record["verified_exact"] or file_hash(path) != record["cache"]:
        raise ValueError("Changed graph block")
    with np.load(path, allow_pickle=False) as arrays:
        contents = {k: arrays[k] for k in arrays.files}
    for i in range(record["batches"]):
        prefix = f"{i}_"
        fields = {k[len(prefix) :]: v for k, v in contents.items() if k.startswith(prefix)}
        yield fields.pop("row"), fields


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args(argv)
    build(a.root, a.jobs, a.batch_size, partial=a.partial)


if __name__ == "__main__":
    main()
