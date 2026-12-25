"""Export each scored pool without exporting the catalogue, SMILES or molecule IDs.

This is an author-side utility. Reading the finished archive only needs NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

TARGETS = ("STK33", "MAP2K4")
FIELDS = ["pool_index", *[f"member_{i}" for i in range(5)]]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(test, message):
    if not test:
        raise ValueError(str(message))


def write(archive, name, data, hashes):
    if isinstance(data, np.ndarray):
        stream = io.BytesIO()
        np.save(stream, data, allow_pickle=False)
        data = stream.getvalue()
    elif isinstance(data, dict):
        data = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    info = ZipInfo(name)
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=2)
    hashes[name] = hashlib.sha256(data).hexdigest()


def population(root, t):
    catalogue = root / t
    record = load(catalogue / "catalogue.json")
    require(record["target"] == t and not record["uses_historical_filter"], t)
    cids = []
    offset = 0
    for name, expected in sorted(record["blocks"].items()):
        path = catalogue / "catalogue_parts" / name
        require(digest(path) == expected, path)
        block = pq.read_table(path, columns=["CID", "pool_index"])
        idx = block.column("pool_index").to_numpy()
        require(np.array_equal(idx, np.arange(offset, offset + len(idx))), name)
        cids.extend(block.column("CID").chunks)
        offset += len(idx)
    source = pa.chunked_array(cids)
    require(pc.count_distinct(source).as_py() == offset == record["counts"]["eligible"], t)
    order = pc.sort_indices(source).to_numpy()
    ranks = np.empty(offset, dtype="<i4")
    ranks[order] = np.arange(offset, dtype="<i4")
    return source.combine_chunks(), ranks


def export(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    hashes = {}
    meta = dict(schema="aldock-pools/1", rounds=15, members=5, targets={})
    total = 0
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / destination.name
        with ZipFile(stage, "w", allowZip64=True) as output:
            for t in TARGETS:
                cids, ranks = population(source, t)
                folder = source / "runs" / t
                info = load(folder / "design.json")
                require(info["catalogue_sha256"] == digest(source / t / "catalogue.json"), t)
                require(info["plan"]["members"] == 5 and info["plan"]["cycles"] == 20, t)
                write(output, t + "/id_order.npy", ranks, hashes)
                enabled = np.ones(len(ranks), dtype=bool)
                part = {}
                meta["targets"][t] = {"eligible": len(ranks), "cycles": part}
                for i in range(1, 16):
                    queue = folder / f"queue_{i - 1:02d}.parquet"
                    checked = load(folder / f"scores_{i - 1:02d}" / "audit.json")
                    require(digest(queue) == checked["queue_sha256"], queue)
                    observed = pq.read_table(queue, columns=["pool_index"])["pool_index"].to_numpy()
                    used = observed[observed >= 0]
                    require(enabled[used].all() and len(used) == len(np.unique(used)), queue)
                    enabled[used] = False
                    here = folder / f"selection_{i:02d}"
                    src = here / "predictions.parquet"
                    record = load(here / "record.json")
                    require(
                        load(here / "verified.json")["record_sha256"]
                        == digest(here / "record.json"),
                        here,
                    )
                    require(digest(src) == record["predictions_sha256"], src)
                    frame = pq.read_table(src, columns=["CID", *FIELDS])
                    idx = frame["pool_index"].to_numpy()
                    require(np.array_equal(idx, np.flatnonzero(enabled)), src)
                    require(
                        pc.all(pc.equal(frame["CID"], pc.take(cids, frame["pool_index"]))).as_py(),
                        src,
                    )
                    require(record["pool"] == len(idx) == len(frame), src)
                    write(output, f"{t}/{i:02d}/index.npy", idx.astype("<i4"), hashes)
                    values = np.stack([frame[k].to_numpy() for k in FIELDS[1:]])
                    require(values.dtype == np.float32 and np.isfinite(values).all(), src)
                    write(output, f"{t}/{i:02d}/members.npy", values, hashes)
                    part[str(i)] = {
                        k: record[k]
                        for k in (
                            "pool",
                            "cycle",
                            "n_training",
                            "alpha",
                            "cutoff",
                            "queue_sha256",
                            "predictions_sha256",
                        )
                    }
                    total += len(idx)
                    print(t, i, len(idx), total, flush=True)
                    del frame, idx, values
            meta["rows"] = total
            write(output, "pools.json", meta, hashes)
            write(
                output,
                "README.txt",
                (
                    b"ALDock, study acquisition pools, format aldock-pools/1.\n"
                    b"Read with the accompanying ALDock release. No extraction is needed.\n"
                    b"Index arrays are zero-based positions in the target's eligible catalogue.\n"
                    b"Members are the five original float32 outputs, shape (5, pool size).\n"
                    b"id_order[pool_index] gives the zero-based lexical rank of the supplier ID.\n"
                    b"This permits exact tie-breaking without listing unselected products.\n"
                    b"pools.json records source file hashes for provenance. Check the enclosed files with SHA256SUMS.\n"
                ),
                hashes,
            )
            write(
                output,
                "SHA256SUMS",
                "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())).encode(),
                hashes,
            )
        with ZipFile(stage) as z:
            require(z.testzip() is None, stage)
        stage.rename(destination)
    print(destination.name, total, digest(destination), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Directory containing the catalogues and runs/")
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    export(args.source, args.destination)
