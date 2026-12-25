"""Fixed-coordinate GNINA rescoring for a hashed, resumable queue."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from aldock.study.dock_batch import file_hash, lock_design
from aldock.vina_gnina import (
    annotate,
    atomic_write,
    best_affinity,
    molecules_from_sdf,
    score_poses,
    sdf_bytes,
)


@lru_cache
def identity(engine, binary):
    return {
        "command_sha256": file_hash(engine),
        "binary_sha256": file_hash(binary) if binary else file_hash(engine),
    }


def score_queue(
    engine: Path,
    receptor: Path,
    queue: Path,
    poses: Path,
    out: Path,
    *,
    device=0,
    chunk=32,
    seed=1742,
    binary: Path | None = None,
    allow_partial=False,
):
    """Never use a partial set of poses or silently switch to a Vina score."""
    if chunk < 1:
        raise ValueError("Invalid chunk size")
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(queue)
    design = json.loads((poses / "design.json").read_text())
    if design["queue"] != file_hash(queue) or design["receptor"] != file_hash(receptor):
        raise ValueError("Incompatible score inputs")
    params = dict(
        **identity(engine, binary),
        docking=design,
        seed=seed,
        device=device,
        chunk=chunk,
        mode="score_only",
        selection="max CNNaffinity, then minimum pose index",
    )
    lock_design(out / "design.json", params)
    all_rows = []
    results = []
    time_start = monotonic()
    ready = 0
    for part, start in enumerate(range(0, len(d), chunk)):
        df = d.iloc[start : start + chunk]
        indices = list(df["index"].astype(int))
        if not all((poses / f"{i}.json").exists() for i in indices):
            if allow_partial:
                continue
            raise ValueError(f"Incomplete docking batch of {design['target']} at position {start}")
        stats = [json.loads((poses / f"{i}.json").read_text()) for i in indices]
        source = {}
        active = []
        for st, i, cid in zip(stats, indices, df.CID, strict=True):
            if st["index"] != i or st["CID"] != cid or st["target"] != design["target"]:
                raise ValueError("Discrepancy between queue and docking records")
            if st["status"] != "docked":
                continue
            path = poses / f"{i}.sdf.gz"
            if file_hash(path) != st["sdf_sha256"]:
                raise ValueError("Mode file checksum mismatch")
            active.append(i)
            source[i] = gzip.decompress(path.read_bytes())
        file = out / f"batch_{part:04d}.json.gz"
        if file.exists():
            old = json.loads(gzip.decompress(file.read_bytes()))
            if old["docked"] != stats:
                raise ValueError("Changed docking records")
            rows = old["predictions"]
        else:
            rows = (
                score_poses(
                    engine,
                    receptor,
                    b"".join(source.values()),
                    seed=seed,
                    device=device,
                    workdir=out,
                )
                if active
                else []
            )
            atomic_write(
                file,
                gzip.compress(
                    json.dumps(dict(docked=stats, predictions=rows), allow_nan=False).encode(),
                    mtime=0,
                ),
            )
            print(
                design["target"],
                queue.stem,
                part,
                len(active),
                len(rows),
                round(monotonic() - time_start, 2),
                flush=True,
            )
        by_index = defaultdict(list)
        for row in rows:
            by_index[row["index"]].append(row)
        if set(active) != set(by_index):
            raise ValueError("Missing ligand or extra prediction")
        for st in stats:
            idx = st["index"]
            record = {k: st[k] for k in ("target", "CID", "index", "status")}
            if st["status"] == "docked":
                lig = by_index[idx]
                if sorted(r["pose"] for r in lig) != list(range(1, st["n_modes"] + 1)):
                    raise ValueError("Missing, duplicate or extra Vina modes")
                if min(r["vina_energy"] for r in lig) != st["vina_min"]:
                    raise ValueError("Inconsistent docking energy")
                best = best_affinity(lig)
                first = next(r for r in lig if r["pose"] == 1)
                record.update(
                    best,
                    status="scored",
                    n_modes=st["n_modes"],
                    vina_min=st["vina_min"],
                    affinity_pose1=first["CNNaffinity"],
                    cnn_pose1=first["CNNscore"],
                )
                path = out / f"{idx}.sdf.gz"
                mol = molecules_from_sdf(source[idx])[best["pose"] - 1]
                chosen = annotate(mol, best)
                chosen.SetProp("_Name", st["CID"])
                chosen.SetDoubleProp("vina_min", st["vina_min"])
                chosen.SetIntProp("n_modes", st["n_modes"])
                atomic_write(path, gzip.compress(sdf_bytes([chosen]), mtime=0))
                record["best_sha256"] = file_hash(path)
            else:
                record.update(detail=st.get("detail", ""), n_modes=0)
            results.append(record)
        ready += len(stats)
        all_rows.extend(rows)
    if ready < len(d):
        return None
    summary = pd.DataFrame(results)
    if not len(summary) or not summary.status.eq("scored").any():
        raise RuntimeError("No scores")
    if len(summary) != len(d) or summary.CID.tolist() != d.CID.tolist():
        raise ValueError("Lost observations")
    merged = d.drop(columns=["fp"]).merge(summary, on=["CID", "index"], validate="one_to_one")
    if not np.isfinite(merged.loc[merged.status == "scored", "CNNaffinity"]).all():
        raise ValueError("Missing affinity in a scored record")
    for data, name in [(pd.DataFrame(all_rows), "modes"), (merged, "results")]:
        tmp = out / f"{name}.tmp"
        data.to_parquet(tmp, index=False)
        tmp.replace(out / f"{name}.parquet")
    return merged
