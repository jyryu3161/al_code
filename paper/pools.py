"""Independently replay 30 acquisition rounds from pre-docking committee predictions."""

from __future__ import annotations

import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from archives import Contents
from recompute import TARGETS, check, close, eq, read


def matrix(src, name):
    return np.load(io.BytesIO(src.read(name)), allow_pickle=False)


def winners(members, alpha, lexical, count):
    """Return the exact ordered top set. Expand any ties before the final lexical sort."""
    check(members.ndim == 2 and members.shape[1] == len(lexical), "committee dimension")
    check(0 < count <= len(lexical) and 0 <= alpha <= 1, "invalid selection size or weight")
    check(np.isfinite(members).all(), "non-finite predictions")
    mu = members.mean(axis=0, dtype=np.float64)
    sigma = members.std(axis=0, dtype=np.float64, ddof=0)

    def normalize(x):
        return (x - x.min()) / (np.ptp(x) or 1.0)

    scores = (1 - alpha) * normalize(mu) + alpha * normalize(sigma)
    kth = np.partition(scores, len(scores) - count)[len(scores) - count]
    above = np.flatnonzero(scores >= kth)
    order = above[np.lexsort((lexical[above], -scores[above]))[:count]]
    return order, scores[order], np.array([mu.min(), mu.max(), sigma.min(), sigma.max()])


def check_round(t, i, idx, members, enabled, lexical, selected, limits, source, audit):
    eq(idx, np.flatnonzero(enabled), f"{t} {i}: missing, repeated or previously attempted row")
    check(
        members.shape == (5, len(idx)) and members.dtype == np.float32 and idx.dtype == np.int32,
        "pool layout",
    )
    check(len(idx) == source["pool"] == limits.pool and source["cycle"] == i, "population")
    check(source["queue_sha256"] == audit.queue_sha256, "queue hash")
    check(source["n_training"] == limits.training_before, "training count")
    alpha = 0.8 + (0.2 - 0.8) * (i - 1) / 19
    close(alpha, source["alpha"], "schedule")
    close(alpha, limits.alpha, "weight")
    # Use the recorded float after validating the analytic schedule.
    # This preserves its exact rounding when two utilities differ by one ulp.
    order, values, bounds = winners(members, source["alpha"], lexical[idx], len(selected))
    close(
        bounds,
        limits[["mu_min", "mu_max", "sigma_min", "sigma_max"]].to_numpy(float),
        "normalization",
    )
    eq(idx[order], selected.pool_index.to_numpy(), f"{t} {i} selected positions")
    close(values, selected.acquisition.to_numpy(), "acquisition order")
    close(values[-1], source["cutoff"], "selection boundary")
    for j in range(5):
        eq(members[j, order], selected[f"member_{j}"].to_numpy(dtype=np.float32), f"member {j}")
    return dict(
        target=t,
        cycle=i,
        pool=len(idx),
        training=source["n_training"],
        selected=len(selected),
        alpha=source["alpha"],
        cutoff=values[-1],
    )


def verify(base, archive, out):
    raw = base / "03_data/records"
    acq = read(raw / "acquisition.csv").set_index(["target", "cycle"])
    audit = read(raw / "round_checks.csv").set_index(["target", "cycle"])
    pop = read(base / "03_data/population.csv").set_index("target")
    result = []
    with ZipFile(archive) as z:
        entries = Contents(z, 4 * 1024**3)
        meta = json.loads(entries.read("pools.json"))
        entries.read("README.txt")
        check(
            meta["schema"] == "aldock-pools/1" and meta["rounds"] == 15 and meta["members"] == 5,
            "pool format",
        )
        for t in TARGETS:
            spec = meta["targets"][t]
            size = spec["eligible"]
            check(size == pop.loc[t, "eligible"], "catalogue size")
            lexical = matrix(entries, f"{t}/id_order.npy")
            eq(np.sort(lexical), np.arange(size), "lexical rank permutation")
            enabled = np.ones(size, dtype=bool)
            requests = read(raw / f"{t}_requests.csv.gz")
            library = requests.loc[requests.pool_index.ge(0)].sort_values("CID")
            check((np.diff(lexical[library.pool_index.to_numpy()]) > 0).all(), "ID order")
            for i in range(1, 16):
                prev = requests.loc[
                    requests.cycle.eq(i - 1) & requests.pool_index.ge(0), "pool_index"
                ].to_numpy()
                check(
                    enabled[prev].all() and len(np.unique(prev)) == len(prev), "repeated requests"
                )
                enabled[prev] = False
                prefix = f"{t}/{i:02d}"
                idx = matrix(entries, prefix + "/index.npy")
                members = matrix(entries, prefix + "/members.npy")
                selected = requests.loc[requests.cycle.eq(i)].sort_values("request")
                result.append(
                    check_round(
                        t,
                        i,
                        idx,
                        members,
                        enabled,
                        lexical,
                        selected,
                        acq.loc[(t, i)],
                        spec["cycles"][str(i)],
                        audit.loc[(t, i)],
                    )
                )
                print(f"PASS {t} round {i:02d}     {len(selected):,} of {len(idx):,}", flush=True)
                del idx, members
        entries.finish()
    df = pd.DataFrame(result)
    check(int(df.pool.sum()) == meta["rows"] and df.selected.sum() == 122880, "acquisition totals")
    df.to_csv(out / "acquisition_audit.csv", index=False)
    return {
        "prediction_rows": int(df.pool.sum()),
        "acquired": int(df.selected.sum()),
        "rounds": len(df),
    }
