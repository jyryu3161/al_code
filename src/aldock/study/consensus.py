"""Nominate by maximum CNNaffinity. Retain two-score ranks for comparison only."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.stats import rankdata

RULE = dict(
    objective="CNNaffinity",
    aggregate="max",
    order="descending",
    rank_method="min",
    cutoff="include ties",
    representative_tie="CID ascending",
)
COMPARISON_FIELDS = ["vina_rank", "affinity_rank", "mean_rank", "consensus_rank"]
COMPARISON_RULE = dict(
    role="comparison only",
    vina_min="ascending",
    CNNaffinity="descending",
    tie_method="average",
    weights=[0.5, 0.5],
    rank_method="min",
)


def affinity_order(data):
    """Canonical input order for clustering, representative choice and assay IDs."""
    return data.sort_values(
        ["CNNaffinity", "CID"],
        ascending=[False, True],
        key=lambda s: s.astype(str) if s.name == "CID" else s,
    ).reset_index(drop=True)


def rank_pool(d):
    """Rank all template-passing queried catalogue molecules within one target."""
    if "target" in d and d.target.nunique() != 1:
        raise ValueError("Rank one target at a time")
    pool = d.loc[d.status.eq("scored") & d.passes.eq(True) & d.pool_index.ge(0)].copy()
    if (
        pool.empty
        or pool.CID.isna().any()
        or pool.CID.astype(str).str.strip().eq("").any()
        or pool.key.isna().any()
        or not pool.CID.is_unique
        or not pool.key.is_unique
        or not np.isfinite(
            pool[["CNNaffinity", "vina_min", "vina_energy", "pose"]].to_numpy()
        ).all()
    ):
        raise ValueError("Requires eligible unique compounds with two finite scores")
    if (pool.vina_energy < pool.vina_min).any() or (pool.pose < 1).any():
        raise ValueError("Invalid molecular minima or pose identifiers")
    pool["nomination_rank"] = pool.CNNaffinity.rank(method="min", ascending=False).astype(int)
    # Report midranks in a separate comparison table. No secondary score breaks ties.
    pool["vina_rank"] = pool.vina_min.rank(method="average", ascending=True)
    pool["affinity_rank"] = pool.CNNaffinity.rank(method="average", ascending=False)
    pool["mean_rank"] = (pool.vina_rank + pool.affinity_rank) * 0.5
    pool["consensus_rank"] = pool.mean_rank.rank(method="min").astype(int)
    pool["pose_differs"] = pool.pose.ne(1)
    pool["chosen_pose_at_vina_min"] = pool.vina_energy.eq(pool.vina_min)
    return affinity_order(pool)


def cutoff(pool, n):
    """Apply the primary rule, retaining all ties and excluding diagnostic ranks."""
    if pool.empty or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Positive rank threshold and a nonempty pool expected")
    energy = rankdata(pool.vina_min)
    affinity = rankdata(-pool.CNNaffinity)
    score = (energy + affinity) / 2.0
    np.testing.assert_array_equal(energy, pool.vina_rank)
    np.testing.assert_array_equal(affinity, pool.affinity_rank)
    np.testing.assert_array_equal(score, pool.mean_rank)
    np.testing.assert_array_equal(rankdata(score, method="min"), pool.consensus_rank)
    primary = rankdata(-pool.CNNaffinity, method="min")
    np.testing.assert_array_equal(primary, pool.nomination_rank)
    idx = min(n, len(pool)) - 1
    limit = -np.partition(-pool.CNNaffinity.to_numpy(), idx)[idx]
    mask = pool.nomination_rank.le(n)
    if not np.array_equal(mask, pool.CNNaffinity.ge(limit)):
        raise ValueError("Inconsistent cutoff group")
    return affinity_order(pool.loc[mask].drop(columns=COMPARISON_FIELDS))


def pairs(d, method):
    ids = d.CID.tolist()
    if len(ids) < 2 or len(set(ids)) != len(d):
        raise ValueError("Expected a group of unique structures")
    gen = GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in d.SMILES]
    data = [
        dict(
            method=method,
            first=ids[i],
            second=ids[j],
            tanimoto=DataStructs.TanimotoSimilarity(fps[i], fps[j]),
        )
        for i, j in combinations(range(len(ids)), 2)
    ]
    return pd.DataFrame(data).sort_values(
        ["tanimoto", "first", "second"], ascending=[False, True, True]
    )


def compare_clusters(pool, reps):
    k = len(reps)
    if k < 2:
        return pd.DataFrame(columns=["method", "first", "second", "tanimoto"])
    if not set(reps.CID) <= set(pool.CID) or not reps.cluster.is_unique:
        raise ValueError("Representatives are not a subset with distinct cluster labels")
    return pd.concat(
        [pairs(affinity_order(pool).head(k), "unclustered"), pairs(reps, "representatives")],
        ignore_index=True,
    )
