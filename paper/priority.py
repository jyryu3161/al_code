"""Audit the purchase tier, fixed structural clusters, and post hoc sensitivity sets."""

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def km(X, k):
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=20, max_iter=500, random_state=42).fit_predict(
            np.ascontiguousarray(X, dtype=np.float32)
        )


def run(base: Path, out: Path):
    if not __debug__:
        raise ValueError("Validation requires normal Python mode")
    out.mkdir(parents=True, exist_ok=True)
    hashes = {
        k: v for v, k in (s.split("  ", 1) for s in (base / "SHA256SUMS").read_text().splitlines())
    }

    def read(name):
        path = base / name
        assert sha256(path.read_bytes()).hexdigest() == hashes[name]
        return pd.read_csv(path, float_precision="round_trip", keep_default_na=False)

    a = read("04_candidates/assay_candidates.csv")
    assert (
        hashes["04_candidates/assay_candidates.csv"]
        == "fe1f1f558dfbd1c2b8eb0df7c89f88155c68a36a9445f04df6ff24f9c7952945"
    )
    c = read("03_data/cluster_members.csv")
    z = read("03_data/embedding.csv")
    rank = read("03_data/ranks.csv")
    old = read("03_data/pairwise_similarity.csv")
    assert c[["target", "CID"]].equals(z[["target", "CID"]])
    assert len(a) == 60 and a.CID.nunique() == 59 and a.assay_id.is_unique
    fp = GetMorganGenerator(radius=2, fpSize=2048)

    groups = ["representatives", "recluster_1000", "recluster_30", "score_only"]
    comparison = []
    rows = []
    pairlist = []
    total = []
    for t in ["STK33", "MAP2K4"]:
        h = c[c.target.eq(t)]
        g = h.reset_index(drop=True).copy()
        X = z.loc[h.index].iloc[:, 2:].to_numpy(dtype=np.float32)
        assert X.shape == (1000, 50)
        assert len(g) == g.CID.nunique() == 1000
        assert g.equals(g.sort_values(["CNNaffinity", "CID"], ascending=[False, True]))
        assert (
            g.CID.tolist()
            == rank[rank.target.eq(t) & rank.nomination_rank.le(1000)]
            .sort_values(["CNNaffinity", "CID"], ascending=[False, True])
            .CID.tolist()
        )
        assert np.array_equal(km(X, 30), g.cluster)
        g["k10"] = km(X, 10)
        reps = g.drop_duplicates("cluster").copy()
        frozen = a[a.target.eq(t)].reset_index(drop=True)
        for field in [
            "CID",
            "cycle",
            "SMILES",
            "nomination_rank",
            "CNNaffinity",
            "cluster",
        ]:
            assert reps[field].tolist() == frozen[field].tolist()
        assert frozen.selection_rank.tolist() == list(range(1, 31))
        g["assay_id"] = g.CID.map(frozen.set_index("CID").assay_id).fillna("")
        reps = g.drop_duplicates("cluster").copy()
        reps["k10_reps"] = km(X[reps.index], 10)
        g["k10_reps"] = reps.k10_reps
        for col in [
            "n_unspecified",
            "PAINS",
            "BRENK",
            "mw",
            "logp",
            "chemical_flags",
            "framework",
            "fixed_passes",
        ]:
            g[col] = g.CID.map(frozen.set_index("CID")[col])
        variants = [
            reps.index[:10],
            g.drop_duplicates("k10").index,
            reps.drop_duplicates("k10_reps").index,
            g.index[:10],
        ]
        for i, ii in enumerate(variants):
            g[f"variant_{i}"] = g.index.isin(ii)
        for i, ii in enumerate(variants):
            part = g.loc[ii]
            assert len(part) == 10
            framework = set()
            molecules = {v.CID: Chem.MolFromSmiles(v.SMILES) for v in part.itertuples()}
            fingerprints = {cid: fp.GetFingerprint(m) for cid, m in molecules.items()}
            for j, v in enumerate(part.itertuples(), 1):
                scaffold = MurckoScaffoldSmiles(mol=molecules[v.CID], includeChirality=False)
                if v.assay_id:
                    assert v.framework == scaffold
                framework.add(scaffold)
                rows.append(
                    dict(
                        target=t,
                        method=groups[i],
                        position=j,
                        assay_id=v.assay_id,
                        CID=v.CID,
                        nomination_rank=v.nomination_rank,
                        CNNaffinity=v.CNNaffinity,
                        cluster=v.cluster,
                        k10=v.k10,
                        k10_reps=v.k10_reps,
                        cycle=v.cycle,
                        SMILES=v.SMILES,
                        framework=scaffold,
                    )
                )
            sim = []
            for cid, other in combinations(part.CID, 2):
                x = DataStructs.TanimotoSimilarity(fingerprints[cid], fingerprints[other])
                if i in (0, 3):
                    check = old[
                        old.target.eq(t)
                        & old.method.eq("representatives" if not i else "unclustered")
                        & old["first"].eq(cid)
                        & old["second"].eq(other)
                    ]
                    assert len(check) == 1 and check.tanimoto.iat[0] == x
                sim.append(x)
                pairlist.append(
                    dict(target=t, method=groups[i], first=cid, second=other, tanimoto=x)
                )
            assert len(sim) == 45 and "" not in framework
            comparison.append(
                dict(
                    target=t,
                    method=groups[i],
                    mean=part.CNNaffinity.mean(),
                    median=np.median(sim),
                    maximum=max(sim),
                    pairs_ge_05=sum(v >= 0.5 for v in sim),
                    frameworks=len(framework),
                    distinct30=part.cluster.nunique(),
                    distinct10=part.k10.nunique(),
                    overlap=int(part.variant_0.sum()),
                    outside=int(part.assay_id.eq("").sum()),
                    last=int(part.nomination_rank.max()),
                )
            )
        total.append(g)
    summary = pd.DataFrame(comparison)
    members = pd.DataFrame(rows)
    sims = pd.DataFrame(pairlist)
    pool = pd.concat(total, ignore_index=True)
    reps = pool[pool.assay_id.ne("")].copy()
    picks = reps[reps.variant_0].copy()
    assert len(picks) == picks.CID.nunique() == 20
    assert picks.assay_id.tolist() == a[a.selection_rank.le(10)].assay_id.tolist()
    assert len(sims) == 360
    print(summary.round(4).to_string(index=False))

    joint = pool[pool.variant_0 | pool.variant_3].copy()
    joint["representative_rank"] = joint.assay_id.map(
        a.set_index("assay_id").selection_rank
    ).astype("Int64")
    joint["set"] = np.select(
        [joint.variant_0 & joint.variant_3, joint.variant_0],
        ["shared", "representatives_only"],
        default="score_only",
    )
    joint["ref"] = np.where(
        joint.assay_id.ne(""),
        joint.assay_id,
        joint.target + "-score-" + joint.nomination_rank.astype(str).str.zfill(2),
    )
    joint = joint.rename(columns={"variant_0": "in_representatives", "variant_3": "in_score_only"})
    joint = joint[
        [
            "target",
            "ref",
            "assay_id",
            "CID",
            "set",
            "in_representatives",
            "in_score_only",
            "representative_rank",
            "nomination_rank",
            "CNNaffinity",
            "cluster",
            "cycle",
            "SMILES",
        ]
    ]
    assert len(joint) == joint.CID.nunique() == 24
    assert joint.groupby("target", sort=False).size().tolist() == [13, 11]
    assert joint[joint["set"] == "shared"].groupby("target", sort=False).size().tolist() == [7, 9]
    assert joint[joint["set"] == "score_only"].assay_id.eq("").all()
    assert picks.groupby("target").cluster.nunique().eq(10).all()
    assert picks.groupby("target").framework.nunique().eq(10).all()
    assert joint[joint["set"] == "score_only"].nomination_rank.tolist() == [4, 9, 10, 8]
    assert set(
        joint.loc[joint.target.eq("STK33") & joint.nomination_rank.isin([1, 4, 9, 10]), "cluster"]
    ) == {9}
    assert joint.loc[joint.ref.eq("STK33-09"), "cluster"].item() == 26
    for filename, table in {
        "method_comparison": summary,
        "method_members": members,
        "method_pairs": sims,
        "top10_union": joint,
    }.items():
        dest = out / (filename + ".csv")
        table.to_csv(dest, index=False, encoding="utf-8-sig")
        reference = read("03_data/selection/" + filename + ".csv")
        written = pd.read_csv(dest, keep_default_na=False, float_precision="round_trip")
        pd.testing.assert_frame_equal(reference, written, rtol=1e-10, atol=1e-10)
    print("PASS 30 clusters per target, 20 distinct priority products, 24 in the union")
    return picks


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.base, args.out)
