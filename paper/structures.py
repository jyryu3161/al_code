"""Recompute similarities and validate identity, assignment order and pose properties."""

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from recompute import TARGETS, check, close, read


def check_sdf(c, a):
    for t in TARGETS:
        mols = Chem.SDMolSupplier(str(c / f"{t}_poses.sdf"), removeHs=False)
        check(len(mols) == 30, "SDF length")
        for m, (_, v) in zip(mols, a[a.target == t].iterrows(), strict=True):
            check(m is not None and m.GetProp("_Name") == v.CID, "SDF product")
            pos = m.GetConformer().GetPositions()
            check(
                m.GetConformer().Is3D() and np.isfinite(pos).all(),
                "invalid coordinates",
            )
            check(m.GetNumHeavyAtoms() == v.heavy, "SDF heavy atoms")
            for key in ["target", "CID", "assay_id", "SMILES"]:
                check(m.GetProp(key) == v[key], f"{v.assay_id} {key}")
            for key in [
                "pose_rank",
                "sample_index",
                "selection_rank",
                "cycle",
                "cluster",
                "nomination_rank",
                "vina_energy",
                "vina_min",
                "CNNaffinity",
                "CNNscore",
                "CNNaffinity_variance",
                "n_modes",
            ]:
                col = {"pose_rank": "pose", "sample_index": "index"}.get(key, key)
                close(float(m.GetProp(key)), v[col], f"{v.assay_id} {key}")
    print("PASS 60 selected SDF poses")


def check_pairs(d, groups):
    pairs = read(d / "pairwise_similarity.csv")
    ids = set(pairs["first"]) | set(pairs["second"])
    model = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {
        (v.target, v.CID): model.GetFingerprint(Chem.MolFromSmiles(v.SMILES))
        for v in groups[groups.CID.isin(ids)].itertuples()
    }
    sims = [
        DataStructs.TanimotoSimilarity(fps[v.target, v.first], fps[v.target, v.second])
        for v in pairs.itertuples()
    ]
    close(pairs.tanimoto, sims, "pairwise similarities")
    for _, g in pairs.groupby(["target", "method"]):
        check(g.tanimoto.is_monotonic_decreasing and len(g) == 435, "pair count/order")
    print(f"PASS {len(sims):,} Tanimoto similarities calculated from SMILES", flush=True)
    return pairs


def verify(base, picks):
    c = base / "04_candidates"
    d = base / "03_data"
    a = read(c / "assay_candidates.csv")
    check_sdf(c, a)
    check_pairs(d, read(d / "cluster_members.csv"))
    original = read(c / "01_priority/priority_20.csv")
    fields = ["target", "assay_id", "CID", "nomination_rank", "cluster", "CNNaffinity"]
    pd.testing.assert_frame_equal(
        original[fields], picks[fields].reset_index(drop=True), check_exact=True
    )
    check(
        original.priority_10.all() and original.selection_rank.between(1, 10).all(), "priority tier"
    )
    return a
