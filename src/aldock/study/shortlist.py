"""Fixed-rank truncation and one catalogue representative per structural cluster."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.cluster import KMeans

from aldock.study.checks import ledger
from aldock.study.consensus import (
    COMPARISON_RULE,
    RULE,
    affinity_order,
    compare_clusters,
    cutoff,
    rank_pool,
)
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.parameters import DEFAULT, settings
from aldock.study.quality import chemistry, identity_match
from aldock.vina_gnina import atomic_write, molecules_from_sdf, sdf_bytes


def best_pose(folder: Path, entry):
    path = folder / f"{int(entry['index'])}.sdf.gz"
    if file_hash(path) != entry["best_sha256"]:
        raise ValueError("Altered candidate pose")
    mols = molecules_from_sdf(gzip.decompress(path.read_bytes()))
    if len(mols) != 1 or mols[0].GetProp("_Name") != entry["CID"]:
        raise ValueError("Mismatched molecule name")
    m = mols[0]
    for field in ("pose", "CNNaffinity", "CNNscore", "vina_energy"):
        prop = "pose_rank" if field == "pose" else field
        if not np.isclose(float(m.GetProp(prop)), float(entry[field]), rtol=0, atol=1e-8):
            raise ValueError(f"Pose record mismatch for {field}")
    if not identity_match(entry["SMILES"], m):
        raise ValueError("Ligand connectivity changed")
    return m


def ranked(d, n):
    return cutoff(rank_pool(d), n)


def cluster(d, k, params=DEFAULT.diversity):
    """Embed binary Morgan fingerprints for clustering, not for the surrogate."""
    from umap import UMAP

    if len(d) < k or len(d) < 3:
        raise ValueError("Not enough distinct template-passing candidates")
    fp = GetMorganGenerator(radius=2, fpSize=2048)
    bits = np.stack([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in d.SMILES])
    if len(np.unique(bits, axis=0)) < k:
        raise ValueError("Insufficient fingerprint diversity for requested clusters")
    shared = bits[:, bits.sum(axis=0) > 1].sum(axis=1)
    if (shared == 0).any():
        isolated = d.CID.loc[shared == 0].astype(str).tolist()
        raise ValueError(
            f"Isolated Jaccard fingerprints would have no UMAP coordinates: {isolated}"
        )
    model = UMAP(
        n_components=params.dimensions,
        n_neighbors=min(len(d) - 1, params.neighbors),
        min_dist=params.min_dist,
        metric="jaccard",
        init="spectral" if len(d) > params.dimensions + 1 else "random",
        random_state=params.seed,
        n_jobs=1,
    )
    z = model.fit_transform(bits.astype(bool))
    if z.shape != (len(d), params.dimensions) or not np.isfinite(z).all():
        raise ValueError("Embedding failed")
    km = KMeans(
        n_clusters=k,
        n_init=params.kmeans_restarts,
        max_iter=params.kmeans_iterations,
        random_state=params.seed,
    )
    labels = km.fit_predict(z)
    if len(np.unique(labels)) != k:
        raise ValueError("A requested cluster is empty")
    data = d.copy()
    data["cluster"] = labels
    data["cluster_size"] = data.groupby("cluster").CID.transform("size")
    emb = pd.DataFrame(z, columns=[f"umap_{i:02d}" for i in range(params.dimensions)])
    emb.insert(0, "CID", d.CID.to_numpy())
    return data, emb


def choose_clusters(annotated, k):
    ordered = affinity_order(annotated)
    reps = ordered.drop_duplicates("cluster", keep="first").reset_index(drop=True)
    if len(reps) != k or not reps.key.is_unique:
        raise ValueError("A cluster has no unique representative")
    reps["selection_rank"] = np.arange(1, len(reps) + 1)
    return reps


def emit(path, blob):
    if path.is_file() and path.read_bytes() != blob:
        raise ValueError(f"Changed locked output {path}")
    if not path.exists():
        atomic_write(path, blob)


def representatives(root, plan):
    """Require all rounds to finish. Never fill a short list from a different source."""
    if not plan.template or plan.policy != "weighted":
        raise ValueError("Final experimental nominations require a primary campaign")
    observations = ledger(root, plan.cycles)
    if (
        set(observations.cycle) != set(range(plan.cycles + 1))
        or len(observations) != plan.initial + plan.cycles * plan.batch * 2
    ):
        raise ValueError("Incomplete study")
    target = json.loads((root / "design.json").read_text())["target"]
    out = root / "experimental"
    out.mkdir(exist_ok=True)
    pool = rank_pool(observations)
    top = cutoff(pool, plan.top)
    table, embedding = cluster(top, plan.clusters, settings(plan).diversity)
    reps = choose_clusters(table, plan.clusters)
    diversity = compare_clusters(pool, reps)
    reps["target"] = target
    reps["assay_id"] = [f"{target}-{i:02d}" for i in reps.selection_rank]
    molecules = []
    annotations = []
    for row in reps.to_dict(orient="records"):
        mol = best_pose(root / f"scores_{row['cycle']:02d}", row)
        # All annotations are post-selection. An alert is never a selection rule.
        flags = chemistry(row["SMILES"])
        flags["stereo_matches_input"] = identity_match(row["SMILES"], mol, strict=True)
        annotations.append(flags)
        for col in [
            "target",
            "CID",
            "assay_id",
            "selection_rank",
            "SMILES",
            "cluster",
            "cycle",
            "nomination_rank",
            "pose_differs",
            "chosen_pose_at_vina_min",
        ]:
            mol.SetProp(col, str(row[col]))
        molecules.append(mol)
    reps = pd.concat([reps, pd.DataFrame(annotations)], axis=1)
    cols = [
        "target",
        "assay_id",
        "selection_rank",
        "CID",
        "SMILES",
        "cluster",
        "cluster_size",
        "nomination_rank",
        "pose_differs",
        "chosen_pose_at_vina_min",
        "CNNaffinity",
        "CNNscore",
        "vina_energy",
        "vina_min",
        "pose",
        "n_modes",
        "cycle",
        "key",
        "inchi_key",
        "fitted_rmsd",
        "fixed_rmsd",
        "mcs_atoms",
        "mcs_fraction",
        "underdetermined",
        "direction_jaccard",
        "direction_contacts",
    ]
    reps = reps[cols + [c for c in reps.columns if c not in cols]]
    for frame, name in [
        (pool, "all_ranks.csv"),
        (diversity, "pairwise_similarity.csv"),
        (reps, "assay_candidates.csv"),
        (table, "cluster_members.csv"),
        (embedding, "embedding.csv"),
    ]:
        emit(out / name, frame.to_csv(index=False).encode())
    emit(out / "poses.sdf", sdf_bytes(molecules))
    lock_design(
        out / "selection.json",
        dict(
            target=target,
            cycles=plan.cycles,
            observations=len(observations),
            origin="supplier catalogue",
            uses_historical_eligibility=False,
            cutoff_rank=plan.top,
            n_clustered=len(table),
            ranking_rule=RULE,
            comparison_rule=COMPARISON_RULE,
            ranked=len(pool),
            cutoff_CNNaffinity=float(top.CNNaffinity.min()),
            poses_differ=int(reps.pose_differs.sum()),
            all_ranks_sha256=file_hash(out / "all_ranks.csv"),
            pairs_sha256=file_hash(out / "pairwise_similarity.csv"),
            candidates=len(reps),
            sha256=file_hash(out / "assay_candidates.csv"),
            sdf=file_hash(out / "poses.sdf"),
            clusters_sha256=file_hash(out / "cluster_members.csv"),
            embedding_sha256=file_hash(out / "embedding.csv"),
            input_audits=[
                file_hash(root / f"scores_{i:02d}/audit.json") for i in range(plan.cycles + 1)
            ],
        ),
    )
    return reps


def freeze(studies, dest, count=30):
    """Lock independent target assignments before any lookup of earlier assay identities."""
    frames = []
    digests = {}
    dest.mkdir(exist_ok=True, parents=True)
    for target, root in studies.items():
        result = root / "experimental"
        spec = json.loads((result / "selection.json").read_text())
        if (
            spec["target"] != target
            or spec.get("ranking_rule") != RULE
            or spec.get("comparison_rule") != COMPARISON_RULE
            or spec["uses_historical_eligibility"]
            or spec["candidates"] != count
        ):
            raise ValueError("Unexpected selection design")
        for f, k in [
            ("all_ranks.csv", "all_ranks_sha256"),
            ("pairwise_similarity.csv", "pairs_sha256"),
            ("assay_candidates.csv", "sha256"),
            ("poses.sdf", "sdf"),
            ("cluster_members.csv", "clusters_sha256"),
            ("embedding.csv", "embedding_sha256"),
        ]:
            if file_hash(result / f) != spec[k]:
                raise ValueError("Changed candidate artifacts")
            emit(dest / f"{target}_{f}", (result / f).read_bytes())
        emit(dest / f"{target}_selection.json", (result / "selection.json").read_bytes())
        digests[target] = file_hash(result / "selection.json")
        nominees = pd.read_csv(
            result / "assay_candidates.csv",
            dtype={"CID": str},
            keep_default_na=False,
            float_precision="round_trip",
        )
        if (
            nominees.selection_rank.tolist() != list(range(1, count + 1))
            or not nominees.target.eq(target).all()
        ):
            raise ValueError("Unexpected assignments")
        frames.append(nominees)
    df = pd.concat(frames, ignore_index=True)
    if not df.assay_id.is_unique or df.duplicated(["target", "key"]).any():
        raise ValueError("Repeated assay assignment")
    blob = df.to_csv(index=False).encode()
    emit(dest / "assay_candidates.csv", blob)
    lock_design(
        dest / "frozen_order.json",
        dict(
            sha256=file_hash(dest / "assay_candidates.csv"),
            sources=digests,
            uses_historical_eligibility=False,
            assignments=len(df),
            unique_compounds=int(df.key.nunique()),
        ),
    )
    return df
