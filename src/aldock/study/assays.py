"""Validate locked nominations, export assay forms, and reconcile returned measurements.

This code reads only a frozen experimental assignment list. It has no path to
the active-learning training set. A compound can be tested against both targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import rankdata

from aldock.study.consensus import COMPARISON_FIELDS, COMPARISON_RULE, RULE
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.quality import identity_match
from aldock.study.shortlist import emit

ASSIGNMENT = ["target", "assay_id", "CID"]
ID = ["target", "assay_id", "CID", "order_sha256"]
SCREEN = [*ID, "concentration_uM", "percent_control", "report_id"]
RESPONSE = [*ID, "replicate", "well", "concentration_nM", "signal", "report_id"]
KD = [*ID, "replicate", "relation", "Kd_nM", "report_id"]
FILES = {
    "all_ranks.csv": "all_ranks_sha256",
    "pairwise_similarity.csv": "pairs_sha256",
    "assay_candidates.csv": "sha256",
    "poses.sdf": "sdf",
    "cluster_members.csv": "clusters_sha256",
    "embedding.csv": "embedding_sha256",
}


def read(path):
    return pd.read_csv(
        path,
        dtype={k: str for k in [*ID, "key", "report_id", "well"]},
        keep_default_na=False,
        float_precision="round_trip",
        low_memory=False,
    )


def check_target(directory, t, nominations, k):
    file = directory / f"{t}_selection.json"
    spec = json.loads(file.read_text())
    if (
        spec["target"] != t
        or spec["uses_historical_eligibility"]
        or spec.get("ranking_rule") != RULE
        or spec.get("comparison_rule") != COMPARISON_RULE
        or spec["candidates"] != k
    ):
        raise ValueError("Unexpected selection design")
    for filename, field in FILES.items():
        if file_hash(directory / f"{t}_{filename}") != spec[field]:
            raise ValueError(f"Changed nomination file {t} {filename}")
    pool = read(directory / f"{t}_all_ranks.csv")
    chosen = read(directory / f"{t}_assay_candidates.csv")
    clusters = read(directory / f"{t}_cluster_members.csv")
    if (
        len(pool) != spec["ranked"]
        or not pool.CID.is_unique
        or not pool.key.is_unique
        or not (pool.status.eq("scored") & pool.passes.eq(True) & pool.pool_index.ge(0)).all()
    ):
        raise ValueError("Nomination population is inconsistent")
    if not np.isfinite(pool[["vina_min", "CNNaffinity"]]).all().all():
        raise ValueError("Non-finite molecular scores")
    av = rankdata(pool.vina_min)
    ag = rankdata(-pool.CNNaffinity)
    mean = (av + ag) / 2
    comparison = rankdata(mean, method="min")
    primary = rankdata(-pool.CNNaffinity, method="min")
    for a, b in [
        (pool.nomination_rank, primary),
        (pool.vina_rank, av),
        (pool.affinity_rank, ag),
        (pool.mean_rank, mean),
        (pool.consensus_rank, comparison),
    ]:
        np.testing.assert_array_equal(a, b)
    order = np.lexsort((pool.CID.to_numpy(), -pool.CNNaffinity.to_numpy()))
    if not np.array_equal(order, np.arange(len(pool))):
        raise ValueError("Molecular ranking must follow maximum CNNaffinity then CID")
    expected = pool.loc[primary <= spec["cutoff_rank"]]
    if (
        len(expected) != spec["n_clustered"]
        or expected.CNNaffinity.min() != spec["cutoff_CNNaffinity"]
        or any(col in df for col in COMPARISON_FIELDS for df in (clusters, chosen, nominations))
    ):
        raise ValueError("Unexpected nomination cutoff or extraneous rank fields")
    cols = [
        "CID",
        "SMILES",
        "key",
        "nomination_rank",
        "CNNaffinity",
        "vina_min",
        "vina_energy",
        "pose",
    ]
    pd.testing.assert_frame_equal(
        expected[cols].reset_index(drop=True), clusters[cols], check_exact=True
    )
    ranked = clusters.drop_duplicates("cluster")
    if not clusters.cluster_size.eq(clusters.groupby("cluster").CID.transform("size")).all():
        raise ValueError("Incorrect cluster size")
    cols += ["cluster", "cluster_size"]
    pd.testing.assert_frame_equal(
        ranked[cols].reset_index(drop=True), chosen[cols], check_exact=True
    )
    fields = [*cols, "target", "assay_id", "selection_rank"]
    pd.testing.assert_frame_equal(
        chosen[fields], nominations[fields].reset_index(drop=True), check_exact=True
    )
    if (
        not chosen.target.eq(t).all()
        or chosen.selection_rank.tolist() != list(range(1, k + 1))
        or chosen.assay_id.tolist() != [f"{t}-{r:02d}" for r in range(1, k + 1)]
    ):
        raise ValueError("Unexpected target or assay order")
    mols = Chem.SDMolSupplier(str(directory / f"{t}_poses.sdf"), removeHs=False)
    for mol, row in zip(mols, chosen.itertuples(index=False), strict=True):
        if (
            mol is None
            or mol.GetProp("assay_id") != row.assay_id
            or mol.GetProp("CID") != row.CID
            or mol.GetProp("target") != t
            or not identity_match(row.SMILES, mol)
        ):
            raise ValueError("Selected structure does not match the assay identity")
        if int(mol.GetProp("pose_rank")) != row.pose:
            raise ValueError("Selected pose identity changed")
        for prop in (
            "CNNaffinity",
            "vina_min",
            "vina_energy",
            "nomination_rank",
            "selection_rank",
            "cluster",
        ):
            if not np.isclose(float(mol.GetProp(prop)), getattr(row, prop), rtol=0, atol=1e-8):
                raise ValueError("Selected pose scores changed")
    return spec


def frozen(directory):
    manifest = json.loads((directory / "frozen_order.json").read_text())
    path = directory / "assay_candidates.csv"
    if manifest["uses_historical_eligibility"] or file_hash(path) != manifest["sha256"]:
        raise ValueError("Invalid frozen file")
    data = read(path)
    if (
        not len(data)
        or len(data) != manifest["assignments"]
        or data.key.nunique() != manifest["unique_compounds"]
        or not data.assay_id.is_unique
        or data.duplicated(["target", "key"]).any()
        or data.duplicated(["target", "CID"]).any()
        or set(data.target) != set(manifest["sources"])
    ):
        raise ValueError("Inconsistent target assignments")
    for t, digest in manifest["sources"].items():
        if (
            not t.replace("_", "").isalnum()
            or file_hash(directory / f"{t}_selection.json") != digest
        ):
            raise ValueError("Candidate settings do not match frozen order")
        subset = data[data.target == t]
        check_target(directory, t, subset, len(subset))
    return data.assign(order_sha256=manifest["sha256"])


def save_table(table, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    emit(output, table.to_csv(index=False).encode())


def forms(fixed, dest):
    if not fixed.assay_id.is_unique or fixed.order_sha256.nunique() != 1:
        raise ValueError("One locked study required")
    d = fixed[ID].copy()
    save_table(
        d.assign(concentration_uM=10.0, percent_control="", report_id=""), dest / "screen_form.csv"
    )
    save_table(pd.DataFrame(columns=RESPONSE), dest / "response_form.csv")
    save_table(pd.DataFrame(columns=KD), dest / "kd_form.csv")


def reconcile(order, raw, required):
    if (
        not len(raw)
        or set(required) != set(raw.columns)
        or raw[ID + ["report_id"]].isna().any().any()
        or raw.report_id.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Incomplete assay schema or missing report identifiers")
    result = raw.merge(order[ID + ["selection_rank"]], on=ID, validate="many_to_one", how="left")
    if result.selection_rank.isna().any():
        raise ValueError("Mismatch between measurements and locked target, compound or assay ID")
    return result


def numeric(data, *fields):
    for name in fields:
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all():
            raise ValueError("Missing or non-finite observation")


def scan(order, records):
    d = reconcile(order, records, SCREEN)
    numeric(d, "concentration_uM", "percent_control")
    if not d.concentration_uM.eq(10.0).all() or len(d) != len(order) or not d.assay_id.is_unique:
        raise ValueError("One 10 micromolar observation per target assignment is required")
    # Report raw values, including results beyond the nominal control range.
    d["primary_hit"] = d.percent_control.lt(50.0)
    return d.sort_values(["target", "selection_rank"]).reset_index(drop=True)


def concentration_response(order, signal, kd):
    d = reconcile(order, signal, RESPONSE)
    k = reconcile(order, kd, KD)
    numeric(d, "replicate", "concentration_nM", "signal")
    numeric(k, "replicate", "Kd_nM")
    if (
        not k.relation.isin(["=", ">", "<", ">=", "<="]).all()
        or not k.Kd_nM.gt(0).all()
        or d.well.astype(str).str.strip().eq("").any()
        or d.duplicated(["assay_id", "replicate", "well"]).any()
        or d.concentration_nM.lt(0).any()
        or d.signal.lt(0).any()
    ):
        raise ValueError("Invalid well identity, measurement, Kd value or censoring indicator")
    groups = ["assay_id", "replicate"]
    if (
        k.duplicated(groups).any()
        or set(zip(d.assay_id, d.replicate, strict=True))
        != set(zip(k.assay_id, k.replicate, strict=True))
        or not all(set(g.replicate) == {1, 2} for _, g in k.groupby("assay_id"))
    ):
        raise ValueError("Expected two separate replicates per measured compound")
    output = []
    for _, g in d.groupby(groups):
        solvent = g.loc[g.concentration_nM.eq(0), "signal"]
        doses = g[g.concentration_nM.gt(0)]
        if (
            len(solvent) != 3
            or len(doses) != 11
            or doses.concentration_nM.nunique() != 11
            or solvent.mean() <= 0
        ):
            raise ValueError(
                "Expected 3 solvent controls and 11 distinct nonzero concentrations per replicate"
            )
        output.append(
            g.assign(solvent_mean=solvent.mean(), percent_control=100 * g.signal / solvent.mean())
        )
    normalized = pd.concat(output).sort_values([*groups, "concentration_nM", "well"])
    for _, g in normalized.groupby("assay_id"):
        if not np.array_equal(
            g.loc[g.replicate.eq(1), "concentration_nM"],
            g.loc[g.replicate.eq(2), "concentration_nM"],
        ):
            raise ValueError("Mismatch between concentration grids")
    # Preserve supplier-reported limits, with no imputation or refitting.
    return normalized.reset_index(drop=True), k.sort_values(groups).reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--priority-per-target",
        type=int,
        help="Restrict the verified list to the first N representatives within each target",
    )
    p.add_argument("--screen", type=Path)
    p.add_argument("--response", type=Path)
    p.add_argument("--kd", type=Path)
    args = p.parse_args(argv)
    if bool(args.response) != bool(args.kd):
        p.error("Supply the signal table and Kd reports together")
    fixed = frozen(args.frozen)
    tier = {}
    if args.priority_per_target is not None:
        from aldock.study.prioritize import annotate

        ordered = annotate(fixed, args.priority_per_target)
        fixed = ordered.loc[ordered.purchase_priority].copy()
        tier = dict(priority_per_target=args.priority_per_target, assignments=len(fixed))
    if args.screen is None and args.response is None:
        forms(fixed, args.output)
        return
    times = {}
    if args.screen:
        scan_results = scan(fixed, read(args.screen))
        save_table(scan_results, args.output / "screen.csv")
        times["screen"] = file_hash(args.screen)
    if args.response:
        response, kd = concentration_response(fixed, read(args.response), read(args.kd))
        save_table(response, args.output / "response.csv")
        save_table(kd, args.output / "kd.csv")
        times.update(response=file_hash(args.response), kd=file_hash(args.kd))
    for name, digest in times.items():
        lock_design(
            args.output / f"{name}.json",
            dict(
                **tier,
                input_sha256=digest,
                order_sha256=fixed.order_sha256.iloc[0],
                output_sha256=file_hash(args.output / f"{name}.csv"),
            ),
        )


if __name__ == "__main__":
    main()
