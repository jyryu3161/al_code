"""Post-hoc robustness of initial scores and template checks without changing a run."""

from __future__ import annotations

import argparse
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from aldock.oracles import parse_modes
from aldock.study.checks import ledger, mode_check
from aldock.study.directional import Partner, hydrogen_bonds, reference_pdbqt
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.metrics import rho
from aldock.study.shortlist import emit
from aldock.study.workflow import Study

LIMITS = tuple(product((3.25, 3.5, 3.75), (110, 120, 130)))
DEFAULT = (3.5, 120)


def sets(protein, block):
    ligand = Partner.parse(block)
    contacts = hydrogen_bonds(protein, ligand, True, 3.75, 110) + hydrogen_bonds(
        ligand, protein, False, 3.75, 110
    )
    return {
        (distance, angle): {
            row["residue"]
            for row in contacts
            if row["distance_A"] <= distance and row["angle_deg"] >= angle
        }
        for distance, angle in LIMITS
    }


def similarity(template, query):
    if not template:
        return np.nan
    return len(template & query) / len(template | query)


def variation(raw, template, queries):
    """Compare the same molecules under nine contact definitions, fixing the pose."""
    if len(raw) != len(queries) or not len(raw) or not raw.CID.is_unique:
        raise ValueError("Unmatched contact records")
    passed = raw.passes.to_numpy(dtype=bool)
    fitted = raw.fitted_rmsd.le(2.0).to_numpy()
    rows = []
    for distance, angle in LIMITS:
        key = distance, angle
        reference = template[key]
        sim = np.array([similarity(reference, q[key]) for q in queries])
        called = fitted & (sim >= 0.3)
        if key == DEFAULT and not (
            reference
            and np.array_equal(called, passed)
            and np.allclose(sim, raw.direction_jaccard, rtol=0, atol=1e-12)
        ):
            raise ValueError("Original contact rule not reproduced")
        rows.append(
            dict(
                distance_A=distance,
                angle_deg=angle,
                residues="|".join(sorted(reference)),
                n_reference=len(reference),
                n=len(raw),
                evaluable=bool(reference),
                passed=int(called.sum()) if reference else None,
                gained=int((called & ~passed).sum()) if reference else None,
                lost=int((~called & passed).sum()) if reference else None,
                fraction_changed=float((called != passed).mean()) if reference else None,
            )
        )
    return pd.DataFrame(rows)


def top_ids(frame, label):
    k = int(np.ceil(0.05 * len(frame)))
    return set(frame.sort_values([label, "CID"], ascending=[False, True]).CID.iloc[:k])


def compare_scores(frame):
    if (
        frame.empty
        or not frame.CID.is_unique
        or not np.isfinite(
            frame[
                [
                    "vina_min",
                    "vina_energy",
                    "CNNaffinity",
                    "affinity_pose1",
                    "pose",
                    "heavy",
                    "n_modes",
                ]
            ]
        )
        .all()
        .all()
    ):
        raise ValueError("Finite scored molecules required")
    diff = frame.CNNaffinity - frame.affinity_pose1
    penalty = frame.vina_energy - frame.vina_min
    if (
        diff.lt(0).any()
        or penalty.lt(0).any()
        or frame.pose.lt(1).any()
        or frame.pose.gt(frame.n_modes).any()
        or ((frame.pose == 1) & ((diff != 0) | (penalty != 0))).any()
        or ((frame.pose != 1) & (diff == 0)).any()
    ):
        raise ValueError("Inconsistent molecular maximum")
    first = top_ids(frame, "affinity_pose1")
    best = top_ids(frame, "CNNaffinity")
    original = frame.passes.eq(True)
    fixed = frame.fixed_passes.eq(True)
    return dict(
        n=len(frame),
        n_modes=int(frame.n_modes.sum()),
        different_from_first=int((frame.pose != 1).sum()),
        energy_differs=int((penalty > 0).sum()),
        median_cnn_increase=float(diff.median()),
        mean_cnn_increase=float(diff.mean()),
        p90_cnn_increase=float(diff.quantile(0.9)),
        rho_pose1_to_max=rho(frame.affinity_pose1, frame.CNNaffinity),
        rho_minus_vina_to_max=rho(-frame.vina_min, frame.CNNaffinity),
        rho_heavy_to_max=rho(frame.heavy, frame.CNNaffinity),
        rho_heavy_to_minus_vina=rho(frame.heavy, -frame.vina_min),
        top5_k=len(best),
        top5_overlap=len(best & first),
        top5_jaccard=len(best & first) / len(best | first),
        fitted_pass=int(original.sum()),
        fixed_pass=int(fixed.sum()),
        fixed_not_fitted=int((fixed & ~original).sum()),
        fitted_not_fixed=int((original & ~fixed).sum()),
        underdetermined=int(frame.underdetermined.eq(True).sum()),
        underdetermined_pass=int((original & frame.underdetermined.eq(True)).sum()),
        median_mcs_fraction=float(frame.mcs_fraction.median()),
        no_match=int(frame.mcs_status.eq("no_match").sum()),
        timeout=int(frame.mcs_status.eq("timeout").sum()),
    )


def recheck(root, reference, receptor, plan):
    observations = ledger(root, 0)
    audit = mode_check(root, 0)
    if len(observations) != plan.initial or audit["requested"] != plan.initial:
        raise ValueError("Complete initialization required")
    protein = Partner.parse(receptor.read_text())
    ref = Chem.SDMolSupplier(str(reference))[0]
    template = sets(protein, reference_pdbqt(ref))
    scored = observations.loc[observations.status.eq("scored")].reset_index(drop=True)
    checks = []
    for record in scored.itertuples(index=False):
        folder = root / "poses_00"
        meta = json.loads((folder / f"{record.index}.json").read_text())
        path = folder / f"{record.index}.pdbqt.gz"
        if meta["CID"] != record.CID or file_hash(path) != meta["pdbqt_sha256"]:
            raise ValueError("Input pose mismatch")
        poses = parse_modes(gzip.decompress(path.read_bytes()).decode())
        energy, block = poses[int(record.pose) - 1]
        if energy != record.vina_energy or len(poses) != record.n_modes:
            raise ValueError("Pose selection mismatch")
        checks.append(sets(protein, block))
    summaries = []
    grids = []
    for group, df in (("all", scored), ("uniform", scored[scored.origin == "screen"])):
        if df.empty:
            continue
        q = [checks[i] for i in df.index]
        grids.append(variation(df, template, q).assign(group=group))
        summaries.append(dict(group=group, modes="all", **compare_scores(df)))
        for count, part in df.groupby("n_modes"):
            summaries.append(dict(group=group, modes=str(int(count)), **compare_scores(part)))
    details = scored[
        [
            "CID",
            "origin",
            "heavy",
            "n_modes",
            "vina_min",
            "vina_energy",
            "pose",
            "affinity_pose1",
            "CNNaffinity",
            "CNNscore",
            "passes",
            "fixed_passes",
            "mcs_atoms",
            "mcs_fraction",
            "fitted_rmsd",
            "fixed_rmsd",
            "underdetermined",
            "direction_jaccard",
            "direction_contacts",
        ]
    ].copy()
    for key in LIMITS:
        details[f"jaccard_{key[0]:.2f}_{key[1]}"] = [
            similarity(template[key], q[key]) for q in checks
        ]
    return {
        "molecules": details,
        "score_sensitivity": pd.DataFrame(summaries),
        "contact_sensitivity": pd.concat(grids, ignore_index=True),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--names", nargs="+")
    args = p.parse_args(argv)
    study = Study(args.config, args.names)
    for name, (plan, ref, rec, _, _) in study.inputs.items():
        study.verify(name)
        root = study.runs / name
        tables = recheck(root, ref, rec, plan)
        out = args.output / name
        out.mkdir(exist_ok=True, parents=True)
        signatures = {}
        for key, table in tables.items():
            dest = out / f"{key}.csv"
            emit(dest, table.to_csv(index=False).encode())
            signatures[dest.name] = file_hash(dest)
        lock_design(
            out / "summary.json",
            dict(
                initial=file_hash(root / "scores_00/audit.json"),
                reference=file_hash(ref),
                receptor=file_hash(rec),
                post_hoc=True,
                used_for_selection=False,
                files=signatures,
            ),
        )
        print(name, tables["score_sensitivity"].to_string(index=False))


if __name__ == "__main__":
    main()
