"""Compare an affinity-selected pose with a 3D ligand template.

The fitted RMSD describes shape after removing the relative translation and
rotation. It is not a measure of how well the physical placement was recovered.
All interactions and the diagnostic fixed RMSD use the original receptor frame.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS

from aldock.study.directional import TemplateContacts
from aldock.study.dock_batch import file_hash
from aldock.study.parameters import DEFAULT
from aldock.vina_gnina import molecules_from_sdf


def rmsds(reference_xyz, query_xyz):
    x = np.asarray(reference_xyz, dtype=float)
    y = np.asarray(query_xyz, dtype=float)
    if (
        x.ndim != 2
        or x.shape != y.shape
        or x.shape[1] != 3
        or len(x) == 0
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError("Expected corresponding finite coordinates")

    def rms(delta):
        return float(np.sqrt(np.mean(np.sum(np.square(delta), axis=1))))

    fixed = rms(y - x)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    u, _, v = np.linalg.svd(y.T @ x)
    if np.linalg.det(u @ v) < 0:
        u[:, -1] *= -1
    return fixed, rms(y @ u @ v - x)


def mcs_metrics(ref, query, timeout_s=60):
    a, b = Chem.RemoveHs(ref), Chem.RemoveHs(query)
    # The first matching pair reproduces the correspondence rule of the study.
    result = rdFMCS.FindMCS(
        [a, b],
        matchValences=True,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
        timeout=timeout_s,
    )
    values = dict(
        mcs_atoms=result.numAtoms,
        mcs_fraction=result.numAtoms / max(a.GetNumAtoms(), b.GetNumAtoms()),
        mcs_status="timeout" if result.canceled else "no_match",
        fixed_rmsd=np.nan,
        fitted_rmsd=np.nan,
        underdetermined=result.numAtoms < 3,
        ref_indices="",
        query_indices="",
    )
    if result.canceled or result.numAtoms < 1:
        return values
    p = Chem.MolFromSmarts(result.smartsString)
    if p is None:
        return values
    match_a, match_b = a.GetSubstructMatch(p), b.GetSubstructMatch(p)
    if not match_a or not match_b:
        return values
    x = a.GetConformer().GetPositions()[list(match_a)]
    y = b.GetConformer().GetPositions()[list(match_b)]
    fixed, fitted = rmsds(x, y)
    values.update(
        mcs_status="matched",
        fixed_rmsd=fixed,
        fitted_rmsd=fitted,
        underdetermined=bool(
            min(np.linalg.matrix_rank(x - x.mean(0)), np.linalg.matrix_rank(y - y.mean(0))) < 2
        ),
        ref_indices=",".join(map(str, match_a)),
        query_indices=",".join(map(str, match_b)),
    )
    return values


class Gate:
    def __init__(self, receptor: Path, reference: Path, thresholds=DEFAULT.thresholds):
        self.thresholds = thresholds
        self.ref = Chem.SDMolSupplier(str(reference))[0]
        self.contacts = TemplateContacts(
            receptor,
            self.ref,
            distance=thresholds.donor_acceptor_angstrom,
            minimum_angle=thresholds.min_angle_degrees,
        )
        if not self.contacts.residues:
            raise ValueError("A reference hydrogen-bond set is required for the Jaccard criterion")

    def assess(self, pose, raw, rank):
        fit = mcs_metrics(self.ref, pose, self.thresholds.mcs_timeout_s)
        extra, contacts = self.contacts.mode(raw, rank)
        if abs(extra["direction_energy"] - float(pose.GetProp("vina_energy"))) > 1e-6:
            raise ValueError("Energy mismatch")
        ok = extra["direction_jaccard"] >= self.thresholds.residue_jaccard
        fitted = fit["fitted_rmsd"] <= self.thresholds.rmsd_angstrom
        fixed = fit["fixed_rmsd"] <= self.thresholds.rmsd_angstrom
        return dict(
            **fit,
            **extra,
            direction_ok=ok,
            fitted_ok=fitted,
            fixed_ok=fixed,
            passes=bool(fitted and ok),
            fixed_passes=bool(fixed and ok),
            bonds=json.dumps(contacts, separators=(",", ":")),
        )

    def record(self, root, cycle, row):
        i = row.index
        path = root / f"scores_{cycle:02d}" / f"{i}.sdf.gz"
        if file_hash(path) != row.best_sha256:
            raise ValueError("Changed selected pose")
        (pose,) = molecules_from_sdf(gzip.decompress(path.read_bytes()))
        p = root / f"poses_{cycle:02d}"
        docking = json.loads((p / f"{i}.json").read_text())
        file = p / f"{i}.pdbqt.gz"
        if (
            file_hash(file) != docking["pdbqt_sha256"]
            or docking["CID"] != row.CID
            or pose.GetProp("_Name") != row.CID
        ):
            raise ValueError("Inconsistent pose identity")
        rank = int(pose.GetProp("pose_rank"))
        if rank != row.pose or abs(float(pose.GetProp("CNNaffinity")) - row.CNNaffinity) > 1e-6:
            raise ValueError("Inconsistent highest-affinity pose")
        raw = gzip.decompress(file.read_bytes()).decode()
        return dict(index=i, **self.assess(pose, raw, rank))
