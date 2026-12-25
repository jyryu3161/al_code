"""Optional template diagnostics in the receptor frame, without alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS
from scipy.spatial import cKDTree

from .config import PoseSpec

POLAR = {7, 8, 16}


def coordinates(mol: Chem.Mol) -> np.ndarray:
    if mol is None or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError("Expected a single 3D conformer")
    xyz = mol.GetConformer().GetPositions()
    if not np.isfinite(xyz).all() or not len(xyz):
        raise ValueError("No finite coordinates")
    return xyz


def reference_molecule(sdf: Path) -> Chem.Mol:
    """Use an explicit chemical graph. A raw PDB does not preserve bond orders reliably."""
    reader = Chem.SDMolSupplier(str(sdf), removeHs=True)
    if len(reader) != 1 or reader[0] is None:
        raise ValueError("Provide exactly one valid reference ligand in SDF format")
    m = reader[0]
    coordinates(m)
    if len(Chem.GetMolFrags(m)) != 1:
        raise ValueError("The reference must be a single molecule")
    return m


def in_place_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMS distance between corresponding atoms. Retain translations and rotations."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or not len(x):
        raise ValueError("Expected matching nonempty n-by-3 coordinate arrays")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Coordinates must be finite")
    return float(np.sqrt(np.square(x - y).sum(axis=1).mean()))


class PolarContacts:
    """N/O/S heavy-atom proximity to protein residues, not hydrogen bond assignments."""

    def __init__(self, receptor: Path, distance: float):
        self.distance = distance
        xyz, keys = [], []
        pdbqt = receptor.suffix.lower() == ".pdbqt"
        for line in receptor.read_text().splitlines():
            if not line.startswith("ATOM  "):
                continue
            if line[16:17] not in {" ", "A"}:
                raise ValueError("Resolve alternate protein conformations before screening")
            element = (line.split()[-1] if pdbqt else line[76:78].strip()).upper()
            if not element:
                raise ValueError("Missing protein element")
            if element not in {"N", "O", "S", "NA", "NS", "OA", "OS", "SA"}:
                continue
            xyz.append([float(line[start : start + 8]) for start in (30, 38, 46)])
            chain = line[21:22].strip() or "_"
            keys.append(f"{chain}:{line[17:20].strip()}{line[22:27].strip()}")
        if not xyz:
            raise ValueError("No polar receptor ATOM records")
        self.tree = cKDTree(xyz)
        self.keys = keys

    def residues(self, mol: Chem.Mol) -> set[str]:
        atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in POLAR]
        if not atoms:
            return set()
        neighbourhoods = self.tree.query_ball_point(coordinates(mol)[atoms], self.distance)
        return {self.keys[idx] for row in neighbourhoods for idx in row}


@dataclass(frozen=True)
class Geometry:
    atoms: int = 0
    coverage: float = 0.0
    rmsd: float | None = None
    reason: str = ""


def common_geometry(ref: Chem.Mol, query: Chem.Mol, spec: PoseSpec) -> Geometry:
    """Minimum in-place RMSD over mappings of the returned common heavy-atom graph.

    Distinct equally optimal MCS graphs are not guaranteed to be enumerated.
    Missing, truncated and timed-out comparisons never pass a strict filter.
    """
    a, b = Chem.RemoveHs(ref), Chem.RemoveHs(query)
    x, y = coordinates(a), coordinates(b)
    mcs = rdFMCS.FindMCS(
        [a, b],
        timeout=spec.timeout_s,
        matchValences=True,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
    )
    if mcs.canceled:
        return Geometry(reason="mcs_timeout")
    n = mcs.numAtoms
    if not n:
        return Geometry(reason="no_mcs")
    frac = n / max(len(x), len(y))
    pattern = Chem.MolFromSmarts(mcs.smartsString)
    if pattern is None:
        return Geometry(n, frac, reason="invalid_mcs")
    matches = [
        m.GetSubstructMatches(pattern, uniquify=False, maxMatches=spec.max_matches + 1)
        for m in (a, b)
    ]
    if not all(matches):
        return Geometry(n, frac, reason="no_mapping")
    if max(map(len, matches)) > spec.max_matches:
        return Geometry(n, frac, reason="mapping_limit")
    xa, yb = x[np.asarray(matches[0])], y[np.asarray(matches[1])]
    # Bound memory when a highly symmetric subgraph yields many mappings.
    best = min(np.square(yb - row).sum(axis=2).mean(axis=1).min() for row in xa)
    return Geometry(n, frac, float(np.sqrt(best)))


@dataclass(frozen=True)
class PoseResult:
    atoms: int
    coverage: float
    rmsd: float | None
    contact_jaccard: float | None
    passed: bool
    reason: str
    residues: str


class PoseEvaluator:
    def __init__(self, receptor: Path, reference: Chem.Mol, spec: PoseSpec):
        self.spec = spec
        self.reference = reference
        self.contacts = PolarContacts(receptor, spec.contact_distance)
        self.reference_keys = self.contacts.residues(reference)
        if not self.reference_keys and spec.mode == "filter":
            raise ValueError("No reference polar contacts. Check coordinates or use report mode")

    def evaluate(self, mol: Chem.Mol) -> PoseResult:
        keys = self.contacts.residues(mol)
        ref = self.reference_keys
        sim = len(keys & ref) / len(keys | ref) if ref else None
        g = common_geometry(self.reference, mol, self.spec)
        reasons = [g.reason] if g.reason else []
        if g.atoms < self.spec.min_atoms or g.coverage < self.spec.min_coverage:
            reasons.append("insufficient_overlap")
        if g.rmsd is not None and g.rmsd > self.spec.rmsd_max:
            reasons.append("rmsd")
        if sim is None:
            reasons.append("empty_reference_contacts")
        elif sim < self.spec.similarity_min:
            reasons.append("polar_contacts")
        return PoseResult(
            g.atoms, g.coverage, g.rmsd, sim, not reasons, ",".join(reasons), "|".join(sorted(keys))
        )
