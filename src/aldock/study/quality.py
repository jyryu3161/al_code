"""Reproducible ligand checks and rigid-receptor pose diagnostics.

All geometric thresholds are prespecified screening heuristics. No binding
claim follows from passing these checks. No ligand fitting is done before RMSD.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, Lipinski, rdMolAlign, rdMolDescriptors
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from scipy.spatial.distance import cdist

VDW = Chem.GetPeriodicTable()
# PDBQT docking atom types. Fail on unrecognized typing rather than infer from atom names.
ELEMENT = {
    "A": "C",
    "C": "C",
    "N": "N",
    "NA": "N",
    "NS": "N",
    "OA": "O",
    "OS": "O",
    "O": "O",
    "S": "S",
    "SA": "S",
    "P": "P",
    "F": "F",
    "Cl": "Cl",
    "Br": "Br",
    "I": "I",
    "Zn": "Zn",
    "ZN": "Zn",
    "MG": "Mg",
    "Mg": "Mg",
    "Ca": "Ca",
    "CA": "Ca",
    "Mn": "Mn",
    "MN": "Mn",
    "Fe": "Fe",
    "FE": "Fe",
    "Cu": "Cu",
    "CU": "Cu",
    "Na": "Na",
}


@lru_cache(maxsize=2)
def alert_filter(family):
    p = FilterCatalog.FilterCatalogParams()
    p.AddCatalog(getattr(p.FilterCatalogs, family))
    return FilterCatalog.FilterCatalog(p)


def chemistry(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumHeavyAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Expected a single sanitizable ligand")
    unspecified = [
        s
        for s in Chem.FindPotentialStereo(mol)
        if s.type in (Chem.StereoType.Atom_Tetrahedral, Chem.StereoType.Bond_Double)
        and s.specified != Chem.StereoSpecified.Specified
    ]
    alerts = {
        name: " | ".join(sorted({a.GetDescription() for a in alert_filter(name).GetMatches(mol)}))
        for name in ("PAINS", "BRENK")
    }
    values = dict(
        mw=Descriptors.MolWt(mol),
        logp=Crippen.MolLogP(mol),
        tpsa=rdMolDescriptors.CalcTPSA(mol),
        hbd=Lipinski.NumHDonors(mol),
        hba=Lipinski.NumHAcceptors(mol),
        rotors=rdMolDescriptors.CalcNumRotatableBonds(mol),
        charge=Chem.GetFormalCharge(mol),
    )
    flags = []
    if unspecified:
        flags.append("stereo")
    flags.extend(family for family, hits in alerts.items() if hits)
    return dict(
        **values,
        **alerts,
        n_unspecified=len(unspecified),
        chemical_flags="|".join(flags),
        framework=MurckoScaffoldSmiles(mol=mol, includeChirality=False),
        canonical_smiles=Chem.MolToSmiles(mol, isomericSmiles=True),
        inchi_key=Chem.MolToInchiKey(mol),
    )


@dataclass
class Protein:
    xyz: np.ndarray
    radii: np.ndarray
    residues: np.ndarray
    atoms: np.ndarray
    numbers: np.ndarray

    @classmethod
    def read(cls, file: Path):
        coords = []
        radii = []
        residues = []
        atoms = []
        numbers = []
        for line in Path(file).read_text().splitlines():
            if line[:6].strip() not in ("ATOM", "HETATM"):
                continue
            code = line.split()[-1]
            if code in {"HD", "H", "HS"}:
                continue
            if code not in ELEMENT:
                raise ValueError(f"Unknown docking atom type {code}")
            num = VDW.GetAtomicNumber(ELEMENT[code])
            numbers.append(num)
            radii.append(VDW.GetRvdw(num))
            coords.append([float(line[i : i + 8]) for i in (30, 38, 46)])
            residues.append(f"{line[21].strip()}:{line[17:20].strip()}{line[22:27].strip()}")
            atoms.append(line[12:16].strip())
        if not coords or not np.isfinite(coords).all():
            raise ValueError("Missing or non-finite receptor coordinates")
        return cls(*(np.asarray(x) for x in [coords, radii, residues, atoms, numbers]))

    def distances(self, mol):
        if not mol or mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
            raise ValueError("One three-dimensional pose is required")
        num = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
        heavy = np.flatnonzero(num > 1)
        positions = mol.GetConformer().GetPositions()[heavy]
        if not len(heavy) or not np.isfinite(positions).all():
            raise ValueError("Missing or non-finite heavy atoms")
        return cdist(positions, self.xyz), num[heavy], heavy

    def measure(self, mol):
        d, num, ix = self.distances(mol)
        radii = np.asarray([VDW.GetRvdw(int(k)) for k in num])
        ratio = d / (radii[:, None] + self.radii[None, :])
        a, b = np.unravel_index(np.argmin(d), d.shape)
        close = np.unique(self.residues[(d <= 4).any(0)])
        min_d = float(d[a, b])
        min_ratio = float(ratio.min())
        return dict(
            min_distance_A=min_d,
            min_vdw_ratio=min_ratio,
            nearest_protein_atom=f"{self.residues[b]}/{self.atoms[b]}",
            nearest_ligand_atom=int(ix[a]),
            contacts_4A="|".join(close),
            n_contacts_4A=len(close),
            clash=bool(min_d < 1.8 or min_ratio < 0.60),
        )


def identity_match(smiles, mol, *, strict=False):
    """Compare original bond orders and connectivity, optionally all specified stereo."""
    requested = Chem.MolFromSmiles(smiles)
    posed = Chem.RemoveHs(Chem.Mol(mol))
    if requested is None:
        raise ValueError("Invalid declared molecule")
    if strict:
        Chem.AssignStereochemistryFrom3D(posed, replaceExistingTags=True)
    # Allow a 3D realization of stereocentres left undefined by the source.
    if Chem.MolToSmiles(requested, isomericSmiles=False) != Chem.MolToSmiles(
        posed, isomericSmiles=False
    ):
        return False
    return not strict or posed.HasSubstructMatch(requested, useChirality=True)


def in_place_rmsd(first, repeat):
    """Symmetry-aware non-hydrogen RMSD in the receptor frame, in Å."""
    a, b = [Chem.RemoveHs(Chem.Mol(m)) for m in [first, repeat]]
    if Chem.MolToSmiles(a, isomericSmiles=False) != Chem.MolToSmiles(b, isomericSmiles=False):
        raise ValueError("RMSD requires identical connectivity")
    return float(
        rdMolAlign.CalcRMS(a, b, maxMatches=1000000, symmetrizeConjugatedTerminalGroups=True)
    )
