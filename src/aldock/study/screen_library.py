"""Shared chemical scope, sampling, and packed molecular features for a new screen.

Use an unsalted reference with explicit bond orders for each target. The digest
is computed on connectivity (including bond order and formal charge) without
stereochemistry, to collapse duplicate catalogue rows in their original order.
"""

from __future__ import annotations

import csv
from hashlib import sha256
from itertools import islice
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

FP = GetMorganGenerator(radius=2, fpSize=1024)
# Preserve the original platform's explicit list of incompatible elements.
# Salts, large molecules and flexible ligands remain eligible for an attempt.
UNSUPPORTED = frozenset(
    [
        "Ac",
        "Ag",
        "Al",
        "Am",
        "As",
        "At",
        "Au",
        "B",
        "Ba",
        "Be",
        "Bh",
        "Bi",
        "Bk",
        "Cd",
        "Ce",
        "Cf",
        "Cm",
        "Cn",
        "Co",
        "Cr",
        "Cs",
        "Cu",
        "Db",
        "Ds",
        "Dy",
        "Er",
        "Es",
        "Eu",
        "Fe",
        "Fl",
        "Fm",
        "Fr",
        "Ga",
        "Gd",
        "Ge",
        "Hf",
        "Hg",
        "Ho",
        "Hs",
        "In",
        "Ir",
        "La",
        "Li",
        "Lr",
        "Lu",
        "Lv",
        "Mc",
        "Md",
        "Mn",
        "Mo",
        "Mt",
        "Nb",
        "Nd",
        "Nh",
        "Ni",
        "No",
        "Np",
        "Og",
        "Os",
        "Pa",
        "Pb",
        "Pd",
        "Pm",
        "Po",
        "Pr",
        "Pt",
        "Pu",
        "Ra",
        "Rb",
        "Re",
        "Rf",
        "Rg",
        "Rh",
        "Rn",
        "Ru",
        "Sb",
        "Se",
        "Sg",
        "Si",
        "Sm",
        "Sn",
        "Sr",
        "Ta",
        "Tb",
        "Tc",
        "Te",
        "Th",
        "Ti",
        "Tl",
        "Tm",
        "Ts",
        "U",
        "V",
        "W",
        "Y",
        "Yb",
        "Zn",
        "Zr",
    ]
)
MIN_SIM = 0.10
FIELDS = ["row", "CID", "SMILES", "key", "heavy", "rotatable", "fp"]


def digest(mol):
    return sha256(Chem.MolToSmiles(mol, isomericSmiles=False).encode()).hexdigest()


def reference(path):
    supplier = Chem.SDMolSupplier(str(path))
    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError("Expected one reference molecule")
    m = supplier[0]
    if len(Chem.GetMolFrags(m)) != 1 or not m.GetConformer().Is3D():
        raise ValueError("Expected a single-component 3D reference")
    return FP.GetFingerprint(m)


def describe(i, cid, smi, refs):
    """Compute the original structural criteria without consulting outcome history."""
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(smi)
    if not m or not m.GetNumHeavyAtoms():
        return None
    fp = FP.GetFingerprint(m)
    sims = DataStructs.BulkTanimotoSimilarity(fp, refs)
    incompatible = any(a.GetSymbol() in UNSUPPORTED for a in m.GetAtoms())
    return [
        i,
        str(cid),
        smi,
        digest(m),
        m.GetNumHeavyAtoms(),
        rdMolDescriptors.CalcNumRotatableBonds(m),
        DataStructs.BitVectToBinaryText(fp),
        *sims,
        incompatible,
    ]


def features(i, cid, smi, refs):
    row = describe(i, cid, smi, refs)
    if row is None:
        return "invalid"
    if max(row[len(FIELDS) : -1]) < MIN_SIM:
        return "similarity"
    if row[-1]:
        return "element"
    return row[:-1]


def chunks(path, size=10000):
    with Path(path).open(encoding="utf-8-sig") as file:
        it = csv.reader(file)
        if next(it) != ["Catalog ID", "smiles"]:
            raise ValueError("Expected Catalog ID,smiles")
        offset = 0
        while batch := list(islice(it, size)):
            yield offset, batch
            offset += len(batch)
