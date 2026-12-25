"""Assign reference ligand bond orders using an authenticated chemical graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from aldock.study.design import mass_center
from aldock.study.dock_batch import file_hash, lock_design
from aldock.vina_gnina import atomic_write, sdf_bytes


def prepare(source: Path, smiles: str, destination: Path, name: str, *, sanitize_input=False):
    """Preserve the input coordinates and compare the assigned stereograph with its source."""
    model = Chem.MolFromSmiles(smiles)
    raw = Chem.MolFromPDBFile(str(source), sanitize=sanitize_input, removeHs=False)
    if model is None or raw is None or len(Chem.GetMolFrags(model)) != 1:
        raise ValueError("Requires a single chemical graph and a valid ligand PDB")
    if not raw.GetConformer().Is3D() or raw.GetNumHeavyAtoms() != model.GetNumHeavyAtoms():
        raise ValueError("Wrong reference dimensionality or atom count")
    xyz = raw.GetConformer().GetPositions()
    assigned = AllChem.AssignBondOrdersFromTemplate(model, raw)
    # Some source PDBs lack aromatic valences, so sanitize after bond assignment.
    # When the source was sanitized, retain its original atom and bond listing.
    if not sanitize_input:
        Chem.SanitizeMol(assigned)
        assigned = Chem.RemoveHs(assigned)
        Chem.AssignStereochemistryFrom3D(assigned)
    elif assigned.GetNumAtoms() != assigned.GetNumHeavyAtoms():
        assigned = Chem.RemoveHs(assigned)
    check = Chem.Mol(assigned)
    Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
    base = Chem.RemoveHs(model)
    if Chem.MolToSmiles(base) != Chem.MolToSmiles(assigned) or Chem.MolToSmiles(
        base
    ) != Chem.MolToSmiles(check):
        raise ValueError("Mismatched reference identity, bond orders or stereochemistry")
    before = xyz[[atom.GetAtomicNum() != 1 for atom in raw.GetAtoms()]]
    if not np.array_equal(before, assigned.GetConformer().GetPositions()):
        raise ValueError("Reference geometry was changed")
    assigned.SetProp("_Name", name)
    data = sdf_bytes([assigned])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.read_bytes() != data:
        raise ValueError("Existing reference differs from the supplied inputs")
    if not destination.exists():
        atomic_write(destination, data)
    loaded = Chem.SDMolSupplier(str(destination))[0]
    if loaded is None or Chem.MolToSmiles(loaded) != Chem.MolToSmiles(base):
        raise ValueError("Unexpected graph after SDF output")
    dx = np.linalg.norm(loaded.GetConformer().GetPositions() - before, axis=1)
    if np.max(dx) > 0.0002:
        raise ValueError("Coordinates changed during SDF round-trip")
    report = dict(
        pdb=file_hash(source),
        sanitize_input=sanitize_input,
        sdf=file_hash(destination),
        smiles=Chem.MolToSmiles(loaded),
        center_heavy_mass_A=mass_center(destination),
        identity=name,
        n_heavy_atoms=loaded.GetNumHeavyAtoms(),
        max_displacement_A=float(np.max(dx)),
        rdkit=rdBase.rdkitVersion,
    )
    lock_design(destination.with_suffix(".json"), report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ligand_pdb", type=Path)
    p.add_argument(
        "smiles",
        help="Stereo-defined reference SMILES obtained independently from the coordinates.",
    )
    p.add_argument("output", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument(
        "--sanitize-input",
        action="store_true",
        help="Also sanitize the incoming PDB before assigning bond orders.",
    )
    a = p.parse_args(argv)
    print(
        json.dumps(
            prepare(a.ligand_pdb, a.smiles, a.output, a.name, sanitize_input=a.sanitize_input),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
