"""Angle-aware, receptor-frame checks on the archived PDBQT coordinates.

These are geometric annotations for comparing poses. The ligand/protein atom
types and modelled polar hydrogens are taken from the docking preparation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from aldock.oracles import parse_modes

DONOR_TYPES = ("N", "NA", "NS", "O", "OA", "OS", "S", "SA")


def _pairs(block: str, prefix: str) -> list[tuple[int, int]]:
    """Read the 1-based integer pairs in one or more Meeko remark lines."""
    pairs = []
    for line in block.splitlines():
        if line == prefix or line.startswith(prefix + " "):
            values = [int(v) for v in line[len(prefix) :].split()]
            if len(values) % 2 or any(v < 1 for v in values):
                raise ValueError(f"Malformed {prefix} atom pairs")
            pairs.extend(zip(values[::2], values[1::2], strict=True))
    return pairs


def _donor_pairs(block, coords, codes, serials):
    """Resolve every HD parent before restricting contacts to the donor types."""
    hyd = np.flatnonzero(codes == "HD")
    if "REMARK H PARENT" in block:
        # H PARENT contains a SMILES heavy atom and a PDBQT hydrogen.
        # SMILES IDX translates the first number to a PDBQT serial.
        heavy = _pairs(block, "REMARK SMILES IDX")
        attached = _pairs(block, "REMARK H PARENT")
        lookup = dict(heavy)
        pos = {int(n): i for i, n in enumerate(serials)}
        if (
            len(pos) != len(serials)
            or len(lookup) != len(heavy)
            or len(set(lookup.values())) != len(heavy)
            or not set(lookup.values()) <= pos.keys()
        ):
            raise ValueError("Ambiguous Meeko heavy-atom indices")
        parent = {h: a for a, h in attached}
        if (
            len(parent) != len(attached)
            or set(parent) != set(serials[hyd])
            or not set(parent.values()) <= lookup.keys()
            or set(parent).intersection(lookup.values())
        ):
            raise ValueError("Incomplete or inconsistent Meeko hydrogen map")
        donors = np.array([pos[lookup[parent[h]]] for h in serials[hyd]], dtype=int)
        lengths = np.linalg.norm(coords[donors] - coords[hyd], axis=1)
    elif len(hyd):
        if "REMARK SMILES IDX" in block:
            raise ValueError("Missing Meeko hydrogen map")
        # Receptors without ligand mapping remarks retain the geometry rule.
        polar = np.flatnonzero(np.isin(codes, DONOR_TYPES))
        if not len(polar):
            raise ValueError("Polar hydrogens without donors")
        lengths, ix = cKDTree(coords[polar]).query(coords[hyd])
        donors = polar[ix]
    else:
        return np.empty(0, dtype=int), hyd
    if np.any(lengths > 1.50) or np.any(lengths < 0.65):
        raise ValueError("Unresolved donor-hydrogen pairing")
    # Meeko also preserves P-H hydrogens with type HD. They must not be
    # reassigned to a nearby heteroatom or expand the N/O/S donor set.
    keep = np.isin(codes[donors], DONOR_TYPES)
    if np.any(codes[donors[~keep]] != "P"):
        raise ValueError("Unexpected HD parent type")
    return donors[keep], hyd[keep]


@dataclass
class Partner:
    xyz: np.ndarray
    residues: np.ndarray
    atom_names: np.ndarray
    serials: np.ndarray
    acceptors: np.ndarray
    donors: np.ndarray
    hydrogens: np.ndarray

    @classmethod
    def parse(cls, block: str):
        atoms = [line for line in block.splitlines() if line.startswith(("ATOM  ", "HETATM"))]
        if not atoms:
            raise ValueError("No docking atoms")
        coords = np.asarray([[float(line[s : s + 8]) for s in [30, 38, 46]] for line in atoms])
        if not np.isfinite(coords).all():
            raise ValueError("Non-finite docking coordinates")
        codes = np.array([line.split()[-1] for line in atoms])
        names = np.array([line[12:16].strip() for line in atoms])
        residues = np.array(
            [f"{line[21].strip()}:{line[17:20].strip()}{line[22:27].strip()}" for line in atoms]
        )
        serials = np.array([int(line[6:11]) for line in atoms])
        acc = np.flatnonzero(np.isin(codes, ["NA", "NS", "OA", "OS", "SA"]))
        donors, hyd = _donor_pairs(block, coords, codes, serials)
        return cls(coords, residues, names, serials, acc, donors, hyd)


def reference_pdbqt(mol):
    """Keep the reference heavy-atom geometry and add idealized proton positions."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    with_h = Chem.AddHs(mol, addCoords=True)
    setups = MoleculePreparation(rigid_macrocycles=True).prepare(with_h)
    if len(setups) != 1:
        raise ValueError("Invalid reference molecule setup")
    block, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise ValueError(err)
    return block


def hydrogen_bonds(
    first: Partner, second: Partner, protein_donor: bool, distance=3.5, minimum_angle=120.0
):
    """List geometric D-H...A contacts using the heavy donor-to-acceptor distance."""
    if not 0 < minimum_angle <= 180 or distance <= 0:
        raise ValueError("Invalid contact thresholds")
    if not len(first.donors) or not len(second.acceptors):
        return []
    neighbours = cKDTree(second.xyz[second.acceptors]).query_ball_point(
        first.xyz[first.donors], distance
    )
    out = []
    for j, locs in enumerate(neighbours):
        d = first.donors[j]
        h = first.hydrogens[j]
        x = first.xyz[d] - first.xyz[h]
        for k in locs:
            a = second.acceptors[k]
            y = second.xyz[a] - first.xyz[h]
            scale = np.linalg.norm(x) * np.linalg.norm(y)
            if not scale:
                continue
            theta = np.degrees(np.arccos(np.clip(np.dot(x, y) / scale, -1.0, 1.0)))
            if theta < minimum_angle:
                continue
            protein, lig, pr, li = (first, second, d, a) if protein_donor else (second, first, a, d)
            out.append(
                dict(
                    residue=protein.residues[pr],
                    atom=protein.atom_names[pr],
                    protein_serial=int(protein.serials[pr]),
                    ligand_serial=int(lig.serials[li]),
                    donor="protein" if protein_donor else "ligand",
                    distance_A=float(np.linalg.norm(first.xyz[d] - second.xyz[a])),
                    angle_deg=float(theta),
                )
            )
    return out


class TemplateContacts:
    def __init__(self, receptor: Path, reference: Chem.Mol, *, distance=3.5, minimum_angle=120.0):
        self.distance = distance
        self.minimum_angle = minimum_angle
        self.protein = Partner.parse(receptor.read_text())
        self.reference = self.contacts(reference_pdbqt(reference))
        self.residues = {row["residue"] for row in self.reference}

    def contacts(self, block):
        query = Partner.parse(block)
        return hydrogen_bonds(
            self.protein, query, True, self.distance, self.minimum_angle
        ) + hydrogen_bonds(query, self.protein, False, self.distance, self.minimum_angle)

    def mode(self, raw, rank):
        modes = parse_modes(raw)
        if not 1 <= rank <= len(modes):
            raise ValueError("Requested pose is absent")
        energy, block = modes[rank - 1]
        rows = self.contacts(block)
        residues = {row["residue"] for row in rows}
        union = self.residues | residues
        similarity = len(self.residues & residues) / len(union) if self.residues else None
        return dict(
            direction_jaccard=similarity,
            direction_contacts="|".join(sorted(residues)),
            n_direction_contacts=len(residues),
            direction_reference="|".join(sorted(self.residues)),
            direction_energy=energy,
        ), rows
