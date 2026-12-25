"""Make a small, completely synthetic software test. Values are not docking scores."""

import csv
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Lipinski

dest = Path(__file__).parent
rows = []
for head in ["C", "CC", "CO", "O", "N", "Cl", "F", "NC(=O)"]:
    for tail in ["C", "O", "N", "CC", "Cl", "C#N", "OC", "CO", "C(=O)O", "C(=O)N"]:
        m = Chem.MolFromSmiles(head + "c1ccc(" + tail + ")cc1")
        smi = Chem.MolToSmiles(m)
        if smi in {r[1] for r in rows}:
            continue
        score = (
            -2
            - 0.28 * m.GetNumHeavyAtoms()
            - 0.13 * Lipinski.NumHAcceptors(m)
            + 0.09 * Lipinski.NumHDonors(m)
        )
        rows.append((f"T{len(rows) + 1:03}", smi, round(score, 2)))
with (dest / "toy.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows([("CID", "SMILES", "score"), *rows])
with (dest / "starting.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows([("CID", "SMILES"), *(r[:2] for r in rows[::14])])

# Two poses of A disagree in energy versus affinity order by design.
with (dest / "rescoring.csv").open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(
        [
            ("CID", "SMILES", "pose_rank", "vina_energy", "CNNaffinity", "CNNscore"),
            ("A", "COc1ccccc1", 1, "-7.8", "5.4", "0.80"),
            ("A", "COc1ccccc1", 2, "-7.2", "6.2", "0.51"),
            ("B", "CNc1ccccc1", 1, "-7.4", "5.8", "0.88"),
            ("C", "OC1CCCCC1", 1, "-6.3", "5.3", "0.70"),
            ("D", "Cc1cccnc1", 1, "-8.1", "5.1", "0.74"),
        ]
    )
