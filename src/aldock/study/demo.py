"""Exercise the official D-MPNN on invented labels in a self-contained finite pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aldock.study.replay_affinity import Budget, run
from aldock.study.shortlist import emit


def toy_panel():
    """These molecules are software fixtures. The numbers are artificial."""
    rows = []
    for i, a in enumerate(["C", "CC", "O", "CO", "Cl", "CCO", "N", "F", "CCC", "C#N"]):
        for j, b in enumerate(["C", "F", "O", "N", "Br", "Cl", "CC", "C#N"]):
            mol = f"{a}c1ccc(NC(=O)c2cnc({b})cc2)cc1"
            # Avoid valence-violating attachment through the terminal nitrile N.
            if i == 9:
                mol = f"N#Cc1ccc(NC(=O)c2cnc({b})cc2)cc1"
            score = 5.0 + float(np.sin(i) + 0.4 * np.cos(2 * j))
            rows.append(
                dict(
                    CID=f"TEST_{i:02d}_{j:02d}",
                    SMILES=mol,
                    origin="initial",
                    CNNaffinity=score,
                    vina_min=-4.0 - float(np.cos(i + j)),
                )
            )
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    file = a.output / "simulated.csv"
    emit(file, toy_panel().to_csv(index=False).encode())
    print("Synthetic labels for software validation only.", flush=True)
    run(
        file,
        a.output / "exercise",
        "cpu",
        ["weighted"],
        [73001],
        Budget(initial=24, holdout=8, rounds=2, batch=6),
    )
    df = pd.read_parquet(a.output / "exercise" / "weighted_73001.selections.parquet")
    if len(df) != 12 or not df.row_index.is_unique:
        raise ValueError("Unexpected query count")
    print(json.dumps(dict(method="Chemprop D-MPNN", members=5, requests=len(df), synthetic=True)))


if __name__ == "__main__":
    main()
