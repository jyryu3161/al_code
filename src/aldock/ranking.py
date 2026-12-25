"""Rank prequalified ligands by maximum CNNaffinity with a separate rank comparison."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from rdkit import Chem

from .library import canonical, molecule
from .run import digest, save_json
from .vina_gnina import best_affinity


def read_table(path):
    """Require a complete pose table for a single target after any eligibility checks."""
    groups = {}
    smi = {}
    names = set()
    targets = set()
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, strict=True)
        columns = reader.fieldnames or []
        required = {"CID", "SMILES", "pose_rank", "vina_energy", "CNNaffinity"}
        if len(columns) != len(set(columns)) or not required <= set(columns):
            raise ValueError(f"Required pose columns are {sorted(required)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Invalid row width")
            targets.add(row.get("target", ""))
            cid = row["CID"].strip()
            m = molecule(row["SMILES"].strip())
            pose = int(row["pose_rank"])
            if not cid or m is None or pose < 1 or (cid, pose) in names:
                raise ValueError("Blank ID, invalid structure or repeated pose")
            names.add((cid, pose))
            graph = canonical(m)
            if smi.setdefault(cid, graph) != graph:
                raise ValueError(f"Conflicting SMILES for {cid}")
            vals = {k: float(row[k]) for k in ("vina_energy", "CNNaffinity")}
            if not all(math.isfinite(x) for x in vals.values()):
                raise ValueError(f"Invalid scores for {cid}")
            if "CNNscore" in row:
                vals["CNNscore"] = float(row["CNNscore"])
                if not 0 <= vals["CNNscore"] <= 1:
                    raise ValueError("CNNscore must be in [0,1] when supplied")
            if (
                any(row.get(key, "True").lower() != "true" for key in ("passes", "eligible"))
                or row.get("status", "scored") != "scored"
            ):
                raise ValueError("Provide complete pose sets of eligible compounds only")
            groups.setdefault(cid, []).append(dict(index=cid, pose=pose, **vals))
    if not groups or len(targets) != 1:
        raise ValueError("Provide ligands for exactly one target")
    result = {}
    for cid, poses in groups.items():
        ordered = sorted(poses, key=lambda row: row["pose"])
        if [p["pose"] for p in ordered] != list(range(1, len(poses) + 1)):
            raise ValueError("Provide all modes starting at pose 1")
        best = best_affinity(poses)
        low = min(p["vina_energy"] for p in poses)
        if low != ordered[0]["vina_energy"]:
            raise ValueError("First Vina mode must be a minimum")
        result[cid] = dict(
            CID=cid,
            SMILES=smi[cid],
            vina_min=low,
            pose_rank=best["pose"],
            vina_energy=best["vina_energy"],
            CNNaffinity=best["CNNaffinity"],
            n_modes=len(poses),
        )
        if "CNNscore" in best:
            result[cid]["CNNscore"] = best["CNNscore"]
    return result


def rank_table(table: Path, output: Path):
    """Rank one externally qualified set. Study nominations also require all rounds."""
    import pandas as pd

    from .study.consensus import COMPARISON_RULE, RULE, rank_pool

    if output.exists():
        raise FileExistsError("Ranking directory exists")
    df = pd.DataFrame(read_table(table).values())
    df["key"] = [Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False) for s in df.SMILES]
    df["pose"] = df.pose_rank
    df["passes"] = True
    df["status"] = "scored"
    df["pool_index"] = df.index
    ordered = rank_pool(df).drop(columns=["pool_index", "key", "pose", "passes", "status"])
    summary = dict(
        input_sha256=digest(table),
        n_ranked=len(ordered),
        ranking_rule=RULE,
        comparison_rule=COMPARISON_RULE,
    )
    output.mkdir(parents=True)
    ordered.to_csv(output / "ranked.csv", index=False)
    summary["sha256"] = digest(output / "ranked.csv")
    save_json(output / "summary.json", summary)
    return summary
