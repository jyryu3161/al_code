"""Stream input tables into a deterministic, disk-backed pool.

The model sees only fingerprints, never pending assay or docking labels. Label
access is isolated in the replay oracle. Each bit vector occupies bits/8 bytes.
"""

from __future__ import annotations

import csv
import math
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from .config import Library, Replay

ELEMENTS = frozenset({"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"})


def molecule(smiles: str) -> Chem.Mol | None:
    parser = Chem.SmilesParserParams()
    parser.parseName = False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles, parser)
    return mol if mol is not None and mol.GetNumHeavyAtoms() else None


def canonical(mol: Chem.Mol) -> str:
    """Preserve specified stereochemistry and isotopes during deduplication."""
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _rows(path: Path, score_column: str | None, *, extra: bool) -> Iterator:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        cols = reader.fieldnames or []
        ids = [k for k in cols if k in ("CID", "Catalog ID", "cid")]
        smi = [k for k in cols if k in ("SMILES", "smiles")]
        if len(set(cols)) != len(cols) or len(ids) != 1 or len(smi) != 1:
            raise ValueError(f"{path} must have one CID or Catalog ID, and one SMILES column")
        if score_column and score_column not in cols and not extra:
            raise ValueError(f"Missing replay column {score_column!r} in {path}")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Inconsistent number of fields in {path} row {line}")
            text = row.get(score_column, "").strip()
            value = None
            if text:
                value = float(text)
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite replay score in {path} row {line}")
            yield line, row[ids[0]].strip(), row[smi[0]].strip(), value


def prepare(
    cfg: Library,
    directory: Path,
    replay: Replay | None = None,
    reference: Chem.Mol | None = None,
) -> dict:
    """Retain the first canonical structure and map initial aliases to its CID."""
    directory.mkdir(exist_ok=True, parents=True)
    db = directory / "pool.sqlite"
    if db.exists():
        raise FileExistsError(f"Pool already present in {directory}")
    if cfg.reference_smiles:
        provided = molecule(cfg.reference_smiles)
        if provided is None or len(Chem.GetMolFrags(provided)) != 1:
            raise ValueError("Invalid reference_smiles")
        if reference is not None and canonical(provided) != canonical(reference):
            raise ValueError("Reference SMILES and SDF describe different structures")
        reference = provided
    if cfg.similarity_min and reference is None:
        raise ValueError("Similarity filtering needs a reference molecule")

    gen = GetMorganGenerator(radius=cfg.radius, fpSize=cfg.bits, includeChirality=cfg.use_chirality)
    ref = gen.GetFingerprint(reference) if reference is not None else None
    counts = Counter(rows=0, accepted=0, initial_eligible=0)
    files = [("library", cfg.csv)]
    if cfg.initial_csv is not None:
        files.append(("initial", cfg.initial_csv))
    with (
        closing(sqlite3.connect(db)) as con,
        (directory / "fingerprints.bin").open("xb") as binary,
        (directory / "exclusions.csv").open("x", newline="", encoding="utf-8") as fh,
    ):
        con.executescript("""
        CREATE TABLE pool (
          idx INTEGER PRIMARY KEY, cid TEXT UNIQUE NOT NULL, smiles TEXT UNIQUE NOT NULL,
          similarity REAL, initial INTEGER NOT NULL, label REAL
        );
        CREATE TABLE aliases (cid TEXT PRIMARY KEY, idx INTEGER NOT NULL);
        """)
        con.execute("PRAGMA cache_size = -65536")
        writer = csv.writer(fh)
        writer.writerow(["source", "row", "cid", "reason", "canonical_cid"])

        def exclude(source, line, cid, reason, mapped=""):
            counts[reason] += 1
            writer.writerow([source, line, cid, reason, mapped])

        for source, path in files:
            extra = source == "initial"
            for line, cid, smi, value in _rows(
                path, replay.score_column if replay else None, extra=extra
            ):
                counts["rows"] += 1
                if not cid or not smi:
                    exclude(source, line, cid, "missing")
                    continue
                if len(cid) > 256 or any(ord(c) < 32 for c in cid):
                    raise ValueError(f"Invalid ID at row {line} in {path}")
                mol = molecule(smi)
                if mol is None:
                    exclude(source, line, cid, "invalid_smiles")
                    continue
                if not cfg.allow_fragments and len(Chem.GetMolFrags(mol)) > 1:
                    exclude(source, line, cid, "multiple_fragments")
                    continue
                if any(a.GetSymbol() not in ELEMENTS for a in mol.GetAtoms()):
                    exclude(source, line, cid, "unsupported_element")
                    continue
                fp = gen.GetFingerprint(mol)
                sim = DataStructs.TanimotoSimilarity(ref, fp) if ref is not None else None
                if sim is not None and sim < cfg.similarity_min:
                    exclude(source, line, cid, "below_similarity")
                    continue
                key = canonical(mol)
                previous = con.execute(
                    "SELECT idx,cid,label FROM pool WHERE smiles=?", (key,)
                ).fetchone()
                known = con.execute("SELECT idx FROM aliases WHERE cid=?", (cid,)).fetchone()
                if known and (not previous or known[0] != previous[0]):
                    raise ValueError(f"Conflicting structures for ID {cid!r}")
                if previous:
                    idx, kept, old = previous
                    if old is not None and value is not None and old != value:
                        raise ValueError(f"Conflicting scores for duplicate structure {cid!r}")
                    con.execute(
                        "UPDATE pool SET initial=max(initial,?),label=coalesce(label,?) WHERE idx=?",
                        (extra, value, idx),
                    )
                    exclude(source, line, cid, "duplicate_structure", kept)
                else:
                    idx = counts["accepted"]
                    con.execute(
                        "INSERT INTO pool VALUES(?,?,?,?,?,?)", (idx, cid, key, sim, extra, value)
                    )
                    binary.write(DataStructs.BitVectToBinaryText(fp))
                    counts["accepted"] += 1
                if not known:
                    con.execute("INSERT INTO aliases VALUES(?,?)", (cid, idx))
                if counts["rows"] % 50000 == 0:
                    con.commit()
        counts["initial_eligible"] = con.execute(
            "SELECT count(*) FROM pool WHERE initial=1"
        ).fetchone()[0]
        if not counts["accepted"]:
            raise ValueError("No eligible compounds")
        if cfg.initial_csv and not counts["initial_eligible"]:
            raise ValueError("No initial compounds survived preprocessing")
        con.commit()
    return dict(counts)


class Pool:
    """Index-aligned features. Data are immutable after preprocessing."""

    def __init__(self, directory: Path, cfg: Library):
        self.path = directory / "pool.sqlite"
        self.con = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        self.ids = np.asarray(
            [row[0] for row in self.con.execute("SELECT cid FROM pool ORDER BY idx")]
        )
        self.initial = np.fromiter(
            (
                row[0]
                for row in self.con.execute("SELECT idx FROM pool WHERE initial=1 ORDER BY idx")
            ),
            dtype=np.int64,
        )
        self.packed = np.memmap(
            directory / "fingerprints.bin",
            mode="r",
            dtype=np.uint8,
            shape=(len(self.ids), cfg.bits // 8),
        )

    def close(self):
        self.con.close()

    def structure(self, index: int) -> str:
        return self.con.execute("SELECT smiles FROM pool WHERE idx=?", (int(index),)).fetchone()[0]

    def features(self, rows: np.ndarray) -> np.ndarray:
        return np.unpackbits(self.packed[rows], axis=1, bitorder="little")

    def scaffolds(self, rows: np.ndarray) -> list[str]:
        return [MurckoScaffoldSmiles(smiles=self.structure(int(i))) for i in rows]


def initial_indices(size: int, priority: np.ndarray, count: int, seed: int) -> np.ndarray:
    if size < count:
        raise ValueError("Initial sample exceeds eligible library size")
    rng = np.random.default_rng(seed)
    if len(priority) >= count:
        return rng.choice(priority, count, replace=False)
    others = np.ones(size, dtype=bool)
    others[priority] = False
    fill = rng.choice(np.flatnonzero(others), count - len(priority), replace=False)
    return np.concatenate((priority, fill)).astype(np.int64)
