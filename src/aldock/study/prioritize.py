"""Export a purchase tier from verified cluster representatives without changing the lock."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from aldock.study.assays import ID, forms, frozen
from aldock.study.dock_batch import file_hash


def annotate(assigned, count):
    """Resolve priorities strictly within target, keeping original assay IDs."""
    if type(count) is not int or count < 1:
        raise ValueError("priority_per_target must be a positive integer")
    for target, rows in assigned.groupby("target", sort=False):
        if len(rows) < count or not rows.cluster.is_unique:
            raise ValueError(f"{target}: insufficient or repeated clusters")
        expected = rows.sort_values(["CNNaffinity", "CID"], ascending=[False, True])
        if (
            rows.selection_rank.tolist() != list(range(1, len(rows) + 1))
            or rows.CID.tolist() != expected.CID.tolist()
        ):
            raise ValueError(f"{target}: representatives are not in score order")
    return assigned.assign(purchase_priority=assigned.selection_rank.le(count))


def populate(directory: Path, dest: Path, count: int):
    fixed = frozen(directory)
    annotated = annotate(fixed, count)
    priorities = annotated[annotated.purchase_priority]
    common = [
        "target",
        "assay_id",
        "selection_rank",
        "CID",
        "cluster",
        "nomination_rank",
        "CNNaffinity",
        "purchase_priority",
    ]
    extra = [
        "SMILES",
        "inchi_key",
        "n_unspecified",
        "PAINS",
        "BRENK",
        "chemical_flags",
        "order_sha256",
    ]
    fields = common + [k for k in extra if k in annotated]
    for name, table in [("assignments", annotated), ("priority", priorities)]:
        table[fields].to_csv(dest / f"{name}.csv", index=False)
    # Collapse repeated catalogue IDs only after verifying that the products agree.
    for col in ("key", "SMILES"):
        if priorities.groupby("CID")[col].nunique().gt(1).any():
            raise ValueError("One product ID describes incompatible structures across targets")
    products = priorities.sort_values("CID").drop_duplicates("CID")
    products[[k for k in ("CID", "inchi_key", "SMILES") if k in products]].to_csv(
        dest / "quote.csv", index=False
    )
    forms(fixed, dest / "forms")
    priorities[ID].assign(concentration_uM=10.0, percent_control="", report_id="").to_csv(
        dest / "forms/priority_screen.csv", index=False
    )
    for target, rows in annotated.groupby("target", sort=False):
        blob = (directory / f"{target}_poses.sdf").read_bytes()
        separator = b"$$$$\n"
        chunks = blob.split(separator)
        if len(chunks) != len(rows) + 1 or chunks[-1].strip():
            raise ValueError(f"Unexpected SDF framing for {target}")
        (dest / f"{target}_priority.sdf").write_bytes(
            b"".join(v + separator for v in chunks[:count])
        )
    metadata = {
        "order_sha256": fixed.order_sha256.iloc[0],
        "priority_per_target": count,
        "assignments": len(fixed),
        "priority_assignments": len(priorities),
        "priority_products": len(products),
        "files": {
            p.relative_to(dest).as_posix(): file_hash(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file()
        },
    }
    (dest / "selection.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def export(directory, dest, count=10):
    """Re-check every written byte on repeat use. Never overwrite measurement forms."""
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        metadata = populate(directory, stage, count)
        if dest.exists() and any(dest.iterdir()):
            for f in stage.rglob("*"):
                if f.is_file():
                    p = dest / f.relative_to(stage)
                    if not p.is_file() or file_hash(p) != file_hash(f):
                        raise ValueError(
                            f"Results already exist or changed at {p}. Use a separate output directory."
                        )
        else:
            stage.rename(dest)
    return metadata


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "frozen",
        type=Path,
        help="Folder with the joint assignment lock and its per-target artifacts",
    )
    p.add_argument("output", type=Path)
    p.add_argument("--per-target", type=int, default=10)
    a = p.parse_args(argv)
    print(json.dumps(export(a.frozen, a.output, a.per_target), indent=2))
