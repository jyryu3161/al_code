"""Export a uniform, successfully scored initial cohort for independent analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from aldock.study.checks import ledger, mode_check
from aldock.study.design import read_plan
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.shortlist import emit


def export(root: Path, dest: Path):
    observed = ledger(root, 0)
    if len(observed) != read_plan(root).initial:
        raise ValueError("The entire initialization must be completed before the benchmark")
    audit = mode_check(root, 0)
    if audit["requested"] != len(observed):
        raise ValueError("Inconsistent initialization count")
    draw = observed.loc[observed.origin.eq("screen")]
    sample = draw.loc[
        draw.status.eq("scored"), ["CID", "SMILES", "CNNaffinity", "vina_min", "passes"]
    ].copy()
    if not (sample.passes.notna().all() and len(sample) and np.isfinite(sample.CNNaffinity).all()):
        raise ValueError("Incomplete template assessment")
    sample["origin"] = "initial"
    dest.parent.mkdir(exist_ok=True, parents=True)
    emit(dest, sample.to_csv(index=False).encode())
    lock_design(
        dest.with_suffix(".json"),
        dict(
            initial_audit=file_hash(root / "scores_00" / "audit.json"),
            sha256=file_hash(dest),
            n_initial=len(observed),
            n_uniform=len(draw),
            n_scored=len(sample),
            selection="all randomly drawn and scored, before template filtering",
        ),
    )
    return sample


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args(argv)
    print("Exported", len(export(a.run, a.output)), "scored structures")


if __name__ == "__main__":
    main()
