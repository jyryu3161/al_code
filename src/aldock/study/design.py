"""Input contracts for a template-guided active-learning campaign."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.parameters import Settings, settings
from aldock.study.screen_library import FIELDS, MIN_SIM, describe, reference
from aldock.vina_gnina import Sampling

QUEUE = [*FIELDS, "similarity", "pool_index", "origin", "index", "cycle"]


@dataclass(frozen=True)
class Plan:
    initial: int = 4096
    batch: int = 2048
    cycles: int = 20
    seed: int = 42
    members: int = 5
    device: str = "cuda"
    policy: str = "weighted"
    template: bool = True
    exhaustiveness: int = 8
    modes: int = 3
    energy_range: float = 5.0
    box: float = 20.0
    timeout_s: int = 14400
    cnn_seed: int = 1742
    cnn_chunk: int = 32
    vina_seed: int = 76381
    clusters: int = 30
    top: int = 1000

    def __post_init__(self):
        for field in (
            "batch",
            "initial",
            "cycles",
            "clusters",
            "cnn_chunk",
            "exhaustiveness",
            "modes",
            "timeout_s",
            "members",
            "seed",
            "cnn_seed",
            "vina_seed",
            "top",
        ):
            if type(getattr(self, field)) is not int:
                raise ValueError(f"Integer expected for {field}")
        if not (0 <= self.cnn_seed < 2**31 and 0 <= self.vina_seed < 2**31):
            raise ValueError("Invalid docking or scoring seed")
        if (
            min(
                self.batch,
                self.initial,
                self.cycles,
                self.clusters,
                self.cnn_chunk,
                self.exhaustiveness,
                self.modes,
                self.timeout_s,
            )
            < 1
        ):
            raise ValueError("Invalid size")
        if (
            self.members < 2
            or self.device not in ("cpu", "cuda")
            or self.policy not in ("weighted", "greedy", "random")
        ):
            raise ValueError("Invalid ensemble, policy or device")
        if (
            self.seed < 0
            or self.seed > 2**30
            or self.top < self.clusters
            or not isinstance(self.template, bool)
        ):
            raise ValueError("Invalid design")
        if any(
            type(v) not in (float, int) or not np.isfinite(v) or v <= 0
            for v in (self.box, self.energy_range)
        ):
            raise ValueError("Invalid docking parameters")


SURROGATES = {
    "chemprop": "Chemprop D-MPNN",
    "forest": "Random forest",
    "xgb": "XGBoost",
    "ridge": "Ridge",
    "mc_dropout": "MC dropout MLP",
}


@dataclass(frozen=True)
class ModelPlan(Plan):
    """A matched five-method comparison may use a nested initial random sample."""

    surrogate: str = "chemprop"
    draw_total: int = 4096
    search_iterations: int = 10
    bootstrap: int = 15

    def __post_init__(self):
        super().__post_init__()
        if any(
            type(v) is not int for v in (self.draw_total, self.search_iterations, self.bootstrap)
        ):
            raise ValueError("Integer settings required for sampling, search and bootstrap counts")
        if self.surrogate not in SURROGATES or self.draw_total < self.initial:
            raise ValueError("Invalid model or nested sample size")
        if self.search_iterations < 1 or self.bootstrap < 2:
            raise ValueError("Invalid tree search or bootstrap count")


@dataclass(frozen=True, kw_only=True)
class ConfiguredPlan(Plan):
    """Additional settings for a primary study, persisted in its design lock."""

    parameters: dict

    def __post_init__(self):
        super().__post_init__()
        checked = Settings.model_validate(self.parameters)
        object.__setattr__(self, "parameters", checked.model_dump())


def parse_plan(values):
    if not isinstance(values, dict):
        raise ValueError("Expected a JSON object for a study plan")
    cls = ModelPlan if "surrogate" in values else Plan
    if "parameters" in values:
        cls = ConfiguredPlan
    try:
        return cls(**values)
    except TypeError as exc:
        raise ValueError(f"Invalid plan field: {exc}") from exc


def read_plan(folder):
    return parse_plan(json.loads((folder / "design.json").read_text())["plan"])


def verified_parts(catalogue):
    meta = json.loads((catalogue / "catalogue.json").read_text())
    for name, digest in sorted(meta["blocks"].items()):
        part = catalogue / "catalogue_parts" / name
        if file_hash(part) != digest:
            raise ValueError(f"Changed catalogue block {name}")
        yield part


def mass_center(path):
    mol = Chem.SDMolSupplier(str(path), removeHs=True)[0]
    if not mol or not mol.GetConformer().Is3D():
        raise ValueError("Expected a 3D reference")
    coords = mol.GetConformer().GetPositions()
    center = np.average(coords, axis=0, weights=[a.GetMass() for a in mol.GetAtoms()])
    return tuple(float(x) for x in center)


def sampler(plan, vina, receptor, ref):
    return Sampling(
        vina,
        receptor,
        mass_center(ref),
        plan.vina_seed,
        size=(plan.box,) * 3,
        exhaustiveness=plan.exhaustiveness,
        modes=plan.modes,
        energy_range=plan.energy_range,
        cpu=1,
        timeout_s=plan.timeout_s,
    )


def starting_panel(path, ref, threshold=MIN_SIM):
    """Only external structures for fresh docking. No response values enter the workflow."""
    cols = [*FIELDS, "similarity"]
    if path is None:
        panel = pd.DataFrame(columns=cols)
        counts = dict(raw=0, valid=0, unique=0, similarity_pass=0, eligible=0)
    else:
        fp = reference(ref)
        with path.open(encoding="utf-8-sig") as f:
            rows = csv.reader(f)
            if next(rows) != ["Catalog ID", "smiles"]:
                raise ValueError("Expected Catalog ID,smiles")
            raw = [describe(i, cid, smi, [fp]) for i, (cid, smi) in enumerate(rows)]
        valid = pd.DataFrame([r for r in raw if r is not None], columns=[*cols, "incompatible"])
        unique = valid.drop_duplicates("key", keep="first")
        similar = unique[unique.similarity >= threshold]
        panel = similar.loc[~similar.incompatible.astype(bool), cols].copy()
        if not panel.CID.is_unique:
            raise ValueError("Non-unique reference identifier")
        counts = dict(
            raw=len(raw),
            valid=len(valid),
            unique=len(unique),
            similarity_pass=len(similar),
            eligible=len(panel),
        )
    panel["pool_index"] = -1
    panel["origin"] = "reference_panel"
    panel.CID = "ref_" + panel.CID.astype(str)
    return panel, counts


def atomic_table(rows, path):
    tmp = path.with_suffix(".part")
    rows.to_parquet(tmp, index=False)
    tmp.replace(path)


def write_queue(rows, root, cycle):
    d = rows.copy().reset_index(drop=True)
    d["cycle"] = cycle
    d = d[QUEUE]
    if not (
        len(d)
        and d.key.is_unique
        and d.CID.is_unique
        and d["index"].is_unique
        and d["index"].ge(0).all()
    ):
        raise ValueError("Repeated or missing query")
    dest = root / f"queue_{cycle:02d}.parquet"
    if dest.exists():
        pd.testing.assert_frame_equal(d, pd.read_parquet(dest), check_exact=True)
    else:
        atomic_table(d, dest)
    return file_hash(dest)


def initialize_run(folder, catalogue, ref, receptor, plan, panel_file=None):
    """Use all eligible training references, then draw uniformly without replacement.

    An overlapping connectivity key is queried only once. The matching supplier
    structure and catalog ID replace the external entry so it remains selectable.
    """
    folder.mkdir(exist_ok=True, parents=True)
    path = catalogue / "catalogue.json"
    spec = json.loads(path.read_text())
    target = spec["target"]
    expected = spec["design"]["references"][spec["design"]["targets"].index(target)]
    if file_hash(ref) != expected:
        raise ValueError("Reference and library disagree")
    threshold = settings(plan).similarity_min
    if spec["design"].get("threshold", MIN_SIM) != threshold:
        raise ValueError("The catalogue and target plan use different similarity thresholds")
    design = dict(
        version=1,
        target=target,
        catalogue_sha256=file_hash(path),
        receptor_sha256=file_hash(receptor),
        reference_sha256=expected,
        center=mass_center(ref),
        panel_sha256=file_hash(panel_file) if panel_file else None,
        plan=asdict(plan),
        model=SURROGATES[getattr(plan, "surrogate", "chemprop")],
        label="max GNINA CNNaffinity",
        objective="maximize",
        prior_outcomes_used=False,
    )
    lock_design(folder / "design.json", design)
    panel, counts = starting_panel(panel_file, ref, threshold)
    size = int(spec["counts"]["eligible"])
    if len(panel) > plan.initial or size < plan.initial - len(panel):
        raise ValueError("Initial sample size incompatible with library")
    # Drawing n entries is sufficient even if every supplied key occurs in this draw.
    ranks = np.random.default_rng(plan.seed).choice(
        size, size=min(size, getattr(plan, "draw_total", plan.initial)), replace=False
    )
    wanted = np.zeros(size, dtype=bool)
    wanted[ranks] = True
    keys = set(panel.key)
    selected = []
    offset = 0
    for part in verified_parts(catalogue):
        cols = ["pool_index", "key"] if keys else ["pool_index"]
        data = pd.read_parquet(part, columns=cols)
        if not np.array_equal(data.pool_index, np.arange(offset, offset + len(data))):
            raise ValueError("Non-contiguous library")
        mask = wanted[offset : offset + len(data)].copy()
        if keys:
            mask |= data.key.isin(keys).to_numpy()
        if mask.any():
            selected.append(pd.read_parquet(part).loc[mask])
        offset += len(data)
    if offset != size:
        raise ValueError("Pool count mismatch")
    pool = pd.concat(selected, ignore_index=True)
    pool["origin"] = "screen"
    matches = pool[pool.key.isin(keys)].copy()
    matches["origin"] = "panel_overlap"
    refs = panel[~panel.key.isin(matches.key)].copy()
    guided = (
        pd.concat([p for p in [refs, matches] if len(p)], ignore_index=True)
        if len(panel)
        else panel
    )
    if len(panel):
        guided = guided.set_index("key").loc[panel.key].reset_index()
    rand = pool.set_index("pool_index").loc[ranks].reset_index()
    rand = rand.loc[~rand.key.isin(keys)].head(plan.initial - len(panel))
    sample = pd.concat([p for p in [guided, rand] if len(p)], ignore_index=True)
    if len(sample) != plan.initial:
        raise ValueError("Incomplete initial sample")
    sample["index"] = np.where(
        sample.pool_index.ge(0), sample.pool_index, size + sample.row
    ).astype("int64")
    digest = write_queue(sample, folder, 0)
    record = dict(
        panel=counts,
        overlap=len(matches),
        panel_only=len(refs),
        random=len(rand),
        size=size,
        n_attempts=len(sample),
        queue_sha256=digest,
    )
    lock_design(folder / "initial.json", record)
    print(target, record, flush=True)
    return sample


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogue", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("receptor", type=Path)
    p.add_argument("--panel", type=Path)
    p.add_argument("--plan", type=Path)
    args = p.parse_args(argv)
    plan = parse_plan(json.loads(args.plan.read_text())) if args.plan else Plan()
    initialize_run(args.output, args.catalogue, args.reference, args.receptor, plan, args.panel)


if __name__ == "__main__":
    main()
