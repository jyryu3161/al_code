"""Generate separate prospective configurations for ablation and model selection."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

from aldock.study.design import SURROGATES, ModelPlan, Plan
from aldock.study.dock_batch import lock_design

SEEDS = (73001, 73002, 73003)


def _plans(common, seed, kind):
    original = replace(common, seed=seed, cycles=15)
    if kind == "comparisons":
        yield "weighted", replace(original, policy="weighted", template=True)
        yield "greedy", replace(original, policy="greedy", template=True)
        yield "ungated", replace(original, policy="weighted", template=False)
    elif kind == "models":
        base = replace(original, initial=1024, batch=512, policy="weighted", template=True)
        for key in SURROGATES:
            yield key, ModelPlan(**asdict(base), surrogate=key, draw_total=common.initial)
    else:
        raise ValueError("Unknown comparison type")


def configure(source, destination, target="STK33", seeds=SEEDS, *, kind="comparisons"):
    base = source.resolve().parent
    destination.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads(source.read_text())
    initial = base_cfg["runs"][target]
    common = Plan(**json.loads((base / initial["plan"]).read_text()))

    def local(x):
        return os.path.relpath((base / x).resolve(), destination.resolve())

    cfg = {
        k: local(v)
        for k, v in base_cfg.items()
        if k in ("catalogue", "vina", "gnina", "gnina_binary")
    }
    cfg.update(
        output=local(base_cfg["output"]) + "/" + kind,
        cnn_device=base_cfg.get("cnn_device", 0),
        runs={},
    )
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct independent replicate seeds")
    for seed in seeds:
        for tag, plan in _plans(common, seed, kind):
            name = f"{target}_{tag}_{seed}"
            lock_design(destination / f"{name}.json", asdict(plan))
            cfg["runs"][name] = dict(
                target=target,
                plan=f"{name}.json",
                reference=local(initial["reference"]),
                receptor=local(initial["receptor"]),
            )
    lock_design(destination / f"{kind}.json", cfg)
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--target", default="STK33")
    p.add_argument(
        "--models",
        action="store_true",
        help="Compare the five surrogate methods using the smaller model-selection batch.",
    )
    a = p.parse_args(argv)
    cfg = configure(a.primary, a.output, a.target, kind="models" if a.models else "comparisons")
    print("Wrote", len(cfg["runs"]), "run definitions")


if __name__ == "__main__":
    main()
