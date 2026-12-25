"""Run fresh template-guided docking, D-MPNN acquisition and experimental selection.

Paths in the input JSON are relative to that file. Each named run has an
independent budget and seed. No previous computed or measured activities are read.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic, time

from filelock import FileLock

from aldock.study.design import initialize_run, parse_plan, sampler
from aldock.study.dock_batch import execute, file_hash, lock_design, validate_shard
from aldock.study.score_batch import score_queue


def resolve(base, x):
    return (base / x).resolve()


class Study:
    def __init__(self, config, names=None):
        cfg = json.loads(config.read_text())
        base = config.resolve().parent
        self.catalogue = resolve(base, cfg["catalogue"])
        self.runs = resolve(base, cfg["output"])
        self.vina = resolve(base, cfg["vina"])
        self.gnina = resolve(base, cfg["gnina"])
        self.binary = resolve(base, cfg.get("gnina_binary", cfg["gnina"]))
        self.device = cfg.get("cnn_device", 0)
        if self.device is not None and (type(self.device) is not int or self.device < 0):
            raise ValueError("cnn_device must be a nonnegative local index or null for CPU")
        self.configured = set(cfg["runs"])
        self.stop_after = cfg.get("stop_after")
        if "stop_after" in cfg and (type(self.stop_after) is not int or self.stop_after < 1):
            raise ValueError("stop_after must be a positive integer")
        if names and (not set(names).issubset(self.configured) or len(names) != len(set(names))):
            raise ValueError("Unknown run or repeated run name")
        wrapper = file_hash(self.gnina)
        self.engines = dict(
            vina=file_hash(self.vina),
            gnina=wrapper,
            binary=file_hash(self.binary) if self.binary != self.gnina else wrapper,
            device=self.device,
        )
        self.inputs = {}
        for name in names or cfg["runs"]:
            entry = cfg["runs"][name]
            if not all(k.replace("_", "").isalnum() for k in [name, entry["target"]]):
                raise ValueError("Expected alphanumeric run and target names")
            plan = parse_plan(json.loads(resolve(base, entry["plan"]).read_text()))
            if self.stop_after is not None and self.stop_after > plan.cycles:
                raise ValueError("stop_after exceeds the weight schedule")
            ref = resolve(base, entry["reference"])
            receptor = resolve(base, entry["receptor"])
            panel = resolve(base, entry["panel"]) if entry.get("panel") else None
            self.inputs[name] = (plan, ref, receptor, panel, self.catalogue / entry["target"])
        if not self.inputs:
            raise ValueError("No study inputs")

    def last_round(self, name):
        """Inclusive observation endpoint. The unchanged plan controls the weight schedule."""
        return self.stop_after if self.stop_after is not None else self.inputs[name][0].cycles

    def check_round(self, cycle):
        if any(not 0 <= cycle <= self.last_round(name) for name in self.inputs):
            raise ValueError("Cycle outside the study endpoint")

    def _window(self, name):
        return dict(stop_after=self.last_round(name), schedule_cycles=self.inputs[name][0].cycles)

    def _check_window(self, name):
        root = self.runs / name
        saved = root / "observation_window.json"
        if saved.is_file() and json.loads(saved.read_text()) != self._window(name):
            raise ValueError("Observation window changed")
        if self.stop_after is None:
            return
        for path in root.iterdir():
            stage, _, number = path.stem.partition("_")
            if (
                stage in {"queue", "selection", "poses", "scores"}
                and number.isdecimal()
                and int(number) > self.last_round(name)
            ):
                raise ValueError(f"Existing work beyond stop_after in {path}")

    def start(self):
        for name, (plan, ref, receptor, panel, catalogue) in self.inputs.items():
            root = self.runs / name
            root.mkdir(parents=True, exist_ok=True)
            lock_design(root / "engines.json", self.engines)
            if (root / "initial.json").is_file():
                self.verify(name)
            else:
                self._check_window(name)
                initialize_run(root, catalogue, ref, receptor, plan, panel)
            if self.stop_after is not None:
                lock_design(root / "observation_window.json", self._window(name))

    def verify(self, name):
        from dataclasses import asdict

        self._check_window(name)
        plan, ref, receptor, panel, catalogue = self.inputs[name]
        root = self.runs / name
        record = json.loads((root / "design.json").read_text())
        if (
            record["plan"] != asdict(plan)
            or file_hash(ref) != record["reference_sha256"]
            or file_hash(receptor) != record["receptor_sha256"]
            or file_hash(catalogue / "catalogue.json") != record["catalogue_sha256"]
            or (file_hash(panel) if panel else None) != record["panel_sha256"]
        ):
            raise ValueError("Design changed")
        init = json.loads((root / "initial.json").read_text())
        if file_hash(root / "queue_00.parquet") != init["queue_sha256"]:
            raise ValueError("Initialization changed")
        engines = json.loads((root / "engines.json").read_text())
        if engines != self.engines:
            raise ValueError("Changed binary/configuration")

    def jobs(self, cycle):
        self.check_round(cycle)
        for name, (plan, ref, receptor, _, _) in self.inputs.items():
            root = self.runs / name
            cfg = sampler(plan, self.vina, receptor, ref)
            q = root / f"queue_{cycle:02d}.parquet"
            if cycle:
                meta = json.loads((root / f"selection_{cycle:02d}/record.json").read_text())
                verified = json.loads((root / f"selection_{cycle:02d}/verified.json").read_text())
                if verified["record_sha256"] != file_hash(
                    root / f"selection_{cycle:02d}/record.json"
                ):
                    raise ValueError("Unverified acquisition")
                if file_hash(q) != meta["queue_sha256"]:
                    raise ValueError("Queue differs from recorded selection")
            yield name, cfg, q, root / f"poses_{cycle:02d}"

    def score(self, cycle, partial=False):
        for name, cfg, q, folder in self.jobs(cycle):
            plan = self.inputs[name][0]
            score_queue(
                self.gnina,
                cfg.receptor,
                q,
                folder,
                q.parent / f"scores_{cycle:02d}",
                device=self.device,
                seed=plan.cnn_seed,
                chunk=plan.cnn_chunk,
                binary=self.binary,
                allow_partial=partial,
            )

    def check(self, cycle):
        from aldock.study.checks import evaluate

        self.check_round(cycle)
        for name, (plan, ref, receptor, _, _) in self.inputs.items():
            evaluate(self.runs / name, cycle, ref, receptor, plan)

    def choose(self, cycle):
        from aldock.study.campaign import select

        self.check_round(cycle)
        if cycle == 0:
            return
        for name, (plan, _, _, _, catalogue) in self.inputs.items():
            select(self.runs / name, catalogue, cycle, plan)

    def finalize(self):
        from aldock.study.shortlist import freeze, representatives

        primary = {
            name: self.runs / name
            for name, (p, _, _, _, c) in self.inputs.items()
            if p.policy == "weighted" and p.template and name == c.name
        }
        if self.stop_after is not None and primary:
            if set(self.inputs) != self.configured:
                raise ValueError("Finalize the complete study after all targets reach stop_after")
            for name, root in primary.items():
                self.verify(name)
                for k in range(self.last_round(name) + 1):
                    if not (root / f"scores_{k:02d}/audit.json").is_file():
                        raise ValueError(f"Unclosed round {k} in {name}")
        for name, root in primary.items():
            # Only the shortlist counts observed rounds. Acquisition uses the signed plan.
            representatives(root, replace(self.inputs[name][0], cycles=self.last_round(name)))
        if (
            set(primary) == self.configured
            and len({p[0].clusters for p in self.inputs.values()}) == 1
        ):
            key = "_".join(sorted(primary))
            freeze(
                primary, self.runs / f"frozen_{key}", next(iter(self.inputs.values()))[0].clusters
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "action", choices=["start", "select", "dock", "score", "check", "finalize", "run"]
    )
    parser.add_argument("--names", nargs="+")
    parser.add_argument(
        "--cycle",
        type=int,
        default=0,
        help="Zero is the initial queue. For run this is the first round to execute.",
    )
    parser.add_argument("--through", type=int, help="Last round to execute, inclusive.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--shard",
        type=int,
        nargs=2,
        metavar=("INDEX", "COUNT"),
        help="Dock only positions INDEX, INDEX+COUNT, ... of each frozen queue (zero-based).",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Only cache complete rescoring blocks, without training.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1 or args.cycle < 0 or (args.partial and args.action != "score"):
        parser.error("Invalid workers, cycle or partial option")
    if args.action != "run" and args.through is not None:
        parser.error("--through requires run")
    if args.shard is not None:
        if args.action != "dock":
            parser.error("--shard is only available for dock")
        try:
            validate_shard(tuple(args.shard))
        except ValueError as exc:
            parser.error(str(exc))
    runner = Study(args.config, args.names)
    cycles = {runner.last_round(name) for name in runner.inputs}
    full = args.action == "run"
    if full and len(cycles) > 1:
        parser.error("Use --names for groups with the same cycle count")
    end = (min(cycles) if args.through is None else args.through) if full else args.cycle
    if not args.cycle <= end <= min(cycles):
        parser.error("Range outside plan or stop_after")
    if args.shard is None:
        runner.start()
    else:
        runner.runs.mkdir(parents=True, exist_ok=True)
        with FileLock(str(runner.runs / ".initialize.lock")):
            runner.start()
    if args.action == "start":
        return
    if args.action == "finalize":
        runner.finalize()
        return
    for cycle in range(args.cycle, end + 1):
        print("Round", cycle, flush=True)
        start = time()
        then = monotonic()
        already_started = {
            n: (runner.runs / n / f"poses_{cycle:02d}" / "design.json").is_file()
            for n in runner.inputs
        }
        if full or args.action == "select":
            runner.choose(cycle)
        prepared = monotonic()
        if full or args.action == "dock":
            batches = list(runner.jobs(cycle))
            if args.shard is None:
                execute(batches, args.workers)
            else:
                execute(batches, args.workers, shard=tuple(args.shard))
        docked = monotonic()
        if full or args.action == "score":
            runner.score(cycle, args.partial)
        scored = monotonic()
        if full or args.action == "check":
            runner.check(cycle)
        if full:
            finished = monotonic()
            for name in runner.inputs:
                out = runner.runs / name / f"scores_{cycle:02d}" / "elapsed.json"
                if not out.is_file():
                    lock_design(
                        out,
                        dict(
                            cycle=cycle,
                            start_utc_epoch=start,
                            workers=args.workers,
                            simultaneous_runs=list(runner.inputs),
                            resumed=already_started[name],
                            elapsed_s=finished - then,
                            acquisition_s=prepared - then,
                            docking_s=docked - prepared,
                            rescoring_s=scored - docked,
                            checks_s=finished - scored,
                        ),
                    )
    if (
        full
        and end == min(cycles)
        and (runner.stop_after is None or set(runner.inputs) == runner.configured)
    ):
        runner.finalize()


if __name__ == "__main__":
    main()
