"""Run the same study engine on a validated YAML protocol, with explicit stopping points."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from filelock import FileLock

from aldock.study.design import mass_center, starting_panel
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.protocol import read_protocol, scaffold
from aldock.study.screen_library import reference
from aldock.study.template import Gate


def initialize(argv=None):
    p = argparse.ArgumentParser(description="Write a new screen.yml and an empty inputs directory")
    p.add_argument("directory", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--tools", type=Path, default=Path("tools"))
    args = p.parse_args(argv)
    path = scaffold(args.directory, args.target, args.tools)
    print(
        f"Created {path}. Add the inputs, review the pilot budget, then use aldock screen {path} plan."
    )


def file_info(path, expected=None):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {path}")
    sha = file_hash(path)
    if expected and expected != sha:
        raise ValueError(f"Source checksum mismatch for {path}. Expected {expected}, found {sha}")
    return sha


def input_count(path):
    """Reject malformed and repeated identifiers before computing any molecular features."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != ["Catalog ID", "smiles"]:
            raise ValueError(f"Expected exactly the columns Catalog ID,smiles in {path}")
        seen = set()
        for n, row in enumerate(rows, 2):
            if (
                len(row) != 2
                or not row[0]
                or row[0].strip() != row[0]
                or not row[1].strip()
                or any(ord(c) < 32 for c in row[0])
            ):
                raise ValueError(f"Malformed input row {n} of {path}")
            if row[0] in seen:
                raise ValueError(f"Repeated product identifier at row {n} of {path}")
            seen.add(row[0])
    if not seen:
        raise ValueError(f"Empty compound table {path}")
    return len(seen)


def probe(engine):
    if not os.access(engine, os.X_OK):
        raise ValueError(f"Not executable: {engine}")
    try:
        p = subprocess.run(
            [str(engine), "--version"],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
            env={**os.environ, "ALDOCK_PYTHON": sys.executable},
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Version check timed out for {engine}") from exc
    desc = (p.stdout + "\n" + p.stderr).strip()
    if p.returncode or not desc:
        raise ValueError(f"Cannot start {engine.name}. {desc[:500]} See docs/installation.md.")
    return desc.splitlines()[0][:200]


class Screen:
    def __init__(self, path):
        self.cfg = read_protocol(path)
        self.base = path.resolve().parent
        self.workspace = self.resolve(self.cfg.workspace)
        self.catalogue = self.workspace / "catalogue"
        self.runs = self.workspace / "runs"
        self.resolved = self.workspace / "resolved"
        self.frozen = self.runs / ("frozen_" + "_".join(sorted(self.cfg.targets)))
        self.spec = self.resolved / "study.json"
        if self.workspace == self.base or self.base.is_relative_to(self.workspace):
            raise ValueError("Use a dedicated workspace, separate from the project files")

    def resolve(self, path):
        return (self.base / path).resolve()

    def inputs(self):
        cfg = self.cfg
        library = self.resolve(cfg.library)
        report = {
            "library_sha256": file_info(library, cfg.library_sha256),
            "library_rows": input_count(library),
            "targets": {},
        }
        for key, entry in cfg.targets.items():
            ref = self.resolve(entry.reference)
            receptor = self.resolve(entry.receptor)
            hashes = {
                "reference": file_info(ref, entry.reference_sha256),
                "receptor": file_info(receptor, entry.receptor_sha256),
            }
            reference(ref)
            gate = Gate(receptor, ref, cfg.parameters.thresholds)
            panel_n = 0
            if entry.panel:
                panel = self.resolve(entry.panel)
                hashes["panel"] = file_info(panel, entry.panel_sha256)
                input_count(panel)
                panel_n = len(starting_panel(panel, ref, cfg.parameters.similarity_min)[0])
            if (
                panel_n > cfg.design.initial
                or report["library_rows"] + panel_n < cfg.design.requests
            ):
                raise ValueError(
                    f"{key}: the panel or library is incompatible with the requested budget"
                )
            report["targets"][key] = {
                "sha256": hashes,
                "center": list(mass_center(ref)),
                "reference_hbond_residues": sorted(gate.contacts.residues),
                "panel_eligible": panel_n,
            }
        return report

    def engines(self):
        import torch

        e = self.cfg.engines
        vina = self.resolve(e.vina)
        gnina = self.resolve(e.gnina)
        binary = self.resolve(e.gnina_binary or e.gnina)
        record = {
            "vina_sha256": file_info(vina, e.vina_sha256),
            "gnina_sha256": file_info(binary, e.gnina_sha256),
            "gnina_command_sha256": file_info(gnina) if binary != gnina else None,
        }
        if binary == gnina:
            record["gnina_command_sha256"] = record["gnina_sha256"]
        if self.cfg.execution.device == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "Training requires CUDA. Install the cuda profile or choose a CPU study."
            )
        if e.cnn_device is not None and e.cnn_device >= torch.cuda.device_count():
            raise ValueError(
                "The configured GNINA GPU is not visible. Check CUDA_VISIBLE_DEVICES or use cnn_device: null."
            )
        record.update(vina=probe(vina), gnina=probe(gnina))
        return record

    def relative(self, path):
        return os.path.relpath(self.resolve(path), self.resolved)

    def configuration(self):
        cfg = self.cfg
        record = dict(
            catalogue="../catalogue",
            output="../runs",
            vina=self.relative(cfg.engines.vina),
            gnina=self.relative(cfg.engines.gnina),
            cnn_device=cfg.engines.cnn_device,
            stop_after=cfg.design.acquisitions,
            runs={},
        )
        if cfg.engines.gnina_binary:
            record["gnina_binary"] = self.relative(cfg.engines.gnina_binary)
        for t, entry in cfg.targets.items():
            item = dict(
                target=t,
                plan=f"{t}.json",
                reference=self.relative(entry.reference),
                receptor=self.relative(entry.receptor),
            )
            if entry.panel:
                item["panel"] = self.relative(entry.panel)
            record["runs"][t] = item
        return record

    def contract(self, inputs):
        spec = self.cfg.model_dump()
        # Concurrency can change on resumption. Seeds, batch geometry and device cannot.
        for k in ("workers", "graph_jobs"):
            del spec["execution"][k]
        return dict(
            protocol=spec,
            target_order=list(self.cfg.targets),
            inputs=inputs,
            packages={
                k: version(k)
                for k in (
                    "aldock-screen",
                    "numpy",
                    "scipy",
                    "pandas",
                    "scikit-learn",
                    "torch",
                    "pyarrow",
                    "rdkit",
                    "meeko",
                    "chemprop",
                    "numba",
                    "umap-learn",
                    "pynndescent",
                )
            },
        )

    def validate_panel_supply(self, name, entry, eligible):
        """Count only genuinely external starting items toward the request capacity."""
        import pandas as pd

        from aldock.study.design import verified_parts

        panel, _ = starting_panel(
            self.resolve(entry.panel),
            self.resolve(entry.reference),
            self.cfg.parameters.similarity_min,
        )
        external = set(panel.key)
        collisions = set()
        ids = set(panel.CID)
        for path in verified_parts(self.catalogue / name):
            chunk = pd.read_parquet(path, columns=["key", "CID"])
            external.difference_update(chunk.key)
            collisions.update(ids.intersection(chunk.CID))
        if not collisions.isdisjoint(panel.loc[panel.key.isin(external), "CID"]):
            raise ValueError(f"{name}: a library ID conflicts with an external panel ID")
        if eligible + len(external) < self.cfg.design.requests:
            raise ValueError(f"{name}: insufficient distinct products after panel overlap")

    def stage(self, inputs):
        """Prepare immutable structural features only. No docking or training at this stage."""
        from aldock.study import catalogue, graph_store
        from aldock.study.campaign import verify_graph_cache
        from aldock.study.design import verified_parts

        cfg = self.cfg
        ready = self.resolved / "prepared.json"
        self.resolved.mkdir(parents=True, exist_ok=True)
        lock_design(self.resolved / "contract.json", self.contract(inputs))
        for t in cfg.targets:
            lock_design(self.resolved / f"{t}.json", asdict(cfg.plan(t)))
        lock_design(self.spec, self.configuration())
        refs = {k: self.resolve(x.reference) for k, x in cfg.targets.items()}
        if not ready.is_file():
            catalogue.catalogue(
                self.resolve(cfg.library),
                refs,
                self.catalogue,
                cfg.execution.graph_jobs,
                similarity_min=cfg.parameters.similarity_min,
            )
            catalogue.assemble(self.catalogue)
            for t in cfg.targets:
                info = json.loads((self.catalogue / t / "catalogue.json").read_text())
                if (
                    info["counts"]["eligible"] + inputs["targets"][t]["panel_eligible"]
                    < cfg.design.requests
                ):
                    raise ValueError(f"{t}: too few eligible library entries for this design")
                entry = cfg.targets[t]
                if entry.panel:
                    self.validate_panel_supply(t, entry, info["counts"]["eligible"])
            graph_store.build(
                self.catalogue, cfg.execution.graph_jobs, cfg.execution.graph_batch_size
            )
        record = {}
        for t in cfg.targets:
            cat = self.catalogue / t
            list(verified_parts(cat))
            verify_graph_cache(cat)
            record[t] = file_hash(cat / "catalogue.json")
        lock_design(
            ready,
            {"catalogues": record, "graphs": file_hash(self.catalogue / "graphs/complete.json")},
        )

    def execute(self, action, through=None, deep=False, inputs_only=False):
        if through is not None and (
            action != "run" or not 0 <= through <= self.cfg.design.acquisitions
        ):
            raise ValueError("Use --through only with run, between 0 and the configured endpoint")
        if inputs_only and action != "check":
            raise ValueError("--inputs-only requires check")
        if deep and action != "audit":
            raise ValueError("--deep requires audit")
        if action == "plan":
            return self.cfg.overview()
        if action == "report":
            return self.report()
        if action == "audit":
            from aldock.study.audit import inspect
            from aldock.study.workflow import Study

            if json.loads(self.spec.read_text()) != self.configuration():
                raise ValueError("The requested study differs from the recorded study")
            if json.loads((self.resolved / "contract.json").read_text()) != self.contract(
                self.inputs()
            ):
                raise ValueError("Inputs, protocol or software versions have changed")
            study = Study(self.spec)
            return {t: inspect(study, t, deep=deep) for t in self.cfg.targets}
        inputs = self.inputs()
        engines = None if action == "prepare" or inputs_only else self.engines()
        if action == "check":
            return {"plan": self.cfg.overview(), "inputs": inputs, "engines": engines}
        self.workspace.mkdir(exist_ok=True, parents=True)
        if not (self.resolved / "contract.json").is_file() and any(
            p.name != ".coordinator.lock" for p in self.workspace.iterdir()
        ):
            raise ValueError("Workspace already contains unrelated files. Choose a new workspace.")
        with FileLock(str(self.workspace / ".coordinator.lock"), timeout=0):
            self.stage(inputs)
            if action == "prepare":
                return {"catalogue": str(self.catalogue)}
            from aldock.study import workflow

            lock_design(self.resolved / "engines.json", engines)
            # A combined study uses exactly one coordinator. The backend uses one Vina CPU per worker.
            args = [str(self.spec), action, "--workers", str(self.cfg.execution.workers)]
            if through is not None:
                args.extend(["--through", str(through)])
            old_python = os.environ.get("ALDOCK_PYTHON")
            os.environ["ALDOCK_PYTHON"] = sys.executable
            try:
                workflow.main(args)
            finally:
                if old_python is None:
                    os.environ.pop("ALDOCK_PYTHON", None)
                else:
                    os.environ["ALDOCK_PYTHON"] = old_python
            if action == "finalize" or (
                action == "run" and through in (None, self.cfg.design.acquisitions)
            ):
                return self.report()
            return {"action": action, "workspace": str(self.workspace), "through": through}

    def report(self):
        from aldock.study.prioritize import export

        for t in self.cfg.targets:
            actual = json.loads((self.resolved / f"{t}.json").read_text())
            if actual != asdict(self.cfg.plan(t)):
                raise ValueError(f"Changed plan for {t}")
        if json.loads(self.spec.read_text()) != self.configuration():
            raise ValueError("The study configuration changed")
        stored = json.loads((self.resolved / "contract.json").read_text())
        asked = self.cfg.model_dump()
        for key in ("graph_jobs", "workers"):
            del asked["execution"][key]
        # A new purchase tier can reuse the existing nominations.
        count = asked["design"].pop("priority_per_target")
        stored["protocol"]["design"].pop("priority_per_target")
        if stored["protocol"] != asked or list(self.cfg.targets) != stored["target_order"]:
            raise ValueError("The screening protocol changed")
        return export(self.frozen, self.workspace / f"priority_{count}", count)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument(
        "action",
        choices=["plan", "check", "prepare", "start", "run", "audit", "finalize", "report"],
    )
    p.add_argument(
        "--through", type=int, help="Execute through this round, inclusive (0 for initialization)"
    )
    p.add_argument(
        "--deep", action="store_true", help="Include fingerprint and pose integrity checks in audit"
    )
    p.add_argument(
        "--inputs-only",
        action="store_true",
        help="Check input data before installing external programs",
    )
    a = p.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        result = Screen(a.config).execute(a.action, a.through, a.deep, a.inputs_only)
    except csv.Error as exc:
        raise ValueError(f"Malformed input CSV: {exc}") from exc
    print(json.dumps(result, indent=2))
