"""Portable YAML format for one or more primary campaigns with common selection rules."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field, model_validator

from aldock.study.design import ConfiguredPlan, Plan
from aldock.study.parameters import DEFAULT, Count, Frozen, Positive, Seed, Settings

FileName = Annotated[str, Field(min_length=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Target(Frozen):
    reference: FileName
    receptor: FileName
    panel: FileName | None = None
    seed: int = Field(default=42, ge=0, le=2**30)
    vina_seed: Seed = 76381
    reference_sha256: Digest | None = None
    receptor_sha256: Digest | None = None
    panel_sha256: Digest | None = None
    box_angstrom: Positive | None = None

    @model_validator(mode="after")
    def valid_panel(self):
        if self.panel_sha256 and not self.panel:
            raise ValueError("panel_sha256 needs a panel")
        return self


class Engines(Frozen):
    vina: FileName
    gnina: FileName
    gnina_binary: FileName | None = None
    cnn_device: int | None = Field(default=None, ge=0)
    vina_sha256: Digest | None = None
    gnina_sha256: Digest | None = None


class Execution(Frozen):
    workers: Count = 4
    graph_jobs: Count = 2
    graph_batch_size: Count = 512
    device: Literal["cpu", "cuda"] = "cpu"


class Sampling(Frozen):
    exhaustiveness: Count = 8
    modes: Count = 3
    energy_range: Positive = 5.0
    box_angstrom: Positive = 20.0
    timeout_s: Count = 14400
    cnn_seed: Seed = 1742
    cnn_chunk: Count = 32


class Design(Frozen):
    initial: int = Field(default=4096, ge=3)
    training_cap: Count = 2048
    acquisitions: Count = 15
    schedule_cycles: Count = 20
    members: int = Field(default=5, ge=2)
    top: int = Field(default=1000, ge=3)
    clusters: int = Field(default=30, ge=2)
    priority_per_target: Count = 10

    @model_validator(mode="after")
    def feasible(self):
        if self.acquisitions > self.schedule_cycles:
            raise ValueError("acquisitions cannot exceed schedule_cycles")
        if not self.priority_per_target <= self.clusters <= self.top:
            raise ValueError("Require priority_per_target <= clusters <= top")
        if self.clusters > self.requests:
            raise ValueError("Too few requests to cover the requested clusters")
        return self

    @property
    def requests(self):
        return self.initial + 2 * self.training_cap * self.acquisitions


class Protocol(Frozen):
    format_version: Literal[1]
    library: FileName
    library_sha256: Digest | None = None
    workspace: FileName
    targets: dict[str, Target] = Field(min_length=1)
    engines: Engines
    execution: Execution = Execution()
    design: Design = Design()
    docking: Sampling = Sampling()
    parameters: Settings = DEFAULT

    @model_validator(mode="after")
    def names(self):
        if self.design.initial * (1 - self.parameters.network.validation_fraction) < 2:
            raise ValueError("Initial sample cannot supply two fit rows after validation")
        if (
            self.design.schedule_cycles * 1009
            + (self.design.members - 1) * 100003
            + max(target.seed for target in self.targets.values())
            >= 2**32
        ):
            raise ValueError("The final member seed would exceed 32 bits")
        for label in self.targets:
            if (
                not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,39}", label)
                or label.lower()
                in {"features", "graphs", "study", "prepared", "contract", "engines"}
                or label.lower().startswith("frozen_")
            ):
                raise ValueError(f"Invalid or reserved target label {label!r}")
        if len(set(t.lower() for t in self.targets)) != len(self.targets):
            raise ValueError("Target labels need to be distinct on case-insensitive filesystems")
        if len("_".join(self.targets)) > 200:
            raise ValueError("Use shorter target labels or split the study across workspaces")
        return self

    def plan(self, name):
        d = self.design
        target = self.targets[name]
        common = dict(
            initial=d.initial,
            batch=d.training_cap,
            cycles=d.schedule_cycles,
            members=d.members,
            top=d.top,
            clusters=d.clusters,
            device=self.execution.device,
            seed=target.seed,
            vina_seed=target.vina_seed,
            box=target.box_angstrom or self.docking.box_angstrom,
            **self.docking.model_dump(exclude={"box_angstrom"}),
        )
        if self.parameters == DEFAULT:
            return Plan(**common)
        return ConfiguredPlan(**common, parameters=self.parameters.model_dump())

    def overview(self):
        d = self.design
        return dict(
            targets=list(self.targets),
            initial=d.initial,
            requests_per_acquisition=2 * d.training_cap,
            training_cap=d.training_cap,
            acquisitions=d.acquisitions,
            schedule_cycles=d.schedule_cycles,
            requests_per_target=d.requests,
            total_requests=d.requests * len(self.targets),
            clusters_per_target=d.clusters,
            priority_per_target=d.priority_per_target,
            total_priority_assignments=d.priority_per_target * len(self.targets),
        )


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"Repeated YAML key near line {node.start_mark.line + 1}")
        return result


def read_protocol(path):
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    return Protocol.model_validate(data)


def scaffold(destination: Path, label: str, tools: Path):
    def binary(name):
        return os.path.relpath((tools / name).resolve(), destination.resolve())

    protocol = Protocol(
        format_version=1,
        library="inputs/library.csv",
        workspace="results",
        engines=Engines(
            vina=binary("vina"), gnina=binary("gnina-launch"), gnina_binary=binary("gnina")
        ),
        targets={label: Target(reference="inputs/reference.sdf", receptor="inputs/receptor.pdbqt")},
        design=Design(
            initial=128,
            training_cap=32,
            acquisitions=3,
            schedule_cycles=3,
            top=64,
            clusters=8,
            priority_per_target=4,
        ),
    )
    path = destination / "screen.yml"
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Keep the existing {path} or choose a new directory")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "inputs").mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(
            "# Adapt this pilot to your target before running. All paths are relative to this file.\n"
        )
        f.write("# Input CSV header: Catalog ID,smiles. Use a 3D SDF in the receptor frame.\n")
        f.write("# cnn_device: null selects CPU GNINA. Set 0 for the first visible CUDA device.\n")
        f.write(dump_protocol(protocol))
    return path


def dump_protocol(protocol):
    data = protocol.model_dump(exclude_none=True)
    data["engines"]["cnn_device"] = protocol.engines.cnn_device
    return yaml.safe_dump(data, sort_keys=False)
