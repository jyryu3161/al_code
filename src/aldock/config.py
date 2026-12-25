"""Typed run specifications. Relative paths resolve next to the YAML file."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

Ratio = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class ModelSpec(Strict):
    name: Literal["mc_dropout", "forest", "ridge"] = "mc_dropout"
    device: Literal["cpu", "cuda"] = "cpu"
    width: PositiveInt = 128
    dropout: float = Field(default=0.2, ge=0, lt=1)
    learning_rate: float = Field(default=0.001, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    batch_size: int = Field(default=256, ge=2)
    epochs: PositiveInt = 100
    patience: PositiveInt = 10
    validation_fraction: float = Field(default=0.2, ge=0, lt=0.5)
    validation_split: Literal["random", "scaffold"] = "random"
    prediction_chunk: PositiveInt = 5000
    mc_samples: int = Field(default=50, ge=2)
    trees: int = Field(default=100, ge=2)
    ridge_alpha: float = Field(default=1.0, gt=0)


class Policy(Strict):
    name: Literal["weighted", "greedy", "uncertainty", "lcb", "ucb", "gaussian", "random"] = (
        "weighted"
    )
    start: Ratio = 0.8
    end: Ratio = 0.2
    beta: float = Field(default=1.0, ge=0)


class Library(Strict):
    csv: Path
    initial_csv: Path | None = None
    similarity_min: Ratio = 0.0
    reference_smiles: str | None = None
    radius: PositiveInt = 2
    bits: int = Field(default=1024, ge=8, multiple_of=8)
    use_chirality: bool = False
    allow_fragments: bool = False


class PoseSpec(Strict):
    mode: Literal["off", "report", "filter"] = "off"
    rmsd_max: float = Field(default=2, gt=0)
    similarity_min: Ratio = 0.3
    contact_distance: float = Field(default=3.5, gt=0)
    min_atoms: int = Field(default=6, ge=3)
    min_coverage: Ratio = 0.25
    timeout_s: PositiveInt = 5
    max_matches: int = Field(default=128, ge=1, le=1024)


class Replay(Strict):
    kind: Literal["replay"] = "replay"
    score_column: str = Field(default="score", min_length=1)

    objective: Literal["minimize", "maximize"] = "minimize"

    @model_validator(mode="after")
    def check_direction(self):
        known = {
            "cnnaffinity": "maximize",
            "cnnscore": "maximize",
            "vina_min": "minimize",
            "vina_energy": "minimize",
            "qvina_affinity": "minimize",
        }
        if known.get(self.score_column.lower(), self.objective) != self.objective:
            raise ValueError("Objective conflicts with the named replay score")
        return self


class Docking(Strict):
    executable: Path
    receptor: Path
    reference_sdf: Path
    size: tuple[float, float, float] = (20, 20, 20)
    center: tuple[float, float, float] | None = None
    exhaustiveness: PositiveInt = 8
    modes: PositiveInt = 3
    energy_range: float = Field(default=5.0, gt=0)
    cpu: PositiveInt = 1
    timeout_s: PositiveInt = 300

    @model_validator(mode="after")
    def geometry(self):
        if min(self.size) <= 0:
            raise ValueError("All box dimensions must be positive")
        return self


class QuickVina(Docking):
    kind: Literal["qvina"]
    objective: Literal["minimize"] = "minimize"
    conformers: PositiveInt = 1


class VinaGNINA(Docking):
    kind: Literal["vina_gnina"]
    objective: Literal["maximize"] = "maximize"
    gnina: Path
    gnina_binary: Path | None = None
    gpu: int | None = Field(default=0, ge=0)
    jobs: PositiveInt = 1
    score_batch: PositiveInt = 32
    exhaustiveness: PositiveInt = 4
    modes: PositiveInt = 30
    energy_range: float = Field(default=100.0, gt=0)
    timeout_s: PositiveInt = 2700
    cnn_timeout_s: PositiveInt = 3600
    cnn_seed: PositiveInt = Field(default=1742, le=2**31 - 1)


class Run(Strict):
    library: Library
    oracle: Annotated[Replay | QuickVina | VinaGNINA, Field(discriminator="kind")] = Replay()
    model: ModelSpec = ModelSpec()
    acquisition: Policy = Policy()
    pose: PoseSpec = PoseSpec()
    output: Path
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    cpu_threads: PositiveInt = 1
    cycles: PositiveInt = 10
    budget: PositiveInt = 1000
    initial_size: int = Field(default=64, ge=2)
    batch_size: PositiveInt = 64
    oversample: PositiveInt = 1
    allow_nonnegative: bool = False
    save_pool_predictions: bool = True
    refit_final: bool = True

    def rank_key(self, row):
        sign = -1 if self.oracle.objective == "maximize" else 1
        return (sign * row["score"], row["cid"])

    def accepts(self, score):
        return score is not None and (
            self.oracle.objective == "maximize" or self.allow_nonnegative or score < 0
        )

    @model_validator(mode="after")
    def check_constraints(self):
        if self.budget < self.initial_size:
            raise ValueError("budget must cover the requested initial sample")
        if isinstance(self.oracle, Replay):
            if self.pose.mode != "off":
                raise ValueError("Replay has no coordinates. Use a docking oracle for pose checks")
            if self.library.similarity_min and not self.library.reference_smiles:
                raise ValueError("Similarity filtering requires reference_smiles")
        if self.acquisition.name in {"lcb", "ucb"} and (self.acquisition.name == "ucb") != (
            self.oracle.objective == "maximize"
        ):
            raise ValueError("Use lcb when minimizing and ucb when maximizing")
        needs_spread = self.acquisition.name not in {"greedy", "random"}
        if self.model.name == "ridge" and needs_spread:
            raise ValueError("Ridge has no spread estimate. Select greedy or random")
        if self.model.name == "mc_dropout" and needs_spread and not self.model.dropout:
            raise ValueError("A spread-based policy requires positive dropout for the MLP")
        if isinstance(self.oracle, Docking) and self.library.allow_fragments:
            raise ValueError("Docking requires a single connected ligand")
        if isinstance(self.oracle, Replay) and self.oracle.score_column in {
            "CID",
            "Catalog ID",
            "cid",
            "SMILES",
            "smiles",
        }:
            raise ValueError("Choose a score column separate from ID and SMILES")
        return self


class _UniqueKeys(yaml.SafeLoader):
    """Fail on overwritten settings, even inside a nested mapping."""

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            self.flatten_mapping(node)
            seen = set()
            for key_node, _ in node.value:
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, str) or key in seen:
                    raise ValueError(
                        f"Duplicate or invalid YAML key {key!r} on line {key_node.start_mark.line + 1}"
                    )
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


# PyYAML defaults to YAML 1.1 where bare off/on also map to booleans.
_UniqueKeys.yaml_implicit_resolvers = {
    key: [
        (tag, pattern)
        for tag, pattern in choices
        if tag != "tag:yaml.org,2002:bool" or key in ("t", "T", "f", "F")
    ]
    for key, choices in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def read_config(path: Path) -> Run:
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeys)
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed configuration: {exc}") from exc
    spec = Run.model_validate(raw)

    def resolve(s):
        d = s.model_dump()
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = (path.parent / v).resolve()
        return type(s).model_validate(d)

    return spec.model_copy(
        update={
            "library": resolve(spec.library),
            "oracle": resolve(spec.oracle),
            "output": (path.parent / spec.output).resolve(),
        }
    )
