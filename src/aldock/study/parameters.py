"""Validated optional settings shared by study execution and independent auditing.

An unextended plan deliberately retains its original serialization. Hence a
legacy campaign continues to match its immutable design.json and queue hashes.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Unit = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=1)]
Seed = Annotated[int, Field(ge=0, lt=2**31)]
Positive = Annotated[float, Field(gt=0)]


class Frozen(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, frozen=True, validate_default=True
    )


class Network(Frozen):
    hidden_size: Count = 300
    depth: Count = 3
    dropout: float = Field(default=0.0, ge=0, lt=1)
    ffn_num_layers: Count = 2
    epochs: int = Field(default=30, ge=2)
    warmup_epochs: Count = 2
    batch_size: Count = 50
    patience: Count = 10
    init_lr: Positive = 1e-4
    max_lr: Positive = 1e-3
    final_lr: Positive = 1e-4
    validation_fraction: float = Field(default=0.2, gt=0, lt=0.5)
    validation_split: Literal["random", "scaffold"] = "random"

    @model_validator(mode="after")
    def valid_learning_schedule(self):
        if self.warmup_epochs >= self.epochs or self.max_lr < max(self.init_lr, self.final_lr):
            raise ValueError(
                "Use a shorter warmup than training and a peak LR at least as high as both endpoints"
            )
        return self


class Thresholds(Frozen):
    rmsd_angstrom: Positive = 2.0
    residue_jaccard: Unit = 0.30
    donor_acceptor_angstrom: Positive = 3.5
    min_angle_degrees: float = Field(default=120, gt=0, le=180)
    mcs_timeout_s: Count = 60


class Diversity(Frozen):
    dimensions: int = Field(default=50, ge=2)
    neighbors: int = Field(default=15, ge=2)
    min_dist: Unit = 0.1
    seed: Seed = 42
    kmeans_restarts: Count = 20
    kmeans_iterations: Count = 500


class Settings(Frozen):
    similarity_min: Unit = 0.10
    exploration_start: Unit = 0.8
    exploration_end: Unit = 0.2
    network: Network = Network()
    thresholds: Thresholds = Thresholds()
    diversity: Diversity = Diversity()


DEFAULT = Settings()


def settings(plan):
    return Settings.model_validate(plan.parameters) if hasattr(plan, "parameters") else DEFAULT
