"""Fit a fresh surrogate per round with a train-only response transform."""

from __future__ import annotations

import os
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import Tensor, nn

from .config import ModelSpec


def initialize(seed: int, threads: int = 1) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def split_indices(n: int, spec: ModelSpec, seed: int, groups=None):
    idx = np.arange(n)
    if spec.validation_fraction == 0:
        return idx, idx[:0]
    if spec.validation_split == "scaffold":
        if groups is None or len(groups) != n or len(set(groups)) < 2:
            raise ValueError("Scaffold validation needs at least two distinct scaffold groups")
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=spec.validation_fraction, random_state=seed
        )
        fit, val = next(splitter.split(idx, groups=groups))
    else:
        fit, val = train_test_split(idx, test_size=spec.validation_fraction, random_state=seed)
    if len(fit) < 2:
        raise ValueError(
            "Need two fit rows after validation splitting. Increase the initial sample"
        )
    return fit, val


class DropoutMLP(nn.Module):
    """Single-output baseline with frozen batch statistics at inference."""

    def __init__(self, features: int, width: int, dropout: float):
        super().__init__()
        self.hidden1 = nn.Sequential(nn.Linear(features, width), nn.BatchNorm1d(width))
        self.hidden2 = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.BatchNorm1d(256))
        self.head = nn.Linear(256, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.dropout(self.hidden1(x))
        return self.head(self.dropout(self.hidden2(h))).squeeze(1)

    def draw(self, x: Tensor, count: int, seed: int) -> Tensor:
        """Reuse a sampled set of dropout masks across chunks and pool members.

        Each mask defines one stochastic function. This makes a fixed probe's
        prediction independent of its neighbours, their order and chunk size.
        """
        if self.training:
            raise RuntimeError("MC inference requires eval mode")
        rng = torch.Generator(device=x.device).manual_seed(seed)
        h = self.hidden1(x)
        keep = 1.0 - self.dropout.p
        m1 = (
            torch.empty((count, h.shape[1]), device=x.device).bernoulli_(keep, generator=rng) / keep
        )
        m2 = torch.empty((count, 256), device=x.device).bernoulli_(keep, generator=rng) / keep
        batch = (h[:, None, :] * m1).flatten(0, 1)
        out = self.hidden2(batch).view(len(x), count, -1)
        return self.head(out * m2).squeeze(-1)


def build_network(features: int, spec: ModelSpec) -> DropoutMLP:
    if spec.name == "mc_dropout":
        return DropoutMLP(features, spec.width, spec.dropout)
    raise ValueError(f"{spec.name} is not a neural network")


def _batches(order: Tensor, batch_size: int) -> Iterator[Tensor]:
    # Fold a singleton remainder into the previous batch for BatchNorm.
    n = len(order)
    start = 0
    while start < n:
        end = min(start + batch_size, n)
        if n - end == 1:
            end = n
        yield order[start:end]
        start = end


@dataclass
class Fit:
    spec: ModelSpec
    seed: int
    features: int
    model: DropoutMLP | RandomForestRegressor | Ridge
    center: float
    scale: float
    summary: dict
    validation: np.ndarray

    @torch.inference_mode()
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.features or not np.isfinite(x).all():
            raise ValueError("Malformed feature matrix")
        if isinstance(self.model, nn.Module):
            self.model.eval()
        means, spreads = np.empty(len(x)), np.empty(len(x))
        chunk = self.spec.prediction_chunk
        for start in range(0, len(x), chunk):
            window = slice(start, start + chunk)
            b = x[window]
            if isinstance(self.model, Ridge):
                means[window] = self.model.predict(b)
                spreads[window] = 0.0
            elif isinstance(self.model, RandomForestRegressor):
                members = np.array([tree.predict(b) for tree in self.model.estimators_])
                means[window] = members.mean(0)
                spreads[window] = members.std(0, ddof=0)
            else:
                t = torch.as_tensor(b, dtype=torch.float32, device=self.spec.device)
                y = self.model.draw(t, self.spec.mc_samples, self.seed + 1)
                means[window] = y.mean(1).cpu().numpy() * self.scale + self.center
                spreads[window] = y.std(1, correction=0).cpu().numpy() * self.scale
        if not (np.isfinite(means).all() and np.isfinite(spreads).all()):
            raise FloatingPointError("Non-finite model predictions")
        return means, spreads

    def save(self, path: Path) -> None:
        """Write tensor-only neural weights and primitive metadata. Trees are refit from the ledger."""
        if not isinstance(self.model, nn.Module):
            raise TypeError("Only neural networks have tensor checkpoints")
        torch.save(
            {
                "format": 1,
                "state": self.model.state_dict(),
                "spec": self.spec.model_dump(),
                "seed": self.seed,
                "features": self.features,
                "center": self.center,
                "scale": self.scale,
                "summary": self.summary,
                "validation": self.validation.tolist(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> Fit:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.pop("format", None) != 1:
            raise ValueError("Unsupported checkpoint format")
        spec = ModelSpec.model_validate({**data.pop("spec"), "device": device})
        model = build_network(data["features"], spec)
        model.load_state_dict(data.pop("state"), strict=True)
        data["validation"] = np.asarray(data["validation"], dtype=np.int64)
        return cls(spec=spec, model=model.to(device).eval(), **data)


def fit_model(x: np.ndarray, y: np.ndarray, spec: ModelSpec, seed: int, groups=None) -> Fit:
    """Train on observed data only. A validation split is used only for neural stopping."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if x.ndim != 2 or not x.shape[1] or len(x) < 2 or y.shape != (len(x),):
        raise ValueError("Expected at least two feature rows and a matching score vector")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Features and labels must be finite")
    if spec.name in {"ridge", "forest"}:
        baseline = (
            Ridge(alpha=spec.ridge_alpha, solver="lsqr")
            if spec.name == "ridge"
            else RandomForestRegressor(n_estimators=spec.trees, n_jobs=1, random_state=seed)
        )
        baseline.fit(x, y)
        return Fit(
            spec,
            seed,
            x.shape[1],
            baseline,
            0.0,
            1.0,
            {"n_fit": len(y), "n_validation": 0},
            np.empty(0, dtype=int),
        )

    fit, val = split_indices(len(x), spec, seed, groups)
    center = float(y[fit].mean())
    scale = float(y[fit].std()) or 1.0
    torch.manual_seed(seed)
    device = spec.device
    net = build_network(x.shape[1], spec).to(device)
    optim = torch.optim.Adam(
        net.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay
    )
    xx = torch.as_tensor(x, device=device)
    yy = torch.as_tensor((y - center) / scale, device=device)
    fit_idx = torch.as_tensor(fit, device=device)
    val_idx = torch.as_tensor(val, device=device)
    best, epoch_best, weights = np.inf, 0, None
    for epoch in range(1, spec.epochs + 1):
        net.train()
        order = fit_idx[torch.randperm(len(fit), device=device)]
        total = torch.zeros((), device=device)
        for batch in _batches(order, spec.batch_size):
            optim.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(xx[batch]), yy[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optim.step()
            total += loss.detach() * len(batch)
        if len(val):
            net.eval()
            with torch.no_grad():
                pred = torch.cat([net(xx[batch]) for batch in val_idx.split(spec.prediction_chunk)])
                monitor = float((pred - yy[val_idx]).square().mean())
        else:
            monitor = float(total / len(fit))
        if not np.isfinite(monitor):
            raise FloatingPointError(f"Invalid loss at epoch {epoch}")
        if monitor < best:
            best, epoch_best = monitor, epoch
            weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - epoch_best >= spec.patience:
            break
    if weights is None:
        raise RuntimeError("No valid training epoch")
    net.load_state_dict(weights)
    summary = {
        "n_fit": len(fit),
        "n_validation": len(val),
        "epochs": epoch,
        "restored_epoch": epoch_best,
        "monitor": "validation" if len(val) else "training",
        "best_mse_standardized": best,
    }
    return Fit(spec, seed, x.shape[1], net.eval(), center, scale, summary, val)
