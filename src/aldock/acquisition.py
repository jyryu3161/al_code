"""Acquisition utilities. An explicit objective maps the prediction scale to a utility."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]


def _vector(x: ArrayLike, name: str) -> Vector:
    v = np.asarray(x, dtype=np.float64)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return v


def normalize(values: ArrayLike) -> Vector:
    """Map the whole eligible pool to [0, 1]. A constant term has no ranking power."""
    x = _vector(values, "values")
    if not x.size or x.max() == x.min():
        return np.zeros_like(x)
    span = float(x.max()) - float(x.min())
    if not np.isfinite(span):
        x = x / max(abs(x.min()), abs(x.max()))
    return (x - x.min()) / np.ptp(x)


def linear_weight(cycle: int, total: int, start: float = 0.8, end: float = 0.2) -> float:
    """Use one-based cycle numbers. A single cycle receives the start weight."""
    if not isinstance(cycle, (int, np.integer)) or not isinstance(total, (int, np.integer)):
        raise ValueError("Cycle counts must be integers")
    if not 1 <= cycle <= total or not (0 <= start <= 1 and 0 <= end <= 1):
        raise ValueError("Invalid cycle or exploration endpoints")
    if cycle == 1:
        return start
    if cycle == total:
        return end
    return start + (end - start) * ((cycle - 1) / (total - 1))


@dataclass(frozen=True)
class Utilities:
    acquisition: Vector
    exploitation: Vector
    exploration: Vector


def utilities(
    mean: ArrayLike,
    spread: ArrayLike,
    *,
    policy: str = "weighted",
    objective: str = "minimize",
    alpha: float = 0.8,
    beta: float = 1.0,
    rng: np.random.Generator | None = None,
) -> Utilities:
    """Compute components once per pool, never inside the prediction batch loop.

    For 'weighted' the exploration weight is not a probability of random sampling.
    'lcb' and 'ucb' operate in score units. 'gaussian' draws independent marginal samples,
    without claiming a joint posterior over molecules.
    """
    mu, sd = _vector(mean, "mean"), _vector(spread, "spread")
    if mu.shape != sd.shape or (sd < 0).any():
        raise ValueError("Mean and nonnegative spread must have identical shapes")
    if not 0 <= alpha <= 1 or not np.isfinite(beta) or beta < 0:
        raise ValueError("alpha must be in [0, 1] and beta must be finite and nonnegative")
    if objective not in ("minimize", "maximize"):
        raise ValueError("Objective must be minimize or maximize")
    direction = 1.0 if objective == "maximize" else -1.0
    preference = direction * mu
    exploit, explore = normalize(preference), normalize(sd)
    if policy == "weighted":
        result = (1 - alpha) * exploit + alpha * explore
    elif policy == "greedy":
        result = preference
    elif policy == "uncertainty":
        result = sd
    elif policy in {"lcb", "ucb"}:
        if (policy == "lcb") != (objective == "minimize"):
            raise ValueError("Use lcb when minimizing and ucb when maximizing")
        result = preference + beta * sd
    elif policy in {"gaussian", "random"}:
        if rng is None:
            raise ValueError("A seeded random generator is required")
        result = (
            direction * rng.normal(mu, beta * sd) if policy == "gaussian" else rng.random(len(mu))
        )
    else:
        raise ValueError(f"Unknown acquisition policy {policy!r}")
    return Utilities(_vector(result, "acquisition"), exploit, explore)


def top_indices(scores: ArrayLike, ids: ArrayLike, count: int) -> NDArray[np.int64]:
    """Order by descending utility, breaking exact ties by unique string ID."""
    values = _vector(scores, "scores")
    if not isinstance(count, (int, np.integer)):
        raise ValueError("Selection count must be an integer")
    keys = np.asarray(ids, dtype=str)
    if count < 0 or keys.shape != values.shape or np.any(keys == ""):
        raise ValueError("Invalid IDs, score lengths or selection count")
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate candidate IDs")
    return np.lexsort((keys, -values))[:count]
