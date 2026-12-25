"""Integrity tests using deterministic stand-in predictions on synthetic molecules."""

# ruff: noqa: E402
from __future__ import annotations

import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from aldock.config import ModelSpec
from aldock.models import split_indices
from aldock.study import surrogates, validation
from aldock.study.dock_batch import file_hash


def stand_in(panel, train, test, name, seed, device, split, *, label, members, audit):
    assert not np.intersect1d(train, test).size
    assert label == "CNNaffinity"
    assert members == 5
    predictions = panel.hac[test] / 10.0 + surrogates.MODELS.index(name) * 0.05
    validation_ids = np.array([], dtype=int)
    spread = np.linspace(0.01, 0.1, len(test))
    if name == "ridge":
        spread.fill(np.nan)
    if name in {"mc_dropout", "chemprop"}:
        _, loc = split_indices(
            len(train), ModelSpec(validation_split=split), seed, panel.scaffold[train]
        )
        validation_ids = train[loc]
    if name == "chemprop":
        samples = predictions + np.arange(-2, 3)[:, None] * spread[None, :]
        for j, vec in enumerate(samples):
            audit[f"member_{j}"] = vec
        spread = samples.std(axis=0)
    return predictions, spread, validation_ids, 2


@pytest.fixture(scope="module")
def oof(tmp_path_factory):
    root = tmp_path_factory.mktemp("folds")
    x = ["C" * j + "C1" + "C" * i + "1" for i in range(2, 12) for j in range(5)]
    data = pd.DataFrame(
        {
            "CID": [f"{j:05d}" for j in range(len(x))],
            "SMILES": x,
            "CNNaffinity": np.linspace(3, 8, len(x)),
            "vina_min": np.linspace(-12, -5, len(x)),
        }
    )
    panel, base = root / "panel.csv", root / "models"
    data.to_csv(panel, index=False)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(surrogates, "learn", stand_in)
        surrogates.run_cv(panel, base, "cpu", surrogates.MODELS)
        m.setattr(surrogates, "learn", lambda *_args, **_kwargs: pytest.fail("repeat fit"))
        surrogates.run_cv(panel, base, "cpu", surrogates.MODELS)
    return panel, base


def test_validation_and_bootstrap(oof, tmp_path):
    panel, base = oof
    data, hashes = validation.collect(panel, base, "A")
    assert len(data) == 500 and len(hashes) == 50 and data.CID.min() == "00000"
    assert data.loc[data.split.eq("scaffold"), "n_inner_overlap"].eq(0).all()
    scaffold, subset = validation.collect(panel, base, "A", scaffold_only=True)
    assert len(scaffold) == 250 and len(subset) == 25
    tables = validation.summaries(data, bootstrap=50)
    assert len(tables["paired"]) == 16 and len(tables["fivefold"]) == 10
    assert tables["pooled"].n.eq(50).all()
    assert len(tables["spread"]) == 40
    validation.evaluate(panel, base, tmp_path, "A")
    record = json.loads((tmp_path / "summary.json").read_text())
    assert record["predictions"] == hashes and record["unit"] == "scaffold"
    assert all(file_hash(tmp_path / k) == v for k, v in record["outputs"].items())


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("file", "Changed benchmark artifact"),
        ("predicted", "Incorrect ensemble moments"),
        ("spread", "Invalid predictive spread"),
        ("inner", "Validation rows do not match"),
        ("CID", "observations or fold assignments"),
        ("design", "design mismatch"),
    ],
)
def test_tampering_cannot_enter_evaluation(oof, tmp_path, change, error):
    from shutil import copytree

    panel, original = oof
    base = copytree(original, tmp_path / "models")
    table = base / "scaffold_1_chemprop.parquet"
    record = table.with_suffix(".json")
    checks = json.loads(record.read_text())
    if change == "file":
        table.write_bytes(b"corrupt")
    elif change == "design":
        spec = json.loads((base / "design.json").read_text())
        spec["trees"] = 2
        (base / "design.json").write_text(json.dumps(spec))
    elif change == "inner":
        file = table.with_suffix(".inner.txt")
        values = np.loadtxt(file, dtype=int, ndmin=1)
        assert len(values) > 1
        np.savetxt(file, values[::-1], fmt="%d")
        checks["validation"] = file_hash(file)
    else:
        data = pd.read_parquet(table)
        data.at[0, change] = "wrong" if change == "CID" else -9.0
        data.to_parquet(table, index=False)
        checks["table"] = file_hash(table)
    record.write_text(json.dumps(checks))
    with pytest.raises(ValueError, match=error):
        validation.collect(panel, base, "A")
