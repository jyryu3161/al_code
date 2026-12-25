"""Independent checks of the six matched finite-population policies."""

# ruff: noqa: E402
from __future__ import annotations

import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from aldock.study import ablation as sim
from aldock.study.dock_batch import file_hash


@pytest.fixture
def toy(tmp_path):
    table = tmp_path / "panel.csv"
    n = 48
    x = np.arange(n)
    pd.DataFrame(
        dict(
            CID=[f"{j:03d}" for j in x],
            SMILES=["C" * (j + 1) for j in x],
            CNNaffinity=x / 10,
            vina_min=-x / 10,
            origin="initial",
            passes=x % 4 != 0,
        )
    ).to_csv(table, index=False)
    design = sim.Contrast(initial=10, cycles=4, test_fraction=0.15, batch_fraction=0.05, members=2)
    return table, design


def deterministic(d, train, query, model, seed, device, *, label, members):
    # Selection is based solely on a known structural property. Test held-out
    # labels below are permuted independently to detect leakage into selection.
    assert not np.intersect1d(train, query).size
    assert model == "chemprop" and members == 2
    return d.sign * d.hac[query] / 10, np.ones(len(query)), train[:2], 3


@pytest.mark.parametrize("endpoint", ["CNNaffinity", "vina_min"])
def test_six_policies_preserve_the_same_hidden_population(toy, monkeypatch, tmp_path, endpoint):
    file, plan = toy
    d = sim.Cohort(file, endpoint)
    out = tmp_path / "study"
    monkeypatch.setattr(sim, "learn", deterministic)
    seed = 73
    sim.run(file, out, sim.ARMS, [seed], "cpu", plan, endpoint)
    test, start, pool, b = plan.partition(d.n, seed)
    found = {}
    split = []
    for arm in sim.ARMS:
        root = out / arm / str(seed)
        split.append(file_hash(root / "split.json"))
        p = pd.read_parquet(root / "choices.parquet")
        m = pd.read_parquet(root / "metrics.parquet")
        meta = json.loads((root / "complete.json").read_text())
        assert meta["queries"] == len(p) == plan.cycles * 2 * b
        assert p.row.is_unique and set(p.row) <= set(pool)
        assert not np.intersect1d(p.row, np.r_[test, start]).size
        assert (p.CID.str.len() == 3).all()
        assert np.all(m.n_available == len(pool) - np.arange(plan.cycles) * 2 * b)
        assert np.all(m.n_added <= b)
        if arm != "ungated":
            assert p.loc[p.accepted, "passes"].all()
        assert m.n_seen.iloc[0] == (len(start) if arm == "ungated" else d.passes[start].sum())
        known = np.sort(d.sign * d.y[pool])[-int(np.ceil(0.1 * len(pool)))]
        np.testing.assert_allclose(m.high_threshold, known * d.sign)
        np.testing.assert_array_equal(d.sign * p.value >= known, p.high)
        assert m.hit_recall.is_monotonic_increasing
        assert m.n_high_population.nunique() == 1
        assert m.high_total.iloc[-1] == p.high.sum()
        found[arm] = p.row.tolist()
    assert len(set(split)) == 1
    assert found["weighted"] == found["greedy"] == found["size"] == found["ungated"]
    assert set(found) == {"weighted", "greedy", "ungated", "size", "random"}
    assert found["weighted"] == sorted(pool, reverse=True)[: 2 * b * plan.cycles]
    assert found["random"] != found["weighted"]

    def unexpected(*args, **kw):
        pytest.fail("Repeated fit for a complete replay")

    monkeypatch.setattr(sim, "learn", unexpected)
    sim.run(file, out, sim.ARMS, [seed], "cpu", plan, endpoint)
    file0 = out / "weighted" / str(seed) / "choices.parquet"
    file0.write_bytes(file0.read_bytes() + b"!")
    with pytest.raises(ValueError, match="checksum"):
        sim.run(file, out, sim.ARMS, [seed], "cpu", plan, endpoint)


def test_unsupported_policy_is_rejected_before_loading_a_cache(tmp_path):
    missing = tmp_path / "missing.csv"
    out = tmp_path / "not_requested"
    with pytest.raises(ValueError, match="Unknown policy"):
        sim.run(missing, out, ["weighted", "unsupported"], [73001], "cpu")
    assert not out.exists()


def test_test_labels_do_not_move_the_query_and_caches_are_checked(toy, monkeypatch, tmp_path):
    file, plan = toy
    d = sim.Cohort(file, "CNNaffinity")
    test, _, _, _ = plan.partition(d.n, 44)
    monkeypatch.setattr(sim, "learn", deterministic)
    first = tmp_path / "a"
    picks, curves = sim.path(d, first, 44, "weighted", plan, "cpu")
    d.y[test] += 50
    p2, c2 = sim.path(d, tmp_path / "b", 44, "weighted", plan, "cpu")
    pd.testing.assert_frame_equal(picks, p2, check_exact=True)
    assert (c2.heldout_mae > curves.heldout_mae).all()
    d.y[test] -= 50
    same, logs = sim.path(d, first, 44, "weighted", plan, "cpu")
    pd.testing.assert_frame_equal(picks, same, check_exact=True)
    pd.testing.assert_frame_equal(curves, logs, check_like=True, check_exact=True)
    held = first / "weighted/44/round_04/heldout.parquet"
    held.write_bytes(held.read_bytes() + b"!")
    with pytest.raises(ValueError, match="test outputs"):
        sim.path(d, first, 44, "weighted", plan, "cpu")


@pytest.mark.parametrize(
    "kw", [{"test_fraction": 0}, {"batch_fraction": 1}, {"cycles": 0}, {"members": 1}]
)
def test_invalid_replay_plan(kw):
    with pytest.raises(ValueError):
        sim.Contrast(**kw)


def test_invalid_cohort_and_seed_collision(toy):
    file, plan = toy
    with pytest.raises(ValueError, match="Incomplete cohort"):
        plan.partition(12, 12)
    d = sim.Cohort(file, "CNNaffinity")
    test, train, pool, _ = plan.partition(d.n, 42)
    with pytest.raises(ValueError, match="Overlap"):
        sim.select_decision(d, np.r_[train, pool[:1]], pool, test, 42, 1, "size", plan, "cpu")
    with pytest.raises(ValueError, match="policy"):
        sim.select_decision(d, train, pool, test, 42, 1, "other", plan, "cpu")
    table = pd.read_csv(file, dtype={"CID": str})
    table["passes"] = 1
    table.to_csv(file, index=False)
    with pytest.raises(ValueError, match="Boolean"):
        sim.Cohort(file, "CNNaffinity")
