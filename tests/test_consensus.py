"""Only the maximum CNNaffinity rank can nominate experimental compounds."""

# ruff: noqa: E402
import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from aldock.study.consensus import compare_clusters, cutoff, rank_pool
from aldock.study.shortlist import choose_clusters


def sample():
    return pd.DataFrame(
        dict(
            CID=list("ABCDEF"),
            key=list("abcdef"),
            status=["scored"] * 6,
            pool_index=[0, 1, 2, 3, -1, 4],
            passes=[True] * 5 + [False],
            target="T",
            vina_min=[-10.0, -9.0, -9.0, -6.0, -15.0, -20.0],
            vina_energy=[-8.0, -9.0, -9.0, -6.0, -15.0, -20.0],
            pose=[2, 1, 1, 2, 1, 1],
            CNNaffinity=[4.0, 9.0, 6.0, 6.0, 11.0, 10.0],
            CNNscore=[1.0, 0.0, 0.1, 0.7, 0.9, 0.9],
            in_training=[True, False, True, True, True, False],
            SMILES=["CO", "CC", "CCN", "COC", "CCO", "CCC"],
        )
    )


def test_compound_midranks_including_different_poses():
    q = sample()
    a = rank_pool(q)
    assert a.CID.tolist() == ["B", "C", "D", "A"]
    assert a.nomination_rank.tolist() == [1, 2, 2, 4]
    assert a.vina_rank.tolist() == [2.5, 2.5, 4.0, 1.0]
    assert a.affinity_rank.tolist() == [1.0, 2.5, 2.5, 4.0]
    assert a.mean_rank.tolist() == [1.75, 2.5, 3.25, 2.5]
    assert a.consensus_rank.tolist() == [1, 2, 4, 2]
    assert cutoff(a, 2).CID.tolist() == ["B", "C", "D"]
    assert a.pose_differs.tolist() == [False, False, True, True]
    assert a.chosen_pose_at_vina_min.tolist() == [True, True, True, False]
    q["CNNscore"] = 1 - q.CNNscore
    q["in_training"] = ~q.in_training
    b = rank_pool(q.sample(frac=1, random_state=71))
    pd.testing.assert_series_equal(a.mean_rank, b.mean_rank)
    assert a.CID.equals(b.CID)


def test_antagonistic_perfect_tie_and_cluster_winner():
    q = sample().iloc[:4].copy()
    q["vina_min"] = [-12.0, -11.0, -10.0, -9.0]
    q["vina_energy"] = q.vina_min
    q["CNNaffinity"] = [1.0, 2.0, 3.0, 4.0]
    d = rank_pool(q)
    assert d.consensus_rank.eq(1).all()
    assert cutoff(d, 1).CID.tolist() == ["D"]
    d["cluster"] = [0, 0, 1, 1]
    reps = choose_clusters(d, 2)
    assert reps.CID.tolist() == ["D", "B"]
    assert compare_clusters(d, reps).shape == (2, 4)


def test_cutoff_at_1000_and_membership_ignore_energy_and_confidence():
    n = 1100
    scores = np.arange(n, 0, -1, dtype=float)
    scores[999:1004] = scores[999]
    q = pd.concat([sample().iloc[:1]] * n, ignore_index=True)
    q["CNNaffinity"] = scores
    q["key"] = q["CID"] = [f"Z{i:04}" for i in range(n)]
    q["pool_index"] = np.arange(n)
    first = rank_pool(q)
    q["vina_min"] = q["vina_energy"] = -np.arange(n)
    q["CNNscore"] = np.linspace(0, 1, n)
    other = rank_pool(q.sample(frac=1, random_state=45))
    assert not first.consensus_rank.equals(other.consensus_rank)
    for pool in (first, other):
        top = cutoff(pool.sample(frac=1, random_state=42), 1000)
        assert "mean_rank" not in top and "consensus_rank" not in top
        assert top.CID.tolist() == list(q.CID.iloc[:1004])
        assert top.nomination_rank.eq(1000).sum() == 5
        top["cluster"] = (top.nomination_rank == 1000).astype(int)
        chosen = choose_clusters(top.iloc[::-1], 2)
        assert chosen.CID.tolist() == ["Z0000", "Z0999"]
        assert chosen.selection_rank.tolist() == [1, 2]


def test_tied_scores_use_id_order_as_text_and_never_energy():
    q = sample().iloc[:4].copy()
    q["CID"] = ["2", "1", "4", "10"]
    q["CNNaffinity"] = 8.0
    pool = rank_pool(q)
    assert pool.nomination_rank.eq(1).all()
    assert cutoff(pool, 1).CID.tolist() == ["1", "10", "2", "4"]
    assert choose_clusters(pool.assign(cluster=0), 1).CID.tolist() == ["1"]
    with pytest.raises(ValueError):
        cutoff(pool, 0)


def test_one_cluster_leader_per_group_and_435_distances():
    n = 60
    d = pd.DataFrame(
        dict(
            CID=[str(i) for i in range(n)],
            key=[str(i) for i in range(n)],
            SMILES=["C" * (i + 1) for i in range(n)],
            CNNaffinity=-np.arange(n),
            cluster=np.repeat(np.arange(30), 2),
        )
    )
    reps = choose_clusters(d, 30)
    sim = compare_clusters(d, reps)
    assert reps.CID.tolist() == list(d.CID[::2])
    assert sim.groupby("method").size().tolist() == [435, 435]
    assert (
        sim.tanimoto.between(0.0, 1.0).all()
        and not sim.duplicated(["method", "first", "second"]).any()
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("target", "U"),
        ("CID", "B"),
        ("CID", ""),
        ("CID", None),
        ("key", None),
        ("key", "b"),
        ("vina_min", np.nan),
        ("vina_energy", -50.0),
        ("pose", 0),
        ("CNNaffinity", np.inf),
    ],
)
def test_invalid_ranking_inputs_fail(key, value):
    q = sample()
    q.loc[0, key] = value
    with pytest.raises(ValueError):
        rank_pool(q)


@pytest.mark.parametrize(
    "column", ["mean_rank", "nomination_rank", "consensus_rank", "vina_rank", "affinity_rank"]
)
def test_altered_rank_is_detected(column):
    q = rank_pool(sample())
    q.loc[0, column] = 50
    with pytest.raises(AssertionError):
        cutoff(q, 3)
