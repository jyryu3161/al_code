"""Sign, calibration and tie rules must survive refactors."""

import numpy as np
import pytest

from aldock.acquisition import linear_weight, normalize, top_indices, utilities
from aldock.config import Run, read_config


@pytest.mark.parametrize("policy", ["weighted", "lcb", "greedy", "gaussian"])
def test_lower_energy_is_better_under_equal_or_zero_spread(policy):
    result = utilities(
        [-5.0, -10.0], [0, 0], policy=policy, alpha=0.4, rng=np.random.default_rng(2)
    )
    assert result.acquisition[1] > result.acquisition[0]
    np.testing.assert_array_equal(result.exploitation, [0, 1])
    np.testing.assert_array_equal(result.exploration, [0, 0])


def test_weighted_direction_and_exploration_are_distinct():
    u = utilities([-5, -10, -7.5], [1, 1, 3], alpha=0.7)
    np.testing.assert_allclose(u.acquisition, [0, 0.3, 0.85])
    assert utilities([-5, -10], [2, 1], alpha=1).acquisition.tolist() == [1, 0]
    assert utilities([-5, -10], [2, 1], alpha=0).acquisition.tolist() == [0, 1]
    np.testing.assert_allclose(
        utilities([-9, -7], [0.5, 2], policy="lcb", beta=2).acquisition, [10, 11]
    )
    assert utilities([-9, -7], [0.5, 2], policy="uncertainty").acquisition.tolist() == [0.5, 2]


def test_scale_invariance_and_constant_terms():
    x = np.array([-12.1, -5.4, -8.9])
    np.testing.assert_allclose(normalize(x), normalize(4 * x + 3))
    np.testing.assert_array_equal(normalize([7, 7]), [0, 0])
    np.testing.assert_allclose(normalize([-1e308, 1e308]), [0, 1])
    assert normalize([]).size == 0


def test_permutation_and_ties():
    s = [4, 4, 5, 4, 2]
    ids = np.array(["e", "a", "z", "c", "b"])
    for order in (np.arange(5), np.array([2, 3, 1, 4, 0])):
        choice = top_indices(np.asarray(s)[order], ids[order], 3)
        assert ids[order][choice].tolist() == ["z", "a", "c"]
    with pytest.raises(ValueError, match="Duplicate"):
        top_indices([1, 2], ["a", "a"], 1)
    with pytest.raises(ValueError):
        top_indices([1], ["a"], -1)
    assert len(top_indices([1], ["a"], 0)) == 0


def test_weight_schedule_includes_endpoints():
    values = [linear_weight(i, 20) for i in range(1, 21)]
    np.testing.assert_allclose(values, np.linspace(0.8, 0.2, 20))
    assert values[0] == 0.8 and values[-1] == 0.2 and values[-2] > 0.2
    assert linear_weight(1, 1, 0.6, 0.1) == 0.6
    for args in [(0, 3), (4, 3), (1, 0), (1, 3, 1.1, 0.2), (1.5, 4)]:
        with pytest.raises(ValueError):
            linear_weight(*args)


@pytest.mark.parametrize(
    "mu,sd", [([0], [-1]), ([1, 2], [1]), ([np.nan], [0]), ([[1]], [[0]]), ([0], [np.inf])]
)
def test_rejects_bad_prediction_vectors(mu, sd):
    with pytest.raises(ValueError):
        utilities(mu, sd)


def test_reproducible_randomness():
    for policy in ("random", "gaussian"):
        with pytest.raises(ValueError, match="generator"):
            utilities([0], [1], policy=policy)

        def choice(policy=policy):
            return utilities(
                [0] * 10, [1] * 10, policy=policy, rng=np.random.default_rng(123)
            ).acquisition

        np.testing.assert_array_equal(choice(), choice())
    with pytest.raises(ValueError, match="Unknown"):
        utilities([0], [0], policy="reversed")


@pytest.mark.parametrize(
    "extra",
    [
        dict(acquisition={"name": "reversed"}),
        dict(model={"name": "ridge"}),
        dict(model={"dropout": 0}),
        dict(library={"csv": "test.csv", "similarity_min": 0.2}),
        dict(seed=-1),
        dict(oracle={"kind": "replay", "score_column": "CID"}),
        dict(budget=10, initial_size=11),
        dict(model={"mc_samples": 1}),
        dict(pose={"mode": "filter"}),
        dict(forgoten=True),
        dict(
            oracle={
                "kind": "qvina",
                "size": [1, 2, 0],
                "executable": "x",
                "receptor": "r",
                "reference_sdf": "s",
            }
        ),
    ],
)
def test_rejects_bad_specs(extra):
    opts = dict(library={"csv": "test.csv"}, output="here")
    opts.update(extra)
    with pytest.raises(ValueError):
        Run.model_validate(opts)


def test_duplicate_yaml_keys_and_yaml_off(tmp_path):
    f = tmp_path / "run.yml"
    f.write_text("library: {csv: a.csv, csv: b.csv}\noutput: results\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_config(f)
    f.write_text(
        "library: {csv: a.csv}\noutput: results\npose: { mode: off }\nrefit_final: false\n"
    )
    cfg = read_config(f)
    assert cfg.library.csv == tmp_path / "a.csv" and cfg.output == tmp_path / "results"
    assert cfg.pose.mode == "off" and not cfg.refit_final
