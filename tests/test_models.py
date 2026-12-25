import numpy as np
import pytest
import torch

from aldock.config import ModelSpec
from aldock.models import Fit, fit_model, initialize, split_indices


@pytest.fixture()
def train_data():
    initialize(9)
    rng = np.random.default_rng(18)
    x = rng.integers(2, size=(21, 32)).astype(np.float32)
    y = -x.sum(1) / 4
    return x, y, ModelSpec(epochs=6, width=8, mc_samples=16, batch_size=5, prediction_chunk=7)


def test_no_held_out_label_in_transform(train_data):
    x, y, spec = train_data
    fit, val = split_indices(len(x), spec, 7)
    y[val] = 2000
    m = fit_model(x, y, spec, 7)
    assert m.center == float(y[fit].mean()) and m.scale == float(y[fit].std())
    assert 0 < m.summary["restored_epoch"] <= m.summary["epochs"]
    np.testing.assert_array_equal(val, m.validation)


def test_mc_draws_freeze_batch_norm_and_are_stable_across_partitions(train_data, tmp_path):
    x, y, spec = train_data
    m = fit_model(x, y, spec, 31)
    state = {k: t.clone() for k, t in m.model.state_dict().items()}
    reference = m.predict(x)
    assert np.all(reference[1] > 0)
    for k, t in m.model.state_dict().items():
        assert torch.equal(t, state[k]), k
    for row in (0, 4, 19):
        np.testing.assert_allclose(
            np.array(m.predict(x[[row]]))[:, 0], np.array(reference)[:, row], atol=2e-6
        )
    perm = np.random.default_rng(2).permutation(len(x))
    m.spec = spec.model_copy(update={"prediction_chunk": 13})
    np.testing.assert_allclose(m.predict(x[perm]), np.array(reference)[:, perm], atol=2e-6)
    m.save(tmp_path / "net.pt")
    read = Fit.load(tmp_path / "net.pt")
    np.testing.assert_array_equal(read.predict(x), m.predict(x))
    np.testing.assert_array_equal(read.validation, m.validation)
    assert read.summary == m.summary
    with pytest.raises(ValueError):
        m.predict(x[:, :1])


def test_shuffle_seed_and_last_singleton_batch(train_data):
    x, y, spec = train_data
    # 21 = 4*5 + 1. BatchNorm cannot train on a singleton.
    spec = spec.model_copy(update={"validation_fraction": 0})
    a = fit_model(x, y, spec, 32)
    b = fit_model(x, y, spec, 32)
    np.testing.assert_array_equal(a.predict(x), b.predict(x))
    assert a.summary["n_fit"] == 21 and a.summary["monitor"] == "training"
    c = fit_model(x, np.zeros(len(x)), spec, 32)
    assert np.isfinite(c.predict(x)).all() and c.scale == 1.0


def test_scaffold_groups_do_not_cross_stopping_split(train_data):
    x, _, spec = train_data
    groups = np.arange(len(x)) // 3
    spec = spec.model_copy(update={"validation_split": "scaffold"})
    fit, val = split_indices(len(x), spec, 18, groups)
    assert not set(groups[fit]) & set(groups[val])
    with pytest.raises(ValueError, match="scaffold"):
        split_indices(len(x), spec, 18, np.zeros(len(x)))


@pytest.mark.parametrize("name", ["ridge", "forest"])
def test_baseline_surrogates(train_data, name, tmp_path):
    x, y, spec = train_data
    spec = spec.model_copy(update={"name": name, "trees": 6})
    m = fit_model(x, y, spec, 33)
    mu, sd = m.predict(x[:5])
    assert mu.shape == sd.shape == (5,) and np.isfinite(mu).all()
    assert (sd == 0).all() if name == "ridge" else (sd > 0).any()
    with pytest.raises(TypeError):
        m.save(tmp_path / "model.pt")
    with pytest.raises(ValueError):
        fit_model(x, y[:1], spec, 33)
