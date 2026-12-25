# ruff: noqa: E402
"""Tests of structural QC, protected held-out data, and repeated acquisition."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from aldock.config import ModelSpec
from aldock.models import initialize

# Optional analysis dependencies must be checked before the research imports.
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")


from aldock.study.quality import Protein, chemistry, identity_match, in_place_rmsd
from aldock.study.replay_affinity import Budget, cutoff, evaluate, partitions, priority, replay
from aldock.study.surrogates import Panel, learn, splits


def panel(tmp_path):
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "examples/toy.csv")
    # The tiny replay example intentionally contains a single aromatic core.
    # Include additional ring systems so a five-way scaffold split is defined.
    extra = pd.DataFrame(
        {
            "CID": [f"EX{i}" for i in range(8)],
            "SMILES": [
                "C1CCCCC1",
                "C1CCOCC1",
                "CC1CC1",
                "CC1CNC1",
                "O=C1CCCN1",
                "C1CCOC1",
                "OC1COC1",
                "N1CCNCC1",
            ],
            "score": -np.linspace(3.3, 5.9, 8),
        }
    )
    frame = pd.concat([frame, extra], ignore_index=True)
    frame["vina_min"] = frame.score
    frame["CNNaffinity"] = -frame.score
    frame["origin"] = "initial"
    src = tmp_path / "benchmark.csv"
    frame.to_csv(src, index=False)
    return Panel(src)


def test_fixed_folds(tmp_path):
    data = panel(tmp_path)
    observed = {"scaffold": set(), "random": set()}
    for kind, _, train, test in splits(data):
        assert not set(train) & set(test)
        assert not observed[kind] & set(test)
        observed[kind].update(test)
        if kind == "scaffold":
            assert not set(data.scaffold[train]) & set(data.scaffold[test])
    assert all(ix == set(range(data.n)) for ix in observed.values())


def test_unobserved_labels_do_not_change_first_decision(tmp_path):
    pytest.importorskip("chemprop")
    data = panel(tmp_path)
    seed = 73001
    initialize(321)
    cap = Budget(initial=18, holdout=7, rounds=2, batch=4)
    _, test, pool, _ = partitions(data, seed, cap)
    picks, probe = replay(data, "weighted", seed, "cpu", cap)
    assert len(picks) == 8 and picks.row_index.is_unique
    assert set(picks.row_index) <= set(pool) and not set(test) & set(picks.row_index)
    trace = evaluate(data, picks, cap)
    assert trace.recall_5.between(0, 1).all() and trace.total_5.is_monotonic_increasing
    new = copy.deepcopy(data)
    new.y[test] += 100
    other, changed_probe = replay(new, "weighted", seed, "cpu", cap)
    pd.testing.assert_frame_equal(picks, other)
    assert (changed_probe.test_mae > probe.test_mae).all()
    new.y[pool] *= -100
    third, _ = replay(new, "weighted", seed, "cpu", cap)
    pd.testing.assert_frame_equal(picks.iloc[:4], third.iloc[:4])
    wrong = picks.copy()
    wrong.loc[0, "row_index"] = test[0]
    with pytest.raises(ValueError, match="Invalid selection ledger"):
        evaluate(data, wrong, cap)


def test_replay_direction_and_cutoff():
    mu = np.array([1.0, 5.0, 4.0])
    sd = np.full(len(mu), 0.5)
    preferences = {a: priority(a, mu, sd, sd, 0.6, None) for a in ["weighted", "energy", "greedy"]}
    assert preferences["weighted"].argmax() == preferences["greedy"].argmax() == 1
    assert preferences["energy"].argmax() == 0
    assert cutoff(np.array([1, 2, 2, 3, 4]), 0.41) == 2
    with pytest.raises(ValueError):
        cutoff([], 0.1)


def test_replay_rejects_unknown_arm_before_training(tmp_path):
    from aldock.study.replay_affinity import PRIMARY, run

    assert PRIMARY == ("weighted", "greedy", "random")
    with pytest.raises(ValueError, match="Unexpected policy"):
        run(tmp_path / "absent", tmp_path / "out", "cpu", ["other"], [73001], None)
    assert not (tmp_path / "out").exists()


def test_model_split_guard(tmp_path):
    data = panel(tmp_path)
    tr = np.arange(24)
    te = np.arange(24, data.n)
    with pytest.raises(ValueError, match="disjoint"):
        learn(data, tr, tr, "ridge", 713, "cpu")
    with pytest.raises(ValueError, match="objective"):
        learn(data, tr, te, "mc_dropout", 713, "cpu", label="CNNscore")
    for name in ["ridge", "forest", "mc_dropout"]:
        mu, sd, v, _ = learn(data, tr, te, name, 713, "cpu")
        assert np.isfinite(mu).all() and len(mu) == len(te)
        assert not set(v) & set(te)
        assert np.isnan(sd).all() if name == "ridge" else np.isfinite(sd).all()


def test_native_chemprop_parity(tmp_path):
    pytest.importorskip("chemprop")
    from aldock.study.chemprop_fit import Graphs, graph_regression

    initialize(47)
    data = panel(tmp_path)
    graphs = Graphs(data.smiles)
    native = copy.copy(graphs)
    native.cached = False
    rng = np.random.default_rng(138)
    for size in [1, 2, 5, 19, 30]:
        indices = rng.permutation(data.n)[:size]
        for left, right in zip(
            graphs.pack(indices).get_components(),
            native.pack(indices).get_components(),
            strict=True,
        ):
            if torch.is_tensor(left):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            else:
                assert left == right
    results = [
        graph_regression(
            g, np.arange(30), data.y[:30], np.arange(30, data.n), ModelSpec(), 7131, None
        )
        for g in (graphs, native)
    ]
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1:] == results[1][1:]


def embedded(s):
    m = Chem.AddHs(Chem.MolFromSmiles(s))
    assert AllChem.EmbedMolecule(m, randomSeed=72) == 0
    return Chem.RemoveHs(m)


def test_stereo_and_alerts():
    annotation = chemistry("COc1ccc(NC(=O)c2ccc(Cl)cc2)cc1")
    assert annotation["chemical_flags"] == "" and "chemical_ok" not in annotation
    long_chain = chemistry("C" * 50)
    assert long_chain["rotors"] > 7 and long_chain["mw"] > 500 and "chemical_ok" not in long_chain
    assert chemistry("CC(O)c1ccccc1")["n_unspecified"] == 1
    assert chemistry("CC=CC")["n_unspecified"] == 1
    assert chemistry("C/C=C/C")["n_unspecified"] == 0
    assert chemistry("CC=O")["BRENK"]
    m = embedded("C[C@@H](N)CC")
    assert identity_match("C[C@@H](N)CC", m, strict=True)
    assert not identity_match("C[C@H](N)CC", m, strict=True)
    assert not identity_match("CCCO", m)


def test_no_ligand_alignment_and_clash_checks(tmp_path):
    m = embedded("CCCC")
    t = Chem.Mol(m)
    for i, p in enumerate(t.GetConformer().GetPositions()):
        t.GetConformer().SetAtomPosition(i, p + [0.0, 0.0, 4.0])
    assert in_place_rmsd(m, t) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        in_place_rmsd(m, embedded("CCO"))
    x, y, z = m.GetConformer().GetAtomPosition(0)
    line = f"ATOM      1  C   GLY A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00     0.0 C\n"
    f = tmp_path / "test.pdbqt"
    f.write_text(line)
    receptor = Protein.read(f)
    hit = receptor.measure(m)
    assert hit["min_distance_A"] < 0.001 and hit["clash"]
    assert hit["nearest_protein_atom"] == "A:GLY1/C"
