"""Matched schedules, reference identity and safe release boundaries."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from aldock.study import comparisons, reference, workflow
from aldock.study.design import SURROGATES, Plan, parse_plan


def write(path: Path, data):
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def settings(tmp_path):
    (tmp_path / "mock").write_bytes(b"test fixture")
    write(tmp_path / "plan.json", asdict(Plan()))
    entry = dict(
        plan="plan.json", reference="reference.sdf", receptor="protein.pdbqt", panel="panel.csv"
    )
    return write(
        tmp_path / "protocol.json",
        dict(
            catalogue="library",
            output="results",
            vina="mock",
            gnina="mock",
            runs={"STK33": dict(target="STK33", **entry), "OTHER": dict(target="OTHER", **entry)},
        ),
    )


@pytest.mark.parametrize(("mode", "n"), [("models", 15), ("comparisons", 9)])
def test_comparison_configuration(settings, tmp_path, mode, n):
    directory = tmp_path / "sub" / mode
    flags = ["--models"] if mode == "models" else []
    comparisons.main([str(settings), str(directory), *flags])
    path = directory / f"{mode}.json"
    setup = json.loads(path.read_text())
    assert len(setup["runs"]) == n
    study = workflow.Study(path)
    variants = set()
    for run, (spec, ref, rec, panel, lib) in study.inputs.items():
        assert panel is None and lib == tmp_path / "library/STK33"
        assert spec.seed in comparisons.SEEDS
        assert spec.cycles == 15 and spec.members == 5
        assert (
            run.startswith("STK33_")
            and ref == tmp_path / "reference.sdf"
            and rec == tmp_path / "protein.pdbqt"
        )
        if mode == "models":
            assert spec.initial == 1024 and spec.batch == 512 and spec.draw_total == 4096
            assert spec.surrogate in SURROGATES and spec.template and spec.policy == "weighted"
            variants.add(spec.surrogate)
        else:
            assert spec.initial == 4096 and spec.batch == 2048
            variants.add((spec.policy, spec.template))
    assert variants == (
        set(SURROGATES)
        if mode == "models"
        else {("weighted", True), ("weighted", False), ("greedy", True)}
    )
    assert setup == comparisons.configure(settings, directory, kind=mode)


def test_not_a_whole_study(settings, monkeypatch):
    from aldock.study import shortlist

    # A partial invocation must never write the combined assay order.
    selected = []
    monkeypatch.setattr(shortlist, "representatives", lambda r, p: selected.append(r.name))
    monkeypatch.setattr(shortlist, "freeze", lambda *args: pytest.fail("partial release"))
    workflow.Study(settings, ["STK33"]).finalize()
    assert selected == ["STK33"]
    with pytest.raises(ValueError, match="Unknown run"):
        workflow.Study(settings, ["STK33", "STK33"])
    with pytest.raises(ValueError, match="Unknown run"):
        workflow.Study(settings, ["ABSENT"])


@pytest.mark.parametrize("end", [None, True, False, 1.5, "15", 0, -1, 21])
def test_stop_after_range(settings, end):
    write(settings, {**json.loads(settings.read_text()), "stop_after": end})
    with pytest.raises(ValueError, match="stop_after"):
        workflow.Study(settings)


def test_primary_schedule_is_independent_of_comparisons(settings, tmp_path):
    write(settings, {**json.loads(settings.read_text()), "stop_after": 15})
    primary = workflow.Study(settings)
    assert primary.inputs["STK33"][0].cycles == 20
    assert primary.last_round("STK33") == 15
    for kind in ("models", "comparisons"):
        folder = tmp_path / kind
        comparisons.configure(settings, folder, kind=kind)
        other = workflow.Study(folder / f"{kind}.json")
        assert other.stop_after is None
        for name, (plan, *_) in other.inputs.items():
            assert other.last_round(name) == plan.cycles == 15
    with pytest.raises(SystemExit):
        workflow.main([str(settings), "run", "--through", "16"])
    with pytest.raises(ValueError, match="complete study"):
        workflow.Study(settings, ["STK33"]).finalize()
    assert not primary.runs.exists()


def test_reject_ambiguous_comparison(settings, tmp_path):
    for seeds in [[], [1, 1]]:
        with pytest.raises(ValueError, match="seeds"):
            comparisons.configure(settings, tmp_path / "tmp", seeds=seeds)
    with pytest.raises(ValueError, match="Unknown comparison"):
        comparisons.configure(settings, tmp_path / "tmp", kind="unsupported")


@pytest.mark.parametrize(
    "changes",
    [
        {"members": True},
        {"initial": 1.5},
        {"batch": "20"},
        {"modes": False},
        {"box": True},
        {"energy_range": np.inf},
        {"cnn_seed": -1},
        {"vina_seed": 2**33},
        {"template": 1},
        {"surrogate": "chemprop", "draw_total": 4096.0},
        {"surrogate": "chemprop", "bootstrap": 1},
        {"surrogate": "unsupported"},
        {"surrogate": "forest", "search_iterations": 0},
    ],
)
def test_validate_json_types(changes):
    with pytest.raises(ValueError):
        parse_plan(changes)


@pytest.mark.parametrize("sanitize", [False, True])
def test_reference_identity_and_coordinates(tmp_path, sanitize):
    smi = "CC(=O)N[C@H](C)CO"
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(m, randomSeed=44) == 0
    m = Chem.RemoveHs(m)
    source = tmp_path / "ref.pdb"
    Chem.MolToPDBFile(m, str(source))
    dest = tmp_path / "out/reference.sdf"
    argv = [str(source), smi, str(dest), "--name", "mock"]
    if sanitize:
        argv.append("--sanitize-input")
    reference.main(argv)
    result = reference.prepare(source, smi, dest, "mock", sanitize_input=sanitize)
    assert result["n_heavy_atoms"] == m.GetNumAtoms()
    assert result["max_displacement_A"] < 0.0002
    assert len(result["center_heavy_mass_A"]) == 3
    with pytest.raises(ValueError, match="Mismatched"):
        reference.prepare(source, smi.replace("@", "@@"), dest, "mock", sanitize_input=sanitize)
    with pytest.raises(ValueError, match="atom count"):
        reference.prepare(source, "CCCC", dest, "mock")
    with pytest.raises(ValueError, match="single chemical graph"):
        reference.prepare(source, "CC.C", dest, "mock")
    dest.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Existing reference"):
        reference.prepare(source, smi, dest, "mock", sanitize_input=sanitize)
