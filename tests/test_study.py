"""One self-contained synthetic screen, from the public CLI to the assay lock.

Only the two external programs are simulated. The graph model, contact tests,
ranking, clustering, resume logic and artifact audits all use production code.
"""

# ruff: noqa: E402
from __future__ import annotations

import gzip
import json
from dataclasses import asdict

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("chemprop")
pytest.importorskip("meeko")
pytest.importorskip("umap")

from aldock.cli import main
from aldock.study import audit, dock_batch, score_batch, workflow
from aldock.study.assays import frozen
from aldock.study.design import Plan
from aldock.study.directional import reference_pdbqt
from aldock.vina_gnina import molecules_from_sdf, sdf_bytes


def positioned(smi):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    mol = Chem.RemoveHs(mol)
    conformer = mol.GetConformer()
    xyz = conformer.GetPositions()
    assert mol.GetAtomWithIdx(0).GetSymbol() == "O"
    for i, point in enumerate(xyz - xyz[0]):
        conformer.SetAtomPosition(i, point)
    return mol


def mock_sampling(cfg, idx, cid, smi, dest):
    mol = positioned(smi)
    block = reference_pdbqt(mol)
    modes = []
    lines = []
    for j in (1, 2):
        x = Chem.Mol(mol)
        energy = -7.0 + idx * 0.01 + 0.1 * (j - 1)
        x.SetProp("_Name", f"m{idx:08d}p{j:03d}")
        x.SetIntProp("sample_index", idx)
        x.SetIntProp("pose_rank", j)
        x.SetDoubleProp("vina_energy", energy)
        modes.append(x)
        lines.append(f"MODEL {j}\nREMARK VINA RESULT: {energy} 0 0\n{block}\nENDMDL\n")
    (dest / f"{idx}.pdbqt.gz").write_bytes(gzip.compress("".join(lines).encode()))
    (dest / f"{idx}.sdf.gz").write_bytes(gzip.compress(sdf_bytes(modes)))
    return dict(vina_min=-7.0 + idx * 0.01, n_modes=2, embed_seed=1, vina_seed=2)


def mock_scoring(engine, receptor, sdf, **kwargs):
    records = []
    for mol in molecules_from_sdf(sdf):
        i = int(mol.GetProp("sample_index"))
        j = int(mol.GetProp("pose_rank"))
        records.append(
            dict(
                name=mol.GetProp("_Name"),
                index=i,
                pose=j,
                CNNaffinity=4.0 + (i * 3 % 13) / 10 + 0.4 * (j == 2 and i % 2 == 0),
                vina_energy=-7.0 + i * 0.01 + 0.1 * (j - 1),
                CNNscore=0.88,
                CNNaffinity_variance=0.01,
                coordinate_error_A=0.0,
            )
        )
    return records


def serial(batches, workers):
    for spec in batches:
        for task in dock_batch.pending(*spec):
            status, _ = dock_batch.run_one(task)
            assert status["status"] == "docked", status


def settings(root):
    options = [
        "F",
        "Cl",
        "Br",
        "C",
        "CC",
        "CCC",
        "C(C)C",
        "C(C)(C)C",
        "CN",
        "CCN",
        "CNC",
        "CO",
        "OC",
        "OCC",
        "OCCC",
        "OC(C)C",
        "C#N",
        "NC",
        "NCC",
        "N(C)C",
        "C(F)(F)F",
        "C(=O)O",
        "C(=O)N",
        "CCO",
        "SC",
        "SCC",
        "C(=O)C",
        "OCF",
        "C(F)F",
        "OCCN",
        "OCCO",
        "C#CC",
    ]
    paths = [f"Oc1ccc({s})cc1" for s in options]
    table = pd.DataFrame({"Catalog ID": [f"{i:06d}" for i in range(len(paths))], "smiles": paths})
    table.to_csv(root / "source.csv", index=False)
    (root / "ref.sdf").write_bytes(sdf_bytes([positioned(paths[0])]))
    # Artificial D-H...O interaction with the oxygen at the origin.
    receptor = "".join(
        f"ATOM  {i:5d} {name:4s} GLY A   1    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00     0.000 {code}\n"
        for i, name, x, code in [(1, " N  ", 3.0, "N"), (2, " H  ", 2.0, "HD")]
    )
    (root / "rec.pdbqt").write_text(receptor)
    for executable in ("mock-vina", "mock-gnina"):
        (root / executable).write_text("test-only stand-in")
        (root / executable).chmod(0o700)
    plan = Plan(
        seed=99,
        initial=12,
        batch=3,
        cycles=2,
        members=2,
        device="cpu",
        modes=2,
        cnn_chunk=4,
        top=18,
        clusters=3,
    )
    (root / "plan.json").write_text(json.dumps(asdict(plan)))
    (root / "study.json").write_text(
        json.dumps(
            dict(
                catalogue="catalogue",
                output="observed",
                vina="mock-vina",
                gnina="mock-gnina",
                cnn_device=0,
                runs={
                    "A": dict(
                        target="A", plan="plan.json", receptor="rec.pdbqt", reference="ref.sdf"
                    )
                },
            )
        )
    )
    return root / "study.json"


@pytest.mark.parametrize("limited", [False, True])
def test_screen_from_raw_to_assay_lock(tmp_path, monkeypatch, limited):
    config = settings(tmp_path)
    if limited:
        plan = tmp_path / "plan.json"
        plan.write_text(json.dumps({**json.loads(plan.read_text()), "cycles": 3}))
        config.write_text(json.dumps({**json.loads(config.read_text()), "stop_after": 2}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dock_batch, "sample_poses", mock_sampling)
    monkeypatch.setattr(score_batch, "score_poses", mock_scoring)
    monkeypatch.setattr(workflow, "execute", serial)
    main(["catalogue", "source.csv", "catalogue", "--reference", "A", "ref.sdf"])
    main(["graphs", "catalogue", "--batch-size", "8"])
    main(["study", "study.json", "start"])
    study = workflow.Study(config)
    root = study.runs / "A"
    assert audit.inspect(study, "A", deep=True)["closed_through"] == -1
    spec = next(study.jobs(0))
    for task in dock_batch.pending(*spec)[:5]:
        assert dock_batch.run_one(task)[0]["status"] == "docked"
    main(["study", "study.json", "score", "--partial"])
    assert len(list((root / "scores_00").glob("batch_*.json.gz"))) == 1
    assert not (root / "scores_00/audit.json").exists()
    with pytest.raises(SystemExit):
        main(["study", "study.json", "select", "--cycle", "1"])
    main(["study", "study.json", "run", "--through", "0"])
    main(["cohort", "observed/A", "initial/cohort.csv"])
    panel = pd.read_csv("initial/cohort.csv", dtype={"CID": str})
    assert len(panel) == 12 and panel.CID.str.len().eq(6).all()
    main(["sensitivity", "study.json", "metrics"])
    variations = pd.read_csv("metrics/A/contact_sensitivity.csv")
    assert len(variations) == 18
    assert variations.fraction_changed.eq(0.0).all()
    main(["study", "study.json", "run", "--cycle", "1"])
    main(["audit-study", "study.json", "--deep"])
    results = audit.inspect(study, "A", deep=True)
    assert results["finished"] and results["expected_final"] == 2
    assert results["schedule_cycles"] == (3 if limited else 2)
    assert not (root / "queue_03.parquet").exists()
    last = json.loads((root / "selection_02/record.json").read_text())
    assert last["alpha"] == pytest.approx(0.5 if limited else 0.2)
    nominated = json.loads((root / "experimental/selection.json").read_text())
    assert nominated["observations"] == 24
    assert nominated["cycles"] == 2 and len(nominated["input_audits"]) == 3
    if limited:
        window = json.loads((root / "observation_window.json").read_text())
        assert window == {"stop_after": 2, "schedule_cycles": 3}
        with pytest.raises(SystemExit):
            main(["study", "study.json", "run", "--cycle", "3"])
        with pytest.raises(ValueError, match="outside"):
            study.choose(3)
        with pytest.raises(ValueError, match="outside"):
            next(study.jobs(3))
        with pytest.raises(ValueError, match="outside"):
            study.check(3)
        cfg = json.loads(config.read_text())
        del cfg["stop_after"]
        alternate = tmp_path / "altered.json"
        alternate.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="window changed"):
            workflow.Study(alternate).start()
        with pytest.raises(ValueError, match="beyond stop_after"):
            unwanted = root / "selection_03"
            unwanted.mkdir()
            audit.inspect(study, "A")
        unwanted.rmdir()
    locked = study.runs / "frozen_A"
    before = frozen(locked)
    assert (
        len(before) == 3
        and np.isfinite(before.nomination_rank).all()
        and before.CNNaffinity.is_monotonic_decreasing
    )
    main(["assays", "observed/frozen_A", "forms"])
    assert (tmp_path / "forms/screen_form.csv").is_file()

    # Completed observations and model files must survive a complete restart.
    def refuse(*args, **kwargs):
        pytest.fail("An observed ligand was redocked or rescored")

    monkeypatch.setattr(dock_batch, "sample_poses", refuse)
    monkeypatch.setattr(score_batch, "score_poses", refuse)
    main(["study", "study.json", "run"])
    pd.testing.assert_frame_equal(before, frozen(locked), check_exact=True)
    original = (root / "queue_00.parquet").read_bytes()
    (root / "queue_00.parquet").write_bytes(original + b"!")
    with pytest.raises(ValueError, match="Initialization changed"):
        audit.inspect(study, "A", deep=True)
