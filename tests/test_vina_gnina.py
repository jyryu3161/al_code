"""Direction, pose-ID, coordinate, cache and resume tests for both scoring conventions."""

import csv
import gzip
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import AllChem

from aldock import vina_gnina as vg
from aldock.acquisition import utilities
from aldock.audit import verify
from aldock.config import Library, ModelSpec, Policy, PoseSpec, Replay, Run, VinaGNINA
from aldock.ranking import rank_table, read_table
from aldock.run import run

EXAMPLE = Path(__file__).resolve().parents[1] / "examples"


def test_direction_in_symmetric_units():
    m = np.array([4.0, 7.0, 6.0])
    s = np.array([0.0, 0.2, 1.0])
    hi = utilities(m, s, objective="maximize", alpha=0.3)
    lo = utilities(-m, s, objective="minimize", alpha=0.3)
    np.testing.assert_array_equal(hi.acquisition, lo.acquisition)
    np.testing.assert_allclose(hi.exploitation, [0.0, 1.0, 2 / 3])
    np.testing.assert_allclose(hi.acquisition, [0.0, 0.76, 0.7 * 2 / 3 + 0.3])
    assert hi.acquisition.argmax() == 2
    for policy in ["weighted", "greedy", "ucb"]:
        assert utilities(m, [1] * 3, policy=policy, objective="maximize").acquisition.argmax() == 1
    assert utilities(m, [1] * 3, objective="minimize").acquisition.argmax() == 0
    for policy, goal in [("ucb", "minimize"), ("lcb", "maximize"), ("greedy", "either")]:
        with pytest.raises(ValueError):
            utilities(m, s, policy=policy, objective=goal)
    with pytest.raises(ValidationError):
        Replay(score_column="CNNaffinity")
    with pytest.raises(ValidationError):
        Replay(score_column="vina_energy", objective="maximize")


def test_positive_replay_and_oversampling(tmp_path):
    src = tmp_path / "positive.csv"
    with (EXAMPLE / "toy.csv").open() as stream, src.open("w", newline="") as dest:
        w = csv.writer(dest)
        w.writerow(["CID", "SMILES", "CNNaffinity"])
        for i, r in enumerate(csv.DictReader(stream)):
            w.writerow([r["CID"], r["SMILES"], i / 10])
    cfg = Run(
        library=Library(csv=src),
        oracle=Replay(score_column="CNNaffinity", objective="maximize"),
        output=tmp_path / "results",
        initial_size=6,
        batch_size=3,
        cycles=2,
        budget=18,
        oversample=2,
        acquisition=Policy(name="greedy"),
        model=ModelSpec(name="ridge"),
    )
    ans = run(cfg)
    assert ans["eligible"] == 18 and ans["objective"] == "maximize"
    assert verify(cfg.output)["verified"]
    for i in (1, 2):
        rec = json.loads((cfg.output / f"cycle_{i:03d}" / "events.json").read_text())
        assert min(r["score"] for r in rec if r["in_update"]) >= max(
            r["score"] for r in rec if not r["in_update"]
        )
    with (cfg.output / "ranked.csv").open() as f:
        ranked = [float(r["score"]) for r in csv.DictReader(f)]
    assert ranked == sorted(ranked, reverse=True)


def modes(i=12, smiles="CCCO"):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=183) == 0
    mol = Chem.RemoveHs(mol)
    before = []
    after = []
    for j in [1, 2, 3]:
        m = Chem.Mol(mol)
        m.SetProp("_Name", f"m{i}p{j}")
        m.SetIntProp("sample_index", i)
        m.SetIntProp("pose_rank", j)
        m.SetDoubleProp("vina_energy", float(-9 + j))
        c = m.GetConformer()
        for a, xyz in enumerate(c.GetPositions()):
            c.SetAtomPosition(a, xyz + np.array([float(j), 0.0, 0.0]))
        before.append(m)
        b = Chem.RenumberAtoms(m, list(reversed(range(m.GetNumAtoms()))))
        b.SetProp("_Name", m.GetProp("_Name"))
        b.SetDoubleProp("CNNscore", 0.95 if j == 1 else 0.6)
        b.SetDoubleProp("CNNaffinity", 4.0 if j == 1 else 6.0)
        b.SetDoubleProp("CNNaffinity_variance", 0.05)
        after.append(b)
    return before, after


def test_match_reordered_atoms_and_pose_selection():
    before, after = modes()
    records = vg.read_rescore(vg.sdf_bytes(before), vg.sdf_bytes(after[::-1]))
    first = vg.best_affinity(records)
    assert first["pose"] == 2 and first["CNNaffinity"] == 6.0 and first["coordinate_error_A"] == 0.0
    selected = vg.annotate(before[1], first)
    assert selected.GetDoubleProp("CNNaffinity") == 6.0
    with pytest.raises(ValueError):
        vg.annotate(before[2], first)
    with pytest.raises(ValueError):
        vg.best_affinity([])
    with pytest.raises(ValueError):
        vg.best_affinity([first, dict(first, index=2)])
    with pytest.raises(ValueError):
        vg.best_affinity([dict(first, CNNaffinity=float("nan"))])


@pytest.mark.parametrize(
    "kind",
    [
        "moved",
        "duplicate",
        "missing",
        "missing_atom",
        "wrong_atom",
        "bad_score",
        "nan",
        "negvar",
        "nohead",
        "noid",
    ],
)
def test_malformed_rescoring_rejected(kind):
    before, after = modes()
    if kind == "moved":
        after[1].GetConformer().SetAtomPosition(0, (0.0, 0.0, 0.0))
    if kind == "duplicate":
        after[0] = after[1]
    if kind == "missing":
        after.pop()
    if kind == "missing_atom":
        m = Chem.RWMol(after[0])
        m.RemoveAtom(0)
        after[0] = m
    if kind == "wrong_atom":
        after[0].GetAtomWithIdx(0).SetAtomicNum(16)
    if kind == "bad_score":
        after[0].SetDoubleProp("CNNscore", 2.0)
    if kind == "nan":
        after[0].SetProp("CNNaffinity", "nan")
    if kind == "negvar":
        after[0].SetDoubleProp("CNNaffinity_variance", -0.2)
    if kind == "nohead":
        after[0].ClearProp("CNNaffinity")
    if kind == "noid":
        after[0].SetProp("_Name", "")
    with pytest.raises(ValueError):
        vg.read_rescore(vg.sdf_bytes(before), vg.sdf_bytes(after))


def test_gnina_command_and_sampling_validation(tmp_path, monkeypatch):
    src, dst = modes()
    engine = Path("/bin/true")
    receptor = tmp_path / "protein.pdbqt"
    receptor.write_text("fixture")
    for changes in [dict(size=(20.0, -1.0, 20.0)), dict(modes=0), dict(center=(0.0, 0.0, np.nan))]:
        args = dict(engine=engine, receptor=receptor, center=(1.0, 2.0, 3.0), seed=15)
        with pytest.raises(ValueError):
            vg.Sampling(**dict(args, **changes))

    def checked(cmd, **kw):
        assert "--score_only" in cmd and "--minimize" not in cmd
        assert cmd[cmd.index("--cnn_scoring") + 1] == "rescore"
        assert "--no_gpu" in cmd
        Path(cmd[cmd.index("-o") + 1]).write_bytes(vg.sdf_bytes(dst))

    monkeypatch.setattr(subprocess, "run", checked)
    assert len(vg.score_poses(engine, receptor, vg.sdf_bytes(src), device=None)) == 3
    with pytest.raises(ValueError):
        vg.score_poses(tmp_path / "x", receptor, b"")
    with pytest.raises(ValueError):
        vg.molecules_from_sdf(b"")


def test_rank_ligand_extrema(tmp_path):
    pytest.importorskip("pandas")
    score = EXAMPLE / "rescoring.csv"
    path = tmp_path / "out"
    result = read_table(score)
    assert result["A"]["CNNaffinity"] == 6.2 and result["A"]["pose_rank"] == 2
    assert result["A"]["vina_energy"] == -7.2 and result["A"]["vina_min"] == -7.8
    info = rank_table(score, path)
    assert info["n_ranked"] == 4 and info["ranking_rule"]["objective"] == "CNNaffinity"
    assert "weights" not in info["ranking_rule"]
    assert info["comparison_rule"]["weights"] == [0.5, 0.5]
    with pytest.raises(FileExistsError):
        rank_table(score, path)
    with (path / "ranked.csv").open() as file:
        items = list(csv.DictReader(file))
    assert [r["CID"] for r in items] == list("ABCD")
    assert [int(r["nomination_rank"]) for r in items] == [1, 2, 3, 4]
    assert [float(r["mean_rank"]) for r in items] == [1.5, 2.5, 3.5, 2.5]
    assert [int(r["consensus_rank"]) for r in items] == [1, 2, 4, 2]
    less = tmp_path / "less.csv"
    less.write_text("".join(r.rsplit(",", 1)[0] + "\n" for r in score.read_text().splitlines()))
    rank_table(less, tmp_path / "no-extra")
    with (tmp_path / "no-extra/ranked.csv").open() as file:
        assert [r["CID"] for r in csv.DictReader(file)] == list("ABCD")


@pytest.mark.parametrize(
    "bad", ["A,COc1ccccc1,1,-8,5.9,0.6", "A,C,3,-9,5.2,0.4", "Z,C,1,-9,NaN,0.3", "Z,C,1,-9,1,2"]
)
def test_wrong_ranking_input(tmp_path, bad):
    f = tmp_path / "test.csv"
    f.write_text((EXAMPLE / "rescoring.csv").read_text() + bad + "\n")
    with pytest.raises(ValueError):
        read_table(f)


@pytest.mark.live
def test_live_score_only_and_cached_restart(tmp_path, monkeypatch):
    if not all(
        os.getenv(k) for k in ("ALDOCK_VINA", "ALDOCK_GNINA", "ALDOCK_RECEPTOR", "ALDOCK_REFERENCE")
    ):
        pytest.skip("Requires prepared receptor, reference, AutoDock Vina and GNINA")
    spec = VinaGNINA(
        kind="vina_gnina",
        executable=Path(os.environ["ALDOCK_VINA"]).resolve(),
        receptor=Path(os.environ["ALDOCK_RECEPTOR"]).resolve(),
        reference_sdf=Path(os.environ["ALDOCK_REFERENCE"]).resolve(),
        gnina=Path(os.environ["ALDOCK_GNINA"]).resolve(),
        exhaustiveness=1,
        modes=4,
    )
    with pytest.raises(ValidationError):
        VinaGNINA(**dict(spec.model_dump(), objective="minimize"))
    ref = Chem.SDMolSupplier(str(spec.reference_sdf))[0]
    backend = vg.VinaGNINAOracle(spec, ref, PoseSpec(mode="report"), 31)
    todo = [(4, "A", "Nc1ccccc1"), (6, "B", "CC.Cl")]
    real = vg.score_poses

    def stop(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "stop")

    monkeypatch.setattr(vg, "score_poses", stop)
    with pytest.raises(RuntimeError, match="Cached Vina poses"):
        list(backend.batch(todo, tmp_path))

    def no_docking(*args, **kwargs):
        raise AssertionError("A cached calculation was repeated")

    monkeypatch.setattr(vg, "score_poses", real)
    monkeypatch.setattr(vg, "sample_poses", no_docking)
    a, b = list(backend.batch(todo, tmp_path))
    assert a.status == "scored" and a.components["CNNaffinity"] == a.score
    assert b.status == "invalid_ligand_or_pose"
    modes = json.loads((tmp_path / "poses/4.json").read_text())
    assert a.score == max(row["CNNaffinity"] for row in modes)
    assert vg.molecules_from_sdf((tmp_path / "poses/4.sdf").read_bytes())[0].GetProp("_Name") == "A"
    (tmp_path / "vina/4.sdf.gz").write_bytes(gzip.compress(b"changed"))
    with pytest.raises(ValueError, match="modified"):
        list(backend.batch(todo, tmp_path))
    backend.close()
