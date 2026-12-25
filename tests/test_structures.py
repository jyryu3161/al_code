import os
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aldock.config import PoseSpec, QuickVina
from aldock.oracles import QuickVinaOracle, parse_modes, seed_for
from aldock.pose import (
    PoseEvaluator,
    common_geometry,
    coordinates,
    in_place_rmsd,
    reference_molecule,
)


def conformer(smi):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(m, randomSeed=132) == 0
    return Chem.RemoveHs(m)


def shifted(m, shift):
    copy = Chem.Mol(m)
    for i, xyz in enumerate(coordinates(m) + np.array(shift)):
        copy.GetConformer().SetAtomPosition(i, xyz)
    return copy


def test_translation_and_rotation_are_not_erased():
    xyz = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert in_place_rmsd(xyz, xyz + [3, 4, 0]) == 5
    assert in_place_rmsd(xyz, xyz * np.array([-1, -1, 1])) == pytest.approx(np.sqrt(8 / 3))
    for value in [xyz[:1], np.ones(4), np.full((3, 3), np.inf)]:
        with pytest.raises(ValueError):
            in_place_rmsd(xyz, value)


def test_symmetric_correspondences_are_recovered_or_reported():
    m = conformer("c1ccccc1")
    rev = Chem.RenumberAtoms(m, [3, 4, 5, 0, 1, 2])
    good = common_geometry(m, rev, PoseSpec())
    assert good.atoms == 6 and good.coverage == 1 and good.rmsd == pytest.approx(0)
    bad = common_geometry(m, m, PoseSpec(max_matches=1))
    assert bad.reason == "mapping_limit" and bad.rmsd is None
    away = common_geometry(m, shifted(m, [8, 0, 0]), PoseSpec())
    assert away.rmsd == pytest.approx(8)
    assert common_geometry(m, conformer("N"), PoseSpec()).reason == "no_mcs"


def receptor(path, xyz):
    x, y, z = xyz
    path.write_text(
        f"ATOM      1  N   GLY A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           N  \n"
    )


def test_polar_contacts_are_residue_proximity_and_have_empty_denominator_guard(tmp_path):
    m = conformer("Oc1ccccc1")
    p = tmp_path / "r.pdb"
    receptor(p, coordinates(m)[0])
    evaluator = PoseEvaluator(p, m, PoseSpec(mode="filter"))
    good = evaluator.evaluate(m)
    assert good.passed and good.contact_jaccard == 1 and good.residues == "A:GLY1"
    far = evaluator.evaluate(shifted(m, [15, 0, 0]))
    assert not far.passed and far.contact_jaccard == 0 and "rmsd" in far.reason
    with pytest.raises(ValueError, match="No reference"):
        PoseEvaluator(p, conformer("CC"), PoseSpec(mode="filter"))
    none = PoseEvaluator(p, conformer("CC"), PoseSpec(mode="report")).evaluate(m)
    assert (
        none.contact_jaccard is None and not none.passed and "insufficient_overlap" in none.reason
    )


def test_sdf_must_be_single_and_3d(tmp_path):
    p = tmp_path / "r.sdf"
    m = conformer("CCO")
    with Chem.SDWriter(str(p)) as out:
        out.write(m)
    assert Chem.MolToSmiles(reference_molecule(p)) == "CCO"
    with Chem.SDWriter(str(p)) as out:
        out.write(m)
        out.write(m)
    with pytest.raises(ValueError, match="exactly one"):
        reference_molecule(p)
    with pytest.raises(ValueError, match="3D"):
        coordinates(Chem.MolFromSmiles("CCO"))


def test_mode_parser_pairs_coordinates_to_energy():
    first = "MODEL 1\nREMARK VINA RESULT: -5.42 0 0\nATOM  1\nENDMDL\n"
    second = "MODEL 2\nREMARK VINA RESULT: -9 1 0\nATOM  2\nENDMDL\n"
    value, block = min(parse_modes(first + second), key=lambda row: row[0])
    assert value == -9 and "ATOM  2" in block
    for text in (
        first[:-7],
        first + "MODEL 2\n",
        first.replace("-5.42", "nan"),
        "empty",
        first.replace("ATOM  ", "X"),
    ):
        with pytest.raises(ValueError):
            parse_modes(text)
    assert seed_for(1, "a", "embed") == seed_for(1, "a", "embed")
    assert 0 < seed_for(1, "a", "0") < 2**31
    assert seed_for(1, "b", "0") != seed_for(1, "a", "0")


@pytest.mark.live
def test_seeded_qvina_and_restore(tmp_path):
    if not all(os.environ.get(k) for k in ("ALDOCK_QVINA", "ALDOCK_RECEPTOR", "ALDOCK_REFERENCE")):
        pytest.skip(
            "Set ALDOCK_QVINA, ALDOCK_RECEPTOR and ALDOCK_REFERENCE to run the integration check"
        )
    cfg = QuickVina(
        kind="qvina",
        executable=Path(os.environ["ALDOCK_QVINA"]).resolve(),
        receptor=Path(os.environ["ALDOCK_RECEPTOR"]).resolve(),
        reference_sdf=Path(os.environ["ALDOCK_REFERENCE"]).resolve(),
        exhaustiveness=1,
        modes=2,
        cpu=1,
    )
    reference = reference_molecule(cfg.reference_sdf)
    oracle = QuickVinaOracle(cfg, reference, PoseSpec(mode="report"), seed=71)
    a, b = [oracle.observe(i, "amine", "Nc1ccccc1", tmp_path) for i in range(2)]
    assert a.status == "scored" and a == b
    assert (tmp_path / "poses/0.pdbqt").read_bytes() == (tmp_path / "poses/1.pdbqt").read_bytes()
    assert Chem.MolToSmiles(reference_molecule(tmp_path / "poses/1.sdf")) == "Nc1ccccc1"
