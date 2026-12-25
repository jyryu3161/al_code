"""PDBQT polar hydrogen parents and the geometric fallback for receptors."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from aldock.study.directional import Partner, reference_pdbqt


def atom(serial, kind, x):
    return (
        f"ATOM  {serial:5d} {kind[0]:^4} UNL     1    {x:8.3f}{0:8.3f}{0:8.3f}"
        f"  1.00  0.00    0.00 {kind}"
    )


def mapped(idx="8 1 9 2", bonds="8 3", *, h=1.41, parent="P"):
    return "\n".join(
        [
            f"REMARK SMILES IDX {idx}",
            f"REMARK H PARENT {bonds}",
            atom(1, parent, 0.0),
            atom(2, "OA", -1.4),
            atom(3, "HD", h),
        ]
    )


def test_ph_retains_oxygen_acceptor_and_skips_hydrogen():
    row = Partner.parse(mapped())
    np.testing.assert_array_equal(row.acceptors, [1])
    assert len(row.donors) == len(row.hydrogens) == 0
    assert row.serials.tolist() == [1, 2, 3]


def test_map_wins_over_a_closer_alternative_and_accepts_line_wraps():
    block = "\n".join(
        [
            "REMARK SMILES IDX 8 1",
            "REMARK SMILES IDX 9 2",
            "REMARK H PARENT 8 3",
            "REMARK H PARENT 8 4",
            atom(1, "N", 0),
            atom(2, "OA", 1.90),
            atom(3, "HD", 1.0),
            atom(4, "HD", -1.0),
        ]
    )
    p = Partner.parse(block)
    assert p.donors.tolist() == [0, 0]
    assert p.hydrogens.tolist() == [2, 3]


def test_ph_does_not_remove_a_mapped_nh_in_the_same_structure():
    block = mapped(idx="8 1 9 2 10 4", bonds="8 3 10 5")
    row = Partner.parse("\n".join([block, atom(4, "N", 4), atom(5, "HD", 5)]))
    assert row.donors.tolist() == [3] and row.hydrogens.tolist() == [4]


def test_geometry_fallback_is_still_checked():
    p = Partner.parse(atom(1, "N", 0.0) + "\n" + atom(2, "HD", 1.01))
    assert p.donors.tolist() == [0] and p.hydrogens.tolist() == [1]
    with pytest.raises(ValueError, match="without donors"):
        Partner.parse(atom(1, "HD", 1.0))
    with pytest.raises(ValueError, match="Unresolved"):
        Partner.parse(atom(1, "N", 0.0) + "\n" + atom(2, "HD", 3.0))
    with pytest.raises(ValueError, match="Missing Meeko"):
        Partner.parse("REMARK SMILES IDX 1 1\n" + atom(1, "N", 0.0) + "\n" + atom(2, "HD", 1.01))


@pytest.mark.parametrize(
    "options, error",
    [
        ({"idx": "8 1 9"}, "Malformed"),
        ({"idx": "8 1 8 2"}, "Ambiguous"),
        ({"idx": "8 1 9 1"}, "Ambiguous"),
        ({"idx": "8 4"}, "Ambiguous"),
        ({"bonds": "8 0"}, "Malformed"),
        ({"bonds": "8 3 9 3"}, "inconsistent"),
        ({"bonds": ""}, "inconsistent"),
        ({"bonds": "1 3"}, "inconsistent"),
        ({"idx": "8 3 9 1"}, "inconsistent"),
        ({"h": 1.501}, "Unresolved"),
        ({"h": 0.649}, "Unresolved"),
        ({"parent": "C"}, "Unexpected HD"),
    ],
)
def test_invalid_mapping(options, error):
    with pytest.raises(ValueError, match=error):
        Partner.parse(mapped(**options))


def test_meeko_mapped_ligand_including_ph_and_nh():
    pytest.importorskip("meeko")
    mol = Chem.AddHs(Chem.MolFromSmiles("C[PH](=O)CCN"))
    assert AllChem.EmbedMolecule(mol, randomSeed=33) == 0
    block = reference_pdbqt(Chem.RemoveHs(mol))
    types = [line.split()[-1] for line in block.splitlines() if line.startswith("ATOM  ")]
    assert types.count("HD") == 3 and "P" in types
    query = Partner.parse(block)
    assert [types[i] for i in query.donors] == ["NA", "NA"]
    assert len(query.hydrogens) == 2
