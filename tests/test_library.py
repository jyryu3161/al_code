import csv
from contextlib import closing

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from aldock.config import Library, Replay
from aldock.library import Pool, initial_indices, prepare
from aldock.oracles import ReplayOracle


def test_stereo_deduplication_alias_resolution_and_packed_bits(tmp_path):
    main, extra = tmp_path / "in.csv", tmp_path / "initial.csv"
    main.write_text(
        "Catalog ID,smiles,score\nA,C[C@@H](O)CC,-5\nB,C[C@H](O)CC,-6\n"
        "C,OCC,\nD,CCO,-3\nE,CC.Cl,-2\nF,[SiH4],-1\nG,bad_smiles,\n"
    )
    extra.write_text("CID,SMILES\nX,CCO\nH,CCC\n")
    cfg = Library(csv=main, initial_csv=extra)
    stats = prepare(cfg, tmp_path / "cache", Replay())
    assert stats["accepted"] == 4 and stats["initial_eligible"] == 2
    assert stats["duplicate_structure"] == 2
    assert (
        stats["unsupported_element"] == stats["multiple_fragments"] == stats["invalid_smiles"] == 1
    )
    with closing(Pool(tmp_path / "cache", cfg)) as p, closing(ReplayOracle(p.path)) as oracle:
        assert p.ids.tolist() == ["A", "B", "C", "H"]
        assert p.initial.tolist() == [2, 3]
        assert oracle.observe(2, "C", "", tmp_path).score == -3
        assert oracle.observe(3, "H", "", tmp_path).status == "missing_label"
        with pytest.raises(ValueError):
            oracle.observe(1, "A", "", tmp_path)
        f = GetMorganGenerator(radius=2, fpSize=1024)
        expected = np.stack(
            [f.GetFingerprintAsNumPy(Chem.MolFromSmiles(p.structure(i))) for i in range(4)]
        )
        np.testing.assert_array_equal(expected, p.features(np.arange(4)))
        assert p.scaffolds(np.array([2, 3])) == ["", ""]
    with (tmp_path / "cache/exclusions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert next(r for r in rows if r["cid"] == "X")["canonical_cid"] == "C"


@pytest.mark.parametrize(
    "lines,reason",
    [
        ("CID,SMILES,score\n1,CO,-1\n1,CC,-2", "Conflicting structures"),
        ("CID,SMILES,score\n1,CO,-1\n2,OC,-2", "Conflicting scores"),
        ("CID,SMILES,score\n1,CO,inf", "Non-finite"),
        ("CID,SMILES,score\n1,CO,-2,e", "number of fields"),
        ("CID,SMILES,score\n1,CO", "number of fields"),
        ("CID,SMILES,score,score\n1,CO,1,1", "one CID"),
        ("CID,SMILES\n1,CO", "Missing replay"),
        ("CID,SMILES,score\n1,,", "No eligible"),
    ],
)
def test_bad_tables_fail_closed(tmp_path, lines, reason):
    path = tmp_path / "in.csv"
    path.write_text(lines + "\n")
    with pytest.raises(ValueError, match=reason):
        prepare(Library(csv=path), tmp_path / "cache", Replay())


def test_similarity_filter_uses_declared_graph(tmp_path):
    path = tmp_path / "lib.csv"
    path.write_text("CID,SMILES\na,OC\nb,NCCN\n")
    cfg = Library(csv=path, reference_smiles="CO", similarity_min=1)
    stats = prepare(cfg, tmp_path / "cache")
    assert stats["accepted"] == stats["below_similarity"] == 1
    with pytest.raises(ValueError, match="different"):
        prepare(cfg, tmp_path / "different", reference=Chem.MolFromSmiles("CCO"))


def test_initial_draw_is_without_replacement():
    a = initial_indices(10, np.array([1, 5]), 7, 53)
    assert set(a[:2]) == {1, 5} and len(set(a)) == 7
    np.testing.assert_array_equal(a, initial_indices(10, np.array([1, 5]), 7, 53))
    assert set(initial_indices(10, np.array([1, 3, 5]), 2, 4)) <= {1, 3, 5}
    with pytest.raises(ValueError):
        initial_indices(1, np.array([], dtype=int), 2, 1)
