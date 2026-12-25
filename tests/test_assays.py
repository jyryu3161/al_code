"""Artificial assay records with deliberately shared IDs across targets."""

# ruff: noqa: E402
import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from aldock.study.assays import ID, concentration_response, forms, read, scan


def fixed():
    return pd.DataFrame(
        [
            dict(
                target=t,
                assay_id=f"{t}-{n:02d}",
                selection_rank=n,
                CID=f"Z{n:04d}",
                order_sha256="d" * 64,
            )
            for t in ("X", "Y")
            for n in range(1, 31)
        ]
    )


def test_screen_60_assignments_duplicated_graph_between_targets(tmp_path):
    order = fixed()
    forms(order, tmp_path)
    data = read(tmp_path / "screen_form.csv")
    assert len(data) == 60 and data.CID.nunique() == 30
    with pytest.raises(ValueError):
        scan(order, data)
    data["report_id"] = "TEST"
    data["percent_control"] = np.tile([49.99, 50.0, 105.0], 20)
    result = scan(order, data.sample(frac=1, random_state=1))
    assert result.primary_hit.sum() == 20
    assert result.percent_control.max() == 105
    assert result.assay_id.tolist() == order.assay_id.tolist()
    with pytest.raises(ValueError):
        scan(order, data.iloc[:-1])
    with pytest.raises(ValueError):
        scan(order, pd.concat([data.iloc[:59], data.head(1)]))
    for col, value in [
        ("CID", "Z2000"),
        ("target", "Y"),
        ("order_sha256", "q" * 64),
        ("percent_control", np.inf),
    ]:
        broken = data.copy()
        broken.loc[0, col] = value
        with pytest.raises(ValueError):
            scan(order, broken)


def measurements():
    head = fixed()[ID].iloc[0].to_dict()
    signal = []
    reported = []
    for j in (1, 2):
        for well, dose in enumerate([0] * 3 + [2**i for i in range(11)]):
            signal.append(
                dict(
                    **head,
                    replicate=j,
                    well=f"C{well}",
                    concentration_nM=dose,
                    signal=100 * j / (1 + dose / 100),
                    report_id="TEST",
                )
            )
        reported.append(
            dict(
                **head,
                replicate=j,
                relation=">" if j == 2 else "=",
                Kd_nM=1024 if j == 2 else 101,
                report_id="TEST",
            )
        )
    return pd.DataFrame(signal), pd.DataFrame(reported)


def test_explicit_limits_and_per_replicate_normalization():
    data, kd = measurements()
    x, result = concentration_response(fixed(), data, kd)
    assert x.loc[x.concentration_nM == 0, "percent_control"].eq(100).all()
    assert result.relation.tolist() == ["=", ">"]
    assert result.Kd_nM.tolist() == [101, 1024]
    np.testing.assert_array_equal(x.percent_control[:14], x.percent_control[14:])
    assert x.solvent_mean.nunique() == 2
    with pytest.raises(ValueError):
        concentration_response(fixed(), data.iloc[1:], kd)
    with pytest.raises(ValueError):
        concentration_response(fixed(), data, kd.head(1))
    with pytest.raises(ValueError):
        concentration_response(fixed(), data, kd.assign(relation="approx"))
    data.loc[27, "concentration_nM"] = 1023
    with pytest.raises(ValueError, match="grids"):
        concentration_response(fixed(), data, kd)


def test_frozen_two_target_affinity_and_pose_identity(tmp_path):
    """All structures, scores and audit packets are test fixtures in a temporary folder."""
    import gzip

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from aldock.study.assays import frozen
    from aldock.study.design import Plan
    from aldock.study.dock_batch import file_hash, lock_design
    from aldock.study.shortlist import freeze, representatives
    from aldock.vina_gnina import sdf_bytes

    pytest.importorskip("umap")
    plan = Plan(initial=8, batch=2, cycles=1, clusters=3, top=10, device="cpu")
    targets = {}
    structures = [
        "CCOC",
        "CCO",
        "CCN",
        "CCC",
        "CNC",
        "CC1CC1",
        "CC1CCCCC1",
        "COC",
        "COCCN",
        "COCCC",
        "Cc1ccccc1",
        "CCCC",
    ]
    for target in ("A", "B"):
        root = tmp_path / target
        root.mkdir()
        lock_design(root / "design.json", dict(target=target))
        targets[target] = root
        for cycle, indices in enumerate([range(8), range(8, 12)]):
            out = root / f"scores_{cycle:02d}"
            out.mkdir()
            rows = []
            for i in indices:
                mol = Chem.AddHs(Chem.MolFromSmiles(structures[i]))
                assert AllChem.EmbedMolecule(mol, randomSeed=44) == 0
                cid = f"id_{i:02d}"
                mol.SetProp("_Name", cid)
                low = -5 - 0.1 * (i % 5)
                pose = 1 + i % 2
                energy = low + 0.2 * (pose - 1)
                label = 5.0 + 0.1 * i
                for key, val in dict(
                    vina_min=low,
                    vina_energy=energy,
                    CNNaffinity=label,
                    CNNscore=0.4,
                    pose_rank=pose,
                ).items():
                    mol.SetProp(key, str(val))
                path = out / f"{i}.sdf.gz"
                path.write_bytes(gzip.compress(sdf_bytes([mol]), mtime=0))
                rows.append(
                    dict(
                        CID=cid,
                        SMILES=structures[i],
                        key=structures[i],
                        cycle=cycle,
                        pool_index=i,
                        index=i,
                        target=target,
                        passes=True,
                        in_training=True,
                        n_modes=2,
                        status="scored",
                        vina_min=low,
                        vina_energy=energy,
                        CNNaffinity=label,
                        CNNscore=0.4,
                        pose=pose,
                        best_sha256=file_hash(path),
                        fitted_rmsd=0.3,
                        fixed_rmsd=3.0,
                        mcs_atoms=2,
                        mcs_fraction=0.2,
                        underdetermined=True,
                        direction_jaccard=0.5,
                        direction_contacts="test",
                    )
                )
            frame = pd.DataFrame(rows)
            path = out / "evaluated.parquet"
            frame.to_parquet(path, index=False)
            queue = root / f"queue_{cycle:02d}.parquet"
            frame[["CID", "index"]].to_parquet(queue, index=False)
            lock_design(
                out / "audit.json",
                dict(
                    queue_sha256=file_hash(queue),
                    evaluated_sha256=file_hash(path),
                    added=len(rows),
                    requested=len(rows),
                ),
            )
            if cycle:
                (root / "selection_01").mkdir()
            lock_design(
                root / ("selection_01/record.json" if cycle else "initial.json"),
                dict(queue_sha256=file_hash(queue)),
            )
        selected = representatives(root, plan)
        assert len(selected) == 3 and selected.cluster.nunique() == 3
        out = root / "experimental"
        data = read(out / "all_ranks.csv")
        assert data.CID.tolist() == [f"id_{i:02d}" for i in range(11, -1, -1)]
        assert data.nomination_rank.tolist() == list(range(1, 13))
        assert not data.consensus_rank.equals(data.nomination_rank)
        expected = read(out / "cluster_members.csv")
        assert expected.CID.tolist() == data.CID.tolist()[:10]
        assert "consensus_rank" not in expected and "mean_rank" not in selected
        assert selected.CID.tolist() == expected.drop_duplicates("cluster").CID.tolist()
        assert selected.CID.iloc[0] == "id_11"
        assert selected.CNNaffinity.is_monotonic_decreasing
        for mol in Chem.SDMolSupplier(str(out / "poses.sdf")):
            assert mol.HasProp("nomination_rank") and not mol.HasProp("mean_rank")
    dest = tmp_path / "frozen"
    freeze(targets, dest, count=3)
    table = frozen(dest)
    assert len(table) == 6 and table.CID.nunique() == 3
    altered = dest / "B_cluster_members.csv"
    altered.write_bytes(altered.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Changed nomination"):
        frozen(dest)
