# ruff: noqa: E402
"""Closed-loop software checks. All labels in this file are synthetic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from aldock.study.campaign import choose, priority_indices, select, verify_selection
from aldock.study.catalogue import assemble, catalogue
from aldock.study.checks import ledger, pick
from aldock.study.design import Plan, initialize_run
from aldock.study.dock_batch import file_hash, lock_design
from aldock.study.graph_store import build
from aldock.study.screen_library import describe, reference
from aldock.study.shortlist import choose_clusters, ranked
from aldock.study.template import mcs_metrics, rmsds


def test_exact_tie_cutoff_and_duplicate_ids():
    assert priority_indices([0.7, 0.8, 0.7, 0.7], ["b", "c", "d", "a"], 2).tolist() == [1, 3]
    assert priority_indices([1] * 3, ["b", "c", "a"], 2).tolist() == [2, 0]
    with pytest.raises(ValueError):
        priority_indices([1.0, np.nan], ["b", "c"], 1)
    with pytest.raises(ValueError):
        priority_indices([1.0, 0.0], ["c", "c"], 1)


def test_full_pool_sign_and_linear_decay():
    x = pd.DataFrame(
        dict(CID=["g", "b", "c", "f"], mu=[0.2, 1.0, 50.0, 100.0], sigma=[5.0, 0.5, 1.0, 0.0])
    )
    d = Plan(batch=1, cycles=20)
    idx, w = choose(x, d, 1)
    assert w == 0.8 and x.CID.iloc[idx[0]] == "g"
    np.testing.assert_allclose(x.utility, (x.mu - 0.2) / 99.8)
    idx, w = choose(x, d, 20)
    assert w == 0.2 and x.CID.iloc[idx[0]] == "f"
    assert choose(x, Plan(batch=1, policy="greedy"), 1)[0].tolist() == [3, 2]
    y = x.copy()
    y["sigma"] = 1.0
    assert choose(y, d, 1)[0].tolist() == [3, 2]


def test_shape_is_not_binding_site_agreement():
    p = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    q = p @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + [4.0, 3.0, 2.0]
    frozen, fit = rmsds(p, q)
    assert frozen > 2 and fit < 1e-12
    assert rmsds(p, p * [-1, 1, 1])[1] > 0.1
    a = Chem.AddHs(Chem.MolFromSmiles("CC(C)C(=O)NCC"))
    assert AllChem.EmbedMolecule(a, randomSeed=22) == 0
    m = mcs_metrics(a, a)
    assert m["mcs_status"] == "matched" and m["fitted_rmsd"] < 1e-7


def test_cap_and_filter():
    x = pd.DataFrame(
        dict(
            CID=["a", "b", "c", "d", "e"],
            key=list("abcde"),
            status=["scored"] * 4 + ["failed"],
            pool_index=[3, 2, -1, 0, 1],
            passes=[True, False, True, True, None],
            CNNaffinity=[5, 10, 8, 5, np.nan],
        )
    )
    assert pick(x, 0, Plan(batch=1)).tolist() == [True, False, True, True, False]
    assert x.loc[pick(x, 1, Plan(batch=1)), "CID"].tolist() == ["c"]
    assert x.loc[pick(x, 1, Plan(batch=1, template=False)), "CID"].tolist() == ["b"]
    x["vina_min"] = -7.0
    x["vina_energy"] = -7.0
    x["pose"] = 1
    x = ranked(x, 1)
    assert x.CID.tolist() == ["a", "d"]
    x["cluster"] = 1
    assert choose_clusters(x, 1).CID.tolist() == ["a"]


def source(tmp_path):
    ref = Chem.AddHs(Chem.MolFromSmiles("Cc1ccc(O)cc1"))
    assert AllChem.EmbedMolecule(ref, randomSeed=20) == 0
    sdf = tmp_path / "ref.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        w.write(ref)
    receptor = tmp_path / "test.pdbqt"
    receptor.write_text("software test only")
    toy = pd.read_csv(Path(__file__).parents[1] / "examples/toy.csv")
    extra = pd.DataFrame(
        dict(
            CID=["dupe", "salt", "large", "long", "unsupported", "invalid", "charged"],
            SMILES=[
                toy.SMILES.iloc[0],
                "Cc1ccc([NH3+])cc1.[Cl-]",
                "C" * 35 + "c1ccc(O)cc1",
                "CCCCCCCCCCCCc1ccc(O)cc1",
                "Cc1ccc(B(O)O)cc1",
                "invalid",
                "Cc1ccc([NH3+])cc1C[NH3+]",
            ],
        )
    )
    d = pd.concat([toy[["CID", "SMILES"]], extra], ignore_index=True)
    path = tmp_path / "input.csv"
    d.rename(columns={"CID": "Catalog ID", "SMILES": "smiles"}).to_csv(path, index=False)
    return path, sdf, receptor


def prepare(tmp_path):
    path, ref, receptor = source(tmp_path)
    base = tmp_path / "catalogue"
    catalogue(path, {"T": ref}, base, jobs=1)
    counts = assemble(base)["T"]
    return path, ref, receptor, base, counts


def test_no_extra_filters_and_panel_initialization(tmp_path):
    path, ref, receptor, base, counts = prepare(tmp_path)
    assert (
        counts["invalid"] == 1 and counts["duplicate"] >= 1 and counts["incompatible_element"] >= 1
    )
    lookup = pd.read_parquet(base / "T" / "catalogue_parts")
    assert {"salt", "large", "long", "charged"} <= set(lookup.CID)
    assert not {"unsupported", "invalid", "dupe"} & set(lookup.CID)
    fp = reference(ref)
    for k in lookup.itertuples(index=False):
        obj = describe(k.row, k.CID, k.SMILES, [fp])
        assert obj[3] == k.key and obj[6] == k.fp
    panel = tmp_path / "panel.csv"
    panel.write_text("Catalog ID,smiles\n1," + lookup.SMILES.iloc[0] + "\n2,Oc1ccc(CCNCCN)cc1\n")
    root = tmp_path / "guided"
    design = Plan(initial=12, device="cpu")
    q = initialize_run(root, base / "T", ref, receptor, design, panel)
    assert q.key.is_unique and q.CID.is_unique
    assert (q.origin == "panel_overlap").sum() == 1 and (q.origin == "reference_panel").sum() == 1
    assert (q.pool_index < 0).sum() == 1
    pd.testing.assert_frame_equal(q, initialize_run(root, base / "T", ref, receptor, design, panel))
    with pytest.raises(ValueError, match="Design mismatch"):
        initialize_run(root, base / "T", ref, receptor, Plan(initial=13), panel)


def inject_round(root, k, plan):
    source = root / f"queue_{k:02d}.parquet"
    d = pd.read_parquet(source).drop(columns="fp")
    d["CNNaffinity"] = np.sin(d.heavy) + d.row * 0.01
    d["status"] = "scored"
    d["passes"] = True
    d.loc[0, "status"] = "invalid_ligand_or_pose"
    d.loc[0, "CNNaffinity"] = np.nan
    d.loc[1, "passes"] = False
    d["in_training"] = pick(d, k, plan)
    folder = root / f"scores_{k:02d}"
    folder.mkdir()
    file = folder / "evaluated.parquet"
    d.to_parquet(file, index=False)
    lock_design(
        folder / "audit.json",
        dict(
            queue_sha256=file_hash(source),
            evaluated_sha256=file_hash(file),
            added=int(d.in_training.sum()),
            requested=len(d),
        ),
    )


def test_closed_loop_dmpnn_and_changed_inputs(tmp_path):
    pytest.importorskip("chemprop")
    path, ref, receptor, base, counts = prepare(tmp_path)
    plan = Plan(initial=15, batch=3, cycles=2, members=2, device="cpu")
    build(base, jobs=1, batch_size=8)
    root = tmp_path / "primary"
    initial = initialize_run(root, base / "T", ref, receptor, plan)
    seen = set(initial.CID)
    for k in [1, 2]:
        inject_round(root, k - 1, plan)
        q = select(root, base / "T", k, plan)
        assert not seen & set(q.CID)
        pred = pd.read_parquet(root / f"selection_{k:02d}" / "predictions.parquet")
        assert len(pred) == counts["eligible"] - len(seen)
        assert not seen & set(pred.CID)
        assert (pred.sigma > 0).any()
        seen.update(q.CID)
        assert verify_selection(root, k, plan, readonly=True)
        if k == 1:
            pd.testing.assert_frame_equal(q, select(root, base / "T", k, plan))
    inject_round(root, 2, plan)
    final = ledger(root, 2)
    assert final.in_training.sum() == 13 + 2 * 3 and len(final) == 27
    bad = root / "selection_02" / "predictions.parquet"
    bad.write_bytes(bad.read_bytes() + b"0")
    with pytest.raises(ValueError, match="Modified selection"):
        verify_selection(root, 2, plan, readonly=True)
    record = root / "scores_00" / "audit.json"
    payload = json.loads(record.read_text())
    payload["queue_sha256"] = "a" * 64
    record.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Modified observations"):
        ledger(root, 2)


@pytest.mark.parametrize("method", ["ridge", "forest", "xgb", "mc_dropout"])
def test_nested_comparisons_raw_draws_and_recovery(tmp_path, method):
    if method == "xgb":
        pytest.importorskip("xgboost")
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    from aldock.study.design import ModelPlan, read_plan
    from aldock.study.fingerprint_fit import unpack

    _, ref, receptor, base, counts = prepare(tmp_path)
    root = tmp_path / method
    plan = ModelPlan(
        initial=15,
        draw_total=20,
        batch=3,
        cycles=2,
        device="cpu",
        surrogate=method,
        search_iterations=1,
        bootstrap=3,
    )
    q = initialize_run(root, base / "T", ref, receptor, plan)
    assert read_plan(root) == plan
    expected = initialize_run(
        tmp_path / "weighted", base / "T", ref, receptor, Plan(initial=20, device="cpu")
    )
    pd.testing.assert_frame_equal(q, expected.head(15))
    fp = GetMorganGenerator(radius=2, fpSize=1024)
    np.testing.assert_array_equal(
        unpack(q.fp.tolist()),
        np.stack([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in q.SMILES]),
    )
    inject_round(root, 0, plan)
    result = select(root, base / "T", 1, plan)
    assert len(result) == 6 and not (set(result.CID) & set(q.CID))
    pd.testing.assert_frame_equal(result, select(root, base / "T", 1, plan), check_exact=True)
    spec = json.loads((root / "selection_01/fit.json").read_text())
    assert spec["n"] == 13 and spec["method"] == method
    if method in ("forest", "xgb"):
        assert sorted(sum(spec["search"]["folds"], [])) == list(range(13))
        assert len(spec["search"]["trials"]) == 1
    raw = next((root / "selection_01/draws").glob("*.parquet"))
    with raw.open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="Modified raw predictions"):
        verify_selection(root, 1, plan)


def test_transfer_only_equivalent_fresh_matched_packets(tmp_path):
    import gzip

    from aldock.study.design import ModelPlan, sampler
    from aldock.study.dock_batch import pending
    from aldock.study.shared import transfer
    from aldock.vina_gnina import seed_for

    _, ref, receptor, base, _ = prepare(tmp_path)
    engine = tmp_path / "engine"
    engine.write_bytes(b"TEST")
    engine.chmod(0o700)
    dig = file_hash(engine)
    donor = tmp_path / "T_weighted_77"
    dest = tmp_path / "T_xgb_77"
    big = Plan(seed=77, initial=12, cnn_chunk=4)
    small = ModelPlan(seed=77, initial=8, draw_total=12, cnn_chunk=4, surrogate="xgb")
    for root, plan in [(donor, big), (dest, small)]:
        initialize_run(root, base / "T", ref, receptor, plan)
        lock_design(root / "engines.json", dict(gnina=dig, binary=dig, vina=dig, device=0))
        pending(
            root.name,
            sampler(plan, engine, receptor, ref),
            root / "queue_00.parquet",
            root / "poses_00",
        )
    assert transfer(donor, dest, dry_run=True) == {"checked": 8}
    poses = donor / "poses_00"
    init = pd.read_parquet(donor / "queue_00.parquet")
    records = []
    score = donor / "scores_00"
    score.mkdir()
    lock_design(
        score / "design.json",
        dict(
            command_sha256=dig,
            binary_sha256=dig,
            device=0,
            seed=big.cnn_seed,
            chunk=4,
            selection="max CNNaffinity, then minimum pose index",
            mode="score_only",
            docking=json.loads((poses / "design.json").read_text()),
        ),
    )
    for item in init.itertuples(index=False):
        record = dict(
            CID=item.CID,
            index=item.index,
            target=donor.name,
            status="docked",
            embed_seed=seed_for(big.vina_seed, item.CID, "embed"),
            vina_seed=seed_for(big.vina_seed, item.CID, "vina"),
        )
        for ext in ["sdf", "pdbqt"]:
            f = poses / f"{item.index}.{ext}.gz"
            f.write_bytes(gzip.compress(b"software QA", mtime=0))
            record[ext + "_sha256"] = file_hash(f)
        records.append(record)
        lock_design(poses / f"{item.index}.json", record)
    for part in range(3):
        packet = dict(docked=records[part * 4 : (part + 1) * 4], predictions=[{"test": part}])
        (score / f"batch_{part:04d}.json.gz").write_bytes(
            gzip.compress(json.dumps(packet).encode(), mtime=0)
        )
    for _ in range(2):
        assert transfer(donor, dest) == dict(shared=8, packets=2)
    assert not (dest / "scores_00/batch_0002.json.gz").exists()
    items = json.loads(gzip.decompress((dest / "scores_00/batch_0000.json.gz").read_bytes()))
    assert all(x["target"] == dest.name for x in items["docked"])
    assert items["predictions"] == [{"test": 0}]
    first = records[0]["index"]
    (dest / f"poses_00/{first}.sdf.gz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Conflicting"):
        transfer(donor, dest)
    file = dest / "design.json"
    settings = json.loads(file.read_text())
    settings["prior_outcomes_used"] = True
    file.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="fresh"):
        transfer(donor, dest, dry_run=True)
