"""Restore the optional 150-network archive and check predictions without a supplier catalogue.

Use the CPU or CUDA platform environment. This check does not refit a model or start docking.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import archives
import numpy as np
from recompute import TARGETS, check, read

MODEL_LOCK = Path(__file__).with_name("models.sha256")
ATOL = 1e-4


def restore(source, entry, info):
    """Restore only the named tensors expected by a native Chemprop model."""
    import torch
    from chemprop.models import MoleculeModel

    from aldock.study.chemprop_fit import Member, native_config

    network = MoleculeModel(native_config("cpu"))
    state = network.state_dict()
    with np.load(io.BytesIO(source.read(entry["file"])), allow_pickle=False) as weights:
        check(len(weights.files) == len(state) and set(weights.files) == set(state), "tensor names")
        tensors = {}
        for key, template in state.items():
            arr = weights[key]
            check(
                arr.dtype == np.float32
                and tuple(arr.shape) == tuple(template.shape)
                and np.isfinite(arr).all(),
                f"tensor contract for {key}",
            )
            tensors[key] = torch.from_numpy(arr)
    network.load_state_dict(tensors, strict=True)
    return Member(
        network.eval(),
        entry["center"],
        entry["scale"],
        np.array(info["validation"]),
        entry["seed"],
        info["split_seed"],
        entry["epoch"],
        entry["validation_mse"],
    )


def verify_round(source, name, info, requests, structures, probe):
    from aldock.config import ModelSpec
    from aldock.models import split_indices
    from aldock.study.chemprop_fit import Graphs

    i = info["cycle"]
    prior = requests.loc[(requests.cycle < i) & requests.in_training].reset_index(drop=True)
    key = hashlib.sha256("\n".join(prior.CID).encode()).hexdigest()
    check(
        info["training"] == len(prior) and key == info["training_order_sha256"], "training history"
    )
    seed = {"STK33": 42, "MAP2K4": 43}[name] + i * 1009
    check(info["split_seed"] == seed and len(info["members"]) == 5, "split or committee size")
    fit, val = split_indices(len(prior), ModelSpec(device="cpu"), seed)
    np.testing.assert_array_equal(val, info["validation"])
    y = prior.CNNaffinity.to_numpy(float)[fit]
    covered = structures[structures.cycle.eq(i)].merge(
        requests[requests.cycle.eq(i)], on=["CID", "cycle"], validate="one_to_one", how="inner"
    )
    check(len(covered) == int(structures.cycle.eq(i).sum()), "missing acquired structure")
    check(set(covered.CID).isdisjoint(prior.CID), "a future query entered training")
    graphs = Graphs(covered.SMILES) if len(covered) else None
    max_abs = 0.0
    probe_error = 0.0
    for j, entry in enumerate(info["members"]):
        check(
            entry["file"] == f"{name}/{i:02d}/member_{j}.npz"
            and entry["seed"] == seed + j * 100003,
            "checkpoint ordering",
        )
        np.testing.assert_allclose(
            [entry["center"], entry["scale"]], [y.mean(), y.std() or 1.0], rtol=0, atol=1e-12
        )
        net = restore(source, entry, info)
        actual = net.predict(probe, np.arange(4))
        expected = np.asarray(entry["probe"])
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0)
        probe_error = max(probe_error, float(np.abs(actual - expected).max()))
        if graphs is not None:
            pred = net.predict(graphs, np.arange(len(covered)))
            recorded = covered[f"member_{j}"].to_numpy(float)
            np.testing.assert_allclose(pred, recorded, rtol=0, atol=ATOL)
            max_abs = max(max_abs, float(np.abs(pred - recorded).max()))
    return dict(
        cycle=i,
        training=len(prior),
        validation=len(val),
        members=5,
        acquired_structures=len(covered),
        real_predictions=5 * len(covered),
        max_abs_error=max_abs,
        synthetic_predictions=20,
        probe_max_abs_error=probe_error,
    )


def verify(folder, models):
    from aldock.study.chemprop_fit import Graphs
    from aldock.study.demo import toy_panel
    from aldock.study.parameters import DEFAULT

    probe = Graphs(toy_panel().SMILES.iloc[:4])
    structures = read(folder / "03_data/cluster_members.csv")
    result = {}
    with ZipFile(models) as z:
        source = archives.Contents(z, 512 * 1024**2)
        source.read("README.txt")
        meta = json.loads(source.read("models.json"))
        check(
            meta["schema"] == "aldock-models/1"
            and set(meta["targets"]) == set(TARGETS)
            and meta["chemprop"] == version("chemprop")
            and meta["options"] == DEFAULT.network.model_dump(),
            "model release or configuration",
        )
        for t in TARGETS:
            requests = read(folder / f"03_data/records/{t}_requests.csv.gz")
            check(requests.target.eq(t).all() and requests.CID.is_unique, "request identity")
            info = meta["targets"][t]
            check([d["cycle"] for d in info] == list(range(1, 16)), "round sequence")
            subset = structures.loc[structures.target.eq(t), ["CID", "SMILES", "cycle"]]
            result[t] = [verify_round(source, t, r, requests, subset, probe) for r in info]
            print(t, "75 networks verified", flush=True)
        source.finish()
    rows = [r for history in result.values() for r in history]
    report = dict(
        targets=result,
        members=sum(r["members"] for r in rows),
        acquisition_predictions=sum(r["real_predictions"] for r in rows),
        synthetic_predictions=sum(r["synthetic_predictions"] for r in rows),
        max_abs_error=max(r["max_abs_error"] for r in rows),
        absolute_tolerance=ATOL,
        relative_tolerance=0,
        status="passed",
    )
    check(
        (report["members"], report["acquisition_predictions"], report["synthetic_predictions"])
        == (150, 9805, 600),
        "verification scope",
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("downloads/ALDock-data-v1.zip"))
    p.add_argument("--models", type=Path, default=Path("downloads/ALDock-models-v1.zip"))
    p.add_argument("--out", type=Path, default=Path("runs/model-audit.json"))
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new report path")
    if not __debug__:
        p.error("Run without Python optimization")
    data_digest = archives.authenticate(a.data, "data")
    model_digest = archives.sha256(a.models)
    check(
        model_digest == archives.parse(MODEL_LOCK.read_text())["ALDock-models-v1.zip"],
        "model archive SHA-256 differs from the release",
    )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "study"
        archives.unpack_data(a.data, folder)
        result = verify(folder, a.models)
    result["archive_sha256"] = {"data": data_digest, "models": model_digest}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print("PASS 150 networks, 9,805 acquisition predictions and 600 synthetic probes")


if __name__ == "__main__":
    main()
