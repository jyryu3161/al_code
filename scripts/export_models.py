"""Export trusted study checkpoints into a portable, pickle-free committee archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import tempfile
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from export_pools import TARGETS, digest, load, require, write

from aldock.study.chemprop_fit import Graphs, Member
from aldock.study.demo import toy_panel
from aldock.study.parameters import DEFAULT


def export(runs, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    probe = Graphs(toy_panel().SMILES.iloc[:4])
    index = np.arange(4)
    archive = {
        "schema": "aldock-models/1",
        "chemprop": version("chemprop"),
        "options": DEFAULT.network.model_dump(),
        "targets": {},
    }
    hashes = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dst = Path(tmp) / "output.zip"
        with ZipFile(dst, "w") as z:
            for t in TARGETS:
                archive["targets"][t] = []
                for i in range(1, 16):
                    work = runs / t / f"selection_{i:02d}"
                    rec = load(work / "record.json")
                    require(
                        digest(work / "record.json")
                        == load(work / "verified.json")["record_sha256"],
                        work,
                    )
                    require(digest(work / "committee.json") == rec["committee_sha256"], work)
                    model = load(work / "model.json")
                    require(digest(work / "training.parquet") == model["training_sha256"], work)
                    training = pd.read_parquet(work / "training.parquet", columns=["CID", "cycle"])
                    require((training.cycle < i).all() and training.CID.is_unique, work)
                    committee = load(work / "committee.json")
                    require(
                        len(committee["members"]) == 5 and len(training) == committee["n_training"],
                        work,
                    )
                    metadata = {
                        "cycle": i,
                        "training": len(training),
                        "training_order_sha256": hashlib.sha256(
                            "\n".join(training.CID).encode()
                        ).hexdigest(),
                        "validation": committee["validation_indices"],
                        "split_seed": model["seed"],
                        "committee_sha256": rec["committee_sha256"],
                        "members": [],
                    }
                    archive["targets"][t].append(metadata)
                    for j, info in enumerate(committee["members"]):
                        f = work / f"member_{j}.pt"
                        require(info["file"] == f.name and digest(f) == info["sha256"], f)
                        member = Member.load(f, "cpu")
                        require(
                            member.options == DEFAULT.network
                            and member.seed == info["seed"]
                            and member.split_seed == metadata["split_seed"]
                            and member.epoch == info["epoch"]
                            and member.best_loss == info["validation_mse"],
                            f,
                        )
                        np.testing.assert_array_equal(member.validation, metadata["validation"])
                        state = {
                            k: v.detach().cpu().numpy()
                            for k, v in member.network.state_dict().items()
                        }
                        require(
                            all(
                                v.dtype == np.float32 and np.isfinite(v).all()
                                for v in state.values()
                            ),
                            f,
                        )
                        buffer = io.BytesIO()
                        np.savez(buffer, **state)
                        path = f"{t}/{i:02d}/member_{j}.npz"
                        write(z, path, buffer.getvalue(), hashes)
                        metadata["members"].append(
                            dict(
                                file=path,
                                source_sha256=info["sha256"],
                                seed=member.seed,
                                center=member.center,
                                scale=member.scale,
                                epoch=member.epoch,
                                validation_mse=member.best_loss,
                                probe=member.predict(probe, index).tolist(),
                            )
                        )
                    print(t, i, "OK", flush=True)
            write(z, "models.json", archive, hashes)
            write(
                z,
                "README.txt",
                (
                    b"ALDock committees, aldock-models/1. Each NPZ contains numeric float32 tensors only.\n"
                    b"Use the matching software and ALDock-data-v1.zip. Run python paper/check_models.py --help.\n"
                    b"The first four synthetic demo structures serve as numerical probes. No supplier structures\n"
                    b"or product IDs are included. Each network was fit before its indicated acquisition.\n"
                    b"These models estimate the computed docking endpoint in the original study domain.\n"
                ),
                hashes,
            )
            write(
                z,
                "SHA256SUMS",
                "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())).encode(),
                hashes,
            )
        with ZipFile(dst) as z:
            require(z.testzip() is None and len(z.namelist()) == 153, dst)
        dst.rename(out)
    print(digest(out), out.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, help="Directory holding the STK33 and MAP2K4 study runs")
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    export(args.runs, args.destination)
