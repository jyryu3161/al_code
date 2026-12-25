"""Replay the two recorded primary screens from data records. No engine is invoked."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import archives
import numpy as np
import pandas as pd
import pools
import priority
import recompute
import structures
import tables
from recompute import TARGETS, check, read


def refit(data, out):
    """Extra check of the nonlinear projection. Always retain the original coordinate file."""
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from umap import UMAP

    fp = GetMorganGenerator(radius=2, fpSize=2048)
    groups = read(data / "cluster_members.csv")
    original = read(data / "embedding.csv")
    report = {}
    for t in TARGETS:
        rows = groups[groups.target.eq(t)]
        ordered = np.stack([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in rows.SMILES])
        coords = UMAP(
            n_components=50,
            n_neighbors=15,
            min_dist=0.1,
            metric="jaccard",
            init="spectral",
            random_state=42,
            n_jobs=1,
        ).fit_transform(ordered.astype(bool))
        saved = original[original.target.eq(t)].iloc[:, 2:].to_numpy(dtype=np.float32)
        labels = priority.km(coords, 30)
        selected = rows.assign(cluster=labels).drop_duplicates("cluster").CID.tolist()
        expected = rows.drop_duplicates("cluster").CID.tolist()
        report[t] = {
            "coordinates_identical": bool(np.array_equal(coords, saved)),
            "cluster_ids_identical": bool(np.array_equal(labels, rows.cluster)),
            "representatives_identical": selected == expected,
            "n_shared": len(set(selected) & set(expected)),
        }
        np.save(out / f"{t}_umap_refit.npy", coords, allow_pickle=False)
        print(t, "UMAP", report[t], flush=True)
        check(selected == expected, f"{t} UMAP produced different representatives on this host")
    return report


def replay(src, dest, options):
    data = src / "03_data"
    metadata = json.loads((src / "dataset.json").read_text(encoding="utf-8"))
    check(
        metadata["schema"] == "aldock-paper/1" and metadata["targets"] == list(TARGETS),
        "unexpected dataset",
    )
    dest.mkdir()
    analysis = dest / "analysis"
    analysis.mkdir()
    results = recompute.rebuild(src)
    for name, frame in results.items():
        path = name + ".csv"
        pd.testing.assert_frame_equal(
            frame, read(data / path), rtol=1e-8, atol=1e-8, check_dtype=False
        )
        frame.to_csv(analysis / path, index=False)
    print("PASS nine summaries recomputed from request and pose ledgers", flush=True)
    picks = priority.run(src, analysis / "selection")
    assignments = structures.verify(src, picks)
    assignments["purchase_priority"] = assignments.selection_rank.le(10)
    output_columns = [
        "target",
        "assay_id",
        "CID",
        "selection_rank",
        "cluster",
        "nomination_rank",
        "CNNaffinity",
        "purchase_priority",
    ]
    assignments[output_columns].to_csv(dest / "assignments.csv", index=False)
    assignments.loc[assignments.purchase_priority, output_columns].to_csv(
        dest / "priority.csv", index=False
    )
    summary = results["summary"]
    report = {
        "environment": {
            "python": platform.python_version(),
            "architecture": platform.machine(),
            **{
                lib: version(lib)
                for lib in (
                    "numpy",
                    "scipy",
                    "pandas",
                    "scikit-learn",
                    "umap-learn",
                    "rdkit",
                    "matplotlib",
                    "numba",
                    "llvmlite",
                )
            },
        },
        "targets": summary[
            [
                "target",
                "requested",
                "scored",
                "failed",
                "poses",
                "eligible_ranked",
                "clustered",
                "nominated",
            ]
        ].to_dict("records"),
        "priority_products": int(picks.CID.nunique()),
        "assignments": len(assignments),
        "unique_products": int(assignments.CID.nunique()),
        "computed_summary_tables": list(results),
        "screening_or_training_run": False,
    }
    if options.pools:
        report["pools"] = pools.verify(src, options.pools, dest)
    if options.refit_umap:
        report["umap_refit"] = refit(data, dest)
    # Feed the calculations above, not the deposited summaries, into typesetting.
    # src lives in an isolated temporary directory and is discarded on completion.
    shutil.copytree(analysis, data, dirs_exist_ok=True)
    tables.write(src, dest / "tables")
    files = sorted((dest / "tables").glob("*.csv"))
    check(len(files) == 7, "expected Table 1 and S1 to S6")
    for table in files:
        check(
            table.read_bytes() == (data / "tables" / table.name).read_bytes(),
            f"changed {table.name}",
        )
    report["matching_print_tables"] = [f.stem for f in files]
    print("PASS seven regenerated publication tables, byte for byte", flush=True)
    if not options.no_figures:
        import figures

        folder = dest / "figures"
        folder.mkdir()
        for fn in (figures.overview, figures.predictions, figures.yields, figures.diversity):
            fn(data, folder)
        check(len(list(folder.glob("Figure_*"))) == 12, "expected four figures in three formats")
        matches = {
            k: archives.sha256(folder / k) == digest
            for k, digest in metadata["figure_png_sha256"].items()
        }
        report["figure_png_matches"] = matches
        if not all(matches.values()):
            print(
                "Rendering differs from the reference PNGs. Check fonts and graphics libraries.",
                file=sys.stderr,
            )
            check(not options.strict_figures, "strict PNG comparison failed")
    return report


def run(opts):
    if not __debug__:
        raise ValueError("Run without Python's optimization flag to keep all checks active.")
    if opts.no_figures and opts.strict_figures:
        raise ValueError("The two figure options are incompatible")
    if opts.out.exists() and (not opts.out.is_dir() or any(opts.out.iterdir())):
        raise ValueError(f"Use a fresh or empty output directory. Keeping {opts.out} intact.")
    hashes = {"data": archives.authenticate(opts.data, "data")}
    if opts.pools:
        hashes["pools"] = archives.authenticate(opts.pools, "pools")
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=opts.out.parent) as tmp:
        source = Path(tmp) / "source"
        output = Path(tmp) / "results"
        archives.unpack_data(opts.data, source)
        report = replay(source, output, opts)
        report["archive_sha256"] = hashes
        report["status"] = "passed"
        (output / "verification.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (output / "SHA256SUMS").write_text(
            "".join(
                f"{archives.sha256(f)}  {f.relative_to(output).as_posix()}\n"
                for f in sorted(output.rglob("*"))
                if f.is_file()
            ),
            encoding="utf-8",
        )
        output.rename(opts.out)
    print("PASS 131,072 requests, 366,947 poses, 60 assignments and 20 priorities")
    print("Results:", opts.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("downloads/ALDock-data-v1.zip"))
    parser.add_argument(
        "--pools",
        type=Path,
        help="Optional ALDock-pools-v1.zip to verify the full acquisition orders",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/paper"))
    parser.add_argument(
        "--refit-umap",
        action="store_true",
        help="Relearn both 50-D embeddings from molecular fingerprints and compare representatives",
    )
    parser.add_argument(
        "--no-figures", action="store_true", help="Skip graphics while retaining table checks"
    )
    parser.add_argument(
        "--strict-figures", action="store_true", help="Also require byte-identical rendered PNGs"
    )
    try:
        run(parser.parse_args())
    except (ValueError, FileNotFoundError, AssertionError) as exc:
        parser.exit(2, f"Reproduction stopped: {exc or 'consistency check failed'}\n")


if __name__ == "__main__":
    main()
